from pathlib import Path
import time
import numpy as np
import pandas as pd

try:
    import requests
except ImportError:
    requests = None
import urllib.request

from src.feature_extractor import (
    FEATURE_COLUMNS,
    extract_feature_vector_from_parsed,
    extract_features_from_record,
)
from src.email_parser import parse_eml_file

PUBLIC_DATASETS = {
    "ceas08": {
        "filename": "CEAS_08.csv",
        "url": "https://huggingface.co/datasets/kudzaiprichard/aura-phishing-email-corpus/resolve/main/CEAS_08.csv",
        "description": "CEAS 2008 Real Phishing & Legitimate Email Corpus (~39,154 emails)",
    },
    "spamassassin": {
        "filename": "SpamAssasin.csv",
        "url": "https://huggingface.co/datasets/kudzaiprichard/aura-phishing-email-corpus/resolve/main/SpamAssasin.csv",
        "description": "Apache SpamAssassin Real Email Corpus (~5,809 emails)",
    },
    "nazario": {
        "filename": "Nazario.csv",
        "url": "https://huggingface.co/datasets/kudzaiprichard/aura-phishing-email-corpus/resolve/main/Nazario.csv",
        "description": "Jose Nazario Real Phishing Corpus (~1,565 emails)",
    },
    "nigerian": {
        "filename": "Nigerian_5.csv",
        "url": "https://huggingface.co/datasets/kudzaiprichard/aura-phishing-email-corpus/resolve/main/Nigerian_5.csv",
        "description": "Nigerian Scam Real Email Corpus (~3,332 emails)",
    },
}


def download_public_dataset(preset_name: str, data_dir: Path) -> Path:
    key = preset_name.lower().strip()
    if key not in PUBLIC_DATASETS:
        raise ValueError(f"Непозната база данни '{preset_name}'. Поддържани: {list(PUBLIC_DATASETS.keys()) + ['multi']}")

    info = PUBLIC_DATASETS[key]
    data_dir.mkdir(parents=True, exist_ok=True)
    out_path = data_dir / info["filename"]

    if out_path.exists() and out_path.stat().st_size > 10_000:
        print(f"[Кеш] Използва се локалното копие: {out_path} ({out_path.stat().st_size / (1024*1024):.1f} MB)")
        return out_path

    print(f"Изтегляне на реална публична база: {info['description']}...")
    print(f"URL: {info['url']}")

    if requests is not None:
        with requests.get(info["url"], stream=True, timeout=60) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            downloaded = 0
            with open(out_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total > 0:
                            pct = downloaded * 100 / total
                            print(f"\r  Изтеглени: {downloaded / (1024*1024):.1f} / {total / (1024*1024):.1f} MB ({pct:.0f}%)", end="", flush=True)
            print()
    else:
        urllib.request.urlretrieve(info["url"], out_path)

    print(f"Готово! Записано в: {out_path}")
    return out_path


def _extract_matrix_from_raw_email_df(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray | None, pd.DataFrame]:
    t0 = time.time()
    col_map = {c.lower().strip(): c for c in df.columns}
    sender_col = col_map.get("sender") or col_map.get("from")
    receiver_col = col_map.get("receiver") or col_map.get("to")
    subject_col = col_map.get("subject")
    body_col = col_map.get("body") or col_map.get("text") or col_map.get("email_text")
    label_col = col_map.get("label") or col_map.get("class")
    urls_col = col_map.get("urls")

    before = len(df)
    dedup_cols = [c for c in (sender_col, subject_col, body_col) if c is not None]
    if dedup_cols:
        df = df.drop_duplicates(subset=dedup_cols).reset_index(drop=True)
    removed = before - len(df)
    if removed > 0:
        print(f"Премахнати дублирани имейли (против data leakage): {removed} (остават {len(df)})")

    senders = df[sender_col].fillna("").tolist() if sender_col else [""] * len(df)
    receivers = df[receiver_col].fillna("").tolist() if receiver_col else [""] * len(df)
    subjects = df[subject_col].fillna("").tolist() if subject_col else [""] * len(df)
    bodies = df[body_col].fillna("").tolist() if body_col else [""] * len(df)
    urls_vals = df[urls_col].fillna(0).tolist() if urls_col else [None] * len(df)

    print(f"Извличане на {len(FEATURE_COLUMNS)} технически признака (домейн, URL, структура) от {len(df)} реални имейла...")
    feat_rows = [
        extract_features_from_record(s, r, subj, b, urls_flag=u)
        for s, r, subj, b, u in zip(senders, receivers, subjects, bodies, urls_vals)
    ]
    feat_df = pd.DataFrame(feat_rows)[FEATURE_COLUMNS]
    X = feat_df.astype(np.float32).values

    y = None
    if label_col is not None:
        raw_y = df[label_col]
        if raw_y.dtype == object:
            y = raw_y.astype(str).str.lower().isin(["1", "spam", "phishing", "phishing email", "malicious"]).astype(int).values
        else:
            y = raw_y.astype(int).values

    print(f"Извличането завърши за {time.time() - t0:.2f} s.")
    return X, y, feat_df


def load_any_dataset(dataset_arg: str | Path, data_dir: Path) -> tuple[np.ndarray, np.ndarray | None, pd.DataFrame, str]:
    """
    Universal real-dataset loader:
      - 'multi': Combines CEAS_08 + SpamAssassin + Nazario (~46,500 real emails) for broad generalization
      - 'ceas08', 'spamassassin', 'nazario', 'nigerian': Single real public corpus
      - Comma-separated combination, e.g. 'ceas08,nazario'
      - Any local CSV file or folder of .eml files (legit/ and phishing/)
    """
    arg_str = str(dataset_arg).strip()

    if arg_str.lower() == "multi":
        presets = ["ceas08", "spamassassin", "nazario"]
        dfs = []
        for p_name in presets:
            p_path = download_public_dataset(p_name, data_dir)
            sub_df = pd.read_csv(p_path, low_memory=False)
            dfs.append(sub_df)
        merged = pd.concat(dfs, ignore_index=True)
        X, y, feat_df = _extract_matrix_from_raw_email_df(merged)
        return X, y, feat_df, "MultiCorpus (CEAS08+SpamAssassin+Nazario)"

    if "," in arg_str:
        parts = [p.strip() for p in arg_str.split(",") if p.strip()]
        dfs = []
        for p_name in parts:
            p_path = download_public_dataset(p_name, data_dir) if p_name.lower() in PUBLIC_DATASETS else Path(p_name)
            dfs.append(pd.read_csv(p_path, low_memory=False))
        merged = pd.concat(dfs, ignore_index=True)
        X, y, feat_df = _extract_matrix_from_raw_email_df(merged)
        return X, y, feat_df, "+".join(parts)

    if arg_str.lower() in PUBLIC_DATASETS:
        csv_path = download_public_dataset(arg_str.lower(), data_dir)
        dataset_name = PUBLIC_DATASETS[arg_str.lower()]["filename"]
    else:
        csv_path = Path(arg_str)
        dataset_name = csv_path.name

    if csv_path.is_file() and csv_path.suffix.lower() == ".csv":
        df = pd.read_csv(csv_path, low_memory=False)
        lower_cols = {c.lower().strip() for c in df.columns}
        if set(FEATURE_COLUMNS).issubset(df.columns):
            X = df[FEATURE_COLUMNS].astype(np.float32).values
            y = df["label"].astype(int).values if "label" in df.columns else None
            return X, y, df, dataset_name
        if any(c in lower_cols for c in ("body", "text", "sender", "from")):
            X, y, feat_df = _extract_matrix_from_raw_email_df(df)
            return X, y, feat_df, dataset_name
        raise ValueError(f"Неразпозната структура на CSV файла {csv_path}.")

    if csv_path.is_dir():
        records = []
        labels = []
        for sub_name, lbl in [("legit", 0), ("ham", 0), ("phishing", 1), ("spam", 1)]:
            sub_dir = csv_path / sub_name
            if not sub_dir.exists():
                continue
            for eml_file in sorted(sub_dir.glob("*.eml")):
                parsed = parse_eml_file(eml_file)
                feats = extract_feature_vector_from_parsed(parsed)
                records.append(feats)
                labels.append(lbl)
        if not records:
            raise ValueError(f"Няма намерени .eml файлове в {csv_path} (очакват се подпапки legit/ и phishing/).")
        feat_df = pd.DataFrame(records)[FEATURE_COLUMNS]
        return feat_df.astype(np.float32).values, np.array(labels, dtype=int), feat_df, dataset_name

    raise FileNotFoundError(f"Невалиден път или име на база данни: {dataset_arg}")
