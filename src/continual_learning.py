"""
Непрекъснато самообучение (continual learning) на невронната мрежа.

Как работи:
  1. Всеки проверен имейл може да стане пример за обучение. Пазят се САМО 24-те технически
     признака, етикетът и домейнът на подателя — без съдържанието на писмото и без пароли.
  2. Етикети:
       * автоматични ("auto") — само когато слоеве 1 и 2 (DNS/WHOIS/хедъри + sandbox) са
         категорични. Етикетът НЕ идва от самата мрежа, за да не "потвърждава" собствените си грешки;
       * ръчни ("manual") — от потребителя (feedback.py или папка Phishing/Legit в Gmail).
         Ръчният етикет винаги е с предимство пред автоматичния.
  3. На всеки N нови примера мрежата се дообучава: новите примери (с по-голяма тежест) +
     случайна извадка от оригиналните данни ("replay"), за да не забрави наученото.
  4. Предпазител: новият модел се приема само ако резултатът му върху оригиналния тестов сет
     (15%) не падне. Иначе се връща предишният. Всяка приета версия се архивира в models/history/.
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np

from src.feature_extractor import FEATURE_COLUMNS

FIELDS = ["sha256", "timestamp", "source", "label", "from_domain"] + FEATURE_COLUMNS
SOURCE_WEIGHTS = {"manual": 15.0, "auto": 4.0}

AUTO_PHISHING_MIN_LIVE_RISK = 0.80
AUTO_PHISHING_MIN_REASONS = 3
DEFAULT_TRAIN_EVERY = 5

REPLAY_FACTOR = 8          # колко стари примера на един нов
REPLAY_MIN = 150
FINE_TUNE_EPOCHS = 15
FINE_TUNE_LR = 3e-4
STEP_TOLERANCE = 0.005     # допустим спад на F1/AUC при едно дообучение (0.5 процентни пункта)
TOTAL_TOLERANCE = 0.010    # допустим общ спад спрямо ОРИГИНАЛНИЯ модел (1 пункт) — спадовете не се натрупват

BUFFERS_FILE = "learning_buffers.npz"


def email_hash(raw_bytes: bytes) -> str:
    return hashlib.sha256(raw_bytes).hexdigest()


def auto_label(infra_risk: float, sandbox_risk: float, reasons: list[str], verified_trusted: bool,
               domain_info: dict, live_dns: bool) -> int | None:
    """1 = сигурен фишинг, 0 = сигурно легитимен, None = несигурно (не се ползва за обучение)."""
    if max(infra_risk, sandbox_risk) >= AUTO_PHISHING_MIN_LIVE_RISK and len(reasons) >= AUTO_PHISHING_MIN_REASONS:
        return 1
    if verified_trusted and live_dns and not domain_info.get("dns_unavailable") and not reasons:
        return 0
    return None


class FeedbackStore:
    """Примерите се пазят в data/feedback/samples.csv (само признаци, без съдържание)."""

    def __init__(self, data_dir: Path):
        self.dir = Path(data_dir) / "feedback"
        self.csv_path = self.dir / "samples.csv"
        self.state_path = self.dir / "state.json"

    # ---------------------------------------------------------------- четене
    def _all_rows(self) -> list[dict]:
        if not self.csv_path.exists():
            return []
        with open(self.csv_path, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def latest(self) -> dict[str, dict]:
        """По един ред на имейл: ръчният етикет печели над автоматичния, по-новият над по-стария."""
        best: dict[str, dict] = {}
        for row in self._all_rows():
            prev = best.get(row["sha256"])
            if prev is None or not (prev["source"] == "manual" and row["source"] == "auto"):
                best[row["sha256"]] = row
        return best

    def dataset(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rows = list(self.latest().values())
        if not rows:
            return np.zeros((0, len(FEATURE_COLUMNS)), np.float32), np.zeros(0, int), np.zeros(0)
        X = np.array([[float(r[c]) for c in FEATURE_COLUMNS] for r in rows], dtype=np.float32)
        y = np.array([int(r["label"]) for r in rows], dtype=int)
        w = np.array([SOURCE_WEIGHTS.get(r["source"], 1.0) for r in rows])
        return X, y, w

    def counts(self) -> dict:
        rows = list(self.latest().values())
        return {
            "total": len(rows),
            "phishing": sum(int(r["label"]) == 1 for r in rows),
            "legit": sum(int(r["label"]) == 0 for r in rows),
            "manual": sum(r["source"] == "manual" for r in rows),
            "auto": sum(r["source"] == "auto" for r in rows),
            "pending": self.pending(),
        }

    def _state(self) -> dict:
        if self.state_path.exists():
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        return {"trained_rows": 0}

    def pending(self) -> int:
        return max(0, len(self._all_rows()) - int(self._state().get("trained_rows", 0)))

    def has_manual(self, sha: str) -> bool:
        row = self.latest().get(sha)
        return bool(row and row["source"] == "manual")

    # ---------------------------------------------------------------- запис
    def add(self, sha: str, source: str, label: int, from_domain: str, feats: dict) -> bool:
        """Добавя пример. False, ако не носи нова информация (същият имейл вече е записан)."""
        prev = self.latest().get(sha)
        if prev is not None:
            if prev["source"] == "manual" and source == "auto":
                return False
            if prev["source"] == source and int(prev["label"]) == int(label):
                return False
        self.dir.mkdir(parents=True, exist_ok=True)
        new_file = not self.csv_path.exists()
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            if new_file:
                writer.writeheader()
            row = {"sha256": sha, "timestamp": datetime.now().isoformat(timespec="seconds"),
                   "source": source, "label": int(label), "from_domain": from_domain or ""}
            row.update({c: float(feats.get(c, 0.0)) for c in FEATURE_COLUMNS})
            writer.writerow(row)
        return True

    def mark_trained(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps({"trained_rows": len(self._all_rows())}), encoding="utf-8")


# -------------------------------------------------------------------- буфери от оригиналното обучение

def save_learning_buffers(model_dir: Path, X_train: np.ndarray, y_train: np.ndarray,
                          X_test: np.ndarray, y_test: np.ndarray, n_replay: int = 3000, seed: int = 42) -> Path:
    """Пази тестовия сет (за предпазителя) и стратифицирана извадка от train (за replay)."""
    rng = np.random.default_rng(seed)
    idx = []
    for cls in (0, 1):
        cls_idx = np.where(y_train == cls)[0]
        take = min(len(cls_idx), int(n_replay * len(cls_idx) / len(y_train)) + 1)
        idx.extend(rng.choice(cls_idx, take, replace=False))
    idx = np.array(sorted(idx))
    out = Path(model_dir) / BUFFERS_FILE
    np.savez_compressed(out, X_replay=X_train[idx].astype(np.float32), y_replay=y_train[idx].astype(np.int8),
                        X_holdout=X_test.astype(np.float32), y_holdout=y_test.astype(np.int8))
    return out


def _evaluate(model, scaler, X: np.ndarray, y: np.ndarray) -> dict:
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    if len(X) == 0:
        return {"accuracy": None, "f1": None, "auc": None, "probs": np.zeros(0)}
    probs = model.predict(scaler.transform(X), verbose=0).ravel()
    pred = (probs >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "auc": float(roc_auc_score(y, probs)) if len(np.unique(y)) == 2 else None,
        "probs": probs,
    }


def fine_tune(model, scaler, model_dir: Path, store: FeedbackStore, log=print) -> dict:
    """Дообучава модела НА МЯСТО. При отказ от предпазителя теглата се връщат както са били."""
    import tensorflow as tf
    from tensorflow import keras

    model_dir = Path(model_dir)
    X_new, y_new, w_new = store.dataset()
    if len(X_new) == 0:
        return {"status": "no_data"}
    buf_path = model_dir / BUFFERS_FILE
    if not buf_path.exists():
        log(f"[Самообучение] Липсва {BUFFERS_FILE}. Създайте го с: python train_and_eval.py --dataset multi --buffers-only")
        return {"status": "no_buffers"}

    buf = np.load(buf_path)
    X_hold, y_hold = buf["X_holdout"], buf["y_holdout"].astype(int)
    X_rep, y_rep = buf["X_replay"], buf["y_replay"].astype(int)

    rng = np.random.default_rng(len(X_new))
    n_rep = min(len(X_rep), max(REPLAY_MIN, REPLAY_FACTOR * len(X_new)))
    rep_idx = rng.choice(len(X_rep), n_rep, replace=False)
    X = np.vstack([X_new, X_rep[rep_idx]])
    y = np.concatenate([y_new, y_rep[rep_idx]])
    w = np.concatenate([w_new, np.ones(n_rep)])

    before_hold = _evaluate(model, scaler, X_hold, y_hold)
    before_new = _evaluate(model, scaler, X_new, y_new)
    old_weights = model.get_weights()

    log(f"[Самообучение] Дообучение: {len(X_new)} нови примера + {n_rep} от оригиналните данни "
        f"({FINE_TUNE_EPOCHS} епохи, learning rate {FINE_TUNE_LR})...")
    tf.random.set_seed(42)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=FINE_TUNE_LR),
                  loss="binary_crossentropy", metrics=["accuracy"])
    model.fit(scaler.transform(X), y, sample_weight=w, epochs=FINE_TUNE_EPOCHS,
              batch_size=32, shuffle=True, verbose=0)

    after_hold = _evaluate(model, scaler, X_hold, y_hold)
    after_new = _evaluate(model, scaler, X_new, y_new)

    config_path = model_dir / "config.json"
    meta = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    base = meta.get("metrics_test", {})
    base_f1 = base.get("f1", before_hold["f1"])
    base_auc = base.get("roc_auc") or before_hold["auc"] or 0
    after_auc = after_hold["auc"] or 0
    accepted = (
        after_hold["f1"] >= before_hold["f1"] - STEP_TOLERANCE
        and after_auc >= (before_hold["auc"] or 0) - STEP_TOLERANCE
        and after_hold["f1"] >= base_f1 - TOTAL_TOLERANCE
        and after_auc >= base_auc - TOTAL_TOLERANCE
    )

    def pct(v):
        return f"{v * 100:.2f}%" if v is not None else "N/A"

    log(f"    Нови примери  -> точност: {pct(before_new['accuracy'])} -> {pct(after_new['accuracy'])}")
    for cls, name in ((1, "фишинг"), (0, "легитимни")):
        mask = y_new == cls
        if mask.any():
            log(f"    Ср. вероятност за фишинг при новите {name}: "
                f"{before_new['probs'][mask].mean() * 100:.1f}% -> {after_new['probs'][mask].mean() * 100:.1f}%")
    log(f"    Тестов сет (15%, {len(y_hold)} имейла) -> F1: {pct(before_hold['f1'])} -> {pct(after_hold['f1'])} | "
        f"AUC: {before_hold['auc']:.4f} -> {after_hold['auc']:.4f}")

    cl = meta.get("continual_learning", {"version": 0, "history": []})

    result = {
        "status": "accepted" if accepted else "rejected",
        "new_samples": int(len(X_new)),
        "replay_samples": int(n_rep),
        "holdout_f1_before": before_hold["f1"], "holdout_f1_after": after_hold["f1"],
        "holdout_auc_before": before_hold["auc"], "holdout_auc_after": after_hold["auc"],
        "new_acc_before": before_new["accuracy"], "new_acc_after": after_new["accuracy"],
    }

    if accepted:
        version = int(cl.get("version", 0)) + 1
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup = model_dir / "history" / f"v{version - 1}_{stamp}"
        backup.mkdir(parents=True, exist_ok=True)
        for fname in ("phishing_nn.keras", "config.json"):
            if (model_dir / fname).exists():
                shutil.copy2(model_dir / fname, backup / fname)
        model.save(model_dir / "phishing_nn.keras")
        cl["version"] = version
        cl.setdefault("history", []).append({
            "version": version, "time": datetime.now().isoformat(timespec="seconds"),
            **{k: v for k, v in result.items() if k != "status"},
        })
        cl["feedback_counts"] = store.counts()
        meta["continual_learning"] = cl
        config_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        log(f"    ПРИЕТО -> модел версия {version} (предишната е архивирана в {backup.relative_to(model_dir.parent)})")
    else:
        model.set_weights(old_weights)
        log(f"    ОТКАЗАНО от предпазителя (тестовият сет падна повече от допустимото; оригинален F1 {base_f1*100:.2f}%) "
            "-> запазен е предишният модел")

    store.mark_trained()
    return result


def rollback(model_dir: Path) -> Path | None:
    """Връща последната архивирана версия на модела."""
    hist = Path(model_dir) / "history"
    versions = sorted(hist.glob("v*_*"), key=lambda p: p.stat().st_mtime) if hist.exists() else []
    if not versions:
        return None
    last = versions[-1]
    for fname in ("phishing_nn.keras", "config.json"):
        if (last / fname).exists():
            shutil.copy2(last / fname, Path(model_dir) / fname)
    shutil.rmtree(last)
    return last


class ContinualLearner:
    """Свързва анализа на имейли със самообучението (ползва се от analyze_email.py)."""

    def __init__(self, base_dir: Path, model, scaler, enabled: bool = True,
                 train_every: int = DEFAULT_TRAIN_EVERY, live_dns: bool = True, log=print):
        self.base_dir = Path(base_dir)
        self.model_dir = self.base_dir / "models"
        self.store = FeedbackStore(self.base_dir / "data")
        self.model = model
        self.scaler = scaler
        self.enabled = enabled
        self.train_every = max(1, int(train_every))
        self.live_dns = live_dns
        self.log = log

    def observe(self, raw_bytes: bytes, parsed: dict, feats: dict, infra_risk: float, sandbox_risk: float,
                reasons: list[str], verified_trusted: bool, domain_info: dict) -> None:
        if not self.enabled:
            return
        label = auto_label(infra_risk, sandbox_risk, reasons, verified_trusted, domain_info, self.live_dns)
        if label is None:
            self.log("[Самообучение] Несигурен случай -> не се ползва за обучение (може да се маркира ръчно).")
            return
        added = self.store.add(email_hash(raw_bytes), "auto", label, parsed.get("from_domain", ""), feats)
        name = "ФИШИНГ" if label == 1 else "ЛЕГИТИМЕН"
        if added:
            self.log(f"[Самообучение] Записан пример: {name} (етикет от слоеве 1-2) | "
                     f"нови: {self.store.pending()}/{self.train_every} до следващото дообучение")
        self.maybe_train()

    def add_manual(self, raw_bytes: bytes, label: int, source_label: str = "") -> bool:
        from src.email_parser import parse_raw_email
        from src.feature_extractor import extract_feature_vector_from_parsed
        parsed = parse_raw_email(raw_bytes)
        feats = extract_feature_vector_from_parsed(parsed)
        added = self.store.add(email_hash(raw_bytes), "manual", label, parsed.get("from_domain", ""), feats)
        if added:
            name = "ФИШИНГ" if label == 1 else "ЛЕГИТИМЕН"
            self.log(f"[Самообучение] Ръчен етикет: {name} <- {source_label or parsed.get('from_addr')} | "
                     f"нови: {self.store.pending()}/{self.train_every}")
        return added

    def maybe_train(self, force: bool = False) -> dict | None:
        if not self.enabled and not force:
            return None
        if force or self.store.pending() >= self.train_every:
            return fine_tune(self.model, self.scaler, self.model_dir, self.store, log=self.log)
        return None
