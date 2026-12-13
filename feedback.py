"""
Ръчно "хранене" на невронната мрежа с нови примери (непрекъснато самообучение).

Примери:
    python feedback.py --status                                   # колко примера има, история на версиите
    python feedback.py --eml email.eml --label phishing           # учи, че този имейл е фишинг
    python feedback.py --folder моите_имейли --label legit         # всички .eml в папката са легитимни
    python feedback.py --train                                    # дообучи веднага с наличните примери
    python feedback.py --rollback                                 # върни предишната версия на модела
"""
import argparse
import json
import os
import sys
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

from src.continual_learning import ContinualLearner, FeedbackStore, rollback, DEFAULT_TRAIN_EVERY

BASE_DIR = Path(__file__).resolve().parent
LABELS = {"phishing": 1, "phish": 1, "spam": 1, "1": 1, "legit": 0, "safe": 0, "ham": 0, "0": 0}


def _resolve(raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() or p.exists() else BASE_DIR / p


def show_status() -> None:
    c = FeedbackStore(BASE_DIR / "data").counts()
    cfg_path = BASE_DIR / "models" / "config.json"
    cl = json.loads(cfg_path.read_text(encoding="utf-8")).get("continual_learning", {}) if cfg_path.exists() else {}
    print(f"Модел версия: {cl.get('version', 0)}  (0 = оригиналният обучен модел)")
    print(f"Примери за обучение: {c['total']} | фишинг: {c['phishing']} | легитимни: {c['legit']} | "
          f"ръчни: {c['manual']} | автоматични: {c['auto']} | чакащи дообучение: {c['pending']}")
    for h in cl.get("history", []):
        print(f"  v{h['version']} ({h['time']}): {h['new_samples']} нови примера | "
              f"F1 на тестовия сет {h['holdout_f1_before']*100:.2f}% -> {h['holdout_f1_after']*100:.2f}% | "
              f"точност на новите {h['new_acc_before']*100:.1f}% -> {h['new_acc_after']*100:.1f}%")


def main():
    ap = argparse.ArgumentParser(description="Ръчно обучение (feedback) на невронната мрежа")
    ap.add_argument("--eml", help="Един .eml файл")
    ap.add_argument("--folder", help="Папка с .eml файлове")
    ap.add_argument("--label", help="phishing или legit")
    ap.add_argument("--train", action="store_true", help="Дообучи веднага (без да чака N нови примера)")
    ap.add_argument("--learn-every", type=int, default=DEFAULT_TRAIN_EVERY)
    ap.add_argument("--status", action="store_true", help="Покажи примерите и историята на версиите")
    ap.add_argument("--rollback", action="store_true", help="Върни предишната версия на модела")
    args = ap.parse_args()

    if args.rollback:
        restored = rollback(BASE_DIR / "models")
        print(f"Върната е версията от {restored}" if restored else "Няма архивирани версии за връщане.")
        return
    if args.status or not (args.eml or args.folder or args.train):
        show_status()
        if not (args.eml or args.folder or args.train):
            return

    from src.nn_model import load_bundle
    model, scaler, _ = load_bundle(BASE_DIR / "models")
    learner = ContinualLearner(BASE_DIR, model, scaler, enabled=True, train_every=args.learn_every)

    files: list[Path] = []
    if args.eml:
        files.append(_resolve(args.eml))
    if args.folder:
        files.extend(sorted(_resolve(args.folder).glob("*.eml")))
    if files:
        if (args.label or "").lower() not in LABELS:
            raise SystemExit("Посочете --label phishing или --label legit")
        label = LABELS[args.label.lower()]
        for f in files:
            if not f.is_file():
                raise SystemExit(f"Файлът не е намерен: {f}")
            if not learner.add_manual(f.read_bytes(), label, source_label=f.name):
                print(f"[Самообучение] {f.name}: вече е записан със същия етикет.")

    if args.train:
        res = learner.maybe_train(force=True)
        if res and res.get("status") == "no_data":
            print("Няма примери за обучение. Добавете с --eml/--folder и --label.")
    else:
        learner.maybe_train()
        pending = learner.store.pending()
        if pending:
            print(f"Чакащи примери: {pending}/{learner.train_every}. Дообучение веднага: python feedback.py --train")


if __name__ == "__main__":
    main()
