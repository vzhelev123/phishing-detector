import argparse
import json
import os
import random
import sys
from pathlib import Path

# Windows: конзолата/пренасочен изход често е cp1252 и гърми на кирилица -> принудително UTF-8
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
)

from src.dataset_loader import load_any_dataset
from src.nn_model import SafeFeatureScaler, build_tabular_nn, save_bundle, load_bundle
from src.continual_learning import save_learning_buffers

SEED = 42


def set_seeds(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    has_both = len(np.unique(y_true)) == 2
    auc_val = float(roc_auc_score(y_true, y_prob)) if has_both else None
    return {
        "samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": auc_val,
        "fpr": float(fp / max(1, fp + tn)) if (fp + tn) > 0 else 0.0,
        "fnr": float(fn / max(1, fn + tp)) if (fn + tp) > 0 else 0.0,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def save_plots(history_dict: dict, y_true: np.ndarray, y_prob: np.ndarray, metrics: dict, results_dir: Path, title_suffix: str):
    results_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=160)
    ep = range(1, len(history_dict["loss"]) + 1)
    axes[0].plot(ep, history_dict["loss"], marker="o", label="Train Loss")
    axes[0].plot(ep, history_dict["val_loss"], marker="s", label="Val Loss")
    axes[0].set_title(f"Функция на загубата ({title_suffix})")
    axes[0].set_xlabel("Епоха")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(ep, history_dict["accuracy"], marker="o", label="Train Accuracy")
    axes[1].plot(ep, history_dict["val_accuracy"], marker="s", label="Val Accuracy")
    axes[1].set_title(f"Точност по епохи ({title_suffix})")
    axes[1].set_xlabel("Епоха")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(results_dir / "training_curves.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=160)
    cm = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    axes[0].imshow(cm, cmap="Blues")
    axes[0].set_xticks([0, 1])
    axes[0].set_yticks([0, 1])
    axes[0].set_xticklabels(["Предсказан Legit", "Предсказан Phishing"])
    axes[0].set_yticklabels(["Реален Legit", "Реален Phishing"])
    axes[0].set_title(f"Матрица на объркванията — Test 15%")
    for i in range(2):
        for j in range(2):
            axes[0].text(j, i, str(cm[i, j]), ha="center", va="center",
                         color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12, fontweight="bold")

    if metrics["roc_auc"] is not None:
        fpr_c, tpr_c, _ = roc_curve(y_true, y_prob)
        axes[1].plot(fpr_c, tpr_c, color="#1D4ED8", lw=2.2, label=f"ROC AUC = {metrics['roc_auc']:.4f}")
        axes[1].plot([0, 1], [0, 1], "--", color="#94A3B8")
        axes[1].set_title(f"ROC крива — Test 15%")
        axes[1].set_xlabel("False Positive Rate (FPR)")
        axes[1].set_ylabel("True Positive Rate (Recall)")
        axes[1].grid(alpha=0.3)
        axes[1].legend(loc="lower right")
    else:
        axes[1].axis("off")

    fig.tight_layout()
    fig.savefig(results_dir / "evaluation_plots.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Обучение и оценка на невронна мрежа върху РЕАЛНИ публични бази (70/15/15)")
    parser.add_argument(
        "--dataset",
        type=str,
        default="multi",
        help="multi (CEAS08+SpamAssassin+Nazario), ceas08, spamassassin, nazario, nigerian или път до CSV / .eml папка",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Само тества вече обучения модел върху друга външна база данни (--dataset)",
    )
    parser.add_argument(
        "--buffers-only",
        action="store_true",
        help="Само създава models/learning_buffers.npz (тестов сет + извадка за самообучението) без ново обучение",
    )
    args = parser.parse_args()

    set_seeds(SEED)
    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / "data"
    model_dir = base_dir / "models"
    results_dir = base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    ds_arg = args.dataset
    if not Path(ds_arg).exists() and (base_dir / ds_arg).exists():
        ds_arg = str(base_dir / ds_arg)
    X, y, df_feats, ds_name = load_any_dataset(ds_arg, data_dir=data_dir)
    print(f"База данни: {ds_name} | Общо уникални имейли: {len(X)} | Технически признаци: {X.shape[1]}")

    if args.eval_only:
        model, scaler, meta = load_bundle(model_dir)
        X_scaled = scaler.transform(X)
        y_prob = model.predict(X_scaled, verbose=0).ravel()
        if y is not None:
            m = evaluate_predictions(y, y_prob)
            auc_str = f"{m['roc_auc']:.4f}" if m["roc_auc"] is not None else "N/A (един клас)"
            print(f"\n=== ВЪНШНА ОЦЕНКА (Cross-Dataset): обучен на {meta.get('dataset')} -> тестван на {ds_name} ===")
            print(f"Записи   : {m['samples']} (Legit={m['tn']+m['fp']}, Phishing={m['tp']+m['fn']})")
            print(f"Accuracy : {m['accuracy']*100:.2f}%")
            print(f"Precision: {m['precision']*100:.2f}%")
            print(f"Recall   : {m['recall']*100:.2f}%")
            print(f"F1-Score : {m['f1']*100:.2f}%")
            print(f"ROC-AUC  : {auc_str}")
            print(f"FPR      : {m['fpr']*100:.2f}% | TN={m['tn']}, FP={m['fp']}, FN={m['fn']}, TP={m['tp']}")
            safe_stem = "".join(ch if ch.isalnum() else "_" for ch in Path(ds_name).stem)
            out_m = results_dir / f"external_eval_{safe_stem}.json"
            out_m.write_text(json.dumps(m, indent=2), encoding="utf-8")
            print(f"Записано в: {out_m}")
        else:
            df_out = df_feats.copy()
            df_out["phishing_probability"] = y_prob
            df_out["prediction"] = np.where(y_prob >= 0.5, "PHISHING", "LEGIT")
            out_pred = results_dir / f"predictions_{Path(ds_name).stem}.csv"
            df_out[["phishing_probability", "prediction"]].to_csv(out_pred, index=False)
            print(f"Записани прогнози без етикети в: {out_pred}")
        return

    if y is None:
        raise ValueError("За обучение базата данни трябва да съдържа колона 'label' (0=Legit, 1=Phishing).")

    n_legit = int((y == 0).sum())
    n_phish = int((y == 1).sum())
    print(f"Разпределение: Legit (0) = {n_legit} ({n_legit*100/len(y):.1f}%) | Phishing/Spam (1) = {n_phish} ({n_phish*100/len(y):.1f}%)")

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=SEED, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp
    )

    print(f"\n=== Стратифицирано разделяне (70% / 15% / 15%) ===")
    print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    # Буфери за непрекъснатото самообучение: тестовият сет служи като предпазител, а извадката от
    # train се смесва с новите примери, за да не "забрави" мрежата наученото.
    model_dir.mkdir(parents=True, exist_ok=True)
    buf_path = save_learning_buffers(model_dir, X_train, y_train, X_test, y_test, seed=SEED)
    print(f"Буфери за самообучението: {buf_path}")
    if args.buffers_only:
        if (model_dir / "phishing_nn.keras").exists():
            model, scaler, _ = load_bundle(model_dir)
            m = evaluate_predictions(y_test, model.predict(scaler.transform(X_test), verbose=0).ravel())
            print(f"Проверка на текущия модел върху запазения тестов сет: Accuracy={m['accuracy']*100:.2f}% | F1={m['f1']*100:.2f}%")
        return

    scaler = SafeFeatureScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    model = build_tabular_nn(X_train_s.shape[1])
    model.summary()

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=4, restore_best_weights=True
    )

    history = model.fit(
        X_train_s, y_train,
        validation_data=(X_val_s, y_val),
        epochs=25,
        batch_size=64,
        callbacks=[early_stop],
        verbose=1,
    )

    y_prob_test = model.predict(X_test_s, verbose=0).ravel()
    metrics = evaluate_predictions(y_test, y_prob_test)

    print(f"\n=== Финални резултати върху Test сета (15% от {ds_name}) ===")
    print(f"Accuracy : {metrics['accuracy']*100:.2f}%")
    print(f"Precision: {metrics['precision']*100:.2f}%")
    print(f"Recall   : {metrics['recall']*100:.2f}%")
    print(f"F1-Score : {metrics['f1']*100:.2f}%")
    print(f"ROC-AUC  : {metrics['roc_auc']:.4f}" if metrics["roc_auc"] is not None else "ROC-AUC  : N/A (един клас)")
    print(f"FPR      : {metrics['fpr']*100:.2f}% (TN={metrics['tn']}, FP={metrics['fp']}, FN={metrics['fn']}, TP={metrics['tp']})")

    save_bundle(model, scaler, model_dir, {
        "dataset": ds_name,
        "train_samples": int(len(X_train)),
        "val_samples": int(len(X_val)),
        "test_samples": int(len(X_test)),
        "metrics_test": metrics,
    })
    save_plots(history.history, y_test, y_prob_test, metrics, results_dir, ds_name)
    (results_dir / "metrics_test.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nМоделът и графиките са записани в {model_dir} и {results_dir}.")


if __name__ == "__main__":
    main()
