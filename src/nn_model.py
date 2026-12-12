import json
import pickle
from pathlib import Path
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

from src.feature_extractor import CONTINUOUS_FEATURES, FEATURE_COLUMNS


class SafeFeatureScaler:
    """
    Scales ONLY continuous features (mean/std z-score) and clips to [-4, +4].
    Binary 0/1 flags remain strictly in [0, 1] so rare indicators never explode.
    Serialized as pure JSON (no pickle) for 100% cross-platform & cross-version portability.
    """
    def __init__(self, n_continuous: int = len(CONTINUOUS_FEATURES), clip_val: float = 4.0):
        self.n_continuous = int(n_continuous)
        self.clip_val = float(clip_val)
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        X_out = X.astype(np.float32).copy()
        cont = X_out[:, :self.n_continuous]
        self.mean_ = cont.mean(axis=0).astype(np.float64)
        std = cont.std(axis=0).astype(np.float64)
        self.scale_ = np.where(std < 1e-8, 1.0, std)
        X_out[:, :self.n_continuous] = np.clip((cont - self.mean_) / self.scale_, -self.clip_val, self.clip_val)
        return X_out

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("SafeFeatureScaler не е обучен (липсват mean_ / scale_).")
        X_out = X.astype(np.float32).copy()
        cont = X_out[:, :self.n_continuous]
        X_out[:, :self.n_continuous] = np.clip((cont - self.mean_) / self.scale_, -self.clip_val, self.clip_val)
        return X_out

    def to_dict(self) -> dict:
        return {
            "n_continuous": self.n_continuous,
            "clip_val": self.clip_val,
            "mean": self.mean_.tolist() if self.mean_ is not None else [],
            "scale": self.scale_.tolist() if self.scale_ is not None else [],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SafeFeatureScaler":
        obj = cls(n_continuous=data["n_continuous"], clip_val=data.get("clip_val", 4.0))
        obj.mean_ = np.array(data["mean"], dtype=np.float64)
        obj.scale_ = np.array(data["scale"], dtype=np.float64)
        return obj


def build_tabular_nn(input_dim: int) -> keras.Model:
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(64, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.30),
        layers.Dense(32, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.20),
        layers.Dense(16, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
            keras.metrics.AUC(name="auc"),
        ],
    )
    return model


def save_bundle(model: keras.Model, scaler: SafeFeatureScaler, out_dir: Path, meta: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save(out_dir / "phishing_nn.keras")
    (out_dir / "scaler.json").write_text(
        json.dumps(scaler.to_dict(), indent=2), encoding="utf-8"
    )
    meta_full = {**meta, "feature_columns": FEATURE_COLUMNS}
    (out_dir / "config.json").write_text(
        json.dumps(meta_full, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def load_bundle(model_dir: Path) -> tuple[keras.Model, SafeFeatureScaler, dict]:
    model_path = model_dir / "phishing_nn.keras"
    config_path = model_dir / "config.json"
    scaler_json = model_dir / "scaler.json"
    scaler_pkl = model_dir / "scaler.pkl"

    if not model_path.exists() or not config_path.exists():
        raise FileNotFoundError(
            f"Не е намерен обучен модел в '{model_dir}'.\n"
            "Първо стартирайте обучението (сваля автоматично реалните данни и обучава за ~30 сек):\n"
            "    python train_and_eval.py --dataset multi"
        )

    model = keras.models.load_model(model_path)
    if scaler_json.exists():
        scaler = SafeFeatureScaler.from_dict(json.loads(scaler_json.read_text(encoding="utf-8")))
    elif scaler_pkl.exists():
        with open(scaler_pkl, "rb") as f:
            scaler = pickle.load(f)
    else:
        raise FileNotFoundError(
            f"Липсва scaler.json в '{model_dir}'. Стартирайте: python train_and_eval.py --dataset multi"
        )

    meta = json.loads(config_path.read_text(encoding="utf-8"))
    return model, scaler, meta


def predict_single_feature_dict(model: keras.Model, scaler: SafeFeatureScaler, feat_dict: dict) -> float:
    x = np.array([[float(feat_dict.get(col, 0.0)) for col in FEATURE_COLUMNS]], dtype=np.float32)
    x_scaled = scaler.transform(x)
    return float(model.predict(x_scaled, verbose=0).ravel()[0])
