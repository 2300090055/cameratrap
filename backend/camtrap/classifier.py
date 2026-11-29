"""O2 reference: species classifier trained on detected-animal crops.

Two feasible reference approaches are implemented and compared (charter O2 requires >= 2):
  A. linear_probe   — multinomial logistic regression on the frozen crop embedding (cheap, calibrated)
  B. mlp_finetune   — 2-layer MLP head fine-tuned end-to-end on the embedding (higher capacity)
  C. torch_efficientnet (optional, GPU path) — EfficientNet-B0 fine-tune, see scripts/train_torch.py

Selection is made on the validation site (S05) only; the AC-3 sites are never seen before acceptance.
"""
from __future__ import annotations

import hashlib
import io
import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_VERSION

APPROACHES = ("linear_probe", "mlp_finetune")


def build_model(approach: str, seed: int):
    if approach == "linear_probe":
        clf = LogisticRegression(max_iter=3000, C=0.5, random_state=seed)
    elif approach == "mlp_finetune":
        clf = MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-3, max_iter=800, early_stopping=False,
                            learning_rate_init=2e-3, random_state=seed)
    else:
        raise ValueError(f"unknown approach {approach}")
    return make_pipeline(StandardScaler(), clf)


@dataclass
class SpeciesClassifier:
    approach: str
    classes: list[str]
    model: object
    seed: int
    trained_at: float = field(default_factory=time.time)
    train_seconds: float = 0.0
    n_train: int = 0
    feature_version: str = FEATURE_VERSION

    @classmethod
    def train(cls, approach: str, X: np.ndarray, y: list[str], seed: int) -> "SpeciesClassifier":
        t = time.perf_counter()
        m = build_model(approach, seed)
        m.fit(X, y)
        obj = cls(approach, list(m.classes_), m, seed, n_train=len(y))
        obj._fit_ood(X, y)
        obj.train_seconds = time.perf_counter() - t
        return obj

    # ---- out-of-distribution gate (NT-1: never-seen species / out-of-envelope crops) ----
    def _fit_ood(self, X: np.ndarray, y: list[str], q: float = 99.0) -> None:
        Z = self.model.named_steps["standardscaler"].transform(X)
        ya = np.asarray(y)
        self.ood_centroids = np.stack([Z[ya == c].mean(0) for c in self.classes])
        self.ood_scale = np.stack([Z[ya == c].std(0) + 0.5 for c in self.classes])
        d = self._ood_dist(Z)
        self.ood_threshold = float(np.percentile(d, q)) * 1.1

    def _ood_dist(self, Z: np.ndarray) -> np.ndarray:
        diff = (Z[:, None, :] - self.ood_centroids[None]) / self.ood_scale[None]
        return np.sqrt((diff ** 2).mean(-1)).min(1)

    def ood_score(self, X: np.ndarray) -> np.ndarray:
        """>1.0 means farther from every known species than 99% of training crops (x1.1 margin)."""
        if getattr(self, "ood_threshold", None) is None:
            return np.zeros(len(np.atleast_2d(X)))
        Z = self.model.named_steps["standardscaler"].transform(np.atleast_2d(X))
        return self._ood_dist(Z) / self.ood_threshold

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(np.atleast_2d(X))

    def size_bytes(self) -> int:
        return len(pickle.dumps(self.model))

    def checksum(self) -> str:
        """Deterministic hash of the learned parameters (stable across pickle round trips)."""
        h = hashlib.sha256()
        for step in self.model.named_steps.values():
            for attr in ("mean_", "scale_", "coef_", "intercept_", "coefs_", "intercepts_"):
                v = getattr(step, attr, None)
                if v is None:
                    continue
                for arr in (v if isinstance(v, list) else [v]):
                    h.update(np.ascontiguousarray(arr, dtype=np.float64).tobytes())
        h.update(",".join(self.classes).encode())
        return h.hexdigest()[:16]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: Path) -> "SpeciesClassifier":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if obj.feature_version != FEATURE_VERSION:
            raise RuntimeError(f"model bundle feature version {obj.feature_version} != {FEATURE_VERSION}")
        return obj
