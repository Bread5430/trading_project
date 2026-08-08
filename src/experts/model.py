"""Per-family boosted-tree experts.

Each expert is a gradient-boosted tree classifier trained on a single signal
family's features. LightGBM is used when available (fast, low memory); the code
transparently falls back to scikit-learn's ``HistGradientBoostingClassifier``
which ships with sklearn and builds cleanly on ARM (Raspberry Pi).

The wrapper guarantees a fixed 5-column probability output regardless of which
classes were actually present in the training fold, so downstream aggregation
math is always well defined.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


def _backend_available(name: str) -> bool:
    if name == "lightgbm":
        try:
            import lightgbm  # noqa: F401
            return True
        except Exception:
            return False
    return True  # histgbdt is always available via sklearn


def resolve_backend(requested: str) -> str:
    if requested == "auto":
        return "lightgbm" if _backend_available("lightgbm") else "histgbdt"
    if requested == "lightgbm" and not _backend_available("lightgbm"):
        return "histgbdt"
    return requested


@dataclass
class ExpertConfig:
    backend: str
    n_classes: int
    n_estimators: int = 200
    learning_rate: float = 0.05
    max_depth: int = 3
    min_samples_leaf: int = 20
    subsample: float = 0.8
    max_threads: int = 2
    random_state: int = 42


class Expert:
    """A single family expert with a stable predict_proba interface."""

    def __init__(self, name: str, cfg: ExpertConfig):
        self.name = name
        self.cfg = cfg
        self.model = None
        self.feature_names: List[str] = []
        self.classes_: np.ndarray = np.arange(cfg.n_classes)
        self._fallback_proba: Optional[np.ndarray] = None

    # -- construction --------------------------------------------------------
    def _build(self):
        backend = self.cfg.backend
        if backend == "lightgbm":
            import lightgbm as lgb

            return lgb.LGBMClassifier(
                n_estimators=self.cfg.n_estimators,
                learning_rate=self.cfg.learning_rate,
                max_depth=self.cfg.max_depth,
                num_leaves=max(2, 2 ** self.cfg.max_depth - 1),
                min_child_samples=self.cfg.min_samples_leaf,
                subsample=self.cfg.subsample,
                subsample_freq=1,
                n_jobs=self.cfg.max_threads,
                random_state=self.cfg.random_state,
                verbose=-1,
            )
        # sklearn fallback
        from sklearn.ensemble import HistGradientBoostingClassifier

        return HistGradientBoostingClassifier(
            max_iter=self.cfg.n_estimators,
            learning_rate=self.cfg.learning_rate,
            max_depth=self.cfg.max_depth,
            min_samples_leaf=self.cfg.min_samples_leaf,
            l2_regularization=1.0,
            random_state=self.cfg.random_state,
            early_stopping=False,
        )

    # -- training ------------------------------------------------------------
    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "Expert":
        self.feature_names = list(X.columns)
        y = np.asarray(y).astype(int)
        unique = np.unique(y)

        # Degenerate fold: only one class present. Skip training and just emit
        # that class as a near-certain prediction (kept slightly soft).
        if len(unique) < 2:
            self.model = None
            proba = np.full(self.cfg.n_classes, 0.02)
            proba[unique[0]] = 1.0 - 0.02 * (self.cfg.n_classes - 1)
            self._fallback_proba = proba
            return self

        self.model = self._build()
        # Keep X as a named DataFrame (both LightGBM and sklearn HistGBDT handle
        # NaN natively). Passing named frames to BOTH fit and predict keeps the
        # feature-name metadata consistent and avoids sklearn/LightGBM's
        # "X does not have valid feature names" warning.
        Xdf = X[self.feature_names].astype("float64")
        self.model.fit(Xdf, y)
        self.classes_ = np.asarray(self.model.classes_).astype(int)
        return self

    # -- inference -----------------------------------------------------------
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        n = len(X)
        if self.model is None:
            # Fallback: broadcast the degenerate-class vector.
            base = self._fallback_proba
            if base is None:
                base = np.full(self.cfg.n_classes, 1.0 / self.cfg.n_classes)
            return np.tile(base, (n, 1))

        # Reindex to the exact training columns/order as a named DataFrame so
        # feature-name metadata matches what the model was fitted with.
        Xdf = X.reindex(columns=self.feature_names).astype("float64")
        raw = self.model.predict_proba(Xdf)

        # Re-index columns to the full fixed class set (0..n_classes-1).
        out = np.zeros((n, self.cfg.n_classes), dtype="float64")
        for j, cls in enumerate(self.classes_):
            out[:, int(cls)] = raw[:, j]
        # Guard against any all-zero rows.
        row_sums = out.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        return out / row_sums


    # -- persistence ---------------------------------------------------------
    def save(self, path) -> None:
        import joblib

        joblib.dump(self, path)

    @staticmethod
    def load(path) -> "Expert":
        import joblib

        return joblib.load(path)


def make_expert(name: str, settings: Dict, n_classes: int) -> Expert:
    m = settings["model"]
    cfg = ExpertConfig(
        backend=resolve_backend(m.get("backend", "auto")),
        n_classes=n_classes,
        n_estimators=int(m.get("n_estimators", 200)),
        learning_rate=float(m.get("learning_rate", 0.05)),
        max_depth=int(m.get("max_depth", 3)),
        min_samples_leaf=int(m.get("min_samples_leaf", 20)),
        subsample=float(m.get("subsample", 0.8)),
        max_threads=int(m.get("max_threads", 2)),
    )
    return Expert(name, cfg)
