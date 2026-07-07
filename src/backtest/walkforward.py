"""Purged, embargoed walk-forward backtesting.

Because the 5-state labels use a forward window of ``steps`` days, adjacent
samples share overlapping outcomes. Naive cross-validation would leak that
overlap between train and test and dramatically over-state skill. We therefore:

1. Split the timeline into sequential expanding-train / fixed-test folds
   (walk-forward, never training on the future).
2. Purge training rows whose label window overlaps the test window.
3. Embargo a few extra days after each test block.

We evaluate every family expert, the performance-weighted ensemble, and two
baselines (majority-class and a simple momentum rule). Metrics: balanced
accuracy, macro-F1, and a volatility-scaled sector-rotation return net of a flat
cost, so skill is judged both statistically and in trading-relevant terms.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score

from ..config import Config
from ..ensemble import aggregator as agg
from ..experts.model import make_expert
from ..features import families as fam
from ..labeling import labels as lab

# State ids and their "position" for the trading-return metric.
# large_down..large_up -> -1..+1 exposure.
POSITION_MAP = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])


@dataclass
class Fold:
    train_idx: np.ndarray
    test_idx: np.ndarray


def purged_walk_forward_folds(
    n: int, n_splits: int, test_size: int, embargo: int
) -> List[Fold]:
    """Generate expanding-window folds with purge+embargo between train/test."""
    folds: List[Fold] = []
    # Place test blocks at the end of the series, moving backwards.
    first_test_start = n - n_splits * test_size
    if first_test_start <= test_size:
        # Not enough data for the requested split; shrink gracefully.
        n_splits = max(1, (n // (2 * test_size)))
        first_test_start = n - n_splits * test_size

    for k in range(n_splits):
        test_start = first_test_start + k * test_size
        test_end = min(test_start + test_size, n)
        if test_start <= 0 or test_start >= n:
            continue
        # Purge: drop the `embargo` training rows whose forward label window
        # would peek into the test block.
        train_end = max(0, test_start - embargo)
        train_idx = np.arange(0, train_end)
        test_idx = np.arange(test_start, test_end)
        if len(train_idx) < test_size or len(test_idx) == 0:
            continue
        folds.append(Fold(train_idx, test_idx))
    return folds


def _momentum_baseline(close_window: pd.Series, steps: int) -> np.ndarray:
    """Predict class from the sign/size of trailing return over `steps` days."""
    trailing = close_window.pct_change(steps)
    # Map trailing return into the 5 classes using its own rolling std.
    sigma = close_window.pct_change().rolling(63).std(ddof=0) * np.sqrt(steps)
    z = (trailing / sigma.replace(0.0, np.nan)).to_numpy()
    z = np.nan_to_num(z, nan=0.0)
    return np.digitize(z, bins=[-1.5, -0.5, 0.5, 1.5])


def _trading_return(y_true_positions: np.ndarray, pred_classes: np.ndarray,
                    fwd_returns: np.ndarray, cost: float = 0.0005) -> float:
    """Mean per-step return of taking the predicted exposure, net of cost."""
    exposure = POSITION_MAP[pred_classes]
    turnover = np.abs(np.diff(exposure, prepend=0.0))
    pnl = exposure * fwd_returns - turnover * cost
    return float(np.nanmean(pnl))


def backtest_sector(
    cfg: Config,
    region: str,
    sector: str,
    ohlcv: pd.DataFrame,
    horizon: str,
) -> List[Tuple[str, str, float, Optional[Dict]]]:
    """Return a list of (model, metric, value, extra) tuples for one sector."""
    hp = cfg.settings["horizons"][horizon]
    lp = cfg.settings["labeling"]
    bt = cfg.settings["backtest"]
    steps = int(hp["steps"])
    embargo = steps + int(bt["embargo_extra"])

    enabled = cfg.enabled_families
    n_classes = cfg.n_classes

    close = ohlcv["close"]
    label_full = lab.make_labels(close, steps, int(lp["sigma_window"]), list(lp["cut_points"]))
    fam_feats = fam.build_all_families(ohlcv, enabled)

    # Common aligned index across all families + labels.
    combined = pd.concat(fam_feats.values(), axis=1)
    combined = combined.replace([np.inf, -np.inf], np.nan)
    aligned = combined.join(label_full.rename("_y")).dropna()
    if len(aligned) < 2 * int(bt["test_size"]) + embargo:
        return []  # not enough clean data to backtest this sector/horizon

    y = aligned["_y"].astype(int).to_numpy()
    fwd = lab.forward_return(close, steps).reindex(aligned.index).to_numpy()
    dates = aligned.index

    fam_cols = {name: [c for c in aligned.columns if c.startswith(f"{name}__")]
                for name in fam_feats}

    folds = purged_walk_forward_folds(
        len(aligned), int(bt["n_splits"]), int(bt["test_size"]), embargo
    )
    if not folds:
        return []

    # Accumulators for out-of-fold predictions.
    experts = list(fam_feats.keys())
    oof_true: List[int] = []
    oof_fwd: List[float] = []
    oof_expert_proba: Dict[str, List[np.ndarray]] = {e: [] for e in experts}
    oof_ensemble_pred: List[int] = []
    oof_majority: List[int] = []
    oof_momentum: List[int] = []

    momentum_all = _momentum_baseline(close, steps)
    momentum_aligned = pd.Series(momentum_all, index=close.index).reindex(dates).to_numpy()

    for fold in folds:
        tr, te = fold.train_idx, fold.test_idx
        y_tr = y[tr]
        majority_cls = int(np.bincount(y_tr, minlength=n_classes).argmax())

        # Train each expert on the fold's training rows.
        fold_expert_proba: Dict[str, np.ndarray] = {}
        rolling_scores: Dict[str, Optional[float]] = {}
        for e in experts:
            cols = fam_cols[e]
            Xtr = aligned.iloc[tr][cols]
            Xte = aligned.iloc[te][cols]
            model = make_expert(e, cfg.settings, n_classes).fit(Xtr, y_tr)
            proba_te = model.predict_proba(Xte)
            fold_expert_proba[e] = proba_te
            # Approximate skill on the training tail for weighting.
            proba_tr = model.predict_proba(Xtr.iloc[-min(len(Xtr), 63):])
            y_tail = y_tr[-min(len(Xtr), 63):]
            sc = np.mean([
                agg.score_prediction(cfg.settings["ensemble"]["score"], proba_tr[i], y_tail[i], n_classes)
                for i in range(len(y_tail))
            ])
            rolling_scores[e] = float(sc)

        weights = agg.compute_weights(
            rolling_scores,
            eta=float(cfg.settings["ensemble"]["eta"]),
            min_weight=float(cfg.settings["ensemble"]["min_weight"]),
        )

        for i, row in enumerate(te):
            probs = {e: fold_expert_proba[e][i] for e in experts}
            combined_vec = np.zeros(n_classes)
            for e in experts:
                combined_vec += weights[e] * probs[e]
                oof_expert_proba[e].append(probs[e])
            oof_ensemble_pred.append(int(np.argmax(combined_vec)))
            oof_true.append(int(y[row]))
            oof_fwd.append(float(fwd[row]) if not np.isnan(fwd[row]) else 0.0)
            oof_majority.append(majority_cls)
            mv = momentum_aligned[row]
            oof_momentum.append(int(mv) if not np.isnan(mv) else 2)

    results: List[Tuple[str, str, float, Optional[Dict]]] = []
    y_true = np.array(oof_true)
    fwd_arr = np.array(oof_fwd)

    def _record(model_name: str, preds: np.ndarray, proba: Optional[np.ndarray] = None):
        results.append((model_name, "balanced_accuracy",
                        float(balanced_accuracy_score(y_true, preds)), None))
        results.append((model_name, "macro_f1",
                        float(f1_score(y_true, preds, average="macro", labels=list(range(n_classes)), zero_division=0)), None))
        results.append((model_name, "trading_return",
                        _trading_return(POSITION_MAP[y_true], preds, fwd_arr), None))
        results.append((model_name, "n_test", float(len(y_true)), None))

    for e in experts:
        proba = np.vstack(oof_expert_proba[e])
        _record(e, proba.argmax(axis=1), proba)
    _record("ensemble", np.array(oof_ensemble_pred))
    _record("baseline_majority", np.array(oof_majority))
    _record("baseline_momentum", np.array(oof_momentum))

    return results
