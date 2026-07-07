"""Performance-weighted aggregation of expert probability vectors.

Each expert emits a probability vector over the 5 states. Experts are combined
by a weighted average of those vectors, where the weight reflects the expert's
recent skill.

Skill tracking (per expert, per region/sector/horizon) uses an exponentially-
weighted score with a configurable half-life, updated whenever a past
prediction's outcome becomes known:

    ew_score <- alpha * new_score + (1 - alpha) * ew_score
    alpha    = 1 - 0.5 ** (1 / half_life)

Scores:
    log_loss           -> we track NEGATIVE log-loss so higher is better.
    balanced_accuracy  -> per-observation correctness proxy (1.0/0.0 hit).

Weights are a softmax over skill (temperature ``eta``) with a floor
``min_weight`` so no expert is ever completely silenced (helps recover when a
regime changes and a previously-weak expert becomes useful again).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


def ew_alpha(half_life: float) -> float:
    half_life = max(1e-9, float(half_life))
    return 1.0 - 0.5 ** (1.0 / half_life)


def score_prediction(score_name: str, proba: np.ndarray, actual: int, n_classes: int) -> float:
    """Return a 'higher is better' score for a single graded prediction."""
    if score_name == "balanced_accuracy":
        return 1.0 if int(np.argmax(proba)) == int(actual) else 0.0
    # default: negative log-loss
    eps = 1e-12
    p = float(np.clip(proba[int(actual)], eps, 1.0))
    return math.log(p)  # in (-inf, 0]; higher (closer to 0) is better


def update_ew_score(prev: Optional[float], new_score: float, half_life: float) -> float:
    if prev is None or (isinstance(prev, float) and math.isnan(prev)):
        return new_score
    a = ew_alpha(half_life)
    return a * new_score + (1.0 - a) * prev


@dataclass
class AggregationResult:
    proba: np.ndarray                 # aggregated probability vector
    pred_class: int
    confidence: float
    weights: Dict[str, float]         # expert -> normalized weight used


def compute_weights(
    ew_scores: Dict[str, Optional[float]],
    *,
    eta: float,
    min_weight: float,
) -> Dict[str, float]:
    """Softmax over skill with a floor, robust to missing/NaN scores.

    Experts without any recorded skill yet are given the mean of known scores
    (neutral), so a brand-new expert neither dominates nor is ignored.
    """
    experts = list(ew_scores.keys())
    known = [s for s in ew_scores.values() if s is not None and not math.isnan(s)]
    default = float(np.mean(known)) if known else 0.0

    vals = np.array(
        [ew_scores[e] if (ew_scores[e] is not None and not math.isnan(ew_scores[e])) else default
         for e in experts],
        dtype="float64",
    )
    # Stabilize softmax.
    vals = vals - vals.max()
    raw = np.exp(eta * vals)
    if raw.sum() == 0 or not np.isfinite(raw).all():
        raw = np.ones_like(raw)
    w = raw / raw.sum()

    # Apply floor then renormalize.
    w = np.maximum(w, min_weight)
    w = w / w.sum()
    return {e: float(wi) for e, wi in zip(experts, w)}


def aggregate(
    expert_probas: Dict[str, np.ndarray],
    ew_scores: Dict[str, Optional[float]],
    *,
    eta: float,
    min_weight: float,
) -> AggregationResult:
    """Weight and sum expert probability vectors into a single decision."""
    experts = list(expert_probas.keys())
    if not experts:
        raise ValueError("no experts to aggregate")

    # Ensure every expert has a weight entry.
    scores = {e: ew_scores.get(e) for e in experts}
    weights = compute_weights(scores, eta=eta, min_weight=min_weight)

    n_classes = len(next(iter(expert_probas.values())))
    combined = np.zeros(n_classes, dtype="float64")
    for e in experts:
        combined += weights[e] * np.asarray(expert_probas[e], dtype="float64")

    s = combined.sum()
    if s > 0:
        combined = combined / s

    pred_class = int(np.argmax(combined))
    confidence = float(combined[pred_class])
    return AggregationResult(combined, pred_class, confidence, weights)
