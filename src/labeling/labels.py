"""Volatility-normalized 5-state trend labeling.

For a horizon of ``steps`` trading days, the forward (log) return is normalized
by the rolling daily volatility scaled to that horizon:

    z_t = fwd_return_t / (sigma_t * sqrt(steps))

where ``sigma_t`` is the rolling std of daily log-returns using only data up to
``t`` (no look-ahead). ``z_t`` is then bucketed into 5 states via configurable
cut points. Normalizing by volatility makes the thresholds meaningful across
instruments and across calm/turbulent regimes, and keeps the classes far more
balanced than fixed-percentage thresholds would.

Class ids: 0 large_down, 1 slight_down, 2 no_change, 3 slight_up, 4 large_up.
"""
from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd


def forward_return(close: pd.Series, steps: int) -> pd.Series:
    """Log return from t to t+steps. NaN for the final `steps` rows."""
    return np.log(close.shift(-steps) / close)


def rolling_sigma(close: pd.Series, window: int) -> pd.Series:
    """Rolling std of daily log-returns, computed causally (up to t)."""
    daily = np.log(close / close.shift(1))
    return daily.rolling(window).std(ddof=0)


def make_labels(
    close: pd.Series,
    steps: int,
    sigma_window: int,
    cut_points: List[float],
) -> pd.Series:
    """Return an integer Series of 5-state labels aligned to ``close``.

    Rows where the forward window or sigma is undefined are NaN and must be
    dropped by the caller before training.
    """
    if len(cut_points) != 4:
        raise ValueError("cut_points must have exactly 4 values (for 5 states)")

    fwd = forward_return(close, steps)
    sigma = rolling_sigma(close, sigma_window)
    horizon_sigma = sigma * np.sqrt(steps)
    z = fwd / horizon_sigma.replace(0.0, np.nan)

    # np.digitize maps to 0..4 using the 4 ascending cut points.
    labels = pd.Series(index=close.index, dtype="float64")
    valid = z.notna()
    labels.loc[valid] = np.digitize(z.loc[valid].to_numpy(), bins=sorted(cut_points))
    return labels


def realized_label(
    close: pd.Series,
    asof_date: pd.Timestamp,
    steps: int,
    sigma_window: int,
    cut_points: List[float],
) -> int | None:
    """Compute the realized label for a prediction made at ``asof_date``.

    Returns None if the forward window has not fully elapsed yet.
    """
    labels = make_labels(close, steps, sigma_window, cut_points)
    if asof_date not in labels.index:
        return None
    val = labels.loc[asof_date]
    if pd.isna(val):
        return None
    return int(val)
