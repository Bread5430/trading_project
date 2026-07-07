"""Assemble raw OHLCV into per-family feature matrices.

Each *family* is a group of related, deliberately distinct signal types so that
the experts built on them make decorrelated errors (the point of the ensemble).

Excluded as direct inputs by design: raw price levels, SMA, and raw volume.
The volume family uses volume ONLY through derived, stationary indicators
(OBV slope, MFI, CMF, A/D slope) and can be disabled via settings.
"""
from __future__ import annotations

from typing import Dict, List

import pandas as pd

from . import indicators as ind

FAMILY_NAMES: List[str] = ["momentum", "trend", "volatility", "mean_reversion", "volume"]


def _momentum(df: pd.DataFrame) -> pd.DataFrame:
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    return pd.DataFrame(
        {
            "rsi_14": ind.rsi(c, 14),
            "stoch_k_14": ind.stochastic_k(h, l, c, 14),
            "williams_r_14": ind.williams_r(h, l, c, 14),
            "cci_20": ind.cci(h, l, c, 20),
            "roc_10": ind.roc(c, 10),
            "roc_20": ind.roc(c, 20),
        }
    )


def _trend(df: pd.DataFrame) -> pd.DataFrame:
    h, l, c = df["high"], df["low"], df["close"]
    adx_df = ind.adx(h, l, c, 14)
    return pd.DataFrame(
        {
            "macd_hist": ind.macd_hist(c),
            "ema_slope_20": ind.ema_slope(c, 20, 5),
            "ema_slope_50": ind.ema_slope(c, 50, 10),
            "adx_14": adx_df["adx"],
            "di_diff": adx_df["plus_di"] - adx_df["minus_di"],
            "aroon_25": ind.aroon(h, l, 25),
        }
    )


def _volatility(df: pd.DataFrame) -> pd.DataFrame:
    h, l, c = df["high"], df["low"], df["close"]
    bb = ind.bollinger(c, 20, 2.0)
    return pd.DataFrame(
        {
            "atr_pct_14": ind.atr_pct(h, l, c, 14),
            "bb_width": bb["bb_width"],
            "bb_pct_b": bb["bb_pct_b"],
            "keltner_pos": ind.keltner_pos(h, l, c, 20),
            "donchian_width_20": ind.donchian_width(h, l, c, 20),
            "realized_vol_20": ind.realized_vol(c, 20),
        }
    )


def _mean_reversion(df: pd.DataFrame) -> pd.DataFrame:
    c = df["close"]
    return pd.DataFrame(
        {
            "price_z_20": ind.price_zscore(c, 20),
            "price_z_50": ind.price_zscore(c, 50),
            "ret_autocorr_20": ind.return_autocorr(c, 20, 1),
            "rsi_dev_14": ind.rsi(c, 14) - 50.0,
        }
    )


def _volume(df: pd.DataFrame) -> pd.DataFrame:
    h, l, c, v = df["high"], df["low"], df["close"], df["volume"]
    return pd.DataFrame(
        {
            "obv_slope_10": ind.obv_slope(c, v, 10),
            "mfi_14": ind.mfi(h, l, c, v, 14),
            "cmf_20": ind.chaikin_money_flow(h, l, c, v, 20),
            "ad_slope_10": ind.ad_slope(h, l, c, v, 10),
        }
    )


_BUILDERS = {
    "momentum": _momentum,
    "trend": _trend,
    "volatility": _volatility,
    "mean_reversion": _mean_reversion,
    "volume": _volume,
}


def build_family(name: str, ohlcv: pd.DataFrame) -> pd.DataFrame:
    if name not in _BUILDERS:
        raise KeyError(f"Unknown family: {name}")
    feats = _BUILDERS[name](ohlcv)
    feats.columns = [f"{name}__{col}" for col in feats.columns]
    return feats


def build_all_families(ohlcv: pd.DataFrame, enabled: List[str]) -> Dict[str, pd.DataFrame]:
    """Return {family_name: feature_frame} for each enabled family."""
    return {name: build_family(name, ohlcv) for name in enabled if name in _BUILDERS}
