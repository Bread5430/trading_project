"""Assemble model-ready datasets from OHLCV frames.

Bridges the feature families and the labeling module into aligned (X, y) frames,
and supports two training modes:

* per-sector: one dataset per (sector, horizon).
* pooled-by-region: stack every sector in a region into one dataset per
  (horizon), adding a one-hot sector identity so a single model per family can
  learn cross-sectionally (more effective samples, fewer models on the Pi).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .config import Config
from .features import families as fam
from .labeling import labels as lab


@dataclass
class FamilyDataset:
    """Aligned features + labels for one family and horizon."""
    family: str
    horizon: str
    X: pd.DataFrame
    y: pd.Series             # integer labels aligned to X.index
    latest_X: pd.DataFrame   # single-row features for the most recent bar


def _horizon_params(cfg: Config, horizon: str) -> Dict:
    return cfg.settings["horizons"][horizon]


def _label_series(cfg: Config, close: pd.Series, horizon: str) -> pd.Series:
    hp = _horizon_params(cfg, horizon)
    lp = cfg.settings["labeling"]
    return lab.make_labels(
        close,
        steps=int(hp["steps"]),
        sigma_window=int(lp["sigma_window"]),
        cut_points=list(lp["cut_points"]),
    )


def build_sector_datasets(
    cfg: Config,
    ohlcv: pd.DataFrame,
    horizon: str,
    enabled_families: List[str],
) -> Dict[str, FamilyDataset]:
    """Build one FamilyDataset per family for a single sector/horizon.

    The training window is trimmed to the horizon's lookback (most recent
    ``lookback_days`` rows that carry a label). The most recent bar (whose label
    is not yet realized) is retained separately as ``latest_X`` for live
    prediction.
    """
    hp = _horizon_params(cfg, horizon)
    lookback = int(hp["lookback_days"])

    label_full = _label_series(cfg, ohlcv["close"], horizon)
    fam_feats = fam.build_all_families(ohlcv, enabled_families)

    out: Dict[str, FamilyDataset] = {}
    for name, feats in fam_feats.items():
        feats = feats.replace([np.inf, -np.inf], np.nan)

        # latest live-prediction row: last bar with fully-formed features.
        feats_valid = feats.dropna()
        latest_X = feats_valid.iloc[[-1]] if len(feats_valid) else feats.iloc[[-1]]

        # training rows: features present AND label realized.
        joined = feats.join(label_full.rename("_y")).dropna()
        if lookback > 0 and len(joined) > lookback:
            joined = joined.iloc[-lookback:]

        X = joined.drop(columns=["_y"])
        y = joined["_y"].astype(int)
        out[name] = FamilyDataset(name, horizon, X, y, latest_X)
    return out


def build_pooled_datasets(
    cfg: Config,
    region: str,
    ohlcv_by_sector: Dict[str, pd.DataFrame],
    horizon: str,
    enabled_families: List[str],
) -> Dict[str, FamilyDataset]:
    """Pool all sectors in a region into one dataset per family/horizon.

    A one-hot sector identity is appended so the shared model can specialize.
    ``latest_X`` contains one row per sector (indexed by a MultiIndex of
    (sector, date)) for live prediction downstream.
    """
    hp = _horizon_params(cfg, horizon)
    lookback = int(hp["lookback_days"])
    sectors = sorted(ohlcv_by_sector.keys())

    per_family_train: Dict[str, List[pd.DataFrame]] = {f: [] for f in enabled_families}
    per_family_latest: Dict[str, List[pd.DataFrame]] = {f: [] for f in enabled_families}

    for sector, ohlcv in ohlcv_by_sector.items():
        label_full = _label_series(cfg, ohlcv["close"], horizon)
        fam_feats = fam.build_all_families(ohlcv, enabled_families)
        onehot = {f"sector__{s}": (1.0 if s == sector else 0.0) for s in sectors}

        for name, feats in fam_feats.items():
            feats = feats.replace([np.inf, -np.inf], np.nan)
            for col, val in onehot.items():
                feats[col] = val

            feats_valid = feats.dropna()
            if len(feats_valid):
                latest = feats_valid.iloc[[-1]].copy()
                latest.index = pd.MultiIndex.from_tuples(
                    [(sector, latest.index[-1])], names=["sector", "date"]
                )
                per_family_latest[name].append(latest)

            joined = feats.join(label_full.rename("_y")).dropna()
            if lookback > 0 and len(joined) > lookback:
                joined = joined.iloc[-lookback:]
            joined = joined.copy()
            joined["_sector"] = sector
            per_family_train[name].append(joined)

    out: Dict[str, FamilyDataset] = {}
    for name in enabled_families:
        if not per_family_train.get(name):
            continue
        train = pd.concat(per_family_train[name], axis=0)
        latest = (
            pd.concat(per_family_latest[name], axis=0)
            if per_family_latest[name]
            else pd.DataFrame()
        )
        y = train["_y"].astype(int)
        X = train.drop(columns=["_y", "_sector"])
        # Keep latest columns aligned to training columns.
        if not latest.empty:
            latest = latest.reindex(columns=X.columns, fill_value=0.0)
        out[name] = FamilyDataset(name, horizon, X.reset_index(drop=True),
                                  y.reset_index(drop=True), latest)
    return out
