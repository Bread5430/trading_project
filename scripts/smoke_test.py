"""Offline smoke test for the ML core (no network / no Yahoo).

Generates synthetic OHLCV, then runs the full chain: features -> labels ->
experts -> performance-weighted aggregation -> walk-forward backtest. Use this
to verify the install (especially the LightGBM/sklearn backend) on a Raspberry
Pi without depending on the flaky Yahoo endpoint.

    python scripts/smoke_test.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Make the project root importable when run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.dataset import build_sector_datasets, build_pooled_datasets
from src.ensemble import aggregator as agg
from src.experts.model import make_expert, resolve_backend
from src.backtest.walkforward import backtest_sector


def synthetic_ohlcv(n: int = 900, seed: int = 0) -> pd.DataFrame:
    """A trending+mean-reverting random walk with realistic OHLCV structure."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2019-01-01", periods=n)
    drift = 0.0003 * np.sin(np.linspace(0, 12 * np.pi, n))  # regime cycles
    shocks = rng.normal(0, 0.011, n)
    ret = drift + shocks
    close = 100.0 * np.exp(np.cumsum(ret))
    close = pd.Series(close, index=dates)
    high = close * (1 + np.abs(rng.normal(0, 0.004, n)))
    low = close * (1 - np.abs(rng.normal(0, 0.004, n)))
    open_ = close.shift(1).fillna(close.iloc[0])
    volume = pd.Series(rng.integers(1_000_000, 5_000_000, n), index=dates).astype(float)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume}
    )


def main() -> int:
    cfg = load_config()
    print(f"model backend resolved to: {resolve_backend(cfg.settings['model']['backend'])}")

    ohlcv = {f"Sector{i}": synthetic_ohlcv(seed=i) for i in range(3)}
    horizon = "day"

    # 1) Per-sector datasets + single expert train/predict.
    ds_map = build_sector_datasets(cfg, ohlcv["Sector0"], horizon, cfg.enabled_families)
    probas = {}
    for family, ds in ds_map.items():
        assert not ds.X.isna().any().any(), f"{family}: NaNs leaked into training X"
        model = make_expert(family, cfg.settings, cfg.n_classes).fit(ds.X, ds.y.to_numpy())
        p = model.predict_proba(ds.latest_X.reindex(columns=ds.X.columns))[0]
        assert len(p) == cfg.n_classes and abs(p.sum() - 1.0) < 1e-6
        probas[family] = p
    print(f"trained {len(probas)} per-sector experts on {len(ds_map['momentum'].X)} rows")

    # 2) Aggregation.
    ew = {f: None for f in probas}  # cold start
    res = agg.aggregate(probas, ew, eta=cfg.settings["ensemble"]["eta"],
                        min_weight=cfg.settings["ensemble"]["min_weight"])
    print(f"aggregated call: {cfg.class_names[res.pred_class]} "
          f"(conf {res.confidence:.2%}); weights={ {k: round(v,3) for k,v in res.weights.items()} }")

    # 3) Pooled datasets.
    pooled = build_pooled_datasets(cfg, "TEST", ohlcv, horizon, cfg.enabled_families)
    print(f"pooled dataset rows per family: "
          f"{ {k: len(v.X) for k, v in pooled.items()} }")

    # 4) Walk-forward backtest on one synthetic sector.
    rows = backtest_sector(cfg, "TEST", "Sector0", ohlcv["Sector0"], horizon)
    ens = {(m, metric): val for (m, metric, val, _) in rows if m == "ensemble"}
    maj = {(m, metric): val for (m, metric, val, _) in rows if m == "baseline_majority"}
    print(f"backtest ensemble balanced_acc="
          f"{ens.get(('ensemble','balanced_accuracy')):.3f} vs "
          f"majority={maj.get(('baseline_majority','balanced_accuracy')):.3f}")

    print("\nSMOKE TEST PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
