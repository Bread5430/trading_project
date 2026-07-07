"""Pipeline orchestration and CLI entry point.

Usage
-----
    python -m src.pipeline.run --mode open      # market-open refresh
    python -m src.pipeline.run --mode close     # market-close refresh
    python -m src.pipeline.run --mode manual    # ad-hoc run
    python -m src.pipeline.run --validate       # validate tickers only
    python -m src.pipeline.run --backtest       # run walk-forward backtest
    python -m src.pipeline.run --region US      # restrict to one region

A run:
  1. fetches daily OHLCV for the universe (recording health),
  2. grades any predictions whose forward window has elapsed (updating expert
     skill),
  3. trains experts and produces a fresh performance-weighted call per
     (region, sector, horizon), writing predictions + expert votes to SQLite.

Regions are processed sequentially and models are trained one family at a time
to keep peak memory low on a Raspberry Pi 4.
"""
from __future__ import annotations

import argparse
import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ..config import Config, load_config
from .. import db
from ..data import fetch as datafetch
from ..dataset import build_pooled_datasets, build_sector_datasets, FamilyDataset
from ..ensemble import aggregator as agg
from ..experts.model import make_expert
from .grade import grade_pending

log = logging.getLogger("pipeline")


# --------------------------------------------------------------------------- #
# Threading caps (must be set before numpy/BLAS heavy work; safe to set here)
# --------------------------------------------------------------------------- #
def _cap_threads(n: int) -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, str(n))


def _target_date(asof: pd.Timestamp, steps: int) -> str:
    # Approximate calendar target date (trading days ~ business days).
    return (asof + pd.tseries.offsets.BDay(steps)).strftime("%Y-%m-%d")


def _predict_from_datasets(
    cfg: Config,
    conn,
    *,
    run_ts: str,
    run_mode: str,
    region: str,
    horizon: str,
    datasets_by_sector: Dict[str, Dict[str, FamilyDataset]],
) -> int:
    """Aggregate + persist a prediction for each sector using trained experts.

    ``datasets_by_sector`` is {sector: {family: FamilyDataset}} where each
    FamilyDataset already carries a trained latest_X row (per-sector mode) OR is
    a shared pooled dataset (handled by the caller which pre-trains).
    """
    ens = cfg.settings["ensemble"]
    n_written = 0

    for sector, fam_ds in datasets_by_sector.items():
        expert_probas: Dict[str, np.ndarray] = {}
        for family, ds in fam_ds.items():
            proba = ds_proba(ds)
            if proba is not None:
                expert_probas[family] = proba
        if not expert_probas:
            continue

        perf_sector = "*" if bool(cfg.settings.get("pool_by_region")) else sector
        perf = db.get_expert_perf(conn, region, perf_sector, horizon)
        ew_scores = {f: (perf[f]["ew_score"] if f in perf else None) for f in expert_probas}

        result = agg.aggregate(
            expert_probas, ew_scores,
            eta=float(ens["eta"]), min_weight=float(ens["min_weight"]),
        )

        asof = _sector_asof(fam_ds)
        steps = int(cfg.settings["horizons"][horizon]["steps"])
        ticker = cfg.region(region).sectors.get(sector, "")
        pid = db.insert_prediction(
            conn,
            run_ts=run_ts, run_mode=run_mode, region=region, sector=sector,
            ticker=ticker, horizon=horizon,
            asof_date=asof.strftime("%Y-%m-%d") if asof is not None else "",
            target_date=_target_date(asof, steps) if asof is not None else None,
            pred_class=result.pred_class,
            pred_label=cfg.class_names[result.pred_class],
            confidence=result.confidence,
            proba=list(result.proba),
        )
        for family, proba in expert_probas.items():
            db.insert_expert_vote(conn, pid, family, result.weights.get(family, 0.0), list(proba))
        n_written += 1

    return n_written


# Attributes stashed on FamilyDataset by the training step below.
def ds_proba(ds: FamilyDataset) -> Optional[np.ndarray]:
    return getattr(ds, "_live_proba", None)


def _sector_asof(fam_ds: Dict[str, FamilyDataset]) -> Optional[pd.Timestamp]:
    for ds in fam_ds.values():
        d = getattr(ds, "_asof", None)
        if d is not None:
            return d
    return None


def _maybe_persist(cfg: Config, model, *, region: str, horizon: str, family: str, sector: str) -> None:
    if not bool(cfg.settings["model"].get("persist_models")):
        return
    safe = f"{region}_{sector}_{horizon}_{family}".replace("/", "_")
    try:
        model.save(cfg.models_dir / f"{safe}.joblib")
    except Exception:  # persistence is best-effort; never fail a run over it
        log.warning("could not persist model %s", safe)


def _train_per_sector(cfg: Config, region: str, ohlcv_by_sector: Dict[str, pd.DataFrame], horizon: str
                      ) -> Dict[str, Dict[str, FamilyDataset]]:
    enabled = cfg.enabled_families
    out: Dict[str, Dict[str, FamilyDataset]] = {}
    min_rows = 40
    for sector, ohlcv in ohlcv_by_sector.items():
        fam_ds = build_sector_datasets(cfg, ohlcv, horizon, enabled)
        for family, ds in fam_ds.items():
            if len(ds.X) < min_rows:
                continue
            model = make_expert(family, cfg.settings, cfg.n_classes).fit(ds.X, ds.y.to_numpy())
            if ds.latest_X is not None and len(ds.latest_X):
                ds._live_proba = model.predict_proba(ds.latest_X.reindex(columns=ds.X.columns))[0]
                ds._asof = ds.latest_X.index[-1]
            _maybe_persist(cfg, model, region=region, horizon=horizon, family=family, sector=sector)
        out[sector] = fam_ds
    return out


def _train_pooled(cfg: Config, region: str, ohlcv_by_sector: Dict[str, pd.DataFrame], horizon: str
                 ) -> Dict[str, Dict[str, FamilyDataset]]:
    enabled = cfg.enabled_families
    pooled = build_pooled_datasets(cfg, region, ohlcv_by_sector, horizon, enabled)

    # Train one model per family on the pooled data, then split predictions by
    # sector using the MultiIndex on latest_X.
    per_sector: Dict[str, Dict[str, FamilyDataset]] = {s: {} for s in ohlcv_by_sector}
    for family, ds in pooled.items():
        if len(ds.X) < 60:
            continue
        model = make_expert(family, cfg.settings, cfg.n_classes).fit(ds.X, ds.y.to_numpy())
        _maybe_persist(cfg, model, region=region, horizon=horizon, family=family, sector="ALL")
        if ds.latest_X is None or ds.latest_X.empty:
            continue
        proba = model.predict_proba(ds.latest_X.reindex(columns=ds.X.columns))
        for i, (sector, date) in enumerate(ds.latest_X.index):
            leaf = FamilyDataset(family, horizon, ds.X, ds.y, ds.latest_X.iloc[[i]])
            leaf._live_proba = proba[i]
            leaf._asof = date
            per_sector.setdefault(sector, {})[family] = leaf
    return per_sector


def run_region(cfg: Config, conn, region_name: str, run_ts: str, run_mode: str,
               ohlcv_by_sector: Dict[str, pd.DataFrame]) -> int:
    written = 0
    for horizon in cfg.settings["horizons"]:
        if bool(cfg.settings.get("pool_by_region")):
            datasets = _train_pooled(cfg, region_name, ohlcv_by_sector, horizon)
        else:
            datasets = _train_per_sector(cfg, region_name, ohlcv_by_sector, horizon)
        written += _predict_from_datasets(
            cfg, conn, run_ts=run_ts, run_mode=run_mode, region=region_name,
            horizon=horizon, datasets_by_sector=datasets,
        )
        log.info("region=%s horizon=%s predictions written", region_name, horizon)
    return written


def _gather_region_ohlcv(cfg: Config, region_name: str,
                         fetched: Dict[str, datafetch.FetchResult]) -> Dict[str, pd.DataFrame]:
    region = cfg.region(region_name)
    out: Dict[str, pd.DataFrame] = {}
    for sector, ticker in region.sectors.items():
        res = fetched.get(ticker)
        if res is not None and res.frame is not None and not res.frame.empty:
            out[sector] = res.frame
    return out


def run_pipeline(mode: str, only_region: Optional[str] = None) -> None:
    cfg = load_config()
    _cap_threads(int(cfg.settings["model"].get("max_threads", 2)))
    db.init_db(cfg.db_path)

    run_ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    log.info("=== pipeline run mode=%s ts=%s ===", mode, run_ts)

    fetched = datafetch.fetch_universe(cfg)
    n_ok = sum(1 for r in fetched.values() if r.status == "ok")
    n_stale = sum(1 for r in fetched.values() if r.status == "stale")
    n_err = sum(1 for r in fetched.values() if r.status == "error")
    log.info("fetched: ok=%d stale=%d error=%d", n_ok, n_stale, n_err)

    # Build close-by-key map for grading across the whole universe.
    close_by_key: Dict[str, pd.Series] = {}
    for ticker, res in fetched.items():
        if res.frame is not None and not res.frame.empty:
            close_by_key[res.label] = res.frame["close"]

    with db.connect(cfg.db_path) as conn:
        graded = grade_pending(cfg, conn, close_by_key)
        log.info("graded %d resolved predictions", graded)

        regions = [only_region] if only_region else [r.name for r in cfg.regions]
        total = 0
        for region_name in regions:
            ohlcv = _gather_region_ohlcv(cfg, region_name, fetched)
            if not ohlcv:
                log.warning("region=%s has no usable data; skipping", region_name)
                continue
            total += run_region(cfg, conn, region_name, run_ts, mode, ohlcv)
        log.info("=== run complete: %d predictions written ===", total)


def run_backtest(only_region: Optional[str] = None) -> None:
    from ..backtest.walkforward import backtest_sector

    cfg = load_config()
    _cap_threads(int(cfg.settings["model"].get("max_threads", 2)))
    db.init_db(cfg.db_path)
    run_ts = datetime.now(timezone.utc).isoformat(timespec="seconds")

    fetched = datafetch.fetch_universe(cfg)
    regions = [only_region] if only_region else [r.name for r in cfg.regions]

    with db.connect(cfg.db_path) as conn:
        for region_name in regions:
            ohlcv = _gather_region_ohlcv(cfg, region_name, fetched)
            for sector, frame in ohlcv.items():
                for horizon in cfg.settings["horizons"]:
                    rows = backtest_sector(cfg, region_name, sector, frame, horizon)
                    for model_name, metric, value, extra in rows:
                        db.insert_backtest_score(
                            conn, run_ts=run_ts, region=region_name, sector=sector,
                            horizon=horizon, model=model_name, metric=metric,
                            value=value, extra=extra,
                        )
                    log.info("backtest region=%s sector=%s horizon=%s done",
                             region_name, sector, horizon)


def validate_only() -> None:
    cfg = load_config()
    db.init_db(cfg.db_path)
    valid, invalid = datafetch.validate_tickers(cfg)
    log.info("valid tickers: %d", len(valid))
    if invalid:
        log.warning("INVALID tickers (see health table): %s", ", ".join(invalid))


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Sector Ensemble Predictor pipeline")
    parser.add_argument("--mode", choices=["open", "close", "manual"], default="manual")
    parser.add_argument("--region", default=None, help="restrict to one region (US/EU/CN)")
    parser.add_argument("--validate", action="store_true", help="validate tickers and exit")
    parser.add_argument("--backtest", action="store_true", help="run walk-forward backtest")
    parser.add_argument("--log", default="INFO")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.validate:
        validate_only()
        return
    if args.backtest:
        run_backtest(args.region)
        return
    run_pipeline(args.mode, args.region)


if __name__ == "__main__":
    main()
