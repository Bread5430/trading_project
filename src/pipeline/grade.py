"""Grade past predictions once their forward window has elapsed.

For every unresolved prediction whose label can now be computed, we:
  * compute the realized 5-state label from the sector's close series,
  * mark the prediction resolved,
  * score each backing expert vote and update its exponentially-weighted skill
    in ``expert_perf`` (which in turn drives future aggregation weights).
"""
from __future__ import annotations

import json
import sqlite3
from typing import Dict

import numpy as np
import pandas as pd

from ..config import Config
from .. import db
from ..ensemble import aggregator as agg
from ..labeling import labels as lab


def _perf_sector(cfg: Config, sector: str) -> str:
    return "*" if bool(cfg.settings.get("pool_by_region")) else sector


def grade_pending(cfg: Config, conn: sqlite3.Connection, close_by_key: Dict[str, pd.Series]) -> int:
    """Grade all resolvable predictions. Returns number graded.

    ``close_by_key`` maps "REGION/Sector" -> close price Series (naive daily).
    """
    lp = cfg.settings["labeling"]
    ens = cfg.settings["ensemble"]
    half_life = float(ens["half_life"])
    score_name = ens["score"]
    n_classes = cfg.n_classes

    rows = conn.execute("SELECT * FROM predictions WHERE resolved=0").fetchall()
    graded = 0

    for p in rows:
        key = f"{p['region']}/{p['sector']}"
        close = close_by_key.get(key)
        if close is None or close.empty:
            continue

        steps = int(cfg.settings["horizons"][p["horizon"]]["steps"])
        asof = pd.Timestamp(p["asof_date"])
        actual = lab.realized_label(
            close, asof, steps, int(lp["sigma_window"]), list(lp["cut_points"])
        )
        if actual is None:
            continue  # window not elapsed yet

        conn.execute(
            "UPDATE predictions SET resolved=1, actual_class=? WHERE id=?",
            (int(actual), p["id"]),
        )
        conn.execute(
            "INSERT OR IGNORE INTO scored (prediction_id, scored_at) VALUES (?, ?)",
            (p["id"], db.utcnow_iso()),
        )

        # Update each expert's rolling skill.
        votes = db.votes_for_prediction(conn, p["id"])
        perf_sector = _perf_sector(cfg, p["sector"])
        perf = db.get_expert_perf(conn, p["region"], perf_sector, p["horizon"])
        for v in votes:
            proba = np.array(json.loads(v["proba_json"]), dtype="float64")
            s = agg.score_prediction(score_name, proba, actual, n_classes)
            prev = perf[v["expert"]]["ew_score"] if v["expert"] in perf else None
            n_prev = perf[v["expert"]]["n_scored"] if v["expert"] in perf else 0
            new_ew = agg.update_ew_score(prev, s, half_life)
            db.upsert_expert_perf(
                conn,
                region=p["region"],
                sector=perf_sector,
                horizon=p["horizon"],
                expert=v["expert"],
                ew_score=new_ew,
                n_scored=int(n_prev) + 1,
            )
        graded += 1

    return graded
