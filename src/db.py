"""SQLite persistence layer.

Tables
------
predictions      One row per (run, region, sector, horizon): the aggregated
                 5-state call plus the full probability vector and metadata.
expert_votes     Per-expert probability vector and weight backing each
                 aggregated prediction (drives the website breakdown).
expert_perf      Rolling skill (exponentially-weighted score) per expert,
                 updated when realized labels become available.
scored           Bookkeeping of which past predictions have been graded, so we
                 never double-count a realized outcome.
backtest_scores  Walk-forward scorecards for experts, ensemble and baselines.
health           Data-fetch / validation status per ticker for the site banner.

A single SQLite file is a good fit for the Pi: no server process, trivial
backups, and the read-mostly website can open it in a separate process.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    run_ts        TEXT NOT NULL,           -- ISO8601 UTC of the pipeline run
    run_mode      TEXT NOT NULL,           -- 'open' | 'close' | 'manual'
    region        TEXT NOT NULL,
    sector        TEXT NOT NULL,
    ticker        TEXT NOT NULL,
    horizon       TEXT NOT NULL,           -- 'day' | 'week' | 'month'
    asof_date     TEXT NOT NULL,           -- date of the last bar used
    target_date   TEXT,                    -- expected date the label resolves
    pred_class    INTEGER NOT NULL,        -- argmax class id
    pred_label    TEXT NOT NULL,
    confidence    REAL NOT NULL,           -- max probability
    proba_json    TEXT NOT NULL,           -- full class-probability vector
    resolved      INTEGER NOT NULL DEFAULT 0,
    actual_class  INTEGER,
    created_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_pred_lookup
    ON predictions (region, sector, horizon, asof_date);

CREATE TABLE IF NOT EXISTS expert_votes (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id INTEGER NOT NULL REFERENCES predictions(id),
    expert        TEXT NOT NULL,           -- family name
    weight        REAL NOT NULL,
    proba_json    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_votes_pred ON expert_votes (prediction_id);

CREATE TABLE IF NOT EXISTS expert_perf (
    region        TEXT NOT NULL,
    sector        TEXT NOT NULL,           -- '*' when pooled per region
    horizon       TEXT NOT NULL,
    expert        TEXT NOT NULL,
    ew_score      REAL NOT NULL,           -- exponentially-weighted skill
    n_scored      INTEGER NOT NULL DEFAULT 0,
    updated_at    TEXT NOT NULL,
    PRIMARY KEY (region, sector, horizon, expert)
);

CREATE TABLE IF NOT EXISTS scored (
    prediction_id INTEGER PRIMARY KEY REFERENCES predictions(id),
    scored_at     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS backtest_scores (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    run_ts        TEXT NOT NULL,
    region        TEXT NOT NULL,
    sector        TEXT NOT NULL,
    horizon       TEXT NOT NULL,
    model         TEXT NOT NULL,           -- family | 'ensemble' | baseline name
    metric        TEXT NOT NULL,           -- 'balanced_accuracy' | 'macro_f1' | ...
    value         REAL NOT NULL,
    extra_json    TEXT
);
CREATE INDEX IF NOT EXISTS idx_bt_lookup
    ON backtest_scores (region, sector, horizon, model);

CREATE TABLE IF NOT EXISTS health (
    ticker        TEXT PRIMARY KEY,
    label         TEXT NOT NULL,           -- 'REGION/Sector'
    status        TEXT NOT NULL,           -- 'ok' | 'stale' | 'error'
    detail        TEXT,
    last_ok_date  TEXT,
    checked_at    TEXT NOT NULL
);
"""


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def connect(db_path: Path) -> Iterator[sqlite3.Connection]:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=30000;")
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: Path) -> None:
    with connect(db_path) as conn:
        conn.executescript(SCHEMA)


# --------------------------------------------------------------------------- #
# Health
# --------------------------------------------------------------------------- #
def upsert_health(
    conn: sqlite3.Connection,
    ticker: str,
    label: str,
    status: str,
    detail: Optional[str],
    last_ok_date: Optional[str],
) -> None:
    conn.execute(
        """
        INSERT INTO health (ticker, label, status, detail, last_ok_date, checked_at)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(ticker) DO UPDATE SET
            label=excluded.label,
            status=excluded.status,
            detail=excluded.detail,
            last_ok_date=COALESCE(excluded.last_ok_date, health.last_ok_date),
            checked_at=excluded.checked_at
        """,
        (ticker, label, status, detail, last_ok_date, utcnow_iso()),
    )


def get_health(conn: sqlite3.Connection) -> List[sqlite3.Row]:
    return list(conn.execute("SELECT * FROM health ORDER BY ticker"))


# --------------------------------------------------------------------------- #
# Predictions + votes
# --------------------------------------------------------------------------- #
def insert_prediction(
    conn: sqlite3.Connection,
    *,
    run_ts: str,
    run_mode: str,
    region: str,
    sector: str,
    ticker: str,
    horizon: str,
    asof_date: str,
    target_date: Optional[str],
    pred_class: int,
    pred_label: str,
    confidence: float,
    proba: List[float],
) -> int:
    cur = conn.execute(
        """
        INSERT INTO predictions
            (run_ts, run_mode, region, sector, ticker, horizon, asof_date,
             target_date, pred_class, pred_label, confidence, proba_json,
             resolved, actual_class, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, NULL, ?)
        """,
        (
            run_ts, run_mode, region, sector, ticker, horizon, asof_date,
            target_date, int(pred_class), pred_label, float(confidence),
            json.dumps([float(x) for x in proba]), utcnow_iso(),
        ),
    )
    return int(cur.lastrowid)


def insert_expert_vote(
    conn: sqlite3.Connection,
    prediction_id: int,
    expert: str,
    weight: float,
    proba: List[float],
) -> None:
    conn.execute(
        "INSERT INTO expert_votes (prediction_id, expert, weight, proba_json) "
        "VALUES (?, ?, ?, ?)",
        (prediction_id, expert, float(weight), json.dumps([float(x) for x in proba])),
    )


def latest_predictions(conn: sqlite3.Connection) -> List[sqlite3.Row]:
    """Most recent prediction per (region, sector, horizon)."""
    return list(
        conn.execute(
            """
            SELECT p.* FROM predictions p
            JOIN (
                SELECT region, sector, horizon, MAX(id) AS mid
                FROM predictions
                GROUP BY region, sector, horizon
            ) last
            ON p.id = last.mid
            ORDER BY p.region, p.sector, p.horizon
            """
        )
    )


def votes_for_prediction(conn: sqlite3.Connection, prediction_id: int) -> List[sqlite3.Row]:
    return list(
        conn.execute(
            "SELECT * FROM expert_votes WHERE prediction_id=? ORDER BY weight DESC",
            (prediction_id,),
        )
    )


# --------------------------------------------------------------------------- #
# Expert performance
# --------------------------------------------------------------------------- #
def get_expert_perf(
    conn: sqlite3.Connection, region: str, sector: str, horizon: str
) -> Dict[str, sqlite3.Row]:
    rows = conn.execute(
        "SELECT * FROM expert_perf WHERE region=? AND sector=? AND horizon=?",
        (region, sector, horizon),
    )
    return {r["expert"]: r for r in rows}


def upsert_expert_perf(
    conn: sqlite3.Connection,
    *,
    region: str,
    sector: str,
    horizon: str,
    expert: str,
    ew_score: float,
    n_scored: int,
) -> None:
    conn.execute(
        """
        INSERT INTO expert_perf
            (region, sector, horizon, expert, ew_score, n_scored, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(region, sector, horizon, expert) DO UPDATE SET
            ew_score=excluded.ew_score,
            n_scored=excluded.n_scored,
            updated_at=excluded.updated_at
        """,
        (region, sector, horizon, expert, float(ew_score), int(n_scored), utcnow_iso()),
    )


# --------------------------------------------------------------------------- #
# Backtest scores
# --------------------------------------------------------------------------- #
def insert_backtest_score(
    conn: sqlite3.Connection,
    *,
    run_ts: str,
    region: str,
    sector: str,
    horizon: str,
    model: str,
    metric: str,
    value: float,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    conn.execute(
        """
        INSERT INTO backtest_scores
            (run_ts, region, sector, horizon, model, metric, value, extra_json)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            run_ts, region, sector, horizon, model, metric, float(value),
            json.dumps(extra) if extra is not None else None,
        ),
    )


def latest_backtest_scores(conn: sqlite3.Connection) -> List[sqlite3.Row]:
    return list(
        conn.execute(
            """
            SELECT b.* FROM backtest_scores b
            JOIN (SELECT MAX(run_ts) AS mrt FROM backtest_scores) m
            ON b.run_ts = m.mrt
            ORDER BY b.region, b.sector, b.horizon, b.model, b.metric
            """
        )
    )
