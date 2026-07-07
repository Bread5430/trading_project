"""Read-only Flask website for the Sector Ensemble Predictor.

The site never trains or fetches; it only reads the SQLite DB written by the
pipeline. It shows, per region, the latest 5-state call and confidence for each
sector/horizon, an expandable per-expert breakdown, a walk-forward backtest
scorecard, and a prominent health/breakage banner.

Data changes twice per market (open + close). The page also auto-refreshes
hourly so a long-lived browser tab stays reasonably current.
"""
from __future__ import annotations

import json
from collections import defaultdict
from typing import Any, Dict, List

from flask import Flask, render_template

from src.config import load_config
from src import db

app = Flask(__name__)
CFG = load_config()

# label id -> (css class, arrow, text)
LABEL_META = {
    "large_down": ("lg-down", "\u25bc\u25bc", "Large Downtrend"),
    "slight_down": ("sl-down", "\u25bc", "Slight Downtrend"),
    "no_change": ("neutral", "\u25ac", "No Change"),
    "slight_up": ("sl-up", "\u25b2", "Slight Uptrend"),
    "large_up": ("lg-up", "\u25b2\u25b2", "Large Uptrend"),
}
HORIZON_ORDER = ["day", "week", "month"]
HORIZON_LABEL = {"day": "Next Day", "week": "Next Week", "month": "Next Month"}


def _build_view() -> Dict[str, Any]:
    with db.connect(CFG.db_path) as conn:
        preds = db.latest_predictions(conn)
        health = db.get_health(conn)
        bt_rows = db.latest_backtest_scores(conn)

        # region -> sector -> horizon -> prediction dict (+ expert votes)
        grid: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(lambda: defaultdict(dict))
        last_run = ""
        for p in preds:
            votes = db.votes_for_prediction(conn, p["id"])
            css, arrow, text = LABEL_META.get(p["pred_label"], ("neutral", "", p["pred_label"]))
            grid[p["region"]][p["sector"]][p["horizon"]] = {
                "label": p["pred_label"],
                "css": css,
                "arrow": arrow,
                "text": text,
                "confidence": round(p["confidence"] * 100, 1),
                "asof": p["asof_date"],
                "proba": json.loads(p["proba_json"]),
                "votes": [
                    {
                        "expert": v["expert"],
                        "weight": round(v["weight"] * 100, 1),
                        "proba": json.loads(v["proba_json"]),
                    }
                    for v in votes
                ],
            }
            last_run = max(last_run, p["run_ts"] or "")

    # Backtest scorecard: region/sector/horizon/model -> {metric: value}
    scorecard: Dict[str, Dict[str, float]] = defaultdict(dict)
    bt_run = ""
    for r in bt_rows:
        key = f"{r['region']} / {r['sector']} / {HORIZON_LABEL.get(r['horizon'], r['horizon'])}"
        scorecard[(key, r["model"])][r["metric"]] = round(r["value"], 4)
        bt_run = max(bt_run, r["run_ts"] or "")

    # Flatten scorecard for templating.
    scorecard_rows = []
    for (key, model), metrics in sorted(scorecard.items()):
        scorecard_rows.append({
            "group": key,
            "model": model,
            "balanced_accuracy": metrics.get("balanced_accuracy"),
            "macro_f1": metrics.get("macro_f1"),
            "trading_return": metrics.get("trading_return"),
            "n_test": metrics.get("n_test"),
        })

    problems = [h for h in health if h["status"] != "ok"]

    return {
        "grid": grid,
        "regions": sorted(grid.keys()),
        "horizons": HORIZON_ORDER,
        "horizon_label": HORIZON_LABEL,
        "class_names": CFG.class_names,
        "health": health,
        "problems": problems,
        "scorecard_rows": scorecard_rows,
        "last_run": last_run,
        "bt_run": bt_run,
    }


@app.route("/")
def index():
    return render_template("index.html", **_build_view())


@app.route("/health.json")
def health_json():
    with db.connect(CFG.db_path) as conn:
        rows = db.get_health(conn)
    return {r["ticker"]: {"status": r["status"], "detail": r["detail"],
                          "last_ok_date": r["last_ok_date"]} for r in rows}


if __name__ == "__main__":
    # For local dev only. On the Pi, serve via `flask run` or a WSGI server.
    app.run(host="0.0.0.0", port=8000, debug=False)
