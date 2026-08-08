# Setup & Usage Guide

A step-by-step walkthrough for setting up and operating every component of the
Sector Ensemble Predictor. Follow the sections in order the first time; after
that you can jump straight to [Daily operation](#8-daily-operation).

Component map (each has its own section below):

| # | Component | Files | What it does |
|---|-----------|-------|--------------|
| 1 | Prerequisites | — | Python, git, OS notes |
| 2 | Install | `requirements.txt` | Virtualenv + dependencies |
| 3 | Configuration | `config/*.yaml` | Universe + tunables |
| 4 | Smoke test | `scripts/smoke_test.py` | Verify the ML core offline |
| 5 | Ticker validation | `src/data/fetch.py` | Confirm feeds, populate health |
| 6 | Pipeline | `src/pipeline/run.py` | Fetch → train → predict → store |
| 7 | Backtest | `src/backtest/walkforward.py` | Walk-forward scorecard |
| 8 | Website | `web/app.py` | Read-only dashboard |
| 9 | Scheduling | `scripts/` | Two runs per market |
| 10 | Pi deployment | `scripts/systemd/`, cron | Unattended operation |

Throughout, **run every command from the project root**
(`C:\Users\wange\Documents\Coding\Trading_Proj` on your machine,
`/home/pi/Trading_Proj` on the Pi) so the `src` package imports resolve.

---

## 1. Prerequisites

- **Python 3.10–3.12** (`python --version`).
- **git** (to clone/update on the Pi).
- Internet access to Yahoo Finance for live runs (the smoke test needs none).
- Disk: a few hundred MB for the cache + SQLite DB.

Platform notes:
- **Windows (dev):** use PowerShell. Activate venv with `venv\Scripts\activate`.
- **Raspberry Pi / Linux:** activate venv with `source venv/bin/activate`.
  If no LightGBM wheel installs, the code auto-falls back to scikit-learn — no
  action required.

---

## 2. Install

```bash
# from the project root
python -m venv venv

# Windows PowerShell:
venv\Scripts\activate
# Linux / Raspberry Pi:
source venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

Verify the imports resolve:

```bash
python -c "import numpy, pandas, sklearn, yfinance, flask, yaml; print('deps OK')"
```

---

## 3. Configuration

Two files under `config/` control everything. You can run with the defaults, but
review these before your first live run.

### 3a. `config/universe.yaml` — what to predict

Defines each region, its market hours/timezone, and the sector→ticker map.

```yaml
regions:
  US:
    timezone: America/New_York
    open: "09:30"
    close: "16:00"
    sectors:
      Technology: XLK
      Financials: XLF
      # ...
```

- To **add/remove a sector**, edit the `sectors:` map.
- To **prune an illiquid or broken ticker**, delete its line (validation in
  step 5 tells you which ones fail).
- The **EU `.DE` tickers are the most likely to need adjustment** because Yahoo
  symbols vary by listing venue.

### 3b. `config/settings.yaml` — how it behaves

Key knobs (defaults are sensible for a Pi):

| Setting | Meaning | Default |
|---------|---------|---------|
| `horizons.{day,week,month}.steps` | forecast horizon in trading days | 1 / 5 / 21 |
| `horizons.*.lookback_days` | training window per horizon | 252 / 756 / 756 |
| `data.history_period` | how much history to pull | `5y` |
| `data.cache_ttl_minutes` | reuse cached data within this window | 60 |
| `labeling.sigma_window` | rolling vol window for labels | 63 |
| `labeling.cut_points` | z-score class boundaries (4 → 5 states) | `[-1.5,-0.5,0.5,1.5]` |
| `families.*` | enable/disable each expert family | all `true` |
| `model.backend` | `auto` / `lightgbm` / `histgbdt` | `auto` |
| `model.max_threads` | BLAS/LightGBM thread cap | 2 |
| `model.persist_models` | dump trained models to `models/` | `false` |
| `pool_by_region` | one model/family across all sectors | `true` |
| `ensemble.score` | `log_loss` or `balanced_accuracy` | `log_loss` |
| `ensemble.half_life` | EW skill half-life (predictions) | 20 |
| `ensemble.eta` / `min_weight` | weight temperature / floor | 2.0 / 0.02 |
| `backtest.n_splits` / `test_size` | walk-forward folds | 5 / 42 |
| `retrain` | `daily` or `weekly` | `daily` |

> Tip: to strictly honor "ignore volume," set `families.volume: false`.

---

## 4. Smoke test (verify the ML core, no network)

Run this first — it exercises features → labels → experts → aggregation →
backtest on synthetic data and confirms your model backend works.

```bash
python scripts/smoke_test.py
```

Expected tail of output:

```
model backend resolved to: lightgbm      # or histgbdt on the Pi
trained 5 per-sector experts on ... rows
aggregated call: ... (conf ...%)
pooled dataset rows per family: {...}
backtest ensemble balanced_acc=... vs majority=...

SMOKE TEST PASSED
```

If this fails, fix the environment before touching live data.

---

## 5. Ticker validation (first live step)

This fetches every configured ticker once, records status to the `health`
table, and lists any that fail so you can prune them.

```bash
python -m src.pipeline.run --validate
```

- Creates `data/app.sqlite` and `data/cache/*.parquet`.
- Watch the log for `INVALID tickers (...)`. Remove those from
  `config/universe.yaml` (most often EU `.DE` symbols).
- Re-run until the invalid list is empty (or acceptable).

---

## 6. Pipeline (produce predictions)

The pipeline fetches data, grades any predictions whose window has elapsed
(updating expert skill), then trains experts and writes fresh calls to SQLite.

```bash
# all regions, ad-hoc run
python -m src.pipeline.run --mode manual

# one region, tagged as the market-open run
python -m src.pipeline.run --mode open --region US

# more logging
python -m src.pipeline.run --mode manual --log DEBUG
```

Flags:
- `--mode {open,close,manual}` — tags the run (open/close are the two daily
  refreshes; manual is for ad-hoc use).
- `--region {US,EU,CN}` — restrict to one region (omit for all).

What lands in the DB after a run:
- `predictions` — one row per (region, sector, horizon) with the 5-state call,
  confidence, and full probability vector.
- `expert_votes` — each family's probability vector + weight backing that call.
- `expert_perf` — rolling skill per expert (grows as predictions get graded on
  later runs).

> Note on grading: expert skill only updates once a prediction's forward window
> has elapsed (e.g. next-day skill after 1 trading day, monthly after ~21). So
> weights are uniform at first and differentiate over subsequent runs.

---

## 7. Backtest (walk-forward scorecard)

Evaluates each expert, the ensemble, and the baselines with purged/embargoed
walk-forward CV, then stores the scorecard for the website.

```bash
python -m src.pipeline.run --backtest            # all regions
python -m src.pipeline.run --backtest --region US
```

Reading the results (also shown on the site): for each
`region/sector/horizon`, compare the `ensemble` row's **balanced accuracy** and
**trading return** against `baseline_majority` and `baseline_momentum`. The
ensemble is only worthwhile where it **beats both baselines**.

---

## 8. Website (dashboard)

Read-only Flask app that renders the latest calls, per-expert breakdown,
backtest scorecard, and a health/breakage banner. It never fetches or trains.

```bash
# simplest:
python -m web.app                    # serves http://localhost:8000

# or via flask:
flask --app web.app run --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000` (or `http://<pi-ip>:8000` from another device).
The page auto-refreshes hourly; the underlying data changes only on the
open/close pipeline runs. `GET /health.json` returns feed status as JSON.

> If the site shows "No predictions yet," run step 6 first.

---

## 9. Scheduling (two refreshes per market)

Predictions refresh at each market's **open** and **close**. Pick cron or
systemd.

### 9a. Cron (simplest)

1. Edit `scripts/crontab.example`: set `PROJ` to your checkout path and adjust
   times to your Pi's timezone.
2. Install:

```bash
chmod +x scripts/run_pipeline.sh scripts/run_backtest.sh
crontab scripts/crontab.example
crontab -l          # verify
```

The example schedules US+CN open/close (US hours, since China ETFs are
US-listed), EU open/close (converted to ET), and a weekly Sunday backtest.

### 9b. systemd timers (alternative)

See `scripts/systemd/README.md`. Copy `sector-predictor@.service` to
`/etc/systemd/system/`, create one timer per run (`open-US`, `close-US`,
`open-CN`, `close-CN`, `open-EU`, `close-EU`), then:

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now sector-predictor@open-US.timer   # ...and the rest
```

Logs land in `logs/pipeline_<mode>.log` and `logs/backtest.log`.

---

## 10. Raspberry Pi deployment (end to end)

```bash
# 1. Get the code onto the Pi
git clone <your-repo> /home/pi/Trading_Proj
cd /home/pi/Trading_Proj

# 2. Install
python -m venv venv && source venv/bin/activate
pip install --upgrade pip && pip install -r requirements.txt

# 3. Verify offline, then validate feeds
python scripts/smoke_test.py
python -m src.pipeline.run --validate      # prune bad tickers in config/universe.yaml

# 4. First real run + backtest
python -m src.pipeline.run --mode manual
python -m src.pipeline.run --backtest

# 5. Schedule the two-per-market refreshes
chmod +x scripts/*.sh
crontab scripts/crontab.example            # after editing PROJ + times

# 6. Serve the site (keep it running)
nohup python -m web.app > logs/web.log 2>&1 &
```

Pi tuning already baked in: sequential region processing, `max_threads` cap,
parquet + SQLite caching, and one-family-at-a-time training. To save cycles set
`retrain: weekly` in `settings.yaml`. Runtime is allowed to be slow.

For a always-on website, consider a `sector-web.service` systemd unit running
`python -m web.app` (or a WSGI server like `waitress`/`gunicorn`) instead of
`nohup`.

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|--------|--------------|-----|
| `SMOKE TEST` import error | deps not installed / wrong venv | re-do step 2, activate venv |
| Many INVALID tickers | wrong Yahoo symbols (esp. EU `.DE`) | prune/adjust in `universe.yaml` |
| Site says "No predictions yet" | pipeline hasn't run | run step 6 |
| Health banner shows `stale` | Yahoo fetch failed, using cache | transient; check network / retry |
| Health banner shows `error` | no data and no cache | verify ticker + connectivity |
| Empty backtest scorecard | too little clean history for folds | lower `backtest.test_size`/`n_splits` or increase `history_period` |
| Predictions all `no_change` | small/imbalanced data, cold start | expected early on; widen data, let skill accumulate |
| High memory on Pi | too many threads/models | lower `model.max_threads`, keep `pool_by_region: true` |

---

## Quick reference

```bash
python scripts/smoke_test.py                     # offline core check
python -m src.pipeline.run --validate            # validate tickers
python -m src.pipeline.run --mode manual         # produce predictions (all regions)
python -m src.pipeline.run --mode open --region US
python -m src.pipeline.run --backtest            # walk-forward scorecard
python -m web.app                                # dashboard on :8000
```
