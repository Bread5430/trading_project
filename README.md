# Sector Ensemble Predictor

An automated, self-retraining **mixture-of-experts** system that classifies the
near-term trend of core **US / EU / China** sector ETFs and publishes the calls
to a small website. It runs comfortably on a **Raspberry Pi 4 (4 GB)**.

For each `(region, sector, horizon)` it produces one of **five states** —
`large_down, slight_down, no_change, slight_up, large_up` — for the **next day,
next week, and next month**, using only daily bars from the last 1–3 years.

> Educational / research project. **Not investment advice.** Outputs are
> volatility-normalized trend classifications, not price targets. Predicting
> short-term sector direction from technical indicators is extremely hard;
> success here means a clean, leakage-free, well-validated pipeline that is
> honestly measured against baselines.

## How it works

```
Yahoo daily OHLCV  ->  indicator families  ->  per-family experts (boosted trees)
                                                      |
                     volatility-normalized 5-state labels
                                                      v
   performance-weighted aggregation  ->  SQLite  ->  Flask website
```

1. **Data** (`src/data/fetch.py`) — daily OHLCV via `yfinance`, cached to
   parquet with retry/backoff and stale-cache fallback. Fetch outcomes are
   written to a `health` table and surfaced on the site.
2. **Features** (`src/features/`) — technical indicators grouped into distinct
   **signal families** (momentum, trend, volatility, mean-reversion, and
   volume-derived) so experts make decorrelated errors. Raw price, SMA, and raw
   volume are excluded as direct inputs by design.
3. **Labels** (`src/labeling/labels.py`) — forward return normalized by rolling
   volatility, bucketed into 5 states via configurable z-score cut points.
4. **Experts** (`src/experts/model.py`) — one gradient-boosted tree per family
   (LightGBM if available, else sklearn `HistGradientBoostingClassifier`).
5. **Aggregation** (`src/ensemble/aggregator.py`) — experts are weighted by an
   exponentially-weighted recent skill score (softmax with a floor) and their
   probability vectors summed into a single decision.
6. **Backtest** (`src/backtest/walkforward.py`) — purged, embargoed
   walk-forward CV vs. majority-class and momentum baselines.
7. **Website** (`web/app.py`) — read-only Flask app showing current calls,
   confidence, per-expert breakdown, the backtest scorecard, and a health
   banner.

## Install

```bash
python -m venv venv
# Windows: venv\Scripts\activate    |    Linux/Pi: source venv/bin/activate
pip install -r requirements.txt
```

On the Raspberry Pi, if a LightGBM wheel is unavailable the code automatically
falls back to scikit-learn's histogram gradient boosting — no action needed.

Verify the ML core offline (no Yahoo dependency):

```bash
python scripts/smoke_test.py   # features -> labels -> experts -> ensemble -> backtest
```

## Usage

Run everything from the project root so the `src` package imports resolve.

```bash
# Validate tickers first (writes results to the health table)
python -m src.pipeline.run --validate

# Produce predictions (writes to data/app.sqlite)
python -m src.pipeline.run --mode manual
python -m src.pipeline.run --mode open --region US

# Walk-forward backtest scorecard
python -m src.pipeline.run --backtest

# Website (read-only). Serve from the project root:
python -m web.app                       # http://localhost:8000
# or: flask --app web.app run --host 0.0.0.0 --port 8000
```

## Configuration

- `config/universe.yaml` — regions, market hours, and the sector→ticker map.
  Prune anything that fails validation.
- `config/settings.yaml` — horizons + per-horizon lookback, labeling thresholds,
  enabled families, model backend/hyperparameters, `pool_by_region`, ensemble
  weighting, and backtest splits.

### Instrument universe

- **US**: SPDR sector ETFs (`XLK`, `XLF`, ...).
- **EU**: iShares STOXX Europe 600 sector UCITS ETFs (Xetra, Yahoo `.DE`).
  Ticker symbols vary by venue — validate at startup.
- **China**: Global X US-listed MSCI China sector ETFs (`CHIK`, `CHIQ`, ...).
  Some have low AUM; because they are US-listed they trade on US hours.

## Scheduling (two refreshes per market)

Predictions refresh at each market's **open** and **close**. Use cron
(`scripts/crontab.example`) or systemd timers (`scripts/systemd/`):

```bash
crontab scripts/crontab.example   # after editing PROJ path + times
```

The website auto-refreshes hourly for long-lived browser tabs, but the
underlying data only changes on the open/close runs.

## Raspberry Pi notes

- BLAS/LightGBM threads are capped via `model.max_threads` (default 2) and env
  vars set at startup.
- Regions are processed sequentially and experts trained one family at a time to
  keep peak memory low.
- `pool_by_region: true` trains one model per family/horizon across all sectors
  (more samples, fewer models) — recommended on the Pi given the small data.
- Set `retrain: weekly` to save cycles; runs are allowed to be slow.
- `model.persist_models` (default off) dumps trained experts to `models/` for
  inspection; leave off to spare Pi disk IO.

## Data model (SQLite)

`predictions`, `expert_votes`, `expert_perf`, `scored`, `backtest_scores`,
`health`. See `src/db.py` for the schema.

## Layout

```
config/            universe.yaml, settings.yaml
src/
  config.py db.py dataset.py
  data/            fetch.py
  features/        indicators.py families.py
  labeling/        labels.py
  experts/         model.py
  ensemble/        aggregator.py
  backtest/        walkforward.py
  pipeline/        run.py grade.py
web/               app.py templates/index.html
scripts/           run_pipeline.sh run_backtest.sh crontab.example systemd/
```
