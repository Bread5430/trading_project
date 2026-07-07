#!/usr/bin/env bash
# Weekly walk-forward backtest refresh.
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
if [ -f "venv/bin/activate" ]; then
  # shellcheck disable=SC1091
  source venv/bin/activate
fi
mkdir -p logs
python -m src.pipeline.run --backtest >> "logs/backtest.log" 2>&1
