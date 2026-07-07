#!/usr/bin/env bash
# Wrapper used by cron / systemd on the Raspberry Pi.
# Usage: run_pipeline.sh <mode> <region>
#   mode:   open | close | manual
#   region: US | EU | CN   (optional; omit for all)
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

MODE="${1:-manual}"
REGION="${2:-}"

# Activate venv if present.
if [ -f "venv/bin/activate" ]; then
  # shellcheck disable=SC1091
  source venv/bin/activate
fi

ARGS=(--mode "$MODE")
if [ -n "$REGION" ]; then
  ARGS+=(--region "$REGION")
fi

mkdir -p logs
python -m src.pipeline.run "${ARGS[@]}" >> "logs/pipeline_${MODE}.log" 2>&1
