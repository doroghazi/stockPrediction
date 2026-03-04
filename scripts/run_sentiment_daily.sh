#!/usr/bin/env bash
# Refresh walk-forward sentiment predictions and replay strategies with execution realism knobs.
# Override any of the uppercase environment variables to customize scheduling behavior.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$ROOT/.venv/bin/python}"
PREDICTIONS_OUTPUT="${PREDICTIONS_OUTPUT:-$ROOT/reports/sentiment_live_preds_daily.csv}"
BACKTEST_OUTPUT="${BACKTEST_OUTPUT:-$ROOT/reports/strategy_backtests.json}"
SIGNALS_CONFIG="${SIGNALS_CONFIG:-$ROOT/config/sample_signal_thresholds.json}"
YEARS="${YEARS:-4}"
FOLDS="${FOLDS:-10}"
BACKTEST_START="${BACKTEST_START:-$(date -u +%Y-01-02)}"
BACKTEST_END="${BACKTEST_END:-$(date -u +%F)}"
EXECUTION_BPS="${EXECUTION_BPS:-10}"
SLIPPAGE_BPS="${SLIPPAGE_BPS:-5}"
FINANCING_BPS_PER_DAY="${FINANCING_BPS_PER_DAY:-1}"
MAX_CONCURRENT="${MAX_CONCURRENT:-3}"
POSITION_SIZE_PCT="${POSITION_SIZE_PCT:-0.3}"
CAPITAL_ALLOCATION_PCT="${CAPITAL_ALLOCATION_PCT:-0.9}"

exec "$PYTHON_BIN" "$ROOT/scripts/run_sentiment_live.py" \
  --years "$YEARS" \
  --folds "$FOLDS" \
  --predictions-output "$PREDICTIONS_OUTPUT" \
  --signals-config "$SIGNALS_CONFIG" \
  --backtest-start "$BACKTEST_START" \
  --backtest-end "$BACKTEST_END" \
  --execution-bps "$EXECUTION_BPS" \
  --slippage-bps "$SLIPPAGE_BPS" \
  --financing-bps-per-day "$FINANCING_BPS_PER_DAY" \
  --max-concurrent "$MAX_CONCURRENT" \
  --position-size-pct "$POSITION_SIZE_PCT" \
  --capital-allocation-pct "$CAPITAL_ALLOCATION_PCT" \
  --backtest-output "$BACKTEST_OUTPUT"
