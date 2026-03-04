#!/usr/bin/env python3
"""Utility wrapper that refreshes sentiment-driven predictions and optional backtests.

This script ties the two main CLI entry points together so that a single command can:
1. Pull fresh market/Reddit/news/macro data and run the stock predictor in walk-forward
   mode to ensure every 2025 trade is scored out-of-sample.
2. Immediately replay the rule-based strategies over a caller-specified date window so
   you can inspect the latest sentiment scalp performance under realistic constraints.

Example:
    python scripts/run_sentiment_live.py \
        --years 4 --folds 8 --predictions-output reports/sentiment_live_preds.csv \
        --backtest-start 2025-01-02 --execution-bps 10 --slippage-bps 5 \
        --max-concurrent 3 --position-size-pct 0.3 --capital-allocation-pct 0.9
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import date, datetime, timezone
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Refresh live sentiment predictions and optional backtests")
    parser.add_argument("--years", type=float, default=4.0, help="History window (in calendar years) for feature pulls")
    parser.add_argument("--folds", type=int, default=8, help="Number of walk-forward folds for the ensemble run")
    parser.add_argument("--max-posts", type=int, default=400, help="Pushshift posts per subreddit cap")
    parser.add_argument(
        "--signals-config",
        default="config/sample_signal_thresholds.json",
        help="Signal threshold JSON passed to stock_predictor",
    )
    parser.add_argument(
        "--subreddits",
        help="Comma-separated subreddit list to pass through to stock_predictor",
    )
    parser.add_argument(
        "--price-cache",
        help="CSV cache of price history to pass through to stock_predictor",
    )
    parser.add_argument(
        "--reddit-cache",
        help="CSV cache of Reddit sentiment to pass through to stock_predictor",
    )
    parser.add_argument(
        "--reddit-archive",
        help="Raw Reddit archive CSV passed through for local scoring",
    )
    parser.add_argument(
        "--predictions-output",
        default="reports/sentiment_live_preds.csv",
        help="Where to save the refreshed prediction CSV",
    )
    parser.add_argument(
        "--skip-backtest",
        action="store_true",
        help="Only refresh predictions and skip the downstream strategy replay",
    )
    parser.add_argument(
        "--backtest-start",
        help="Override the backtest start date (YYYY-MM-DD). Defaults to Jan 1 of the current year",
    )
    parser.add_argument(
        "--backtest-end",
        help="Override the backtest end date (YYYY-MM-DD). Defaults to today (UTC)",
    )
    parser.add_argument("--starting-capital", type=float, default=1000.0, help="Initial bankroll per strategy")
    parser.add_argument("--execution-bps", type=float, default=10.0, help="Commission + fees in basis points")
    parser.add_argument("--slippage-bps", type=float, default=5.0, help="Additional slippage in basis points")
    parser.add_argument(
        "--financing-bps-per-day",
        type=float,
        default=0.0,
        help="Daily financing/borrow drag applied inside the strategy backtester",
    )
    parser.add_argument("--max-concurrent", type=int, default=3, help="Portfolio concurrency limit")
    parser.add_argument(
        "--position-size-pct",
        type=float,
        default=0.3,
        help="Fraction of equity per new position when sizing trades",
    )
    parser.add_argument(
        "--capital-allocation-pct",
        type=float,
        default=0.9,
        help="Maximum share of equity that can be invested simultaneously",
    )
    parser.add_argument(
        "--backtest-output",
        default="reports/strategy_backtests.json",
        help="Destination for the replay JSON summary",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python interpreter to use (defaults to the current venv interpreter)",
    )
    return parser.parse_args()


def _resolve_default_start(raw: str | None) -> str:
    if raw:
        return raw
    today = datetime.now(timezone.utc).date()
    start = date(today.year, 1, 1)
    return start.isoformat()


def _resolve_default_end(raw: str | None) -> str:
    if raw:
        return raw
    return datetime.now(timezone.utc).date().isoformat()


def run() -> None:
    args = parse_args()
    predictions_path = Path(args.predictions_output)
    predictions_path.parent.mkdir(parents=True, exist_ok=True)

    predictor_cmd = [
        args.python,
        "-m",
        "stock_predictor",
        "--years",
        str(args.years),
        "--walk-forward",
        "--walk-forward-folds",
        str(max(args.folds, 1)),
        "--model-type",
        "ensemble",
        "--predictions-output",
        str(predictions_path),
        "--signals-config",
        args.signals_config,
        "--max-posts",
        str(args.max_posts),
    ]

    if args.subreddits:
        predictor_cmd.extend(["--subreddits", args.subreddits])
    if args.price_cache:
        predictor_cmd.extend(["--price-cache", args.price_cache])
    if args.reddit_cache:
        predictor_cmd.extend(["--reddit-cache", args.reddit_cache])
    if args.reddit_archive:
        predictor_cmd.extend(["--reddit-archive", args.reddit_archive])

    print("[run_sentiment_live] Refreshing predictions via:")
    print("  ", " ".join(predictor_cmd))
    subprocess.run(predictor_cmd, check=True)

    if args.skip_backtest:
        return

    start_date = _resolve_default_start(args.backtest_start)
    end_date = _resolve_default_end(args.backtest_end)

    backtest_cmd = [
        args.python,
        "scripts/backtest_strategies.py",
        "--predictions",
        str(predictions_path),
        "--start-date",
        start_date,
        "--end-date",
        end_date,
        "--starting-capital",
        str(args.starting_capital),
        "--execution-bps",
        str(args.execution_bps),
        "--slippage-bps",
        str(args.slippage_bps),
        "--financing-bps-per-day",
        str(args.financing_bps_per_day),
        "--max-concurrent",
        str(args.max_concurrent),
        "--position-size-pct",
        str(args.position_size_pct),
        "--capital-allocation-pct",
        str(args.capital_allocation_pct),
        "--output",
        args.backtest_output,
    ]

    print("[run_sentiment_live] Replaying strategies via:")
    print("  ", " ".join(backtest_cmd))
    subprocess.run(backtest_cmd, check=True)


if __name__ == "__main__":
    run()
