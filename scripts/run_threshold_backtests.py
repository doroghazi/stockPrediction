#!/usr/bin/env python3
"""Sweep global buy/sell thresholds on an existing prediction CSV and replay strategies."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run backtests for multiple buy thresholds")
    parser.add_argument("--predictions", default="reports/sentiment_live_preds_daily.csv", help="Base prediction CSV")
    parser.add_argument("--thresholds", nargs="+", type=float, required=True, help="Buy thresholds to test")
    parser.add_argument(
        "--output-root",
        default="reports/experiments/threshold_sensitivity",
        help="Directory to store per-threshold artifacts",
    )
    parser.add_argument("--start-date", default="2025-01-02", help="Backtest start date (YYYY-MM-DD)")
    parser.add_argument("--end-date", help="Optional backtest end date (YYYY-MM-DD)")
    parser.add_argument("--starting-capital", type=float, default=1000.0)
    parser.add_argument("--execution-bps", type=float, default=10.0)
    parser.add_argument("--slippage-bps", type=float, default=5.0)
    parser.add_argument("--financing-bps-per-day", type=float, default=0.1)
    parser.add_argument("--max-concurrent", type=int, default=3)
    parser.add_argument("--position-size-pct", type=float, default=0.3)
    parser.add_argument("--capital-allocation-pct", type=float, default=0.9)
    parser.add_argument("--python", default=sys.executable, help="Python interpreter for the backtester")
    return parser.parse_args()


def _label_signals(df: pd.DataFrame, buy_threshold: float) -> pd.DataFrame:
    sell_threshold = -abs(buy_threshold)
    labeled = df.copy()
    scores = labeled["y_pred_zscore"].astype(float)
    labeled["signal_score"] = scores
    labeled["signal"] = np.where(
        scores >= buy_threshold,
        "buy",
        np.where(scores <= sell_threshold, "sell", "hold"),
    )
    return labeled


def main() -> None:
    args = parse_args()
    base_df = pd.read_csv(args.predictions)
    root = Path(args.output_root)
    root.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict] = []

    for thresh in args.thresholds:
        label = f"buy_{thresh:.2f}".replace(".", "p")
        out_dir = root / label
        out_dir.mkdir(parents=True, exist_ok=True)

        labeled_df = _label_signals(base_df, thresh)
        preds_path = out_dir / "sentiment_live_preds.csv"
        labeled_df.to_csv(preds_path, index=False)

        backtest_path = out_dir / "strategy_backtests.json"
        backtest_cmd = [
            args.python,
            "scripts/backtest_strategies.py",
            "--predictions",
            str(preds_path),
            "--start-date",
            args.start_date,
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
            str(backtest_path),
        ]
        if args.end_date:
            backtest_cmd.extend(["--end-date", args.end_date])

        print(f"[threshold_sweep] Running backtest for buy>={thresh:.2f}")
        subprocess.run(backtest_cmd, check=True)

        data = json.loads(backtest_path.read_text())
        metrics = data["strategies"]["sentiment"]["metrics"]
        summary_rows.append(
            {
                "label": label,
                "buy_threshold": thresh,
                "sell_threshold": -abs(thresh),
                "final_capital": metrics["final_capital"],
                "cumulative_return_pct": metrics["cumulative_return_pct"],
                "win_rate": metrics["win_rate"],
                "executed_trades": metrics["executed_trades"],
                "backtest_path": str(backtest_path),
                "predictions_path": str(preds_path),
            }
        )

    summary_path = root / "summary.json"
    summary_path.write_text(json.dumps({"rows": summary_rows}, indent=2))
    print(f"[threshold_sweep] Summary written to {summary_path}")


if __name__ == "__main__":
    main()
