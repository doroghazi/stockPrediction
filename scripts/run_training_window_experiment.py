#!/usr/bin/env python3
"""Compare multiple training windows by wrapping run_sentiment_live iteratively."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


@dataclass
class ExperimentResult:
    label: str
    years: float
    predictions_path: Path
    backtest_path: Path
    metrics: dict[str, dict[str, Any]]
    meta: dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run run_sentiment_live.py across multiple training windows and summarize results"
    )
    parser.add_argument(
        "--years-options",
        type=float,
        nargs="+",
        default=[2.0, 3.0],
        help="Distinct calendar-year windows to evaluate (e.g., 2 3 4)",
    )
    parser.add_argument("--folds", type=int, default=8, help="Walk-forward folds passed through to run_sentiment_live")
    parser.add_argument(
        "--max-posts",
        type=int,
        default=400,
        help="Pushshift post cap forwarded to run_sentiment_live",
    )
    parser.add_argument(
        "--signals-config",
        default="config/sample_signal_thresholds.json",
        help="Signal threshold config shared across experiment runs",
    )
    parser.add_argument(
        "--backtest-start",
        help="Optional ISO date forwarded to run_sentiment_live --backtest-start",
    )
    parser.add_argument(
        "--backtest-end",
        help="Optional ISO date forwarded to run_sentiment_live --backtest-end",
    )
    parser.add_argument(
        "--starting-capital",
        type=float,
        default=1000.0,
        help="Capital per strategy fed to run_sentiment_live",
    )
    parser.add_argument(
        "--execution-bps",
        type=float,
        default=10.0,
        help="Execution cost basis points passed to the backtester",
    )
    parser.add_argument(
        "--slippage-bps",
        type=float,
        default=5.0,
        help="Slippage basis points passed to the backtester",
    )
    parser.add_argument(
        "--financing-bps-per-day",
        type=float,
        default=0.0,
        help="Daily financing drag forwarded to run_sentiment_live",
    )
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=3,
        help="Concurrent position cap passed to the backtester",
    )
    parser.add_argument(
        "--position-size-pct",
        type=float,
        default=0.3,
        help="Per-position sizing fraction passed to the backtester",
    )
    parser.add_argument(
        "--capital-allocation-pct",
        type=float,
        default=0.9,
        help="Portfolio exposure cap passed to the backtester",
    )
    parser.add_argument(
        "--output-dir",
        default="reports/experiments/training_windows",
        help="Directory where experiment artifacts will be stored",
    )
    parser.add_argument(
        "--summary-output",
        help="Optional override for the aggregated summary JSON path",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python interpreter used to invoke run_sentiment_live",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = Path(args.summary_output) if args.summary_output else output_dir / "summary.json"

    deduped_windows = list(_unique_preserving_order(args.years_options))
    if not deduped_windows:
        raise ValueError("Provide at least one value via --years-options")

    results: list[ExperimentResult] = []
    for years in deduped_windows:
        result = _run_single_window(years, args, output_dir)
        results.append(result)

    _emit_summary(results, summary_path)


def _run_single_window(years: float, args: argparse.Namespace, output_dir: Path) -> ExperimentResult:
    label = _format_year_label(years)
    run_dir = output_dir / label
    run_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = run_dir / "sentiment_live_preds.csv"
    backtest_path = run_dir / "strategy_backtests.json"

    cmd = [
        args.python,
        "scripts/run_sentiment_live.py",
        "--years",
        str(years),
        "--folds",
        str(max(args.folds, 1)),
        "--max-posts",
        str(max(args.max_posts, 1)),
        "--signals-config",
        args.signals_config,
        "--predictions-output",
        str(predictions_path),
        "--backtest-output",
        str(backtest_path),
        "--starting-capital",
        str(args.starting_capital),
        "--execution-bps",
        str(args.execution_bps),
        "--slippage-bps",
        str(args.slippage_bps),
        "--financing-bps-per-day",
        str(args.financing_bps_per_day),
        "--max-concurrent",
        str(max(args.max_concurrent, 1)),
        "--position-size-pct",
        str(max(min(args.position_size_pct, 1.0), 0.0)),
        "--capital-allocation-pct",
        str(max(min(args.capital_allocation_pct, 1.0), 0.0)),
    ]

    if args.backtest_start:
        cmd.extend(["--backtest-start", args.backtest_start])
    if args.backtest_end:
        cmd.extend(["--backtest-end", args.backtest_end])

    print(f"\n[training-window] Running {label} ({years} years)\n  {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

    payload = json.loads(backtest_path.read_text())
    metrics = _extract_strategy_metrics(payload)
    meta = {
        "start_date": payload.get("start_date"),
        "end_date": payload.get("end_date"),
        "generated_at": payload.get("generated_at"),
    }

    return ExperimentResult(
        label=label,
        years=years,
        predictions_path=predictions_path,
        backtest_path=backtest_path,
        metrics=metrics,
        meta=meta,
    )


def _extract_strategy_metrics(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    strategies = payload.get("strategies", {})
    summary: dict[str, dict[str, Any]] = {}
    for name, data in strategies.items():
        metrics = data.get("metrics", {})
        summary[name] = {
            "final_capital": metrics.get("final_capital"),
            "cumulative_return_pct": metrics.get("cumulative_return_pct"),
            "win_rate": metrics.get("win_rate"),
            "executed_trades": metrics.get("executed_trades"),
        }
    return summary


def _emit_summary(results: Iterable[ExperimentResult], summary_path: Path) -> None:
    rows = []
    for result in results:
        for strategy, metrics in result.metrics.items():
            rows.append(
                {
                    "label": result.label,
                    "years": result.years,
                    "strategy": strategy,
                    "final_capital": metrics.get("final_capital"),
                    "cumulative_return_pct": metrics.get("cumulative_return_pct"),
                    "win_rate": metrics.get("win_rate"),
                    "executed_trades": metrics.get("executed_trades"),
                    "predictions_path": str(result.predictions_path),
                    "backtest_path": str(result.backtest_path),
                    **result.meta,
                }
            )

    data = {"rows": rows}
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(data, indent=2))

    if rows:
        print("\n[training-window] Summary")
        header = f"{'Label':<14}{'Years':<7}{'Strategy':<12}{'FinalCap':>12}{'CumRet%':>10}{'WinRate':>10}{'Trades':>8}"
        print(header)
        print("-" * len(header))
        for row in rows:
            final_cap = row.get("final_capital") or 0.0
            cum_ret = row.get("cumulative_return_pct") or 0.0
            win_rate = row.get("win_rate") or 0.0
            trades = row.get("executed_trades") or 0
            print(
                f"{row['label']:<14}{row['years']:<7.2f}{row['strategy']:<12}{final_cap:>12.2f}{cum_ret:>10.4f}{win_rate:>10.3f}{trades:>8}"
            )
    else:
        print("[training-window] No summary rows were produced (check backtest outputs)")


def _format_year_label(years: float) -> str:
    safe = str(years).replace("-", "neg").replace(".", "p")
    return f"years_{safe}"


def _unique_preserving_order(values: Iterable[float]) -> Iterable[float]:
    seen: set[float] = set()
    for value in values:
        if value not in seen:
            seen.add(value)
            yield value


if __name__ == "__main__":
    main()
