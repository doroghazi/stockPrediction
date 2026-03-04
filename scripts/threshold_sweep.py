"""Evaluate buy/sell thresholds against prediction CSVs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_THRESHOLDS = [0.0005, 0.001, 0.0025, 0.005, 0.0075, 0.01]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search thresholds for Buy/Hold/Sell signals")
    parser.add_argument("--input", required=True, help="Prediction CSV produced by --predictions-output")
    parser.add_argument(
        "--thresholds",
        type=str,
        help="Comma-separated thresholds in decimal form (default: 0.25%–1.5%)",
    )
    parser.add_argument(
        "--per-ticker",
        action="store_true",
        help="Compute best threshold separately for each ticker",
    )
    parser.add_argument(
        "--metric",
        choices=["avg_return", "directional_acc"],
        default="avg_return",
        help="Metric to optimize: realized return on Buy/Sell trades or directional accuracy",
    )
    parser.add_argument(
        "--prediction-column",
        default="y_pred",
        help="Prediction column to threshold (e.g., y_pred_centered, y_pred_zscore)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    thresholds = _parse_thresholds(args.thresholds)
    df = pd.read_csv(args.input)
    required_cols = {"y_true", args.prediction_column}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Input must include columns: {', '.join(sorted(required_cols))}")

    if args.per_ticker and "ticker" not in df.columns:
        raise ValueError("--per-ticker requested but 'ticker' column missing")

    results = []
    groups = df.groupby("ticker") if args.per_ticker else [("ALL", df)]

    for label, group in groups:
        best = _evaluate_thresholds(group, thresholds, args.metric, args.prediction_column)
        results.append((label, best))

    print(f"Metric: {args.metric}")
    print("Label, Threshold, Metric, Buy trades, Sell trades")
    for label, result in results:
        print(
            f"{label}, {result['threshold']:.4f}, {result['score']:.6f}, {result['buy_count']}, {result['sell_count']}"
        )


def _parse_thresholds(raw: str | None) -> list[float]:
    if not raw:
        return DEFAULT_THRESHOLDS
    return [float(tok.strip()) for tok in raw.split(",") if tok.strip()]


def _evaluate_thresholds(
    df: pd.DataFrame,
    thresholds: list[float],
    metric: str,
    prediction_column: str,
) -> dict[str, float]:
    best: dict[str, float] | None = None
    for threshold in thresholds:
        signals = _apply_threshold(df, threshold, prediction_column)
        if metric == "avg_return":
            score = _avg_return_metric(signals)
        else:
            score = _directional_accuracy(signals)
        entry = {
            "threshold": threshold,
            "score": score,
            "buy_count": int((signals["signal"] == "buy").sum()),
            "sell_count": int((signals["signal"] == "sell").sum()),
        }
        if np.isnan(entry["score"]):
            continue
        if best is None or entry["score"] > best["score"]:
            best = entry
    return best or {"threshold": float("nan"), "score": float("nan"), "buy_count": 0, "sell_count": 0}


def _apply_threshold(df: pd.DataFrame, threshold: float, column: str) -> pd.DataFrame:
    signals = df.copy()
    signals["signal"] = "hold"
    signals.loc[signals[column] >= threshold, "signal"] = "buy"
    signals.loc[signals[column] <= -threshold, "signal"] = "sell"
    return signals


def _avg_return_metric(signals: pd.DataFrame) -> float:
    buy_returns = signals.loc[signals["signal"] == "buy", "y_true"]
    sell_returns = -signals.loc[signals["signal"] == "sell", "y_true"]
    combined = pd.concat([buy_returns, sell_returns])
    if combined.empty:
        return float("nan")
    return float(combined.mean())


def _directional_accuracy(signals: pd.DataFrame) -> float:
    subset = signals[signals["signal"] != "hold"]
    if subset.empty:
        return float("nan")
    preds = np.sign(np.where(subset["signal"] == "buy", 1.0, -1.0))
    actuals = np.sign(subset["y_true"])
    return float((preds == actuals).mean())


if __name__ == "__main__":
    main()
