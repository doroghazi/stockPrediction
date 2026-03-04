"""Apply ticker-specific signal thresholds to an existing predictions CSV."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Add Buy/Hold/Sell signals to a prediction CSV")
    parser.add_argument("--input", required=True, help="Path to the predictions CSV")
    parser.add_argument("--output", required=True, help="Where to write the labeled CSV")
    parser.add_argument(
        "--config",
        required=True,
        help="JSON file mapping tickers to {'column','buy_threshold','sell_threshold'} entries",
    )
    parser.add_argument(
        "--default-column",
        default="y_pred_zscore",
        help="Prediction column to use when a ticker has no override (default: y_pred_zscore)",
    )
    parser.add_argument(
        "--default-buy-threshold",
        type=float,
        default=0.5,
        help="Fallback buy threshold if no ticker-specific value exists",
    )
    parser.add_argument(
        "--default-sell-threshold",
        type=float,
        help="Fallback sell threshold (defaults to negative buy threshold)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = Path(args.input)
    target = Path(args.output)
    config = _load_config(args.config)
    frame = pd.read_csv(source)
    if "ticker" not in frame.columns:
        raise ValueError("Prediction file must include a 'ticker' column")

    labeled = frame.copy()
    labeled["signal"] = "hold"
    labeled["signal_score"] = np.nan
    labeled["signal_source"] = args.default_column
    labeled["signal_buy_threshold"] = args.default_buy_threshold
    fallback_sell = args.default_sell_threshold if args.default_sell_threshold is not None else -args.default_buy_threshold
    labeled["signal_sell_threshold"] = fallback_sell

    for ticker, group_idx in labeled.groupby("ticker").groups.items():
        overrides = config.get(ticker, {})
        column = overrides.get("column", args.default_column)
        buy = overrides.get("buy_threshold", args.default_buy_threshold)
        sell = overrides.get("sell_threshold", fallback_sell if fallback_sell is not None else -abs(buy))
        if column not in labeled.columns or buy is None:
            continue
        values = labeled.loc[group_idx, column]
        decisions = np.where(values >= buy, "buy", np.where(values <= sell, "sell", "hold"))
        labeled.loc[group_idx, "signal"] = decisions
        labeled.loc[group_idx, "signal_score"] = values
        labeled.loc[group_idx, "signal_source"] = column
        labeled.loc[group_idx, "signal_buy_threshold"] = buy
        labeled.loc[group_idx, "signal_sell_threshold"] = sell

    target.parent.mkdir(parents=True, exist_ok=True)
    labeled.to_csv(target, index=False)
    print(f"Signals written to {target}")


def _load_config(path: str) -> dict[str, dict[str, float | str]]:
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(cfg_path)
    data = json.loads(cfg_path.read_text())
    if not isinstance(data, dict):
        raise ValueError("Config must be a JSON object keyed by ticker")
    normalized: dict[str, dict[str, float | str]] = {}
    for ticker, payload in data.items():
        if not isinstance(payload, dict):
            continue
        normalized[ticker.upper()] = payload
    return normalized


if __name__ == "__main__":
    main()
