"""Command-line entry point for the stock predictor."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from . import config
from .cache_utils import load_price_cache, load_reddit_cache
from .features import build_feature_table
from .market_data import fetch_price_history
from .model import train_model, walk_forward_backtest
from .reddit import collect_sentiment, collect_sentiment_from_archive
from .news import collect_news_sentiment
from .macro import fetch_macro_indicators

EMA_SPAN = 30


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stock prediction CLI with Reddit sentiment")
    parser.add_argument(
        "--tickers",
        help="Comma-separated tickers (defaults to curated tech basket)",
    )
    parser.add_argument(
        "--subreddits",
        help="Comma-separated subreddits (defaults to curated list)",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=config.DEFAULT_WINDOW_DAYS,
        help="Trailing market days for training window",
    )
    parser.add_argument(
        "--years",
        type=float,
        help="Calendar years of market data to fetch (overrides --days)",
    )
    parser.add_argument(
        "--lookahead",
        type=int,
        default=config.DEFAULT_LOOKAHEAD,
        help="Days ahead return target",
    )
    parser.add_argument(
        "--reddit-window",
        type=int,
        help="Days of Reddit sentiment to ingest (default matches --days)",
    )
    parser.add_argument(
        "--max-posts",
        type=int,
        default=config.DEFAULT_MAX_POSTS,
        help="Max Pushshift posts per subreddit",
    )
    parser.add_argument(
        "--reddit-archive",
        help="CSV archive of raw Reddit posts to score instead of calling live APIs",
    )
    parser.add_argument(
        "--price-cache",
        help="CSV path containing cached price history to reuse",
    )
    parser.add_argument(
        "--reddit-cache",
        help="CSV path containing cached Reddit sentiment to reuse",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Holdout ratio for evaluation (0-1)",
    )
    parser.add_argument(
        "--model-type",
        choices=["rf", "mlp", "lstm", "ensemble"],
        default="rf",
        help="Choose random forest (rf), PyTorch MLP (mlp), sequential LSTM (lstm), or the blended ensemble",
    )
    parser.add_argument(
        "--mlp-epochs",
        type=int,
        help="Epochs for neural trainers (MLP/LSTM). Default: 50",
    )
    parser.add_argument(
        "--mlp-patience",
        type=int,
        help="Early stopping patience for neural trainers (default: 3)",
    )
    parser.add_argument(
        "--mlp-quiet",
        action="store_true",
        help="Suppress per-epoch neural training loss logging",
    )
    parser.add_argument(
        "--sequence-length",
        type=int,
        default=30,
        help="Rolling window size (days) fed to the LSTM (default: 30)",
    )
    parser.add_argument(
        "--lstm-hidden-size",
        type=int,
        default=64,
        help="Hidden size for the LSTM state (default: 64)",
    )
    parser.add_argument(
        "--lstm-num-layers",
        type=int,
        default=2,
        help="Number of stacked LSTM layers (default: 2)",
    )
    parser.add_argument(
        "--lstm-dropout",
        type=float,
        default=0.1,
        help="Dropout applied between stacked LSTM layers (default: 0.1)",
    )
    parser.add_argument(
        "--lstm-embedding-dim",
        type=int,
        default=16,
        help="Ticker embedding dimension for the LSTM (default: 16)",
    )
    parser.add_argument(
        "--lstm-batch-size",
        type=int,
        default=256,
        help="Mini-batch size for LSTM training (default: 256)",
    )
    parser.add_argument(
        "--walk-forward",
        action="store_true",
        help="Enable walk-forward backtesting instead of a single holdout split",
    )
    parser.add_argument(
        "--walk-forward-folds",
        type=int,
        default=5,
        help="Maximum number of walk-forward folds to evaluate (default: 5)",
    )
    parser.add_argument(
        "--output",
        help="Optional CSV path for engineered dataset",
    )
    parser.add_argument(
        "--predictions-output",
        help="Optional CSV path for model predictions (adds fold labels for walk-forward)",
    )
    parser.add_argument(
        "--signals-config",
        help="JSON file mapping tickers to signal columns and thresholds",
    )
    parser.add_argument(
        "--signal-column",
        default="y_pred_zscore",
        help="Prediction column to threshold for Buy/Sell signals (default: y_pred_zscore)",
    )
    parser.add_argument(
        "--signal-buy-threshold",
        type=float,
        default=0.5,
        help="Global buy threshold in the chosen signal column (default: 0.5)",
    )
    parser.add_argument(
        "--signal-sell-threshold",
        type=float,
        help="Global sell threshold; default mirrors the negative buy threshold",
    )
    return parser.parse_args()


def main(args: argparse.Namespace | None = None) -> None:
    args = args or parse_args()
    tickers = _resolve_tickers(args.tickers)
    subreddits = _resolve_subreddits(args.subreddits)
    today = datetime.now(timezone.utc).date()
    window_days = _determine_window_days(args)
    price_start = today - timedelta(days=max(window_days + 40, 60))
    sentiment_window = args.reddit_window or window_days
    sentiment_window = max(30, sentiment_window)
    sentiment_start = today - timedelta(days=sentiment_window)

    if args.price_cache:
        print(f"Loading cached prices from {args.price_cache}...")
        price_frame = load_price_cache(args.price_cache, tickers, price_start, today)
    else:
        print(f"Fetching yfinance data for {len(tickers)} tickers...")
        price_frame = fetch_price_history(tickers, price_start, today)

    print("Collecting macro indicators...")
    macro_frame = fetch_macro_indicators(
        symbols=config.MACRO_SYMBOLS,
        start_date=price_start,
        end_date=today,
    )

    if args.reddit_cache:
        print(f"Loading cached Reddit sentiment from {args.reddit_cache}...")
        sentiment_frame = load_reddit_cache(args.reddit_cache, tickers, sentiment_start, today)
    elif args.reddit_archive:
        print(f"Building Reddit sentiment from archive {args.reddit_archive}...")
        sentiment_frame = collect_sentiment_from_archive(
            tickers=tickers,
            subreddits=subreddits,
            start=datetime.combine(sentiment_start, datetime.min.time(), tzinfo=timezone.utc),
            end=datetime.combine(today, datetime.max.time(), tzinfo=timezone.utc),
            archive_path=args.reddit_archive,
        )
    else:
        print(f"Collecting Reddit sentiment across {len(subreddits)} subreddits...")
        sentiment_frame = collect_sentiment(
            tickers=tickers,
            subreddits=subreddits,
            start=datetime.combine(sentiment_start, datetime.min.time(), tzinfo=timezone.utc),
            end=datetime.combine(today, datetime.max.time(), tzinfo=timezone.utc),
            max_posts=args.max_posts,
        )

    print("Scraping news sentiment across curated feeds...")
    news_frame = collect_news_sentiment(
        tickers=tickers,
        feeds=config.NEWS_FEEDS,
        start=datetime.combine(price_start, datetime.min.time(), tzinfo=timezone.utc),
        end=datetime.combine(today, datetime.max.time(), tzinfo=timezone.utc),
        max_articles=config.NEWS_MAX_ARTICLES,
    )

    print("Building feature table...")
    dataset = build_feature_table(
        price_frame,
        sentiment_frame,
        lookahead=args.lookahead,
        news_frame=news_frame,
        macro_frame=macro_frame,
    )
    cutoff = pd.Timestamp(today - timedelta(days=window_days))
    dataset = dataset[dataset["date"] >= cutoff]

    if dataset.empty:
        raise RuntimeError("No rows available after feature engineering; widen the window or verify data availability")

    if args.walk_forward:
        print(f"Running walk-forward backtest with up to {args.walk_forward_folds} folds...")
        report = walk_forward_backtest(
            dataset,
            model_type=args.model_type,
            test_size=args.test_size,
            folds=args.walk_forward_folds,
            epochs=args.mlp_epochs,
            patience=args.mlp_patience,
            verbose=not args.mlp_quiet,
            sequence_length=args.sequence_length,
            lstm_hidden_size=args.lstm_hidden_size,
            lstm_num_layers=args.lstm_num_layers,
            lstm_dropout=args.lstm_dropout,
            lstm_embedding_dim=args.lstm_embedding_dim,
            lstm_batch_size=args.lstm_batch_size,
        )
        for idx, fold in enumerate(report.folds, start=1):
            train_span = _format_span(fold.train_range)
            test_span = _format_span(fold.test_range)
            metrics_str = ", ".join(f"{k}={v:.6f}" for k, v in fold.metrics.items())
            print(f"Fold {idx}: train {train_span} -> test {test_span} | {metrics_str}")
        print("Aggregate metrics:")
        for key, value in report.aggregate_metrics.items():
            print(f"  {key}: {value:.6f}")

        fold_predictions = _collect_fold_predictions(report)
        fold_predictions = _augment_predictions(fold_predictions)
        fold_predictions = _apply_signal_labels(
            fold_predictions,
            signal_column=args.signal_column,
            buy_threshold=args.signal_buy_threshold,
            sell_threshold=args.signal_sell_threshold,
            config_path=args.signals_config,
        )
        _print_per_ticker_metrics(fold_predictions, heading="Per-ticker metrics across folds:")

        if args.predictions_output and fold_predictions is not None:
            _write_predictions(fold_predictions, args.predictions_output)
    else:
        print(f"Training {args.model_type.upper()} model...")
        result = train_model(
            dataset,
            model_type=args.model_type,
            test_size=args.test_size,
            epochs=args.mlp_epochs,
            patience=args.mlp_patience,
            verbose=not args.mlp_quiet,
            sequence_length=args.sequence_length,
            lstm_hidden_size=args.lstm_hidden_size,
            lstm_num_layers=args.lstm_num_layers,
            lstm_dropout=args.lstm_dropout,
            lstm_embedding_dim=args.lstm_embedding_dim,
            lstm_batch_size=args.lstm_batch_size,
        )

        print("Metrics:")
        for key, value in result.metrics.items():
            print(f"  {key}: {value:.6f}")

        pred_frame = _augment_predictions(result.predictions)
        pred_frame = _apply_signal_labels(
            pred_frame,
            signal_column=args.signal_column,
            buy_threshold=args.signal_buy_threshold,
            sell_threshold=args.signal_sell_threshold,
            config_path=args.signals_config,
        )
        _print_per_ticker_metrics(pred_frame)

        if args.predictions_output:
            _write_predictions(pred_frame, args.predictions_output)

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        dataset.to_csv(output_path, index=False)
        print(f"Dataset saved to {output_path}")


def _resolve_tickers(arg_value: str | None) -> Sequence[str]:
    if not arg_value:
        return config.TICKERS
    return [token.strip().upper() for token in arg_value.split(",") if token.strip()]


def _resolve_subreddits(arg_value: str | None) -> Sequence[str]:
    if not arg_value:
        return config.SUBREDDITS
    return [token.strip().lower() for token in arg_value.split(",") if token.strip()]


def _determine_window_days(args: argparse.Namespace) -> int:
    window_days = max(int(args.days), 1)
    if args.years and args.years > 0:
        approx_trading_days = max(int(round(args.years * 252)), 1)
        window_days = max(window_days, approx_trading_days)
    return window_days



def _format_span(span: tuple[pd.Timestamp, pd.Timestamp] | None) -> str:
    if not span:
        return "n/a"
    start, end = span
    return f"{start.date()}–{end.date()}"


def _print_per_ticker_metrics(predictions: pd.DataFrame | None, heading: str = "Per-ticker metrics:") -> None:
    if predictions is None or predictions.empty:
        return
    if not {"ticker", "y_true", "y_pred"}.issubset(predictions.columns):
        return

    rows: list[tuple[str, int, float, float, float]] = []
    for ticker, group in predictions.groupby("ticker"):
        if group.empty:
            continue
        y_true = group["y_true"].to_numpy(dtype=float)
        y_pred = group["y_pred"].to_numpy(dtype=float)
        diff = y_true - y_pred
        rmse = float(np.sqrt(np.mean(diff**2)))
        mae = float(np.mean(np.abs(diff)))
        ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
        ss_res = float(np.sum(diff**2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        rows.append((ticker, len(group), rmse, mae, r2))

    if not rows:
        return

    print(heading)
    for ticker, count, rmse, mae, r2 in sorted(rows):
        print(f"  {ticker}: rmse={rmse:.6f}, mae={mae:.6f}, r2={r2:.6f}, n={count}")


def _augment_predictions(predictions: pd.DataFrame | None) -> pd.DataFrame | None:
    if predictions is None or predictions.empty:
        return predictions
    if "ticker" not in predictions.columns:
        return predictions

    augmented = predictions.copy()
    sort_cols = ["ticker"] + (["date"] if "date" in augmented.columns else [])
    augmented = augmented.sort_values(sort_cols).reset_index(drop=True)
    grouped = augmented.groupby("ticker", group_keys=False)

    augmented["y_pred_centered"] = grouped["y_pred"].transform(lambda s: s - s.mean())
    augmented["y_pred_zscore"] = grouped["y_pred"].transform(_simple_zscore)
    augmented["y_pred_centered_ema"] = grouped["y_pred"].transform(
        lambda s: s - s.ewm(span=EMA_SPAN, adjust=False).mean()
    )
    augmented["y_pred_zscore_ema"] = grouped["y_pred"].transform(_ema_zscore)
    return augmented


def _simple_zscore(series: pd.Series) -> pd.Series:
    std = series.std(ddof=0)
    if std <= 1e-9:
        return pd.Series(0.0, index=series.index)
    return (series - series.mean()) / std


def _ema_zscore(series: pd.Series) -> pd.Series:
    mean = series.ewm(span=EMA_SPAN, adjust=False).mean()
    std = series.ewm(span=EMA_SPAN, adjust=False).std(bias=False)
    std = std.replace(0, np.nan)
    z = (series - mean) / std
    return z.fillna(0.0)


def _collect_fold_predictions(report) -> pd.DataFrame | None:
    frames: list[pd.DataFrame] = []
    for idx, fold in enumerate(report.folds, start=1):
        if fold.predictions is None or fold.predictions.empty:
            continue
        frame = fold.predictions.copy()
        frame["fold"] = idx
        frames.append(frame)
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True)


def _write_predictions(predictions: pd.DataFrame, output_path: str | Path) -> None:
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(target, index=False)
    print(f"Predictions saved to {target}")


def _apply_signal_labels(
    predictions: pd.DataFrame | None,
    signal_column: str,
    buy_threshold: float | None,
    sell_threshold: float | None,
    config_path: str | None,
) -> pd.DataFrame | None:
    if predictions is None or predictions.empty:
        return predictions

    config = _load_signal_config(config_path)
    column = signal_column if signal_column in predictions.columns else "y_pred"
    default_sell = sell_threshold if sell_threshold is not None else (-buy_threshold if buy_threshold else None)
    if not config and buy_threshold is None and default_sell is None:
        return predictions

    labeled = predictions.copy()
    labeled["signal"] = "hold"
    labeled["signal_score"] = np.nan
    labeled["signal_source"] = column
    labeled["signal_buy_threshold"] = buy_threshold
    labeled["signal_sell_threshold"] = default_sell

    ticker_groups = labeled.groupby("ticker").groups if "ticker" in labeled.columns else {"ALL": labeled.index}
    for ticker, indices in ticker_groups.items():
        overrides = config.get(ticker, {})
        col = overrides.get("column", column)
        buy = overrides.get("buy_threshold", buy_threshold)
        sell = overrides.get("sell_threshold", default_sell)
        if col not in labeled.columns or buy is None:
            continue
        eff_sell = sell if sell is not None else -abs(buy)
        values = labeled.loc[indices, col]
        decisions = np.where(
            values >= buy,
            "buy",
            np.where(values <= eff_sell, "sell", "hold"),
        )
        labeled.loc[indices, "signal"] = decisions
        labeled.loc[indices, "signal_score"] = values
        labeled.loc[indices, "signal_source"] = col
        labeled.loc[indices, "signal_buy_threshold"] = buy
        labeled.loc[indices, "signal_sell_threshold"] = eff_sell

    return labeled


def _load_signal_config(path: str | None) -> dict[str, dict[str, float | str]]:
    if not path:
        return {}
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Missing signals config: {config_path}")
    data = json.loads(config_path.read_text())
    if not isinstance(data, dict):
        raise ValueError("Signal config must be a JSON object keyed by ticker")

    normalized: dict[str, dict[str, float | str]] = {}
    for ticker, payload in data.items():
        if not isinstance(payload, dict):
            continue
        normalized[ticker.upper()] = {
            "column": payload.get("column"),
            "buy_threshold": payload.get("buy_threshold"),
            "sell_threshold": payload.get("sell_threshold"),
        }
    return normalized


if __name__ == "__main__":
    main(parse_args())
