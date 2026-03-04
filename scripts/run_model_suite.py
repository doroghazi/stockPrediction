#!/usr/bin/env python3
"""Orchestrate multiple model trainings on a shared dataset."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Sequence

import pandas as pd

from src.stock_predictor import config
from src.stock_predictor.cli import (
    _apply_signal_labels,
    _augment_predictions,
    _collect_fold_predictions,
    _determine_window_days,
    _print_per_ticker_metrics,
    _resolve_subreddits,
    _resolve_tickers,
)
from src.stock_predictor.cache_utils import load_price_cache, load_reddit_cache
from src.stock_predictor.features import build_feature_table
from src.stock_predictor.market_data import fetch_price_history
from src.stock_predictor.model import train_model, walk_forward_backtest
from src.stock_predictor.reddit import collect_sentiment
from src.stock_predictor.macro import fetch_macro_indicators
from src.stock_predictor.news import collect_news_sentiment

DEFAULT_MODEL_ORDER = ["rf", "mlp", "lstm", "ensemble"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train multiple stock predictor models in one pass")
    parser.add_argument("--tickers", help="Comma-separated tickers to override the default basket")
    parser.add_argument("--subreddits", help="Comma-separated subreddits to override the default list")
    parser.add_argument(
        "--days",
        type=int,
        default=config.DEFAULT_WINDOW_DAYS,
        help="Trailing market days for the training window",
    )
    parser.add_argument(
        "--years",
        type=float,
        help="Calendar years of history to fetch (overrides --days if larger)",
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
        help="Days of Reddit sentiment history (defaults to --days)",
    )
    parser.add_argument(
        "--max-posts",
        type=int,
        default=config.DEFAULT_MAX_POSTS,
        help="Maximum Pushshift posts per subreddit",
    )
    parser.add_argument("--price-cache", help="CSV path containing cached price history")
    parser.add_argument("--reddit-cache", help="CSV path containing cached Reddit sentiment")
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Holdout ratio for the evaluation split",
    )
    parser.add_argument(
        "--walk-forward",
        action="store_true",
        help="Enable walk-forward evaluation for every model",
    )
    parser.add_argument(
        "--walk-forward-folds",
        type=int,
        default=5,
        help="Maximum number of walk-forward folds to evaluate",
    )
    parser.add_argument(
        "--model-types",
        default=",".join(DEFAULT_MODEL_ORDER),
        help="Comma-separated list of model architectures to train",
    )
    parser.add_argument(
        "--mlp-epochs",
        type=int,
        help="Epochs for neural trainers (MLP/LSTM/ensemble members)",
    )
    parser.add_argument(
        "--mlp-patience",
        type=int,
        help="Early stopping patience for neural trainers",
    )
    parser.add_argument(
        "--mlp-quiet",
        action="store_true",
        help="Suppress per-epoch neural training logs",
    )
    parser.add_argument(
        "--sequence-length",
        type=int,
        default=30,
        help="Rolling window size fed to the LSTM",
    )
    parser.add_argument(
        "--lstm-hidden-size",
        type=int,
        default=64,
        help="Hidden size for the LSTM state",
    )
    parser.add_argument(
        "--lstm-num-layers",
        type=int,
        default=2,
        help="Number of stacked LSTM layers",
    )
    parser.add_argument(
        "--lstm-dropout",
        type=float,
        default=0.1,
        help="Dropout applied between LSTM layers",
    )
    parser.add_argument(
        "--lstm-embedding-dim",
        type=int,
        default=16,
        help="Ticker embedding dimension for the LSTM",
    )
    parser.add_argument(
        "--lstm-batch-size",
        type=int,
        default=256,
        help="Mini-batch size for LSTM training",
    )
    parser.add_argument(
        "--signals-config",
        help="Optional JSON path with per-ticker signal overrides",
    )
    parser.add_argument(
        "--signal-column",
        default="y_pred_zscore",
        help="Prediction column to threshold for Buy/Sell signals",
    )
    parser.add_argument(
        "--signal-buy-threshold",
        type=float,
        default=0.5,
        help="Global buy threshold in the signal column",
    )
    parser.add_argument(
        "--signal-sell-threshold",
        type=float,
        help="Global sell threshold (defaults to mirrored buy)",
    )
    parser.add_argument(
        "--output-dir",
        default="reports/model_suite",
        help="Directory for per-model prediction CSVs and summary",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tickers = _resolve_tickers(args.tickers)
    subreddits = _resolve_subreddits(args.subreddits)
    window_days = _determine_window_days(args)
    dataset = _prepare_dataset(args, tickers, subreddits, window_days)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_types = _parse_model_types(args.model_types)
    summary_rows: list[dict[str, object]] = []

    for model_type in model_types:
        print(f"=== Running {model_type.upper()} model ===")
        summary = _run_single_model(
            dataset=dataset,
            args=args,
            model_type=model_type,
            output_dir=output_dir,
        )
        summary_rows.append(summary)

    summary_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "window_days": window_days,
        "tickers": tickers,
        "models": summary_rows,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2, default=str))
    print(f"Model suite summary written to {summary_path}")


def _prepare_dataset(
    args: argparse.Namespace,
    tickers: Sequence[str],
    subreddits: Sequence[str],
    window_days: int,
) -> pd.DataFrame:
    today = datetime.now(timezone.utc).date()
    price_start = today - timedelta(days=max(window_days + 40, 60))
    sentiment_window = args.reddit_window or window_days
    sentiment_start = today - timedelta(days=max(sentiment_window, 30))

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
    return dataset


def _parse_model_types(raw: str | None) -> list[str]:
    if not raw:
        return DEFAULT_MODEL_ORDER
    requested = [token.strip().lower() for token in raw.split(",") if token.strip()]
    if not requested:
        return DEFAULT_MODEL_ORDER
    unsupported = [model for model in requested if model not in DEFAULT_MODEL_ORDER]
    if unsupported:
        raise ValueError(f"Unsupported model types requested: {unsupported}")
    return requested


def _run_single_model(
    dataset: pd.DataFrame,
    args: argparse.Namespace,
    model_type: str,
    output_dir: Path,
) -> dict[str, object]:
    common_kwargs = dict(
        model_type=model_type,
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

    if args.walk_forward:
        report = walk_forward_backtest(
            dataset,
            folds=args.walk_forward_folds,
            **common_kwargs,
        )
        predictions = _collect_fold_predictions(report)
        metrics = report.aggregate_metrics
    else:
        result = train_model(dataset=dataset, **common_kwargs)
        predictions = result.predictions
        metrics = result.metrics

    augmented = _augment_predictions(predictions)
    augmented = _apply_signal_labels(
        augmented,
        signal_column=args.signal_column,
        buy_threshold=args.signal_buy_threshold,
        sell_threshold=args.signal_sell_threshold,
        config_path=args.signals_config,
    )
    _print_per_ticker_metrics(augmented, heading=f"Per-ticker metrics for {model_type.upper()}")

    pred_path = output_dir / f"{model_type}_predictions.csv"
    if augmented is not None and not augmented.empty:
        augmented.to_csv(pred_path, index=False)
        print(f"Saved {model_type} predictions to {pred_path}")

    signal_counts = {}
    if augmented is not None and "signal" in augmented.columns:
        signal_counts = augmented["signal"].value_counts().to_dict()

    row_count = int(len(augmented)) if augmented is not None else 0
    return {
        "model_type": model_type,
        "metrics": metrics,
        "rows": row_count,
        "signal_counts": signal_counts,
        "walk_forward": args.walk_forward,
        "predictions_path": str(pred_path) if row_count else None,
    }

if __name__ == "__main__":
    main()
