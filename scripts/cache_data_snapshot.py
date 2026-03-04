#!/usr/bin/env python3
"""Pre-fetch price and Reddit sentiment data for faster training runs."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.stock_predictor import config
from src.stock_predictor.cli import _determine_window_days, _resolve_subreddits, _resolve_tickers
from src.stock_predictor.market_data import fetch_price_history
from src.stock_predictor.reddit import collect_sentiment, collect_sentiment_from_archive


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cache price + Reddit sentiment snapshots to disk")
    parser.add_argument("--tickers", help="Comma-separated tickers (default: config.TICKERS)")
    parser.add_argument("--subreddits", help="Comma-separated subreddits (default: config.SUBREDDITS)")
    parser.add_argument(
        "--days",
        type=int,
        default=config.DEFAULT_WINDOW_DAYS,
        help="Trailing market days for the training window",
    )
    parser.add_argument("--years", type=float, help="Calendar years to cover (overrides --days when larger)")
    parser.add_argument(
        "--reddit-window",
        type=int,
        help="Days of Reddit history (defaults to --days, minimum 30)",
    )
    parser.add_argument(
        "--max-posts",
        type=int,
        default=config.DEFAULT_MAX_POSTS,
        help="Maximum Pushshift posts per subreddit pull",
    )
    parser.add_argument(
        "--output-dir",
        default="data/cache",
        help="Directory to store the cached CSV files",
    )
    parser.add_argument(
        "--label",
        help="Optional label for the generated files (default uses date span)",
    )
    parser.add_argument(
        "--reddit-archive",
        help="CSV archive of raw Reddit posts to score locally instead of PullPush",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tickers = _resolve_tickers(args.tickers)
    subreddits = _resolve_subreddits(args.subreddits)
    window_days = _determine_window_days(args)

    today = datetime.now(timezone.utc).date()
    price_start = today - timedelta(days=max(window_days + 40, 60))
    sentiment_window = args.reddit_window or window_days
    sentiment_window = max(30, sentiment_window)
    sentiment_start = today - timedelta(days=sentiment_window)

    print(f"Caching price history for {len(tickers)} tickers: {price_start}→{today}")
    price_frame = fetch_price_history(tickers, price_start, today)

    print(f"Caching Reddit sentiment for {len(subreddits)} subreddits: {sentiment_start}→{today}")
    sentiment_start_dt = datetime.combine(sentiment_start, datetime.min.time(), tzinfo=timezone.utc)
    sentiment_end_dt = datetime.combine(today, datetime.max.time(), tzinfo=timezone.utc)
    if args.reddit_archive:
        sentiment_frame = collect_sentiment_from_archive(
            tickers=tickers,
            subreddits=subreddits,
            start=sentiment_start_dt,
            end=sentiment_end_dt,
            archive_path=args.reddit_archive,
        )
    else:
        sentiment_frame = collect_sentiment(
            tickers=tickers,
            subreddits=subreddits,
            start=sentiment_start_dt,
            end=sentiment_end_dt,
            max_posts=args.max_posts,
        )

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    label = args.label or f"{price_start}_{today}"
    safe_label = label.replace("/", "-")

    price_path = output_dir / f"prices_{safe_label}.csv"
    reddit_path = output_dir / f"reddit_sentiment_{safe_label}.csv"

    price_frame.to_csv(price_path, index=False)
    sentiment_frame.to_csv(reddit_path, index=False)

    metadata = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "tickers": tickers,
        "subreddits": subreddits,
        "price_start": price_start.isoformat(),
        "price_end": today.isoformat(),
        "sentiment_start": sentiment_start.isoformat(),
        "sentiment_end": today.isoformat(),
        "price_rows": len(price_frame),
        "reddit_rows": len(sentiment_frame),
        "price_cache": str(price_path),
        "reddit_cache": str(reddit_path),
    }
    metadata_path = output_dir / f"metadata_{safe_label}.json"
    metadata_path.write_text(json.dumps(metadata, indent=2))

    print("Cache complete:")
    print(f"  Prices -> {price_path}")
    print(f"  Reddit -> {reddit_path}")
    print(f"  Metadata -> {metadata_path}")


if __name__ == "__main__":
    main()
