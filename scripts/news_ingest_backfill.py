#!/usr/bin/env python3
"""Backfill news articles into Postgres and Parquet backups."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import List

from news_ingestion.providers import QueryWindow, fetch_eventregistry, fetch_fmp, fetch_newsapi
from news_ingestion.schemas import RawArticle
from news_ingestion.storage import backup_raw_articles, upsert_raw_articles


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Backfill news articles for tickers")
    parser.add_argument("--tickers", required=True, help="Comma-separated tickers")
    parser.add_argument("--start", required=True, help="Start date YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="End date YYYY-MM-DD")
    parser.add_argument("--aliases", help="Path to JSON mapping ticker -> aliases list", default=None)
    parser.add_argument("--max-articles", type=int, default=1000, help="Per-provider cap per ticker per window")
    parser.add_argument("--backup-dir", default="data/news_backups", help="Backup directory for Parquet dumps")
    return parser.parse_args()


def load_aliases(path: str | None) -> dict:
    if not path:
        return {}
    import json

    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> None:
    args = parse_args()
    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    aliases = load_aliases(args.aliases)
    window = QueryWindow(
        start=datetime.fromisoformat(args.start),
        end=datetime.fromisoformat(args.end),
        tickers=tickers,
        company_aliases=aliases,
        max_articles=args.max_articles,
    )

    collected: List[RawArticle] = []
    for fetcher in (fetch_eventregistry, fetch_newsapi, fetch_fmp):
        try:
            articles = fetcher(window)
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] {fetcher.__name__} failed: {exc}")
            continue
        collected.extend(articles)
        print(f"[INFO] {fetcher.__name__}: collected {len(articles)} articles")

    written = upsert_raw_articles(collected)
    print(f"[INFO] Upserted {written} articles into Postgres")
    backup_path = backup_raw_articles(collected, args.backup_dir)
    if backup_path:
        print(f"[INFO] Backup written to {backup_path}")


if __name__ == "__main__":
    main()
