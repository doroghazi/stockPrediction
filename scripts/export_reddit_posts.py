#!/usr/bin/env python3
"""Export Reddit submissions for selected subreddits via PRAW (primary) and Pushshift (fallback).

Usage example:
    PYTHONPATH=. .venv/bin/python scripts/export_reddit_posts.py \
      --subreddits stocks,investing,stockmarket,wallstreetbets,valueinvesting \
      --years 3 \
      --max-posts 1200 \
      --output-dir data/reddit_dumps

Requirements:
    - PRAW installed in the active environment (pip install praw)
    - Env vars REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET set for OAuth
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests

# PRAW is optional; we only import when credentials exist.
try:  # pragma: no cover - optional dependency
    import praw
except ImportError:  # pragma: no cover - optional dependency
    praw = None

PUSHSHIFT_URL = "https://api.pullpush.io/reddit/search/submission/"
BATCH_SIZE = 500
MAX_RETRIES = 5
BASE_BACKOFF = 1.0
JITTER = 0.3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export Reddit submissions for specified subreddits")
    parser.add_argument("--subreddits", required=True, help="Comma-separated subreddits to export")
    parser.add_argument("--days", type=int, help="Lookback in days")
    parser.add_argument("--years", type=float, help="Lookback in calendar years (overrides --days when larger)")
    parser.add_argument(
        "--max-posts",
        type=int,
        default=1200,
        help="Maximum posts per subreddit per chunk (combined PRAW + Pushshift)",
    )
    parser.add_argument(
        "--output-dir",
        default="data/reddit_dumps",
        help="Directory to write per-subreddit CSV files",
    )
    parser.add_argument(
        "--chunk-days",
        type=int,
        default=0,
        help="Split the window into N-day chunks processed sequentially (default: disabled)",
    )
    parser.add_argument(
        "--archive-path",
        default="data/reddit_archive.csv.gz",
        help="Path to append a deduped running archive (CSV, gz). Set to '' to skip",
    )
    parser.add_argument(
        "--no-archive",
        action="store_true",
        help="Skip writing/merging the running archive even if --archive-path is provided",
    )
    return parser.parse_args()


def resolve_window(args: argparse.Namespace) -> tuple[int, int]:
    today = datetime.now(timezone.utc)
    if args.years and args.years > 0:
        days = max(int(round(args.years * 365)), 1)
    else:
        days = max(args.days or 180, 1)
    start = today - timedelta(days=days)
    return int(start.timestamp()), int(today.timestamp())


def iter_chunks(start_ts: int, end_ts: int, chunk_days: int) -> list[tuple[int, int]]:
    if chunk_days <= 0:
        return [(start_ts, end_ts)]
    chunk_seconds = max(chunk_days, 1) * 24 * 3600
    windows = []
    cursor = end_ts
    while cursor > start_ts:
        chunk_start = max(start_ts, cursor - chunk_seconds)
        windows.append((chunk_start, cursor))
        cursor = chunk_start
    return windows


def init_praw_client():
    if praw is None:
        return None
    cid = os.getenv("REDDIT_CLIENT_ID")
    csecret = os.getenv("REDDIT_CLIENT_SECRET")
    if not cid or not csecret:
        return None
    return praw.Reddit(
        client_id=cid,
        client_secret=csecret,
        user_agent="stock-predictor/0.1 (reddit export)",
        check_for_async=False,
    )


def fetch_praw(reddit, subreddit: str, start_ts: int, end_ts: int, max_posts: int) -> list[dict]:
    if reddit is None:
        return []
    results: list[dict] = []
    query = f"timestamp:{start_ts}..{end_ts}"
    for submission in reddit.subreddit(subreddit).search(
        query=query,
        syntax="cloudsearch",
        sort="new",
        limit=max_posts,
        params={"restrict_sr": True},
    ):
        results.append(
            {
                "id": submission.id,
                "created_utc": int(submission.created_utc),
                "title": submission.title or "",
                "selftext": submission.selftext or "",
                "score": submission.score,
                "num_comments": submission.num_comments,
                "url": submission.url,
                "subreddit": subreddit,
                "source": "praw",
            }
        )
    return results


def fetch_pushshift(subreddit: str, start_ts: int, end_ts: int, max_posts: int) -> list[dict]:
    collected: list[dict] = []
    before = end_ts
    remaining = max_posts
    session = requests.Session()
    session.headers.setdefault("User-Agent", "stock-predictor/0.1 (reddit export)")
    while remaining > 0:
        size = min(BATCH_SIZE, remaining)
        params = {
            "subreddit": subreddit,
            "before": before,
            "after": start_ts,
            "size": size,
            "sort": "desc",
            "sort_type": "created_utc",
        }
        attempts = 0
        while True:
            try:
                resp = session.get(PUSHSHIFT_URL, params=params, timeout=20)
                if resp.status_code in (429, 500, 502, 503, 504, 525):
                    raise requests.HTTPError(f"status {resp.status_code}")
                resp.raise_for_status()
                break
            except requests.RequestException as exc:
                attempts += 1
                if attempts > MAX_RETRIES:
                    print(f"[{subreddit}] Pushshift giving up: {exc}")
                    return collected
                sleep_for = BASE_BACKOFF * (2 ** (attempts - 1)) + random.random() * JITTER
                print(f"[{subreddit}] Pushshift retry {attempts}/{MAX_RETRIES} in {sleep_for:.1f}s ({exc})")
                time.sleep(sleep_for)
        data = resp.json().get("data", [])
        if not data:
            break
        for row in data:
            collected.append(
                {
                    "id": row.get("id"),
                    "created_utc": row.get("created_utc"),
                    "title": row.get("title", ""),
                    "selftext": row.get("selftext", ""),
                    "score": row.get("score"),
                    "num_comments": row.get("num_comments"),
                    "url": row.get("url"),
                    "subreddit": subreddit,
                    "source": "pushshift",
                }
            )
        remaining -= len(data)
        before = data[-1]["created_utc"] - 1
        time.sleep(0.5)
    return collected


def dedupe(posts: list[dict]) -> list[dict]:
    seen = set()
    unique = []
    for row in posts:
        pid = row.get("id")
        if pid in seen or pid is None:
            continue
        seen.add(pid)
        unique.append(row)
    return unique


def _load_archive(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, compression="infer")


def _update_archive(path: Path, new_rows: list[dict]) -> tuple[int, int]:
    """Append new_rows into the archive CSV (gzip) with dedupe on subreddit+id.

    Returns (before_count, after_count).
    """

    frame_new = pd.DataFrame(new_rows)
    if frame_new.empty:
        return 0, 0

    if not {"subreddit", "id"}.issubset(frame_new.columns):
        return 0, 0

    if path.exists():
        frame_existing = _load_archive(path)
    else:
        frame_existing = pd.DataFrame()

    combined = pd.concat([frame_existing, frame_new], ignore_index=True)
    before = len(combined)
    combined = combined.drop_duplicates(subset=["subreddit", "id"], keep="last")
    # Sort for stable file layout
    if "created_utc" in combined.columns:
        combined = combined.sort_values(["subreddit", "created_utc", "id"], ascending=[True, False, True])
    else:
        combined = combined.sort_values(["subreddit", "id"], ascending=[True, True])

    path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(path, index=False, compression="gzip")
    return before, len(combined)


def _ts_str(ts: int | None) -> str:
    if ts is None:
        return "n/a"
    try:
        return datetime.fromtimestamp(int(ts), tz=timezone.utc).isoformat()
    except Exception:
        return "n/a"


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = sorted({k for row in rows for k in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    subreddits = [s.strip().lower() for s in args.subreddits.split(",") if s.strip()]
    start_ts, end_ts = resolve_window(args)
    windows = iter_chunks(start_ts, end_ts, args.chunk_days)
    reddit = init_praw_client()

    print(f"Window: {datetime.fromtimestamp(start_ts, tz=timezone.utc)} → {datetime.fromtimestamp(end_ts, tz=timezone.utc)}")
    if len(windows) > 1:
        print(f"Chunked into {len(windows)} windows of ~{max(args.chunk_days, 1)} days each")
    aggregate_rows: list[dict] = []
    for sub in subreddits:
        print(f"Collecting r/{sub} ...")
        combined: list[dict] = []
        for idx, (chunk_start, chunk_end) in enumerate(windows, start=1):
            chunk_label = (
                f"    chunk {idx}/{len(windows)}"
                f" [{datetime.fromtimestamp(chunk_start, tz=timezone.utc)} → {datetime.fromtimestamp(chunk_end, tz=timezone.utc)}]"
            )
            praw_rows = fetch_praw(reddit, sub, chunk_start, chunk_end, args.max_posts) if reddit else []
            ps_rows = fetch_pushshift(sub, chunk_start, chunk_end, args.max_posts)
            chunk_rows = praw_rows + ps_rows
            combined.extend(chunk_rows)
            print(f"{chunk_label} +{len(chunk_rows)} posts")
        combined = dedupe(combined)
        if not combined:
            print(f"  no posts collected for r/{sub}")
            continue
        out_path = Path(args.output_dir) / f"{sub}_posts.csv"
        write_csv(out_path, combined)
        aggregate_rows.extend(combined)
        earliest = min((row.get("created_utc") for row in combined if row.get("created_utc") is not None), default=None)
        latest = max((row.get("created_utc") for row in combined if row.get("created_utc") is not None), default=None)
        print(f"  wrote {len(combined)} posts to {out_path} | window { _ts_str(earliest) } → { _ts_str(latest) }")

    if aggregate_rows and not args.no_archive and args.archive_path:
        archive_path = Path(args.archive_path)
        before, after = _update_archive(archive_path, aggregate_rows)
        delta = after - (before - len(aggregate_rows)) if before else len(aggregate_rows)
        print(f"Archive updated: {after} rows total ({delta} new, file={archive_path})")
    elif not aggregate_rows:
        print("No rows collected; archive unchanged")
    else:
        print("Archive skipped by user request")


if __name__ == "__main__":
    main()
