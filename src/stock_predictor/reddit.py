"""Reddit ingestion helpers with OAuth-first Reddit API and Pushshift fallback."""

from __future__ import annotations

import os
import random
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests
import requests.auth
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from . import config

_PUSHSHIFT_URL = "https://api.pullpush.io/reddit/search/submission/"
_REDDIT_SEARCH_URL = "https://www.reddit.com/r/{subreddit}/search.json"
_REDDIT_OAUTH_TOKEN_URL = "https://www.reddit.com/api/v1/access_token"
_REDDIT_OAUTH_SEARCH_URL = "https://oauth.reddit.com/r/{subreddit}/search"


def _build_oauth_session(user_agent: str = "stock-predictor/0.1 (reddit sentiment)") -> requests.Session:
    client_id = os.getenv("REDDIT_CLIENT_ID")
    client_secret = os.getenv("REDDIT_CLIENT_SECRET")
    if not client_id or not client_secret:
        raise RuntimeError("REDDIT_CLIENT_ID/REDDIT_CLIENT_SECRET must be set for OAuth fetches")
    auth = requests.auth.HTTPBasicAuth(client_id, client_secret)
    data = {"grant_type": "client_credentials"}
    headers = {"User-Agent": user_agent}
    resp = requests.post(_REDDIT_OAUTH_TOKEN_URL, auth=auth, data=data, headers=headers, timeout=15)
    resp.raise_for_status()
    token = resp.json().get("access_token")
    if not token:
        raise RuntimeError("Failed to obtain Reddit OAuth token")
    session = requests.Session()
    session.headers.update({
        "Authorization": f"bearer {token}",
        "User-Agent": user_agent,
    })
    return session


def fetch_subreddit_posts(
    subreddit: str,
    start: datetime,
    end: datetime,
    max_posts: int,
    session: requests.Session | None = None,
    max_retries: int = 3,
    retry_backoff: float = 1.0,
) -> list[dict]:
    """Fetch submissions for a subreddit between two timestamps."""

    remaining = max_posts
    before = int(end.timestamp())
    after_ts = int(start.timestamp())
    posts: list[dict] = []
    session = session or requests.Session()

    while remaining > 0:
        size = min(500, remaining)
        params = {
            "subreddit": subreddit,
            "before": before,
            "after": after_ts,
            "size": size,
            "sort": "desc",
            "sort_type": "created_utc",
        }
        attempts = 0
        while True:
            try:
                response = session.get(_PUSHSHIFT_URL, params=params, timeout=20)
                if response.status_code in (429, 500, 502, 503, 504, 525):
                    raise requests.HTTPError(f"status {response.status_code}")
                response.raise_for_status()
                break
            except requests.RequestException as exc:
                attempts += 1
                if attempts > max_retries:
                    raise
                jitter = random.random() * getattr(config, "PULLPUSH_JITTER", 0.25)
                sleep_for = retry_backoff * (2 ** (attempts - 1)) + jitter
                print(
                    f"[reddit] r/{subreddit} request failed ({exc}); retry {attempts}/{max_retries} in {sleep_for:.1f}s",
                    flush=True,
                )
                time.sleep(sleep_for)
        batch = response.json().get("data", [])
        if not batch:
            break
        posts.extend(batch)
        remaining -= len(batch)
        oldest_ts = batch[-1]["created_utc"]
        before = oldest_ts - 1
        time.sleep(0.5)

    return posts


def fetch_subreddit_posts_reddit_oauth(
    subreddit: str,
    start: datetime,
    end: datetime,
    max_posts: int,
    session: requests.Session,
    max_retries: int = 3,
    retry_backoff: float = 1.0,
) -> list[dict]:
    """Fetch submissions via Reddit OAuth search API (preferred)."""

    query = f"timestamp:{int(start.timestamp())}..{int(end.timestamp())}"
    remaining = max_posts
    after_token: str | None = None
    aggregated: list[dict] = []

    while remaining > 0:
        limit = min(100, remaining)
        params = {
            "q": query,
            "restrict_sr": "on",
            "sort": "new",
            "syntax": "cloudsearch",
            "limit": limit,
        }
        if after_token:
            params["after"] = after_token

        attempts = 0
        while True:
            try:
                resp = session.get(
                    _REDDIT_OAUTH_SEARCH_URL.format(subreddit=subreddit),
                    params=params,
                    timeout=20,
                )
                resp.raise_for_status()
                break
            except requests.RequestException as exc:
                attempts += 1
                if attempts > max_retries:
                    raise
                sleep_for = retry_backoff * (2 ** (attempts - 1))
                print(
                    f"[reddit] OAuth search r/{subreddit} failed ({exc}); retry {attempts}/{max_retries} in {sleep_for:.1f}s",
                    flush=True,
                )
                time.sleep(sleep_for)

        payload = resp.json().get("data", {})
        children = payload.get("children", [])
        if not children:
            break
        for child in children:
            data = child.get("data", {})
            aggregated.append(
                {
                    "created_utc": data.get("created_utc"),
                    "title": data.get("title", ""),
                    "selftext": data.get("selftext", ""),
                }
            )
        remaining -= len(children)
        after_token = payload.get("after")
        if not after_token:
            break
        time.sleep(0.5)

    return aggregated


def fetch_subreddit_posts_reddit_api(
    subreddit: str,
    start: datetime,
    end: datetime,
    max_posts: int,
    session: requests.Session | None = None,
) -> list[dict]:
    """Fallback that scrapes Reddit's JSON search API."""

    session = session or requests.Session()
    headers = {"User-Agent": session.headers.get("User-Agent", "stock-predictor/0.1 (reddit fallback)")}
    query = f"timestamp:{int(start.timestamp())}..{int(end.timestamp())}"
    remaining = max_posts
    after_token: str | None = None
    aggregated: list[dict] = []

    while remaining > 0:
        limit = min(100, remaining)
        params = {
            "q": query,
            "restrict_sr": "on",
            "sort": "new",
            "syntax": "cloudsearch",
            "limit": limit,
        }
        if after_token:
            params["after"] = after_token
        response = session.get(
            _REDDIT_SEARCH_URL.format(subreddit=subreddit),
            params=params,
            headers=headers,
            timeout=20,
        )
        response.raise_for_status()
        payload = response.json().get("data", {})
        children = payload.get("children", [])
        if not children:
            break
        for child in children:
            data = child.get("data", {})
            aggregated.append(
                {
                    "created_utc": data.get("created_utc"),
                    "title": data.get("title", ""),
                    "selftext": data.get("selftext", ""),
                }
            )
        remaining -= len(children)
        after_token = payload.get("after")
        if not after_token:
            break
        time.sleep(0.5)

    return aggregated


def _fetch_pushshift_with_windows(
    subreddit: str,
    start: datetime,
    end: datetime,
    max_posts: int,
    session: requests.Session,
) -> list[dict]:
    """Chunk Pushshift fetches into smaller windows to reduce 5xx frequency."""

    window_hours = max(1, getattr(config, "PULLPUSH_WINDOW_HOURS", 12))
    window_delta = timedelta(hours=window_hours)
    aggregated: list[dict] = []
    window_start = start

    while window_start < end and len(aggregated) < max_posts:
        window_end = min(window_start + window_delta, end)
        remaining = max_posts - len(aggregated)
        try:
            chunk = fetch_subreddit_posts(
                subreddit,
                window_start,
                window_end,
                remaining,
                session=session,
            )
        except requests.RequestException as exc:
            print(
                f"[reddit] Pushshift chunk failed for r/{subreddit} {window_start:%Y-%m-%d %H:%M}→{window_end:%Y-%m-%d %H:%M} ({exc}); continuing",
                flush=True,
            )
            chunk = []
        if chunk:
            aggregated.extend(chunk)
            print(
                f"[reddit] Pushshift chunk collected {len(chunk)} posts for r/{subreddit} ({len(aggregated)}/{max_posts})",
                flush=True,
            )
        window_start = window_end

    return aggregated


def collect_sentiment(
    tickers: Iterable[str],
    subreddits: Iterable[str],
    start: datetime,
    end: datetime,
    max_posts: int,
) -> pd.DataFrame:
    """Return daily sentiment scores for tickers based on Reddit posts.

    Flow: OAuth Reddit API first (preferred), then Pushshift fallback, finally
    legacy HTML JSON search. This keeps runs fast but resilient to rate limits.
    """

    analyzer = SentimentIntensityAnalyzer()
    records: list[dict] = []
    tickers = sorted({t.upper() for t in tickers})
    subreddits = sorted({s.lower() for s in subreddits})

    failed_subs: list[str] = []
    max_pullpush_posts = min(max_posts, config.PULLPUSH_MAX_POSTS)
    with requests.Session() as pushshift_session, requests.Session() as html_fallback_session:
        pushshift_session.headers.setdefault("User-Agent", "stock-predictor/0.1 (reddit sentiment)")
        html_fallback_session.headers.setdefault("User-Agent", "stock-predictor/0.1 (reddit fallback)")

        try:
            oauth_session = _build_oauth_session()
        except Exception as exc:  # noqa: BLE001
            oauth_session = None
            print(f"[reddit] OAuth session unavailable ({exc}); will use Pushshift fallback", flush=True)

        for subreddit in subreddits:
            posts: list[dict] = []

            if oauth_session:
                try:
                    posts = fetch_subreddit_posts_reddit_oauth(
                        subreddit,
                        start,
                        end,
                        max_posts,
                        session=oauth_session,
                    )
                    if posts:
                        print(f"[reddit] OAuth fetched {len(posts)} posts for r/{subreddit}", flush=True)
                except requests.RequestException as exc:
                    print(
                        f"[reddit] OAuth fetch failed for r/{subreddit} ({exc}); falling back to Pushshift",
                        flush=True,
                    )

            if not posts:
                posts = _fetch_pushshift_with_windows(
                    subreddit,
                    start,
                    end,
                    max_pullpush_posts,
                    session=pushshift_session,
                )

            if not posts:
                try:
                    posts = fetch_subreddit_posts_reddit_api(
                        subreddit,
                        start,
                        end,
                        max_posts,
                        session=html_fallback_session,
                    )
                    if posts:
                        print(
                            f"[reddit] Collected {len(posts)} posts from Reddit HTML fallback for r/{subreddit}",
                            flush=True,
                        )
                    else:
                        raise RuntimeError("Fallback returned no posts")
                except Exception as fallback_exc:  # noqa: BLE001
                    failed_subs.append(subreddit)
                    print(
                        f"[reddit] Skipping r/{subreddit} after fallback failure: {fallback_exc}",
                        flush=True,
                    )
                    continue

            records.extend(_score_posts(posts, tickers, start, end, analyzer))

    sentiment_frame = _records_to_frame(records)
    if failed_subs and not sentiment_frame.empty:
        sentiment_frame.attrs["failed_subreddits"] = failed_subs
    return sentiment_frame


def collect_sentiment_from_archive(
    tickers: Iterable[str],
    subreddits: Iterable[str],
    start: datetime,
    end: datetime,
    archive_path: str | Path,
) -> pd.DataFrame:
    """Compute sentiment scores from a locally cached Reddit archive CSV."""

    archive = Path(archive_path).expanduser().resolve()
    if not archive.exists():
        raise FileNotFoundError(f"Reddit archive not found: {archive}")

    frame = pd.read_csv(archive, compression="infer")
    if frame.empty:
        return _empty_sentiment_frame()

    required = {"subreddit", "created_utc", "title", "selftext"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Archive is missing required columns: {sorted(missing)}")

    subreddits = sorted({s.lower() for s in subreddits})
    tickers = sorted({t.upper() for t in tickers})

    filtered = frame.copy()
    filtered["subreddit"] = filtered["subreddit"].astype(str).str.lower()
    filtered = filtered[filtered["subreddit"].isin(subreddits)]
    if filtered.empty:
        return _empty_sentiment_frame()

    filtered["created_utc"] = pd.to_numeric(filtered["created_utc"], errors="coerce")
    filtered = filtered.dropna(subset=["created_utc"])
    filtered["created_dt"] = pd.to_datetime(filtered["created_utc"], unit="s", utc=True, errors="coerce")
    filtered = filtered.dropna(subset=["created_dt"])
    mask = (filtered["created_dt"] >= start) & (filtered["created_dt"] <= end)
    filtered = filtered.loc[mask]
    if filtered.empty:
        return _empty_sentiment_frame()

    posts = filtered[["subreddit", "created_utc", "title", "selftext"]].to_dict("records")
    print(
        f"[reddit] Using archive {archive} with {len(posts)} posts between {start.date()} and {end.date()}",
        flush=True,
    )
    analyzer = SentimentIntensityAnalyzer()
    records = _score_posts(posts, tickers, start, end, analyzer)
    return _records_to_frame(records)


def _score_posts(
    posts: Iterable[dict],
    tickers: list[str],
    start: datetime,
    end: datetime,
    analyzer: SentimentIntensityAnalyzer,
) -> list[dict]:
    window_start = start.date()
    window_end = end.date()
    scored: list[dict] = []

    for post in posts:
        created_raw = post.get("created_utc")
        if created_raw is None:
            continue
        try:
            created = datetime.utcfromtimestamp(int(created_raw))
        except Exception:
            continue
        post_date = created.date()
        if post_date < window_start or post_date > window_end:
            continue
        text = f"{post.get('title', '')}\n{post.get('selftext', '')}".upper()
        if not text.strip():
            continue
        score = analyzer.polarity_scores(text)["compound"]
        subreddit = post.get("subreddit", "")
        for ticker in tickers:
            if ticker in text:
                scored.append(
                    {
                        "ticker": ticker,
                        "date": pd.Timestamp(post_date),
                        "sentiment": score,
                        "subreddit": subreddit,
                    }
                )
    return scored


def _records_to_frame(records: list[dict]) -> pd.DataFrame:
    if not records:
        return _empty_sentiment_frame()
    frame = pd.DataFrame(records)
    grouped = (
        frame.groupby(["ticker", "date"], as_index=False)
        .agg(sentiment_mean=("sentiment", "mean"), mention_count=("sentiment", "size"))
        .sort_values(["ticker", "date"])
    )
    return grouped.reset_index(drop=True)


def _empty_sentiment_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=["ticker", "date", "sentiment_mean", "mention_count"])
