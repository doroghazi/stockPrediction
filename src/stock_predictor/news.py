"""News ingestion and sentiment helpers."""

from __future__ import annotations

from datetime import datetime, timezone
import calendar
from typing import Iterable, Sequence

import feedparser
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


def collect_news_sentiment(
    tickers: Sequence[str],
    feeds: Iterable[str],
    start: datetime,
    end: datetime,
    max_articles: int = 200,
) -> pd.DataFrame:
    """Pull RSS headlines, score sentiment, and align by ticker/date."""

    start = _ensure_datetime(start)
    end = _ensure_datetime(end)
    analyzer = SentimentIntensityAnalyzer()
    ticker_pool = {ticker.upper() for ticker in tickers}

    records: list[dict[str, object]] = []
    for feed in feeds:
        if not feed:
            continue
        try:
            parsed = feedparser.parse(feed)
        except Exception as exc:  # pragma: no cover - network/parsing errors
            print(f"[WARN] Failed to parse feed {feed}: {exc}")
            continue
        entries = parsed.entries[:max_articles] if hasattr(parsed, "entries") else []
        for entry in entries:
            published = _extract_entry_datetime(entry)
            if not published or published < start or published > end:
                continue
            text = " ".join(
                part
                for part in (
                    getattr(entry, "title", ""),
                    getattr(entry, "summary", ""),
                    getattr(entry, "description", ""),
                )
                if part
            )
            if not text:
                continue
            sentiment = analyzer.polarity_scores(text)["compound"]
            matches = _match_tickers(text, ticker_pool)
            targets = matches or ["MARKET"]
            for target in targets:
                records.append(
                    {
                        "ticker": target,
                        "date": published.date(),
                        "sentiment_score": sentiment,
                        "article_count": 1,
                    }
                )

    if not records:
        return pd.DataFrame(columns=["ticker", "date", "news_sentiment_mean", "news_article_count"])

    frame = pd.DataFrame.from_records(records)
    grouped = (
        frame.groupby(["ticker", "date"], as_index=False)
        .agg(news_sentiment_mean=("sentiment_score", "mean"), news_article_count=("article_count", "sum"))
        .sort_values(["ticker", "date"])
    )
    return grouped


def _ensure_datetime(value: datetime) -> datetime:
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)
    raise TypeError("start/end must be datetime objects")


def _extract_entry_datetime(entry) -> datetime | None:
    for attr in ("published_parsed", "updated_parsed"):
        struct = getattr(entry, attr, None)
        if struct:
            return datetime.fromtimestamp(calendar.timegm(struct), tz=timezone.utc)
    for attr in ("published", "updated"):
        raw = getattr(entry, attr, None)
        if not raw:
            continue
        parsed = pd.to_datetime(raw, utc=True, errors="coerce")
        if pd.isna(parsed):
            continue
        return parsed.to_pydatetime()
    return None


def _match_tickers(text: str, tickers: set[str]) -> list[str]:
    upper = text.upper()
    return [ticker for ticker in tickers if ticker in upper]
