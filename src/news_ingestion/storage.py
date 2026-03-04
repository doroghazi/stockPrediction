"""Persistence helpers for news ingestion.

This module writes raw articles and sentiment scores to Postgres and mirrors raw
articles to a Parquet backup for durability.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd
from psycopg import connect
from psycopg.extras import execute_values

from .schemas import RawArticle, SentimentRun, SentimentScore


def _get_conn(dsn: str | None = None):
    dsn = dsn or os.environ.get("NEWS_DB_DSN")
    if not dsn:
        raise RuntimeError("NEWS_DB_DSN is not set; cannot connect to Postgres")
    return connect(dsn)


def upsert_raw_articles(records: Sequence[RawArticle], dsn: str | None = None) -> int:
    if not records:
        return 0
    rows = [
        (
            r.article_id,
            r.source,
            r.feed,
            r.company,
            r.published_at,
            r.ingested_at,
            r.title,
            r.summary,
            r.raw_text,
            r.language,
            r.url,
            r.providers,
            r.metadata,
        )
        for r in records
    ]
    sql = """
    INSERT INTO raw_news_articles (
        article_id, source, feed, company, published_at, ingested_at,
        title, summary, raw_text, language, url, providers, metadata
    ) VALUES %s
    ON CONFLICT (article_id) DO UPDATE SET
        source = EXCLUDED.source,
        feed = EXCLUDED.feed,
        company = EXCLUDED.company,
        published_at = EXCLUDED.published_at,
        ingested_at = EXCLUDED.ingested_at,
        title = EXCLUDED.title,
        summary = EXCLUDED.summary,
        raw_text = EXCLUDED.raw_text,
        language = EXCLUDED.language,
        url = EXCLUDED.url,
        providers = EXCLUDED.providers,
        metadata = EXCLUDED.metadata;
    """
    with _get_conn(dsn) as conn, conn.cursor() as cur:
        execute_values(cur, sql, rows)
    return len(rows)


def upsert_sentiment_run(run: SentimentRun, dsn: str | None = None) -> None:
    sql = """
    INSERT INTO sentiment_runs (
        run_id, model_name, model_version, pipeline_version,
        run_type, run_date, article_count
    ) VALUES (%s, %s, %s, %s, %s, %s, %s)
    ON CONFLICT (run_id) DO UPDATE SET
        model_name = EXCLUDED.model_name,
        model_version = EXCLUDED.model_version,
        pipeline_version = EXCLUDED.pipeline_version,
        run_type = EXCLUDED.run_type,
        run_date = EXCLUDED.run_date,
        article_count = EXCLUDED.article_count;
    """
    with _get_conn(dsn) as conn, conn.cursor() as cur:
        cur.execute(
            sql,
            (
                run.run_id,
                run.model_name,
                run.model_version,
                run.pipeline_version,
                run.run_type,
                run.run_date,
                run.article_count,
            ),
        )


def upsert_sentiment_scores(records: Sequence[SentimentScore], dsn: str | None = None) -> int:
    if not records:
        return 0
    rows = [
        (
            r.article_id,
            r.run_id,
            r.sentiment_score,
            r.label,
            r.confidence,
            r.processed_at,
        )
        for r in records
    ]
    sql = """
    INSERT INTO sentiment_scores (
        article_id, run_id, sentiment_score, label, confidence, processed_at
    ) VALUES %s
    ON CONFLICT (article_id, run_id) DO UPDATE SET
        sentiment_score = EXCLUDED.sentiment_score,
        label = EXCLUDED.label,
        confidence = EXCLUDED.confidence,
        processed_at = EXCLUDED.processed_at;
    """
    with _get_conn(dsn) as conn, conn.cursor() as cur:
        execute_values(cur, sql, rows)
    return len(rows)


def backup_raw_articles(records: Iterable[RawArticle], backup_dir: str | Path) -> Path | None:
    records = list(records)
    if not records:
        return None
    backup_dir = Path(backup_dir)
    backup_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        [
            {
                "article_id": r.article_id,
                "source": r.source,
                "feed": r.feed,
                "company": r.company,
                "published_at": r.published_at,
                "ingested_at": r.ingested_at,
                "title": r.title,
                "summary": r.summary,
                "raw_text": r.raw_text,
                "language": r.language,
                "url": r.url,
                "providers": r.providers,
                "metadata": r.metadata,
            }
            for r in records
        ]
    )
    timestamp = frame["ingested_at"].max()
    filename = f"raw_news_{timestamp:%Y%m%dT%H%M%S}.parquet"
    output = backup_dir / filename
    frame.to_parquet(output, index=False)
    return output
