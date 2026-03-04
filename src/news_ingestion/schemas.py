"""Schema definitions for news ingestion and sentiment storage."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional


@dataclass
class RawArticle:
    article_id: str
    source: str
    feed: Optional[str]
    company: str
    published_at: datetime
    ingested_at: datetime
    title: Optional[str]
    summary: Optional[str]
    raw_text: Optional[str]
    language: Optional[str]
    url: Optional[str]
    providers: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SentimentRun:
    run_id: str
    model_name: str
    model_version: str
    pipeline_version: str
    run_type: str
    run_date: datetime
    article_count: int


@dataclass
class SentimentScore:
    article_id: str
    run_id: str
    sentiment_score: float
    label: Optional[str]
    confidence: Optional[float]
    processed_at: datetime
