"""Provider adapters for news ingestion (EventRegistry, NewsAPI, FMP, RSS)."""

from __future__ import annotations

import os
from datetime import datetime
from typing import Iterable, List, Optional, Sequence

import requests
from pydantic import BaseModel, Field

from .schemas import RawArticle


class ProviderConfig(BaseModel):
    eventregistry_api_key: Optional[str] = Field(default=None)
    newsapi_key: Optional[str] = Field(default=None)
    fmp_key: Optional[str] = Field(default=None)


class QueryWindow(BaseModel):
    start: datetime
    end: datetime
    tickers: Sequence[str]
    company_aliases: dict[str, List[str]] = Field(default_factory=dict)
    max_articles: int = 1000


def _alias_query(ticker: str, aliases: List[str]) -> str:
    parts = [ticker] + aliases
    return " OR ".join(f'"{p}"' for p in parts)


def fetch_eventregistry(window: QueryWindow, api_key: str | None = None) -> List[RawArticle]:
    api_key = api_key or os.environ.get("EVENTREGISTRY_API_KEY")
    if not api_key:
        raise RuntimeError("EVENTREGISTRY_API_KEY not set")
    articles: List[RawArticle] = []
    for ticker in window.tickers:
        query = _alias_query(ticker, window.company_aliases.get(ticker, []))
        params = {
            "apiKey": api_key,
            "action": "getArticles",
            "keyword": query,
            "lang": "eng",
            "forceMaxDataTimeWindow": False,
            "dateStart": window.start.date().isoformat(),
            "dateEnd": window.end.date().isoformat(),
            "includeArticleImage": False,
            "includeArticleConcepts": False,
            "includeArticleCategories": False,
            "includeArticleLocation": False,
            "includeArticleSentiment": False,
            "resultType": "articles",
            "articlesPage": 1,
            "articlesCount": window.max_articles,
        }
        resp = requests.get("https://eventregistry.org/api/v1/article/getArticles", params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json().get("articles", {}).get("results", [])
        for item in data:
            art_id = item.get("uri") or item.get("id") or item.get("url")
            published = item.get("dateTime", item.get("dateTimePub"))
            if not art_id or not published:
                continue
            pub_dt = datetime.fromisoformat(published.replace("Z", "+00:00"))
            articles.append(
                RawArticle(
                    article_id=art_id,
                    source="eventregistry",
                    feed=item.get("source", {}).get("title"),
                    company=ticker,
                    published_at=pub_dt,
                    ingested_at=datetime.utcnow(),
                    title=item.get("title"),
                    summary=item.get("body", ""),
                    raw_text=item.get("body", ""),
                    language=item.get("lang"),
                    url=item.get("url"),
                    providers=["eventregistry"],
                    metadata={"source": item.get("source")},
                )
            )
    return articles


def fetch_newsapi(window: QueryWindow, api_key: str | None = None) -> List[RawArticle]:
    api_key = api_key or os.environ.get("NEWSAPI_KEY")
    if not api_key:
        raise RuntimeError("NEWSAPI_KEY not set")
    articles: List[RawArticle] = []
    session = requests.Session()
    for ticker in window.tickers:
        query = _alias_query(ticker, window.company_aliases.get(ticker, []))
        params = {
            "q": query,
            "language": "en",
            "from": window.start.date().isoformat(),
            "to": window.end.date().isoformat(),
            "pageSize": 100,
            "page": 1,
            "sortBy": "publishedAt",
            "apiKey": api_key,
        }
        while True:
            resp = session.get("https://newsapi.org/v2/everything", params=params, timeout=30)
            resp.raise_for_status()
            payload = resp.json()
            for item in payload.get("articles", []):
                pub_raw = item.get("publishedAt")
                if not pub_raw:
                    continue
                pub_dt = datetime.fromisoformat(pub_raw.replace("Z", "+00:00"))
                art_id = item.get("url")
                articles.append(
                    RawArticle(
                        article_id=art_id,
                        source="newsapi",
                        feed=item.get("source", {}).get("name"),
                        company=ticker,
                        published_at=pub_dt,
                        ingested_at=datetime.utcnow(),
                        title=item.get("title"),
                        summary=item.get("description"),
                        raw_text=item.get("content"),
                        language=item.get("language"),
                        url=item.get("url"),
                        providers=["newsapi"],
                        metadata={},
                    )
                )
            total = payload.get("totalResults", 0)
            if params["page"] * params["pageSize"] >= min(total, window.max_articles):
                break
            params["page"] += 1
    return articles


def fetch_fmp(window: QueryWindow, api_key: str | None = None) -> List[RawArticle]:
    api_key = api_key or os.environ.get("FMP_KEY")
    if not api_key:
        raise RuntimeError("FMP_KEY not set")
    articles: List[RawArticle] = []
    session = requests.Session()
    for ticker in window.tickers:
        params = {
            "tickers": ticker,
            "from": window.start.date().isoformat(),
            "to": window.end.date().isoformat(),
            "apikey": api_key,
            "limit": window.max_articles,
        }
        resp = session.get("https://financialmodelingprep.com/api/v3/stock_news", params=params, timeout=30)
        resp.raise_for_status()
        for item in resp.json():
            pub_raw = item.get("publishedDate")
            if not pub_raw:
                continue
            pub_dt = datetime.fromisoformat(pub_raw.replace("Z", "+00:00"))
            art_id = item.get("url")
            articles.append(
                RawArticle(
                    article_id=art_id,
                    source="fmp",
                    feed=item.get("site"),
                    company=ticker,
                    published_at=pub_dt,
                    ingested_at=datetime.utcnow(),
                    title=item.get("title"),
                    summary=item.get("text"),
                    raw_text=item.get("text"),
                    language=item.get("lang"),
                    url=item.get("url"),
                    providers=["fmp"],
                    metadata={"image": item.get("image")},
                )
            )
    return articles
