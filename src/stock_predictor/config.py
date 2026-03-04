"""Central configuration for tickers and subreddit coverage."""

from __future__ import annotations

TICKERS = [
    "AAPL",
    "ADBE",
    "AI",
    "AMD",
    "AMZN",
    "ANET",
    "ARM",
    "AVGO",
    "BCRX",
    "BEAM",
    "BIIB",
    "BNTX",
    "CRM",
    "CRSP",
    "CRWD",
    "DDOG",
    "DUK",
    "EDIT",
    "ENPH",
    "ESTC",
    "FSLR",
    "GEV",
    "GILD",
    "GOOGL",
    "ILMN",
    "INTC",
    "JNJ",
    "MA",
    "META",
    "MRNA",
    "MSFT",
    "MU",
    "NEE",
    "NET",
    "NFLX",
    "NOW",
    "NTLA",
    "NVDA",
    "ORCL",
    "PANW",
    "PLTR",
    "QCOM",
    "REGN",
    "SMCI",
    "SNOW",
    "TSLA",
    "V",
    "VRTX",
    "WMT",
    "ZS",
]

SUBREDDITS = [
    "stocks",
    "investing",
    "stockmarket",
    "wallstreetbets",
    "investing_discussion",
    "stocksuggestions",
    "valueinvesting",
]

NEWS_FEEDS = [
    "https://www.cnbc.com/id/100003114/device/rss/rss.html",
    "https://feeds.marketwatch.com/marketwatch/topstories/",
    "https://www.investing.com/rss/news_301.rss",
]

NEWS_MAX_ARTICLES = 200

MACRO_SYMBOLS = ["^VIX", "^GSPC", "^TNX"]

DEFAULT_LOOKAHEAD = 1
DEFAULT_WINDOW_DAYS = 180
DEFAULT_MAX_POSTS = 200
REDDIT_MAX_WINDOW_DAYS = 120
PULLPUSH_MAX_POSTS = 250
PULLPUSH_WINDOW_HOURS = 12
PULLPUSH_MAX_RETRIES = 4
PULLPUSH_BASE_BACKOFF = 1.0
PULLPUSH_JITTER = 0.25
