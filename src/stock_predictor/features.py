"""Feature engineering helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "return_1d",
    "return_5d",
    "volatility_10d",
    "ma_ratio_5_20",
    "sentiment_mean",
    "sentiment_trend_3d",
    "mention_count",
    "mention_trend_3d",
    "news_sentiment_mean",
    "news_article_count",
    "news_sentiment_trend_3d",
    "news_article_trend_3d",
    "market_news_sentiment",
    "market_news_count",
    "macro_vix_level",
    "macro_vix_change_5d",
    "macro_sp500_return_5d",
    "macro_tnx_change_5d",
]

TARGET_COLUMN = "target_return"


def build_feature_table(
    price_frame: pd.DataFrame,
    sentiment_frame: pd.DataFrame,
    lookahead: int,
    news_frame: pd.DataFrame | None = None,
    macro_frame: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Merge market and sentiment data into a modeling table."""

    engineered = _engineer_price_features(price_frame, lookahead)
    merged = engineered.merge(
        sentiment_frame,
        on=["ticker", "date"],
        how="left",
    )
    merged["sentiment_mean"] = pd.to_numeric(merged["sentiment_mean"], errors="coerce").fillna(0.0)
    merged["mention_count"] = pd.to_numeric(merged["mention_count"], errors="coerce").fillna(0.0)
    merged = _add_sentiment_trends(merged)
    merged = _merge_news_features(merged, news_frame)
    merged = _merge_macro_features(merged, macro_frame)
    merged = merged.dropna(subset=[TARGET_COLUMN])
    merged = merged.dropna(subset=FEATURE_COLUMNS)
    return merged.reset_index(drop=True)


def _engineer_price_features(frame: pd.DataFrame, lookahead: int) -> pd.DataFrame:
    frame = frame.copy().sort_values(["ticker", "date"])
    group = frame.groupby("ticker", group_keys=False)

    frame["return_1d"] = group["adj_close"].pct_change(periods=1, fill_method=None)
    frame["return_5d"] = group["adj_close"].pct_change(periods=5, fill_method=None)
    frame["volatility_10d"] = group["return_1d"].rolling(window=10, min_periods=5).std().reset_index(level=0, drop=True)
    frame["ma_5"] = group["adj_close"].rolling(window=5, min_periods=5).mean().reset_index(level=0, drop=True)
    frame["ma_20"] = group["adj_close"].rolling(window=20, min_periods=20).mean().reset_index(level=0, drop=True)
    frame["ma_ratio_5_20"] = frame["ma_5"] / frame["ma_20"] - 1

    future_price = group["adj_close"].shift(-lookahead)
    frame[TARGET_COLUMN] = (future_price - frame["adj_close"]) / frame["adj_close"]

    return frame


def _add_sentiment_trends(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy().sort_values(["ticker", "date"])
    group = frame.groupby("ticker", group_keys=False)
    frame["sentiment_trend_3d"] = group["sentiment_mean"].rolling(window=3, min_periods=1).mean().reset_index(level=0, drop=True)
    frame["mention_trend_3d"] = group["mention_count"].rolling(window=3, min_periods=1).mean().reset_index(level=0, drop=True)
    return frame


def _merge_news_features(frame: pd.DataFrame, news_frame: pd.DataFrame | None) -> pd.DataFrame:
    frame = frame.copy().sort_values(["ticker", "date"])
    columns = [
        "news_sentiment_mean",
        "news_article_count",
        "market_news_sentiment",
        "market_news_count",
    ]
    if news_frame is None or news_frame.empty:
        for column in columns:
            frame[column] = 0.0
        frame = _add_news_trends(frame)
        return frame

    data = news_frame.copy()
    data["date"] = pd.to_datetime(data["date"])
    ticker_news = data[data["ticker"] != "MARKET"]
    if not ticker_news.empty:
        frame = frame.merge(ticker_news, on=["ticker", "date"], how="left")
    else:
        frame["news_sentiment_mean"] = np.nan
        frame["news_article_count"] = np.nan

    market_news = data[data["ticker"] == "MARKET"].drop(columns=["ticker"], errors="ignore")
    if not market_news.empty:
        market_news = market_news.rename(
            columns={
                "news_sentiment_mean": "market_news_sentiment",
                "news_article_count": "market_news_count",
            }
        )
        frame = frame.merge(market_news, on="date", how="left")
    else:
        frame["market_news_sentiment"] = np.nan
        frame["market_news_count"] = np.nan

    for column in columns:
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)
        else:
            frame[column] = 0.0

    frame = _add_news_trends(frame)
    return frame


def _add_news_trends(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy().sort_values(["ticker", "date"])
    group = frame.groupby("ticker", group_keys=False)
    frame["news_sentiment_trend_3d"] = group["news_sentiment_mean"].rolling(window=3, min_periods=1).mean().reset_index(level=0, drop=True)
    frame["news_article_trend_3d"] = group["news_article_count"].rolling(window=3, min_periods=1).mean().reset_index(level=0, drop=True)
    return frame


def _merge_macro_features(frame: pd.DataFrame, macro_frame: pd.DataFrame | None) -> pd.DataFrame:
    frame = frame.copy().sort_values(["ticker", "date"])
    columns = [
        "macro_vix_level",
        "macro_vix_change_5d",
        "macro_sp500_return_5d",
        "macro_tnx_change_5d",
    ]
    if macro_frame is None or macro_frame.empty:
        for column in columns:
            frame[column] = 0.0
        return frame

    macro = macro_frame.copy()
    macro["date"] = pd.to_datetime(macro["date"])
    frame = frame.merge(macro, on="date", how="left")

    for column in columns:
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)
        else:
            frame[column] = 0.0
    return frame
