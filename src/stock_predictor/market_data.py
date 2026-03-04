"""Utilities for downloading and shaping market data."""

from __future__ import annotations

from datetime import date
from typing import Iterable

import pandas as pd
import yfinance as yf


def fetch_price_history(
    tickers: Iterable[str],
    start_date: date,
    end_date: date,
) -> pd.DataFrame:
    """Return daily OHLCV data in long format for the requested tickers."""

    tickers = sorted({ticker.upper() for ticker in tickers})
    if not tickers:
        raise ValueError("At least one ticker is required")

    raw = yf.download(
        tickers=tickers,
        start=start_date.isoformat(),
        end=(end_date + pd.Timedelta(days=1)).isoformat(),
        auto_adjust=True,
        group_by="ticker",
        progress=False,
        threads=True,
    )

    if raw.empty:
        raise RuntimeError("yfinance returned no rows; check ticker list or date range")

    tidy = _normalize_frame(raw, tickers)
    tidy = tidy[(tidy["date"] >= pd.Timestamp(start_date)) & (tidy["date"] <= pd.Timestamp(end_date))]
    return tidy.reset_index(drop=True)


def _normalize_frame(raw: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Flatten yfinance's multi-index shape into tidy rows."""

    raw = raw.copy()
    if isinstance(raw.columns, pd.MultiIndex):
        tidy = raw.stack(level=0, future_stack=True).reset_index()
        tidy = tidy.rename(columns={"Ticker": "ticker"})
    else:
        tidy = raw.reset_index()
        tidy["ticker"] = tickers[0]

    tidy = tidy.rename(
        columns={
            "Date": "date",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Adj Close": "adj_close",
            "Volume": "volume",
        }
    )

    if "adj_close" not in tidy:
        tidy["adj_close"] = tidy["close"]

    columns = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]
    return tidy[columns]
