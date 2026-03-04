"""Helpers for caching and reusing expensive data pulls."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Iterable

import pandas as pd


_PRICE_COLUMNS = {"date", "ticker", "open", "high", "low", "close", "adj_close", "volume"}
_REDDIT_COLUMNS = {"ticker", "date", "sentiment_mean", "mention_count"}


def _prepare_frame(path: str | Path, parse_dates: list[str]) -> pd.DataFrame:
    location = Path(path).expanduser().resolve()
    if not location.exists():
        raise FileNotFoundError(f"Cache file not found: {location}")
    frame = pd.read_csv(location, parse_dates=parse_dates)
    return frame


def _validate_columns(frame: pd.DataFrame, required: set[str], source: str) -> None:
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Cache {source} is missing required columns: {sorted(missing)}")


def load_price_cache(
    path: str | Path,
    tickers: Iterable[str],
    start_date: date,
    end_date: date,
) -> pd.DataFrame:
    """Return cached price rows covering the requested tickers/date span."""

    frame = _prepare_frame(path, parse_dates=["date"])
    _validate_columns(frame, _PRICE_COLUMNS, "prices")
    tickers = sorted({ticker.upper() for ticker in tickers})
    subset = frame[frame["ticker"].isin(tickers)].copy()
    if subset.empty:
        raise ValueError("Price cache contains none of the requested tickers")
    mask = (subset["date"] >= pd.Timestamp(start_date)) & (subset["date"] <= pd.Timestamp(end_date))
    subset = subset.loc[mask]
    if subset.empty:
        raise ValueError("Price cache does not cover the requested date range")
    _ensure_coverage(subset, tickers, start_date, end_date, "price")
    return subset.sort_values(["ticker", "date"]).reset_index(drop=True)


def load_reddit_cache(
    path: str | Path,
    tickers: Iterable[str],
    start_date: date,
    end_date: date,
) -> pd.DataFrame:
    """Return cached Reddit sentiment rows covering the requested tickers/date span."""

    frame = _prepare_frame(path, parse_dates=["date"])
    _validate_columns(frame, _REDDIT_COLUMNS, "reddit sentiment")
    tickers = sorted({ticker.upper() for ticker in tickers})
    subset = frame[frame["ticker"].isin(tickers)].copy()
    if subset.empty:
        raise ValueError("Reddit cache contains none of the requested tickers")
    mask = (subset["date"] >= pd.Timestamp(start_date)) & (subset["date"] <= pd.Timestamp(end_date))
    subset = subset.loc[mask]
    if subset.empty:
        raise ValueError("Reddit cache does not cover the requested date range")
    _ensure_coverage(subset, tickers, start_date, end_date, "reddit")
    return subset.sort_values(["ticker", "date"]).reset_index(drop=True)


def _ensure_coverage(
    frame: pd.DataFrame,
    tickers: list[str],
    start_date: date,
    end_date: date,
    label: str,
) -> None:
    min_date = frame["date"].min()
    max_date = frame["date"].max()
    if min_date > pd.Timestamp(start_date) or max_date < pd.Timestamp(end_date):
        raise ValueError(
            f"Cached {label} data only spans {min_date.date()}→{max_date.date()} but requested "
            f"{start_date}→{end_date}"
        )
    missing_tickers = [ticker for ticker in tickers if ticker not in frame["ticker"].unique()]
    if missing_tickers:
        raise ValueError(f"Cached {label} data is missing tickers: {missing_tickers}")
