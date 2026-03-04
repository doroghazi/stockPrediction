"""Macro-indicator ingestion helpers."""

from __future__ import annotations

from datetime import date
from typing import Sequence

import pandas as pd
import yfinance as yf

SYMBOL_COLUMN_MAP = {
    "^VIX": "macro_vix_level",
    "^GSPC": "macro_sp500_level",
    "^TNX": "macro_tnx_yield",
}


def fetch_macro_indicators(
    symbols: Sequence[str],
    start_date: date,
    end_date: date,
) -> pd.DataFrame:
    """Download macro series and derive daily features keyed by date."""

    tickers = [symbol.upper() for symbol in symbols if symbol]
    if not tickers:
        return pd.DataFrame(columns=["date"])

    raw = yf.download(
        tickers=tickers,
        start=start_date.isoformat(),
        end=(end_date + pd.Timedelta(days=1)).isoformat(),
        progress=False,
        group_by="ticker",
        auto_adjust=False,
        threads=True,
    )

    if raw.empty:
        return pd.DataFrame(columns=["date"])

    closes = _extract_adjusted_closes(raw, tickers)
    if closes.empty:
        return pd.DataFrame(columns=["date"])

    closes = closes.sort_index()
    closes.index = pd.to_datetime(closes.index)
    features = closes.reset_index()
    if "index" in features.columns:
        features = features.rename(columns={"index": "date"})
    elif "Date" in features.columns:
        features = features.rename(columns={"Date": "date"})
    else:
        # Fallback: ensure the first column becomes the canonical date label
        first_col = features.columns[0]
        features = features.rename(columns={first_col: "date"})

    for ticker, column in SYMBOL_COLUMN_MAP.items():
        if ticker in features.columns:
            features[column] = features[ticker]
        else:
            features[column] = pd.NA

    features["macro_vix_change_5d"] = features["macro_vix_level"].pct_change(periods=5)
    features["macro_sp500_return_5d"] = features["macro_sp500_level"].pct_change(periods=5)
    features["macro_tnx_change_5d"] = features["macro_tnx_yield"].pct_change(periods=5)

    fill_columns = [
        "macro_vix_level",
        "macro_vix_change_5d",
        "macro_sp500_level",
        "macro_sp500_return_5d",
        "macro_tnx_yield",
        "macro_tnx_change_5d",
    ]
    for column in fill_columns:
        if column in features:
            features[column] = pd.to_numeric(features[column], errors="coerce").fillna(0.0)

    keep = ["date"] + [col for col in fill_columns if col in features.columns]
    return features[keep]


def _extract_adjusted_closes(raw: pd.DataFrame, tickers: Sequence[str]) -> pd.DataFrame:
    if isinstance(raw.columns, pd.MultiIndex):
        frames = []
        for ticker in tickers:
            if ticker not in raw.columns.get_level_values(0):
                continue
            subset = raw[ticker]
            column = None
            for candidate in ("Adj Close", "Close"):
                if candidate in subset.columns:
                    column = candidate
                    break
            if column is None:
                continue
            frames.append(subset[column].rename(ticker))
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, axis=1)

    column = None
    for candidate in ("Adj Close", "Close"):
        if candidate in raw.columns:
            column = candidate
            break
    if column is None:
        return pd.DataFrame()
    ticker = tickers[0] if tickers else "MACRO"
    return raw[[column]].rename(columns={column: ticker})
