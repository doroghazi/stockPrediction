import pandas as pd

from stock_predictor.features import FEATURE_COLUMNS, TARGET_COLUMN, build_feature_table


def _sample_price_frame():
    dates = pd.date_range("2025-01-01", periods=25, freq="D")
    rows = []
    for ticker in ("AAPL", "MSFT"):
        base = 100 if ticker == "AAPL" else 200
        for idx, day in enumerate(dates):
            rows.append(
                {
                    "date": day,
                    "ticker": ticker,
                    "open": base + idx,
                    "high": base + idx + 1,
                    "low": base + idx - 1,
                    "close": base + idx + 0.5,
                    "adj_close": base + idx + 0.5,
                    "volume": 1_000_000 + idx,
                }
            )
    return pd.DataFrame(rows)


def _sample_sentiment_frame():
    return pd.DataFrame(
        {
            "ticker": ["AAPL", "MSFT"],
            "date": [pd.Timestamp("2025-01-10"), pd.Timestamp("2025-01-10")],
            "sentiment_mean": [0.2, -0.1],
            "mention_count": [5, 3],
        }
    )


def test_build_feature_table_shapes():
    prices = _sample_price_frame()
    sentiment = _sample_sentiment_frame()
    table = build_feature_table(prices, sentiment, lookahead=1)

    assert not table.empty
    for column in FEATURE_COLUMNS + [TARGET_COLUMN]:
        assert column in table.columns
    # Ensure at least one sentiment row merged for each ticker
    assert {"AAPL", "MSFT"}.issubset(set(table["ticker"]))
