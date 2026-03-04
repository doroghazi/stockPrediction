import pandas as pd

from stock_predictor import config


def test_ticker_list_contains_expected_count():
    assert len(config.TICKERS) == 50
    assert len(set(config.TICKERS)) == 50
    assert all(ticker == ticker.upper() for ticker in config.TICKERS)


def test_subreddit_list_not_empty_and_lowercase():
    assert config.SUBREDDITS
    assert all(subreddit == subreddit.lower() for subreddit in config.SUBREDDITS)


def test_default_windows_are_positive():
    assert config.DEFAULT_LOOKAHEAD > 0
    assert config.DEFAULT_WINDOW_DAYS > 0
    assert config.DEFAULT_MAX_POSTS > 0
