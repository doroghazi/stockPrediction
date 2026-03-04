import numpy as np
import pandas as pd

from stock_predictor.features import FEATURE_COLUMNS, TARGET_COLUMN
from stock_predictor.model import train_model, walk_forward_backtest


def _synthetic_dataset(rows: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    records = []
    base_date = pd.Timestamp("2024-01-01")
    for idx in range(rows):
        record = {
            "ticker": "TEST",
            "date": base_date + pd.Timedelta(days=idx),
            TARGET_COLUMN: rng.normal(scale=0.02),
        }
        for feature in FEATURE_COLUMNS:
            record[feature] = rng.normal()
        records.append(record)
    return pd.DataFrame.from_records(records)


def test_train_model_random_forest_returns_metrics():
    data = _synthetic_dataset()
    result = train_model(data, model_type="rf", test_size=0.3, random_state=123)
    assert result.metrics["rmse"] >= 0
    assert len(result.predictions) > 0


def test_train_model_mlp_returns_metrics():
    data = _synthetic_dataset()
    result = train_model(
        data,
        model_type="mlp",
        test_size=0.3,
        random_state=123,
        epochs=5,
        patience=2,
        verbose=False,
    )
    assert result.metrics["rmse"] >= 0
    assert len(result.predictions) > 0


def test_train_model_lstm_returns_metrics():
    data = _synthetic_dataset()
    result = train_model(
        data,
        model_type="lstm",
        test_size=0.3,
        random_state=123,
        epochs=3,
        patience=2,
        verbose=False,
        sequence_length=10,
    )
    assert result.metrics["rmse"] >= 0
    assert len(result.predictions) > 0


def test_walk_forward_backtest_produces_folds():
    data = _synthetic_dataset(80)
    report = walk_forward_backtest(data, model_type="rf", test_size=0.2, folds=3)
    assert len(report.folds) > 0
    assert {"rmse", "mae", "r2"}.issubset(report.aggregate_metrics.keys())
