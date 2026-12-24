import pandas as pd
import pytest

from src.data import generate_synthetic_ohlcv
from src.features import supervised_frame
from src.model import backtest, chronological_split, forecast


@pytest.fixture(scope="module")
def outcome():
    return backtest(generate_synthetic_ohlcv(n_days=700, seed=42))


def test_split_is_chronological():
    data = supervised_frame(generate_synthetic_ohlcv(n_days=400, seed=42))
    train, test = chronological_split(data)
    assert train["date"].max() < test["date"].min()
    assert len(train) + len(test) == len(data)


def test_backtest_scores_model_and_baselines(outcome):
    metrics = outcome["metrics"]
    assert set(metrics) == {"model", "naive_baseline", "sma5_baseline"}
    for values in metrics.values():
        assert values["mae"] > 0
        assert values["rmse"] >= values["mae"]
        assert 0.0 <= values["directional_accuracy"] <= 1.0
    assert len(outcome["predictions"]) == len(outcome["test"])


def test_forecast_returns_requested_horizon(outcome):
    frame = generate_synthetic_ohlcv(n_days=700, seed=42)
    result = forecast(outcome["model"], frame, horizon=10)
    assert len(result) == 10
    assert (result["predicted_close"] > 0).all()
    assert result["date"].min() > pd.to_datetime(frame["date"].max())
    assert all(day.weekday() < 5 for day in result["date"])


def test_forecast_rejects_bad_horizon(outcome):
    frame = generate_synthetic_ohlcv(n_days=200, seed=42)
    with pytest.raises(ValueError):
        forecast(outcome["model"], frame, horizon=0)
