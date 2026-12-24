import numpy as np
import pytest

from src.metrics import directional_accuracy, evaluate, mae, rmse


def test_mae_and_rmse_known_values():
    actual = np.array([10.0, 12.0, 14.0])
    predicted = np.array([11.0, 12.0, 12.0])
    assert mae(actual, predicted) == pytest.approx(1.0)
    assert rmse(actual, predicted) == pytest.approx(np.sqrt(5.0 / 3.0))


def test_directional_accuracy_counts_flat_prediction_honestly():
    previous = np.array([100.0, 100.0, 100.0])
    actual = np.array([101.0, 99.0, 100.0])
    predicted = np.array([102.0, 98.0, 100.0])
    assert directional_accuracy(previous, actual, predicted) == pytest.approx(1.0)
    naive = previous.copy()
    assert directional_accuracy(previous, actual, naive) == pytest.approx(1.0 / 3.0)


def test_evaluate_returns_all_metrics():
    result = evaluate(
        np.array([100.0, 101.0]), np.array([101.0, 100.0]), np.array([100.5, 100.5])
    )
    assert set(result) == {"mae", "rmse", "mape_percent", "directional_accuracy"}
    assert result["directional_accuracy"] == pytest.approx(1.0)
