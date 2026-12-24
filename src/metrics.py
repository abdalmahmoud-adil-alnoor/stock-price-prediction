"""Backtest metrics for one step ahead price forecasts."""

from __future__ import annotations

import numpy as np


def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(predicted))))


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    errors = np.asarray(actual, dtype=float) - np.asarray(predicted, dtype=float)
    return float(np.sqrt(np.mean(errors**2)))


def mape_percent(actual: np.ndarray, predicted: np.ndarray) -> float:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    return float(np.mean(np.abs((actual - predicted) / actual)) * 100.0)


def directional_accuracy(
    previous_close: np.ndarray, actual: np.ndarray, predicted: np.ndarray
) -> float:
    """Share of days where the predicted direction matches the actual move.

    A flat prediction (equal to the previous close, as the naive baseline
    makes) counts as correct only when the actual move is also flat, so
    the baseline is scored honestly rather than given free credit.
    """
    previous_close = np.asarray(previous_close, dtype=float)
    actual_direction = np.sign(np.asarray(actual, dtype=float) - previous_close)
    predicted_direction = np.sign(np.asarray(predicted, dtype=float) - previous_close)
    return float(np.mean(actual_direction == predicted_direction))


def evaluate(
    previous_close: np.ndarray, actual: np.ndarray, predicted: np.ndarray
) -> dict[str, float]:
    return {
        "mae": mae(actual, predicted),
        "rmse": rmse(actual, predicted),
        "mape_percent": mape_percent(actual, predicted),
        "directional_accuracy": directional_accuracy(
            previous_close, actual, predicted
        ),
    }
