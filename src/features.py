"""Feature engineering with no lookahead.

Every feature on a row uses only that row and earlier rows. The target is
the next trading day log return, shifted back one row, so the last row
has no target and is dropped from supervised training data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "return_lag_1",
    "return_lag_2",
    "return_lag_3",
    "return_lag_5",
    "return_lag_10",
    "rolling_mean_return_5",
    "rolling_mean_return_10",
    "rolling_mean_return_20",
    "rolling_std_return_5",
    "rolling_std_return_10",
    "rolling_std_return_20",
    "close_to_sma_5",
    "close_to_sma_20",
    "close_to_sma_50",
    "rsi_14",
    "macd_ratio",
    "bollinger_position_20",
    "range_ratio",
    "gap_ratio",
    "volume_change_1",
    "volume_to_mean_20",
    "day_of_week",
]


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``frame`` with feature and target columns added.

    Rows with incomplete rolling windows keep NaN features; callers drop
    them before training. The target column is ``target_next_log_return``.
    """
    data = frame.copy()
    data["date"] = pd.to_datetime(data["date"])
    data = data.sort_values("date").reset_index(drop=True)

    log_return = np.log(data["close"] / data["close"].shift(1))
    data["log_return"] = log_return

    for lag in (1, 2, 3, 5, 10):
        data[f"return_lag_{lag}"] = log_return.shift(lag - 1)

    for window in (5, 10, 20):
        data[f"rolling_mean_return_{window}"] = log_return.rolling(window).mean()
        data[f"rolling_std_return_{window}"] = log_return.rolling(window).std()

    for window in (5, 20, 50):
        sma = data["close"].rolling(window).mean()
        data[f"close_to_sma_{window}"] = data["close"] / sma - 1.0

    data["rsi_14"] = _rsi(data["close"], 14) / 100.0

    ema_fast = data["close"].ewm(span=12, adjust=False).mean()
    ema_slow = data["close"].ewm(span=26, adjust=False).mean()
    data["macd_ratio"] = (ema_fast - ema_slow) / data["close"]

    sma_20 = data["close"].rolling(20).mean()
    std_20 = data["close"].rolling(20).std()
    data["bollinger_position_20"] = (data["close"] - sma_20) / (2.0 * std_20)

    data["range_ratio"] = (data["high"] - data["low"]) / data["close"]
    data["gap_ratio"] = data["open"] / data["close"].shift(1) - 1.0
    data["volume_change_1"] = np.log(data["volume"] / data["volume"].shift(1))
    data["volume_to_mean_20"] = (
        data["volume"] / data["volume"].rolling(20).mean() - 1.0
    )
    data["day_of_week"] = [day.weekday() for day in data["date"]]

    data["target_next_log_return"] = log_return.shift(-1)
    data["target_next_close"] = data["close"].shift(-1)
    return data


def supervised_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Features plus target, with incomplete rows removed."""
    data = build_features(frame)
    return data.dropna(subset=FEATURE_COLUMNS + ["target_next_log_return"]).reset_index(
        drop=True
    )
