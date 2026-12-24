"""Model training, chronological backtest, and recursive forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

from src.features import FEATURE_COLUMNS, build_features, supervised_frame
from src.metrics import evaluate

RANDOM_STATE = 42
TEST_FRACTION = 0.20


def make_model() -> HistGradientBoostingRegressor:
    """Gradient boosting regressor that predicts the next day log return."""
    # Deliberately regularised: daily returns are mostly noise, so a deep
    # or long boosted model memorises the training period and backtests
    # worse than the naive baseline.
    return HistGradientBoostingRegressor(
        learning_rate=0.03,
        max_iter=100,
        max_depth=2,
        min_samples_leaf=40,
        l2_regularization=1.0,
        random_state=RANDOM_STATE,
    )


def chronological_split(
    data: pd.DataFrame, test_fraction: float = TEST_FRACTION
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by time order. The test block is always the most recent rows."""
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be between 0 and 1")
    cut = int(len(data) * (1.0 - test_fraction))
    if cut <= 0 or cut >= len(data):
        raise ValueError("not enough rows for the requested split")
    return data.iloc[:cut].copy(), data.iloc[cut:].copy()


def backtest(frame: pd.DataFrame) -> dict:
    """Train on the early block and score one step ahead on the late block.

    The model predicts the next day log return; the predicted close is
    rebuilt from the current close. Two baselines are scored on the same
    days: naive persistence (tomorrow equals today) and a 5 day moving
    average of past closes.
    """
    data = supervised_frame(frame)
    train, test = chronological_split(data)

    model = make_model()
    model.fit(train[FEATURE_COLUMNS], train["target_next_log_return"])

    predicted_return = model.predict(test[FEATURE_COLUMNS])
    predicted_close = test["close"].to_numpy() * np.exp(predicted_return)
    actual_close = test["target_next_close"].to_numpy()
    previous_close = test["close"].to_numpy()

    naive_close = previous_close.copy()
    sma5_close = (
        frame.set_index("date")["close"]
        .rolling(5)
        .mean()
        .reindex(test["date"])
        .to_numpy()
    )

    results = {
        "model": evaluate(previous_close, actual_close, predicted_close),
        "naive_baseline": evaluate(previous_close, actual_close, naive_close),
        "sma5_baseline": evaluate(previous_close, actual_close, sma5_close),
    }

    importance = permutation_importance(
        model,
        test[FEATURE_COLUMNS],
        test["target_next_log_return"],
        n_repeats=5,
        random_state=RANDOM_STATE,
    )
    importance_frame = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "importance": importance.importances_mean,
        }
    ).sort_values("importance", ascending=False)

    predictions = pd.DataFrame(
        {
            # Date of the predicted close, one business day after the
            # feature row that produced the forecast.
            "date": (test["date"] + pd.tseries.offsets.BDay(1)).to_numpy(),
            "previous_close": previous_close,
            "actual_next_close": actual_close,
            "predicted_next_close": predicted_close,
            "naive_next_close": naive_close,
        }
    )

    return {
        "model": model,
        "train": train,
        "test": test,
        "predictions": predictions,
        "metrics": results,
        "importance": importance_frame.reset_index(drop=True),
    }


def forecast(model, frame: pd.DataFrame, horizon: int = 10) -> pd.DataFrame:
    """Recursive multi day forecast from the end of ``frame``.

    Each predicted close becomes a new synthetic row (open, high, and low
    set to the close, volume set to the recent median) so features for
    the next step can be rebuilt. Uncertainty grows with the horizon and
    these values are an illustration on synthetic data only.
    """
    if horizon < 1:
        raise ValueError("horizon must be at least 1")

    history = frame.copy()
    history["date"] = pd.to_datetime(history["date"])
    history = history.sort_values("date").reset_index(drop=True)
    median_volume = int(history["volume"].tail(20).median())

    rows = []
    for _ in range(horizon):
        featured = build_features(history)
        last = featured.iloc[[-1]]
        if last[FEATURE_COLUMNS].isna().any(axis=None):
            raise ValueError("not enough history to build forecast features")
        predicted_return = float(model.predict(last[FEATURE_COLUMNS])[0])
        last_close = float(history["close"].iloc[-1])
        next_close = last_close * float(np.exp(predicted_return))
        next_date = history["date"].iloc[-1] + pd.tseries.offsets.BDay(1)
        rows.append(
            {
                "date": next_date,
                "predicted_close": round(next_close, 2),
                "predicted_log_return": predicted_return,
            }
        )
        history = pd.concat(
            [
                history,
                pd.DataFrame(
                    [
                        {
                            "date": next_date,
                            "open": next_close,
                            "high": next_close,
                            "low": next_close,
                            "close": next_close,
                            "volume": median_volume,
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )
    return pd.DataFrame(rows)
