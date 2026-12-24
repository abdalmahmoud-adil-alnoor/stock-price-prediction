import numpy as np

from src.data import generate_synthetic_ohlcv
from src.features import FEATURE_COLUMNS, build_features, supervised_frame


def test_supervised_frame_has_no_missing_features_or_target():
    data = supervised_frame(generate_synthetic_ohlcv(n_days=400, seed=42))
    assert len(data) > 300
    assert not data[FEATURE_COLUMNS].isna().any().any()
    assert not data["target_next_log_return"].isna().any()


def test_target_is_next_day_return():
    frame = generate_synthetic_ohlcv(n_days=200, seed=42)
    data = build_features(frame)
    expected = np.log(frame["close"].shift(-1) / frame["close"])
    np.testing.assert_allclose(
        data["target_next_log_return"].iloc[:-1], expected.iloc[:-1]
    )


def test_features_do_not_use_future_rows():
    frame = generate_synthetic_ohlcv(n_days=300, seed=42)
    baseline = build_features(frame)
    changed = frame.copy()
    changed.loc[250:, ["open", "high", "low", "close"]] *= 3.0
    changed.loc[250:, "volume"] *= 5
    rebuilt = build_features(changed)
    # Features up to row 249 must be identical: nothing looks ahead.
    np.testing.assert_allclose(
        baseline[FEATURE_COLUMNS].iloc[60:250].to_numpy(),
        rebuilt[FEATURE_COLUMNS].iloc[60:250].to_numpy(),
    )
