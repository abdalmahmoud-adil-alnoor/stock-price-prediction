import pandas as pd
import pytest

from src.data import generate_synthetic_ohlcv


def test_generation_is_reproducible_with_seed_42():
    first = generate_synthetic_ohlcv(n_days=200, seed=42)
    second = generate_synthetic_ohlcv(n_days=200, seed=42)
    pd.testing.assert_frame_equal(first, second)


def test_different_seed_gives_different_series():
    first = generate_synthetic_ohlcv(n_days=200, seed=42)
    other = generate_synthetic_ohlcv(n_days=200, seed=7)
    assert not first["close"].equals(other["close"])


def test_ohlc_ordering_and_positive_volume():
    frame = generate_synthetic_ohlcv(n_days=500, seed=42)
    assert (frame["high"] >= frame[["open", "close"]].max(axis=1)).all()
    assert (frame["low"] <= frame[["open", "close"]].min(axis=1)).all()
    assert (frame["volume"] > 0).all()
    assert (frame[["open", "high", "low", "close"]] > 0).all().all()


def test_dates_are_business_days_in_order():
    frame = generate_synthetic_ohlcv(n_days=120, seed=42)
    assert frame["date"].is_monotonic_increasing
    assert all(day.weekday() < 5 for day in frame["date"])


def test_too_few_days_rejected():
    with pytest.raises(ValueError):
        generate_synthetic_ohlcv(n_days=10)
