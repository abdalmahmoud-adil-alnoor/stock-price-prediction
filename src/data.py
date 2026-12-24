"""Synthetic OHLCV data generation.

The series in this project is fully synthetic. It is not a real ticker,
not downloaded market data, and must not be read as a market record.
Generation uses a fixed seed (42 by default) so every run is reproducible.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_SEED = 42
DEFAULT_DAYS = 1500
START_DATE = "2019-01-02"
START_PRICE = 100.0


def generate_synthetic_ohlcv(
    n_days: int = DEFAULT_DAYS,
    seed: int = DEFAULT_SEED,
    start_date: str = START_DATE,
    start_price: float = START_PRICE,
) -> pd.DataFrame:
    """Generate a synthetic daily OHLCV series with a labelled seed.

    The close follows a geometric Brownian motion style process with a
    slow trend cycle, a weekly seasonal effect, and volatility regimes
    that switch occasionally. Open, high, low, and volume are derived
    around the close so the usual OHLC ordering always holds.

    Args:
        n_days: Number of trading days to generate.
        seed: Random seed. The default seed is 42.
        start_date: First date of the series.
        start_price: Price level on the day before the first row.

    Returns:
        DataFrame with columns date, open, high, low, close, volume.
    """
    if n_days < 60:
        raise ValueError("n_days must be at least 60 to build rolling features")

    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start_date, periods=n_days)
    t = np.arange(n_days)

    # Volatility regimes: a Markov style switch between calm and busy states.
    regime = np.zeros(n_days, dtype=int)
    state = 0
    for i in range(n_days):
        if rng.random() < 0.02:
            state = 1 - state
        regime[i] = state
    daily_vol = np.where(regime == 1, 0.022, 0.010)

    # Slow trend cycle plus a small weekly seasonal effect.
    drift = 0.0004 + 0.0009 * np.sin(2 * np.pi * t / 260.0)
    weekday = np.array([day.weekday() for day in dates])
    seasonal = np.where(weekday == 0, -0.0006, np.where(weekday == 4, 0.0005, 0.0))

    shocks = rng.normal(0.0, 1.0, n_days)
    log_returns = drift + seasonal - 0.5 * daily_vol**2 + daily_vol * shocks
    close = start_price * np.exp(np.cumsum(log_returns))

    prev_close = np.concatenate([[start_price], close[:-1]])
    gap = rng.normal(0.0, 0.003, n_days)
    open_price = prev_close * np.exp(gap)

    intraday_range = np.abs(rng.normal(0.0, daily_vol * 0.7, n_days))
    high = np.maximum(open_price, close) * np.exp(intraday_range)
    low = np.minimum(open_price, close) * np.exp(-intraday_range)

    # Volume rises with volatility and with the size of the daily move.
    base_volume = 1_000_000 * np.where(regime == 1, 1.6, 1.0)
    volume = base_volume * np.exp(
        18.0 * np.abs(log_returns) + rng.normal(0.0, 0.25, n_days)
    )

    frame = pd.DataFrame(
        {
            "date": dates,
            "open": np.round(open_price, 2),
            "high": np.round(high, 2),
            "low": np.round(low, 2),
            "close": np.round(close, 2),
            "volume": np.round(volume).astype(int),
        }
    )
    # Rounding can break ordering by a cent, so enforce it explicitly.
    frame["high"] = frame[["open", "high", "close"]].max(axis=1)
    frame["low"] = frame[["open", "low", "close"]].min(axis=1)
    return frame
