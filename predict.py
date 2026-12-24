"""Forecast the next trading days from the trained model.

Usage:
    python predict.py --days 10

The forecast is recursive and runs on the labelled synthetic series in
data/synthetic-ohlcv.csv. It is an educational illustration on synthetic
data, not financial advice and not a prediction for any real security.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.data import generate_synthetic_ohlcv
from src.model import forecast

ROOT = Path(__file__).resolve().parent


def load_history() -> pd.DataFrame:
    csv_path = ROOT / "data" / "synthetic-ohlcv.csv"
    if csv_path.exists():
        return pd.read_csv(csv_path, parse_dates=["date"])
    return generate_synthetic_ohlcv()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=10,
                        help="forecast horizon in trading days (default 10)")
    args = parser.parse_args()

    model_path = ROOT / "models" / "model.joblib"
    if not model_path.exists():
        raise SystemExit("No trained model found. Run: python train.py")

    model = joblib.load(model_path)
    history = load_history()
    result = forecast(model, history, horizon=args.days)

    print("Synthetic series forecast (seed 42 data). Not financial advice.")
    print(f"Last observed close: {history['close'].iloc[-1]:.2f} "
          f"on {pd.to_datetime(history['date'].iloc[-1]).date()}")
    for row in result.itertuples(index=False):
        print(f"{row.date.date()}  predicted close {row.predicted_close:.2f}  "
              f"predicted log return {row.predicted_log_return:+.4f}")


if __name__ == "__main__":
    main()
