"""Train the model, run the backtest, and save every artifact.

Usage:
    python train.py

Outputs:
    data/synthetic-ohlcv.csv   labelled synthetic series, seed 42
    models/model.joblib        trained gradient boosting model
    assets/*.png               charts
    results.json               backtest metrics and run details
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib

from src.charts import save_charts
from src.data import DEFAULT_DAYS, DEFAULT_SEED, generate_synthetic_ohlcv
from src.model import backtest

ROOT = Path(__file__).resolve().parent


def main() -> None:
    frame = generate_synthetic_ohlcv(n_days=DEFAULT_DAYS, seed=DEFAULT_SEED)

    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)
    frame.to_csv(ROOT / "data" / "synthetic-ohlcv.csv", index=False)

    outcome = backtest(frame)
    train, test = outcome["train"], outcome["test"]

    joblib.dump(outcome["model"], ROOT / "models" / "model.joblib")
    charts = save_charts(
        frame=frame,
        predictions=outcome["predictions"],
        importance=outcome["importance"],
        split_date=test["date"].iloc[0],
        assets_dir=ROOT / "assets",
    )

    results = {
        "data": "synthetic OHLCV, not a real ticker",
        "seed": DEFAULT_SEED,
        "rows": int(len(frame)),
        "start_date": str(frame["date"].min().date()),
        "end_date": str(frame["date"].max().date()),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "test_start_date": str(test["date"].min().date()),
        "test_end_date": str(test["date"].max().date()),
        "target": "next trading day log return, rebuilt as next close",
        "metrics": outcome["metrics"],
        "top_features": outcome["importance"].head(8).to_dict(orient="records"),
    }
    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    print(f"Synthetic OHLCV rows: {len(frame)} (seed {DEFAULT_SEED})")
    print(f"Train rows: {len(train)}  Test rows: {len(test)}")
    for name, values in outcome["metrics"].items():
        print(
            f"{name}: MAE={values['mae']:.4f} RMSE={values['rmse']:.4f} "
            f"MAPE={values['mape_percent']:.3f}% "
            f"directional accuracy={values['directional_accuracy']:.3f}"
        )
    print("Charts:", ", ".join(str(path.relative_to(ROOT)) for path in charts))
    print("Saved data/synthetic-ohlcv.csv, models/model.joblib, results.json")


if __name__ == "__main__":
    main()
