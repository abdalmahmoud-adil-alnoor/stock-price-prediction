"""Chart generation. Every chart states that the data is synthetic."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SYNTHETIC_NOTE = "Synthetic data, seed 42. Not a real ticker."
MODEL_COLOR = "#2563eb"
ACTUAL_COLOR = "#111827"
BASELINE_COLOR = "#9ca3af"
ACCENT_COLOR = "#0e7490"


def _style(ax, title: str, ylabel: str) -> None:
    ax.set_title(f"{title}\n{SYNTHETIC_NOTE}", fontsize=11, loc="left")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)


def save_charts(
    frame: pd.DataFrame,
    predictions: pd.DataFrame,
    importance: pd.DataFrame,
    split_date: pd.Timestamp,
    assets_dir: Path,
) -> list[Path]:
    assets_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. Full synthetic price history with the train and test split.
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(frame["date"], frame["close"], color=ACTUAL_COLOR, linewidth=1.1)
    ax.axvline(split_date, color=MODEL_COLOR, linestyle="--", linewidth=1.2)
    ax.text(split_date, ax.get_ylim()[1], " test period starts", color=MODEL_COLOR,
            va="top", fontsize=9)
    _style(ax, "Synthetic close price history", "Close price")
    fig.tight_layout()
    path = assets_dir / "price-history.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    saved.append(path)

    # 2. Actual against predicted close on the held out test period.
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(predictions["date"], predictions["actual_next_close"],
            color=ACTUAL_COLOR, linewidth=1.2, label="Actual next close")
    ax.plot(predictions["date"], predictions["predicted_next_close"],
            color=MODEL_COLOR, linewidth=1.0, alpha=0.85,
            label="Model predicted next close")
    _style(ax, "Backtest: actual against predicted close (one step ahead)",
           "Close price")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    path = assets_dir / "backtest-actual-vs-predicted.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    saved.append(path)

    # 3. Residuals for the model and the naive baseline.
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(predictions["date"],
            predictions["actual_next_close"] - predictions["predicted_next_close"],
            color=MODEL_COLOR, linewidth=0.9, label="Model error")
    ax.plot(predictions["date"],
            predictions["actual_next_close"] - predictions["naive_next_close"],
            color=BASELINE_COLOR, linewidth=0.9, alpha=0.8,
            label="Naive baseline error")
    ax.axhline(0, color=ACTUAL_COLOR, linewidth=0.8)
    _style(ax, "Backtest errors by day", "Actual minus predicted")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    path = assets_dir / "backtest-errors.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    saved.append(path)

    # 4. Permutation importance on the test period.
    top = importance.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.barh(top["feature"], top["importance"], color=ACCENT_COLOR)
    ax.axvline(0, color=ACTUAL_COLOR, linewidth=0.8)
    _style(ax, "Permutation feature importance (test period)", "")
    ax.set_xlabel("Drop in score when shuffled")
    fig.tight_layout()
    path = assets_dir / "feature-importance.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    saved.append(path)

    return saved
