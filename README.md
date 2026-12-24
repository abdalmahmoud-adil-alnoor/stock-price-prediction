# Stock Price Prediction

A small machine learning project that forecasts the next trading day close from daily OHLCV data, evaluated with an honest chronological backtest against simple baselines.

> **Important:** the data in this project is fully synthetic, generated in code with seed 42. It is not a real ticker, not downloaded market data, and not financial advice. Nothing here is a recommendation to buy, sell, or hold any security.

## What this project does

1. Generates a reproducible synthetic daily OHLCV series of 1,500 trading days, from 2 January 2019 to 1 October 2024, using seed 42.
2. Builds technical features from past data only, with no lookahead.
3. Trains a gradient boosting model to predict the next trading day log return, then rebuilds the predicted close from the current close.
4. Backtests one step ahead on the most recent 20 percent of the data and compares the model with two baselines.
5. Saves charts, metrics, the trained model, and a recursive forecast script.

## Data

The synthetic series is created in `src/data.py`. The close follows a geometric Brownian motion style process with a slow trend cycle, a small weekly seasonal effect, and volatility regimes that switch between calm and busy states. Open, high, low, and volume are derived around the close so the usual OHLC ordering always holds, and volume rises when volatility and daily moves are larger.

The generated file is saved to `data/synthetic-ohlcv.csv` when training runs. Because the seed is fixed at 42, every run produces exactly the same series and the same results.

## Features

Features are built in `src/features.py`. Every feature on a row uses only that row and earlier rows:

- Recent log returns at lags of 1, 2, 3, 5, and 10 days
- Rolling mean and rolling standard deviation of returns over 5, 10, and 20 days
- Distance of the close from its 5, 20, and 50 day simple moving averages
- RSI over 14 days
- MACD as a ratio to the close
- Bollinger band position over 20 days
- Daily range ratio and overnight gap ratio
- Volume change and volume relative to its 20 day mean
- Day of the week

The target is the next trading day log return. Predicting the return rather than the price level keeps the model from simply memorising the price scale.

## Model and backtest design

The model is a regularised `HistGradientBoostingRegressor` from scikit-learn. Daily returns are mostly noise, so the model is kept shallow with strong regularisation to reduce memorising the training period.

The split is chronological, never shuffled. After dropping rows with incomplete rolling windows, there are 1,450 supervised rows: 1,160 for training and 290 for testing. Test feature rows run from 22 August 2023 to 30 September 2024, each predicting the following trading day close, through 1 October 2024.

Two baselines are scored on exactly the same test days:

- **Naive persistence:** tomorrow close equals today close.
- **5 day moving average:** tomorrow close equals the mean of the last 5 closes.

## Results

| Method | MAE | RMSE | MAPE | Directional accuracy |
| --- | ---: | ---: | ---: | ---: |
| Gradient boosting model | 0.3692 | 0.4766 | 0.901% | 51.7% |
| Naive persistence baseline | 0.3671 | 0.4723 | 0.895% | 0.7% |
| 5 day moving average baseline | 0.5336 | 0.6703 | 1.291% | 49.0% |

MAE and RMSE are in price units on the synthetic series. Directional accuracy is the share of test days where the predicted direction of movement matches the actual direction. The naive baseline predicts no movement at all, so it is only counted correct on the rare days the close is unchanged, which is why its directional accuracy is near zero. It is still the baseline to beat on MAE and RMSE.

The honest reading of these numbers: **the model does not beat the naive baseline on MAE or RMSE** on this synthetic test period, although it is close, it clearly beats the moving average baseline, and its directional accuracy of 51.7% is slightly above a coin flip. That is a realistic outcome for daily price forecasting, where most of the daily move is noise. The value of the project is the clean pipeline, the leakage free features, and the fair comparison, not a claim of market beating performance.

Full metrics are saved to `results.json` on every training run.

![Backtest actual against predicted close](backtest-actual-vs-predicted.png)

The most useful feature on the test period was the distance of the close from its 5 day moving average, followed by the most recent return and the 10 day rolling mean return. Several features had near zero or slightly negative importance, which is expected when the signal is weak.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train.py
```

Training regenerates the synthetic data, trains the model, runs the backtest, and writes the charts to `assets/`, the model to `models/model.joblib`, and the metrics to `results.json`.

Forecast the next 10 trading days with the trained model:

```bash
python predict.py --days 10
```

Example output from the current trained model:

```text
Synthetic series forecast (seed 42 data). Not financial advice.
Last observed close: 44.04 on 2024-10-01
2024-10-02  predicted close 44.02  predicted log return -0.0003
2024-10-03  predicted close 43.99  predicted log return -0.0009
2024-10-04  predicted close 43.99  predicted log return +0.0000
2024-10-07  predicted close 43.97  predicted log return -0.0004
2024-10-08  predicted close 43.95  predicted log return -0.0004
2024-10-09  predicted close 43.93  predicted log return -0.0004
2024-10-10  predicted close 43.92  predicted log return -0.0004
2024-10-11  predicted close 43.90  predicted log return -0.0004
2024-10-14  predicted close 43.88  predicted log return -0.0004
2024-10-15  predicted close 43.87  predicted log return -0.0002
```

The forecast is recursive: each predicted close becomes a new row so features for the next step can be rebuilt. Uncertainty grows with the horizon, and the small predicted moves reflect how weak the daily signal is.

Run the tests:

```bash
python -m pytest -q
```

All 15 tests pass. They cover seed reproducibility, OHLC ordering, feature leakage, metric correctness, the chronological split, the backtest, and the forecast horizon.

## Project layout

```text
stock-price-prediction/
  train.py            train, backtest, save charts and metrics
  predict.py          recursive forecast from the trained model
  requirements.txt    Python dependencies
  results.json        backtest metrics from the latest run
  src/data.py         synthetic OHLCV generation, seed 42
  src/features.py     leakage free feature engineering
  src/model.py        model, chronological backtest, forecasting
  src/metrics.py      MAE, RMSE, MAPE, directional accuracy
  src/charts.py       chart generation
  data/               generated synthetic CSV
  models/             trained model file
  assets/             chart images used in this README
  tests/              pytest test suite
```

## Limitations

- The data is synthetic, so results say nothing about any real market or security.
- A single chronological split is used. A walk forward evaluation with several folds would give a stronger estimate.
- Transaction costs, slippage, and trading rules are out of scope. This is a forecasting exercise, not a trading strategy, and no profitability claim is made.
- The recursive forecast feeds predictions back as inputs, so errors compound over longer horizons.

## License

MIT. See `LICENSE`.

Built by Abdalmahmoud Adil Alnoor Suliman.

## Portfolio

Project page: [Stock Price Prediction by Abdalmahmoud Adil Alnoor Suliman](https://abdalmahmoud-adil.pages.dev/en/projects/stock-price-prediction/) · [Arabic project page](https://abdalmahmoud-adil.pages.dev/ar/projects/stock-price-prediction/) · [Portfolio](https://abdalmahmoud-adil.pages.dev/en/)
