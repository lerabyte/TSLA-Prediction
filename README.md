# TSLA-Prediction

A Python stock prediction project using XGBoost to forecast Tesla's five-day returns, with feature engineering, chronological evaluation, trading backtests, and visualizations.

The code includes comments matching the video narration and prints dataset previews, training progress, predictions, individual trades, and results.

## Results

Historical test period: **January 2024–December 2025**.

| Metric | Result |
|---|---:|
| Buy signals | 68 |
| Completed trades | 24 |
| Win rate after costs | 50.00% |
| Average net return per trade | -1.00% |
| Compounded net portfolio return | -27.87% |
| Buy-and-hold TSLA return after costs | +79.47% |

This implementation lost money and underperformed buy-and-hold during the test period. These are measured historical results, not a claim of profitable prediction.

![Portfolio comparison](results/portfolio_comparison.png)

## Run locally

Use Python 3.12, the version used for the recorded experiment. Extract the ZIP, open a terminal inside `TSLA-Prediction`, then run:

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Or on macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies and run:

```bash
python -m pip install -r requirements.txt
python run_backtest.py
```

Run from the repository root: paths are based on the current working directory. The included cached daily data preserves the input used for the recorded results. If cached files are removed, the code downloads the same historical date range from Yahoo Finance; vendor revisions may change the results.

## Use in Jupyter

Open a notebook in the repository folder and run:

```python
%run run_backtest.py
```

Display the first rows as a table in another cell:

```python
from IPython.display import display

data = load_frame("TSLA")
data["future_close"] = data["close"].shift(-5)
data["target"] = data["future_close"] / data["close"] - 1

display(data.head().style.format({"target": "{:.2%}"}))
```

Graphs are saved as PNG files. Display one in a notebook with:

```python
from IPython.display import Image, display
display(Image(filename="results/predicted_vs_actual.png"))
```

## How it works

1. Load Tesla OHLCV data plus S&P 500, Nasdaq Composite, and VIX history.
2. Engineer trailing returns, moving-average ratios, volatility, volume, and market-relative features.
3. Set the target to the closing-price return over the next five trading sessions.
4. Train using 2015–2021 examples, select the number of boosting trees on 2022–2023, and refit using pre-2024 examples. Remove labels that extend into the next split.
5. Evaluate the fixed model on 2024–2025 and compare forecast errors with simple baselines.
6. Buy when the forecast exceeds 2%, enter at the next session's open, and exit at the fifth session's close after the signal.

The strategy allocates available equity to one long position at a time, permits fractional shares, uses no leverage, and assumes a 0.1% cost on each side. Idle cash earns no interest. Additional signals while holding a position are not executed. Taxes are omitted.

The forecast target is close-to-close; realized trade returns are next-open-to-fifth-close. Only non-overlapping completed trade returns are compounded.

## Files

| Path | Contents |
|---|---|
| `run_backtest.py` | Complete commented implementation with progress output |
| `requirements.txt` | Package versions used in the recorded run |
| `config.json` | Snapshot of the experiment settings; the code's `CONFIG` is authoritative |
| `data/` | Cached source responses and engineered features/targets |
| `results/summary.json` | Precise metrics and provenance |
| `results/predictions.csv` | Every test prediction and actual target |
| `results/signals.csv` | Qualifying signals and execution flags |
| `results/trades.csv` | Completed trade ledger |
| `results/equity.csv` | Daily strategy and benchmark equity |
| `results/model.ubj` | Fitted XGBoost model |
| `results/*.png` | Portfolio, return-prediction, and feature-importance graphs |
| `Tesla_Backtest_Results.md` | Detailed methodology and recorded results |

CSV return values use decimals: `0.02` means 2%. Changing `config.json` alone does not change the model; edit `CONFIG` in `run_backtest.py`.

## Scope and reproducibility

This is a new implementation of the video's described method; the original NVIDIA source code was unavailable. It evaluates historical dates through December 2025 and does not produce a forecast using today's latest market data. It is an educational experiment, not a trading recommendation.

The code checks price integrity, market-date coverage, feature prefix invariance, split boundaries, overlapping executions, and portfolio reconciliation. The commented version was verified against all 497 original test predictions and the original backtest metrics. Exact results can vary with different inputs or software platforms.

Data source: [Yahoo Finance](https://finance.yahoo.com/quote/TSLA/history/). Model: [XGBoost](https://xgboost.readthedocs.io/). Source URLs and hashes are retained in the data manifest and results summary. Market data is third-party content and remains subject to its provider's terms.

## Upload to GitHub

Create an empty repository named `TSLA-Prediction`. Extract this ZIP and upload the **contents inside** the `TSLA-Prediction` folder, so `README.md` and `run_backtest.py` appear at the repository root. Upload the extracted files, rather than the ZIP itself.
