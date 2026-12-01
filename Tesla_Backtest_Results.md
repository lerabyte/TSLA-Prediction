# Tesla stock prediction: measured backtest results

Run date: November 30, 2026. Test period: January 2, 2024–December 31, 2025.

This is a new, reproducible implementation of the method described in the user's script. The supplied NVIDIA PDF did not include source code, model settings, or test dates, so this is not a ticker-only rerun of the NVIDIA experiment. All design choices and the two-percent threshold were fixed before looking at the test results.

## Ready-to-read script

During our 2024–2025 backtest, the model generated 68 buy signals, which resulted in 24 completed trades because we held only one position at a time. Although 50% of those trades were profitable, the average trade lost about 1.00% after estimated trading costs, and the simulated portfolio finished the test period down approximately 27.9%.

## Results

| Metric | Result |
|---|---:|
| Daily buy signals (predicted five-session return > 2%) | 68 |
| Completed, non-overlapping trades | 24 |
| Signals ignored while already holding TSLA | 44 |
| Winning completed trades, after costs | 12 |
| Win rate, after costs | 50.00% |
| Arithmetic mean return per completed trade, after costs | -1.0017% |
| Arithmetic mean return per completed trade, before costs | -0.8035% |
| Compounded portfolio return, after costs | -27.8716% |
| Compounded portfolio return, before costs | -24.3250% |
| $10,000 starting portfolio at test end | $7,212.84 |
| Maximum drawdown, daily closing equity | -60.40% |
| Buy-and-hold TSLA return, same period and assumed costs | 79.47% |
| Buy-and-hold maximum drawdown, daily closing equity | -53.77% |

The model lost money and underperformed buy-and-hold TSLA in this test. Its forecast errors were also slightly worse than predicting no price change. These are outcomes from this specific implementation, period, and execution assumptions; they do not establish that every TSLA prediction model will behave the same way.

## Data and prediction setup

- Yahoo Finance daily OHLCV data for TSLA; S&P 500 (^GSPC), Nasdaq Composite (^IXIC), and VIX (^VIX) for market context. Prices use the vendor's adjustment factor. All source responses and hashes are included.
- Data downloaded from January 2014 through December 2025, with 2014 used as rolling-feature warmup. The test period comprises two complete calendar years; it is not a through-November-2026 test.
- Target: close five TSLA trading sessions ahead divided by the signal-day close, minus one.
- 54 features: trailing returns, lagged returns, price-to-moving-average ratios, volatility, relative volume, volume changes, intraday range/return, overnight gap, market returns, relative performance, correlation, beta, and VIX features.
- Initial training examples: 2015-01-02 to 2021-12-23 (1758 rows). All training outcomes mature before validation begins.
- Validation examples: 2022-01-03 to 2023-12-21 (496 rows). Validation chooses only the number of boosting trees; the other settings were fixed.
- XGBoost selected 21 trees. The final model was then fitted on 2259 pre-test examples whose five-day outcomes were all known by December 29, 2023.
- Test prediction dates: 2024-01-02 to 2025-12-23 (497 predictions), with final outcomes through December 31, 2025. The last five sessions have no fully observable five-day target within this test window, so they cannot generate new trades.
- No test-period parameter search, threshold optimization, or retraining was performed.

## Execution and portfolio assumptions

- Compute signals after the day's observations are available. Enter at the next TSLA trading session's open, avoiding same-close lookahead.
- Exit at the close of the fifth TSLA session after the signal: five market sessions including the entry session.
- A forecast is a close-to-close return; the executed trade is next-open-to-fifth-close and therefore has a different realized return.
- A qualifying forecast is strictly greater than +2%. While a position is open, additional buy signals are recorded but not executed. A signal on the exit date can be executed at the following open.
- Allocate all available equity to one long position, allow fractional shares, and use no leverage. Idle cash earns no interest; taxes are omitted.
- Assume 0.1% total transaction/slippage cost on entry and 0.1% on exit; these are declared modeling assumptions, not observed execution costs.
- Net trade factor = exit close × (1 − 0.001) / [entry open × (1 + 0.001)].
- Portfolio return compounds only completed, non-overlapping trade factors. It does not compound overlapping daily signals as if each used the whole portfolio independently.
- Buy-and-hold enters at the January 2, 2024 open and exits at the December 31, 2025 close, using the same per-side costs.
- The 24 completed trades are a limited sample. Five-day forecast outcomes overlap and are not statistically independent.

## Prediction metrics

| Metric | XGBoost | Predict zero return |
|---|---:|---:|
| Mean absolute error, percentage points | 6.7151 | 6.6279 |
| Root mean squared error, percentage points | 9.0382 | 8.9992 |

Direction accuracy (positive versus non-positive return) was 49.30%. This differs from the win rate on the selected, executed trades.

## Verification

The run checked price validity, sorted unique dates, market-data coverage, feature prefix invariance, label maturity at time-split boundaries, non-overlapping executions, and reconciliation of the daily portfolio with compounded completed-trade returns. An independent calculation from the raw TSLA prices then reconciled all 24 entry/exit pairs and the final return.

## Sources and reproduction

- [Yahoo Finance TSLA history](https://finance.yahoo.com/quote/TSLA/history/)
- [XGBoost Python API](https://xgboost.readthedocs.io/en/stable/python/python_api.html)
- Raw request URLs and SHA-256 hashes: `data/sources.json` and `results/summary.json`.
- Full configuration: `config.json`.
- Exact package versions: `requirements.txt` and `results/summary.json`.

Run `python -m pip install -r requirements.txt`, then `python run_backtest.py`. Cached source responses are used by default. Retaining the bundled data avoids vendor revisions changing the input. Floating-point differences across platforms can affect tree training.

The `results` directory contains every prediction, signal, completed trade, daily equity value, feature importance, and the fitted model. Three charts show portfolio performance, predicted versus actual returns, and the top features. Feature gain describes this fitted model's reliance on an input, not causation or guaranteed predictive value.
