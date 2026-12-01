"""Reproducible TSLA five-session XGBoost experiment; no test-set tuning.

Usage: python run_backtest.py
Cached Yahoo chart responses in data/ are used by default. Delete them to fetch
the same date range again; later vendor corrections may change the results.
"""
# VIDEO GUIDE: Comments beginning with SCRIPT match the narration.
# SUPPORT comments identify setup, validation, or saving code.
# Functions define the steps; main() runs them in order.
# This file covers the historical backtest and graphs. The narration's
# final forecast using today's latest data is not implemented here.
from __future__ import annotations

import hashlib
import importlib.metadata
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

# SUPPORT: Folders and fixed settings used by the original backtest.
ROOT = Path.cwd()  # Notebook-compatible: __file__ is not defined in notebooks.
DATA = ROOT / "data"
OUT = ROOT / "results"
CONFIG = {
    # SCRIPT: "...so let's predict TSLA instead."
    "symbol": "TSLA",
    # SCRIPT: Give Tesla's movements context using the wider market.
    "context_symbols": ["^GSPC", "^IXIC", "^VIX"],
    "download_start": "2014-01-01",
    "download_end_exclusive": "2026-01-01",
    "train_start": "2015-01-01",
    "validation_start": "2022-01-01",
    "test_start": "2024-01-01",
    "test_end": "2025-12-31",
    # SCRIPT: Predict the percentage change over five trading days.
    "horizon_sessions": 5,
    # SCRIPT: Buy only when the forecast exceeds two percent.
    "threshold": 0.02,
    # SCRIPT: Account for trading costs: 0.1% on entry and on exit.
    "cost_per_side": 0.001,
    "starting_capital": 10000.0,
    "allocation": "All available equity in one long position; fractional shares; no leverage",
    "entry": "Next trading session's open after a qualifying close-of-day signal",
    "exit": "Close of the fifth trading session after the signal",
    "overlap": "Ignore additional signals while a position is open",
    "cash_interest": 0.0,
    "parameters": {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "max_depth": 3,
        "learning_rate": 0.03,
        "min_child_weight": 20,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 10.0,
        "reg_alpha": 0.0,
        "tree_method": "hist",
        "random_state": 42,
        "n_jobs": 2,
    },
    "max_trees": 1500,
    "early_stopping_rounds": 75,
}


# SUPPORT: Print labeled sections and readable DataFrame previews.
def section(title):
    print(f"\n{title}\n", flush=True)


def preview(title, data, rows=5):
    print(f"\n{title}")
    with pd.option_context("display.float_format", "{:.4f}".format):
        print(data.head(rows).to_string())


def percent(value):
    return "N/A" if value is None else f"{value:.2f}%"


# SCRIPT: "The project starts with a dataset where each row represents
# one trading day." Download the daily prices and trading volume.
def download_if_missing():
    DATA.mkdir(exist_ok=True)
    manifests = []
    for symbol in [CONFIG["symbol"], *CONFIG["context_symbols"]]:
        path = DATA / (symbol.replace("^", "INDEX_") + ".json")
        params = urlencode({
            "period1": int(pd.Timestamp(CONFIG["download_start"], tz="UTC").timestamp()),
            "period2": int(pd.Timestamp(CONFIG["download_end_exclusive"], tz="UTC").timestamp()),
            "interval": "1d", "events": "div,splits", "includeAdjustedClose": "true",
        })
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(symbol)}?{params}"
        print(f"Loading {symbol}: {'cached data' if path.exists() else 'downloading daily history'}", flush=True)
        if not path.exists():
            with urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60) as response:
                path.write_bytes(response.read())
        raw = path.read_bytes()
        manifests.append({"symbol": symbol, "url": url, "file": str(path.relative_to(ROOT)),
                          "sha256": hashlib.sha256(raw).hexdigest()})
    return manifests


# SCRIPT: Opening, high, low, closing price, and trading volume.
# SUPPORT: Turn the downloaded response into a dated table and apply
# the vendor's price-adjustment factor before computing returns.
def load_frame(symbol):
    payload = json.loads((DATA / (symbol.replace("^", "INDEX_") + ".json")).read_text())
    assert payload["chart"]["error"] is None
    result = payload["chart"]["result"][0]
    dates = pd.to_datetime(result["timestamp"], unit="s", utc=True)
    dates = dates.tz_convert("America/New_York").normalize().tz_localize(None)
    frame = pd.DataFrame(result["indicators"]["quote"][0], index=dates)
    frame.index.name = "date"
    adj_close = np.asarray(result["indicators"]["adjclose"][0]["adjclose"], dtype=float)
    factor = adj_close / frame["close"].to_numpy()
    frame.loc[:, ["open", "high", "low", "close"]] = frame[["open", "high", "low", "close"]].mul(factor, axis=0)
    frame = frame.sort_index().dropna(subset=["open", "high", "low", "close"])
    assert frame.index.is_unique and frame.index.is_monotonic_increasing
    assert (frame[["open", "high", "low", "close"]] > 0).all().all()
    assert (frame["high"] >= frame[["open", "close"]].max(axis=1) - 1e-7).all()
    assert (frame["low"] <= frame[["open", "close"]].min(axis=1) + 1e-7).all()
    return frame


# SCRIPT: "...we create our features, which are the numerical inputs
# it will use to generate a prediction."
def make_features(frames):
    stock = frames["TSLA"]
    price, volume = stock["close"], stock["volume"]
    ret = price.pct_change(fill_method=None)
    features = {}
    # SCRIPT: Describe how much the stock changed over different periods.
    for window in (1, 2, 5, 10, 20, 60):
        features[f"tsla_return_{window}d"] = price.pct_change(window, fill_method=None)
    # Previous daily returns give the model recent price history.
    for lag in range(1, 6):
        features[f"tsla_daily_return_lag_{lag}"] = ret.shift(lag)
    # SCRIPT: Compare the current price with its recent moving average.
    for window in (5, 10, 20, 50, 200):
        features[f"tsla_price_vs_sma_{window}d"] = price / price.rolling(window).mean() - 1
    # SCRIPT: Volatility measures how much daily returns fluctuate.
    for window in (5, 10, 20, 60):
        features[f"tsla_volatility_{window}d"] = ret.rolling(window).std()
    # SCRIPT: Check whether trading activity is unusually high or low.
    for window in (5, 20):
        features[f"tsla_relative_volume_{window}d"] = volume / volume.rolling(window).mean()
    features["tsla_volume_change_1d"] = volume.pct_change(fill_method=None)
    features["tsla_volume_change_5d"] = volume.pct_change(5, fill_method=None)
    features["tsla_intraday_range"] = (stock["high"] - stock["low"]) / price
    features["tsla_intraday_return"] = price / stock["open"] - 1
    features["tsla_overnight_gap"] = stock["open"] / price.shift(1) - 1
    # SCRIPT: Compare Tesla's performance with the broader market.
    for symbol, prefix in (("^GSPC", "sp500"), ("^IXIC", "nasdaq")):
        other = frames[symbol]["close"].reindex(stock.index)
        market_ret = other.pct_change(fill_method=None)
        for window in (1, 5, 20, 60):
            mret = other.pct_change(window, fill_method=None)
            features[f"{prefix}_return_{window}d"] = mret
            if window != 60:
                features[f"tsla_excess_{prefix}_{window}d"] = price.pct_change(window, fill_method=None) - mret
        features[f"{prefix}_volatility_20d"] = market_ret.rolling(20).std()
        features[f"{prefix}_price_vs_sma_20d"] = other / other.rolling(20).mean() - 1
        features[f"tsla_{prefix}_correlation_60d"] = ret.rolling(60).corr(market_ret)
        features[f"tsla_{prefix}_beta_60d"] = ret.rolling(60).cov(market_ret) / market_ret.rolling(60).var()
    # SCRIPT: Add the VIX to describe expected market volatility.
    vix = frames["^VIX"]["close"].reindex(stock.index)
    features["vix_close"] = vix
    for window in (1, 5, 20):
        features[f"vix_change_{window}d"] = vix.pct_change(window, fill_method=None)
    features["vix_vs_sma_20d"] = vix / vix.rolling(20).mean() - 1
    return pd.DataFrame(features).replace([np.inf, -np.inf], np.nan)


# SCRIPT: Measure prediction error and how often the direction was right.
# MAE/RMSE are reported in percentage points; direction accuracy is a percent.
def prediction_metrics(actual, predicted):
    error = np.asarray(predicted) - np.asarray(actual)
    return {
        "mae_percentage_points": float(np.mean(np.abs(error)) * 100),
        "rmse_percentage_points": float(np.sqrt(np.mean(error ** 2)) * 100),
        "direction_accuracy_pct": float(np.mean((np.asarray(predicted) > 0) == (np.asarray(actual) > 0)) * 100),
    }


# SCRIPT: "...we can run a backtest to explore how its predictions
# might have translated into trading results."
# Forecasts are close-to-close; executed trades enter at the NEXT open.
def simulate(stock, predictions):
    horizon, threshold, cost = (CONFIG[k] for k in ("horizon_sessions", "threshold", "cost_per_side"))
    chosen = []
    last_exit = pd.Timestamp.min
    # SCRIPT: Generate a buy signal when the predicted gain exceeds 2%.
    signals = predictions[predictions["predicted_return"] > threshold].copy()
    signals["executed"] = False
    for signal_date, row in signals.iterrows():
        position = stock.index.get_loc(signal_date)
        entry_date, exit_date = stock.index[position + 1], stock.index[position + horizon]
        assert exit_date <= pd.Timestamp(CONFIG["test_end"])
        # SCRIPT: Account for overlapping signals: hold one position at a time.
        if entry_date <= last_exit:
            continue
        entry_open, exit_close = stock.loc[entry_date, "open"], stock.loc[exit_date, "close"]
        gross_factor = exit_close / entry_open
        # SCRIPT: Subtract the assumed entry and exit costs.
        net_factor = gross_factor * (1 - cost) / (1 + cost)
        chosen.append({
            "signal_date": signal_date, "entry_date": entry_date, "exit_date": exit_date,
            "predicted_return": float(row["predicted_return"]),
            "entry_open": float(entry_open), "exit_close": float(exit_close),
            "gross_return": float(gross_factor - 1), "net_return": float(net_factor - 1),
        })
        signals.loc[signal_date, "executed"] = True
        last_exit = exit_date
        print(
            f"Trade {len(chosen):02d} | signal {signal_date.date()} | "
            f"buy {entry_date.date()} at {entry_open:.2f} | "
            f"sell {exit_date.date()} at {exit_close:.2f} | "
            f"forecast {row['predicted_return'] * 100:+.2f}% | "
            f"net return {(net_factor - 1) * 100:+.2f}%",
            flush=True,
        )
    columns = ["signal_date", "entry_date", "exit_date", "predicted_return", "entry_open", "exit_close", "gross_return", "net_return"]
    trades = pd.DataFrame(chosen, columns=columns)
    if len(trades):
        assert (trades["entry_date"].iloc[1:].to_numpy() > trades["exit_date"].iloc[:-1].to_numpy()).all()
    # SCRIPT: Track portfolio performance as the simulated trades occur.
    # Invest available equity, mark it to market daily, and retain cash otherwise.
    entries = {t["entry_date"]: t for t in chosen}
    cash, shares, pending_exit = CONFIG["starting_capital"], 0.0, None
    curve = []
    period = stock.loc[CONFIG["test_start"]:CONFIG["test_end"]]
    for date, row in period.iterrows():
        if date in entries:
            assert shares == 0 and pending_exit is None
            shares = cash / (row["open"] * (1 + cost))
            cash = 0.0
            pending_exit = entries[date]["exit_date"]
        if date == pending_exit:
            cash = shares * row["close"] * (1 - cost)
            shares, pending_exit = 0.0, None
        curve.append({"date": date, "equity": cash + shares * row["close"], "holding_at_close": shares > 0})
    assert shares == 0
    curve = pd.DataFrame(curve).set_index("date")
    trade_product = float(np.prod(1 + trades["net_return"]))
    assert np.isclose(cash / CONFIG["starting_capital"], trade_product, rtol=1e-12)
    # SCRIPT: Compare the strategy with simply holding Tesla during the test.
    benchmark_shares = CONFIG["starting_capital"] / (period.iloc[0]["open"] * (1 + cost))
    curve["buy_and_hold_equity"] = benchmark_shares * period["close"]
    curve.loc[curve.index[-1], "buy_and_hold_equity"] *= (1 - cost)
    peak = curve["equity"].cummax().clip(lower=CONFIG["starting_capital"])
    benchmark_peak = curve["buy_and_hold_equity"].cummax().clip(lower=CONFIG["starting_capital"])
    stats = {
        "raw_buy_signals": len(signals),
        "completed_trades": len(trades),
        "signals_skipped_while_in_trade": int(len(signals) - len(trades)),
        "winning_trades": int((trades["net_return"] > 0).sum()),
        "win_rate_pct": float((trades["net_return"] > 0).mean() * 100) if len(trades) else None,
        "mean_net_return_per_trade_pct": float(trades["net_return"].mean() * 100) if len(trades) else None,
        "mean_gross_return_per_trade_pct": float(trades["gross_return"].mean() * 100) if len(trades) else None,
        "cumulative_net_return_pct": (trade_product - 1) * 100,
        "cumulative_gross_return_pct": float((np.prod(1 + trades["gross_return"]) - 1) * 100),
        "final_portfolio_value": float(cash),
        "max_drawdown_pct": float((curve["equity"] / peak - 1).min() * 100),
        "buy_and_hold_net_return_pct": float((curve["buy_and_hold_equity"].iloc[-1] / CONFIG["starting_capital"] - 1) * 100),
        "buy_and_hold_max_drawdown_pct": float((curve["buy_and_hold_equity"] / benchmark_peak - 1).min() * 100),
    }
    return stats, trades, signals, curve


# SCRIPT: Show the portfolio, predicted versus actual returns,
# and the features that the fitted model relied on most.
def plot_results(predictions, curve, importance):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                        "axes.spines.right": False, "figure.facecolor": "white"})
    fig, ax = plt.subplots(figsize=(12, 5.7), layout="constrained")
    # SCRIPT: Visualize the strategy against buying and holding Tesla.
    ax.plot(curve.index, curve["equity"], label="Model strategy, after assumed costs", color="#3457d5", lw=2)
    ax.plot(curve.index, curve["buy_and_hold_equity"], label="Buy and hold TSLA, after assumed costs", color="#9298a4", lw=1.6)
    ax.set(title="Tesla backtest · 2024–2025", ylabel="Portfolio value in USD (initial balance: 10,000)")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(alpha=.15)
    fig.savefig(OUT / "portfolio_comparison.png", dpi=180)
    print("Saved graph:", OUT / "portfolio_comparison.png")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(12, 5.7), layout="constrained")
    # SCRIPT: "...plot the predicted and actual five-day returns on the same graph."
    ax.plot(predictions.index, predictions["actual_return"] * 100, color="#adb3bf", alpha=.85, label="Actual five-session return", lw=1)
    ax.plot(predictions.index, predictions["predicted_return"] * 100, color="#3457d5", label="Predicted five-session return", lw=1.4)
    ax.axhline(0, color="#444", lw=.7)
    ax.set(title="Tesla · predictions on unseen dates", ylabel="Five-session close-to-close return (%)")
    ax.legend(frameon=False)
    ax.grid(alpha=.15)
    fig.savefig(OUT / "predicted_vs_actual.png", dpi=180)
    print("Saved graph:", OUT / "predicted_vs_actual.png")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, 7), layout="constrained")
    # SCRIPT: "...show which features contributed most to the model overall."
    top = importance.head(15).iloc[::-1]
    ax.barh(top["feature"], top["normalized_gain"], color="#3457d5")
    ax.set(title="XGBoost · top 15 features", xlabel="Normalized split gain (model reliance, not causation)")
    fig.savefig(OUT / "feature_importance.png", dpi=180)
    print("Saved graph:", OUT / "feature_importance.png")
    plt.close(fig)


# SCRIPT: The complete workflow runs here, from the dataset to the results.
def main():
    section("1. CHOOSE THE STOCK AND TEST SETTINGS")
    print("Stock:", CONFIG["symbol"])
    print("Market context:", ", ".join(CONFIG["context_symbols"]))
    print("Forecast horizon:", CONFIG["horizon_sessions"], "trading sessions")
    print("Test period:", CONFIG["test_start"], "to", CONFIG["test_end"])
    print("Starting portfolio:", f"${CONFIG['starting_capital']:,.2f}")
    OUT.mkdir(exist_ok=True)
    (ROOT / "config.json").write_text(json.dumps(CONFIG, indent=2) + "\n")
    # SCRIPT: Collect Tesla's history and the market-context datasets.
    section("2. DOWNLOAD AND PREVIEW THE DATA")
    sources = download_if_missing()
    frames = {symbol: load_frame(symbol) for symbol in [CONFIG["symbol"], *CONFIG["context_symbols"]]}
    stock = frames["TSLA"]
    for symbol, frame in frames.items():
        print(f"{symbol}: {len(frame):,} rows, {frame.index.min().date()} to {frame.index.max().date()}")
    # This is the raw-data head to show while discussing daily stock data.
    preview("Tesla data.head(): first five trading days", stock[["open", "high", "low", "close", "volume"]])
    print("Missing values in Tesla's loaded price table:")
    print(stock.isna().sum().to_string())
    context = pd.DataFrame({symbol: frames[symbol]["close"].reindex(stock.index)
                            for symbol in CONFIG["context_symbols"]})
    preview("Market context, aligned to Tesla's trading dates", context)
    for symbol in CONFIG["context_symbols"]:
        assert stock.index.difference(frames[symbol].index).empty, f"Missing stock trading dates in {symbol}"
    # SCRIPT: Turn the raw history into useful numerical features.
    section("3. FEATURE ENGINEERING")
    features = make_features(frames)
    print("Number of features:", features.shape[1])
    print("Feature names:", ", ".join(features.columns))
    preview_columns = ["tsla_return_1d", "tsla_return_5d", "tsla_price_vs_sma_20d",
                       "tsla_volatility_20d", "tsla_relative_volume_20d",
                       "sp500_return_5d", "nasdaq_return_5d", "vix_close"]
    preview("features.head(): selected columns after the rolling warmup", features.dropna()[preview_columns])
    # Prefix invariance checks that feature engineering never reads future rows.
    cutoff = pd.Timestamp("2023-06-30")
    prefix = make_features({s: f.loc[:cutoff] for s, f in frames.items()})
    pd.testing.assert_frame_equal(features.loc[:cutoff], prefix)
    print("Passed: adding future rows does not change earlier features.")
    # SCRIPT: "...take the closing price five trading days later, divide it
    # by the closing price on that date, and subtract one."
    section("4. CREATE THE FIVE-DAY TARGET AND SUPERVISED EXAMPLES")
    horizon = CONFIG["horizon_sessions"]
    target = stock["close"].shift(-horizon) / stock["close"] - 1
    target_dates = pd.Series(stock.index, index=stock.index).shift(-horizon)
    # SCRIPT: Every completed example contains the day's inputs and its outcome.
    dataset = features.copy()
    dataset["target"] = target
    dataset["target_date"] = target_dates
    rows_before = len(dataset)
    dataset = dataset.dropna()
    print(f"Complete examples: {len(dataset):,}; dropped warmup/incomplete rows: {rows_before - len(dataset):,}")
    target_preview = pd.DataFrame({
        "close_today": stock["close"],
        "close_in_5_sessions": stock["close"].shift(-horizon),
        "forward_return_pct": target * 100,
        "target_date": target_dates,
    }).loc[dataset.index]
    preview("Target calculation: values known later become training answers", target_preview)
    preview("Supervised examples: selected inputs plus the target", dataset[preview_columns[:3] + ["target", "target_date"]])
    print("Returns are stored as decimals: 0.02 means +2%.")
    assert np.isfinite(dataset[features.columns].to_numpy()).all()
    # SCRIPT: "We'll divide our dataset chronologically..."
    # Purge examples whose five-day outcomes reach into the next period.
    section("5. SPLIT BY TIME AND CHECK FOR LEAKAGE")
    validation_start, test_start, test_end = map(pd.Timestamp, (CONFIG["validation_start"], CONFIG["test_start"], CONFIG["test_end"]))
    train = dataset[(dataset.index >= CONFIG["train_start"]) & (dataset["target_date"] < validation_start)]
    val = dataset[(dataset.index >= validation_start) & (dataset["target_date"] < test_start)]
    final_train = dataset[(dataset.index >= CONFIG["train_start"]) & (dataset["target_date"] < test_start)]
    test = dataset[(dataset.index >= test_start) & (dataset["target_date"] <= test_end)]
    assert train["target_date"].max() < val.index.min()
    assert final_train["target_date"].max() < test.index.min()
    split_preview = pd.DataFrame([
        {"split": name, "rows": len(frame), "first_example": frame.index.min().date(),
         "last_example": frame.index.max().date(), "last_outcome": frame["target_date"].max().date()}
        for name, frame in (("Initial training", train), ("Validation", val),
                            ("Final training", final_train), ("Test", test))
    ])
    preview("Chronological datasets", split_preview, rows=4)
    print("Passed: training outcomes are known before validation/test starts.")
    # SCRIPT: XGBoost adds decision trees that help correct earlier errors.
    section("6. TRAIN XGBOOST")
    print("Model parameters:", CONFIG["parameters"])
    print("Validation RMSE is logged every 25 rounds in decimal-return units.")
    cols = list(features.columns)
    selection_model = XGBRegressor(**CONFIG["parameters"], n_estimators=CONFIG["max_trees"],
                                  early_stopping_rounds=CONFIG["early_stopping_rounds"])
    selection_model.fit(train[cols], train["target"], eval_set=[(val[cols], val["target"])], verbose=25)
    selected_trees = int(selection_model.best_iteration + 1)
    print(f"Selected {selected_trees} trees using validation data only; evaluating the fixed model once.", flush=True)
    model = XGBRegressor(**CONFIG["parameters"], n_estimators=selected_trees)
    print(f"Refitting {selected_trees} trees on {len(final_train):,} pre-test examples...")
    model.fit(final_train[cols], final_train["target"])
    print("Training complete. The model is now fixed for the test period.")
    # SCRIPT: Evaluate forecasts using dates the model has never trained on.
    section("7. MAKE AND EVALUATE TEST PREDICTIONS")
    predicted = model.predict(test[cols])
    predictions = pd.DataFrame({"predicted_return": predicted, "actual_return": test["target"],
                                "target_date": test["target_date"]}, index=test.index)
    forecast_preview = pd.DataFrame({
        "predicted_return_pct": predicted * 100,
        "actual_return_pct": test["target"] * 100,
        "error_percentage_points": (predicted - test["target"]) * 100,
        "target_date": test["target_date"],
    }, index=test.index)
    preview("First ten predictions versus actual outcomes", forecast_preview, rows=10)
    # SCRIPT: Compare prediction errors with the zero-return baseline.
    metric_preview = pd.DataFrame({
        "XGBoost": prediction_metrics(test["target"], predicted),
        "Zero-return baseline": prediction_metrics(test["target"], np.zeros(len(test))),
        "Training-mean baseline": prediction_metrics(test["target"], np.full(len(test), final_train["target"].mean())),
    }).T
    preview("Forecast performance: errors in percentage points, accuracy in percent", metric_preview, rows=3)
    # SCRIPT: Test a rule that buys when the predicted five-day gain exceeds 2%.
    section("8. SIMULATE THE TRADES")
    print("Signal threshold:", percent(CONFIG["threshold"] * 100))
    print("Entry:", CONFIG["entry"])
    print("Exit:", CONFIG["exit"])
    print("Position sizing:", CONFIG["allocation"])
    print("Cost per side:", percent(CONFIG["cost_per_side"] * 100))
    backtest, trades, signals, curve = simulate(stock, predictions)
    # SCRIPT: The paragraph reporting signals, win rate, average return, and total return.
    section("9. BACKTEST RESULTS")
    print("Buy signals:", backtest["raw_buy_signals"])
    print("Completed trades:", backtest["completed_trades"])
    print("Signals skipped while holding a position:", backtest["signals_skipped_while_in_trade"])
    print("Winning trades:", backtest["winning_trades"])
    print("Win rate:", percent(backtest["win_rate_pct"]))
    print("Average net return per trade:", percent(backtest["mean_net_return_per_trade_pct"]))
    print("Compounded net portfolio return:", percent(backtest["cumulative_net_return_pct"]))
    print("Final portfolio value:", f"${backtest['final_portfolio_value']:,.2f}")
    print("Maximum drawdown:", percent(backtest["max_drawdown_pct"]))
    print("Buy-and-hold return after costs:", percent(backtest["buy_and_hold_net_return_pct"]))
    trade_preview = trades.copy()
    for name in ("predicted_return", "gross_return", "net_return"):
        trade_preview[name + "_pct"] = trade_preview.pop(name) * 100
    preview("First ten completed trades: return columns are percentages", trade_preview, rows=10)
    preview("Daily portfolio values", curve)
    stats = {
        "run_at_utc": datetime.now(timezone.utc).isoformat(),
        "implementation": "New implementation of the script's method, not a reproduction of unavailable NVIDIA code",
        "config": CONFIG,
        "sources": sources,
        "package_versions": {p: importlib.metadata.version(p) for p in ("xgboost", "pandas", "numpy", "scikit-learn", "matplotlib")},
        "feature_count": len(cols), "selected_trees": selected_trees,
        "splits": {name: {"rows": len(df), "first_signal_date": str(df.index.min().date()),
                           "last_signal_date": str(df.index.max().date()), "last_target_date": str(df["target_date"].max().date())}
                   for name, df in (("initial_train", train), ("validation", val), ("final_train", final_train), ("test", test))},
        "model_test_metrics": prediction_metrics(test["target"], predicted),
        "zero_return_baseline": prediction_metrics(test["target"], np.zeros(len(test))),
        "training_mean_baseline": prediction_metrics(test["target"], np.full(len(test), final_train["target"].mean())),
        "backtest": backtest,
        "checks": ["Unique, increasing price dates", "Positive prices and valid OHLC ranges", "Complete context dates",
                   "Feature prefix invariance", "Training targets mature before validation/test", "Finite features",
                   "No overlapping executed trades", "No same-close execution", "All positions closed by test end",
                   "Portfolio cash reconciles to product of non-overlapping trade returns"],
    }
    importance = pd.DataFrame({"feature": cols, "normalized_gain": model.feature_importances_}).sort_values("normalized_gain", ascending=False)
    # SCRIPT: Show which features the fitted model relied on most.
    section("10. FEATURE IMPORTANCE AND GRAPHS")
    preview("Top 15 features by normalized split gain", importance, rows=15)
    # SUPPORT: Save the full numerical results and model for reproducibility.
    (OUT / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    dataset.to_csv(DATA / "features_and_targets.csv")
    for name, df in (("predictions", predictions), ("trades", trades), ("signals", signals), ("equity", curve), ("feature_importance", importance)):
        df.to_csv(OUT / f"{name}.csv", index=(name not in ("trades", "feature_importance")))
    model.save_model(OUT / "model.ubj")
    plot_results(predictions, curve, importance)
    section("11. FINISHED")
    print("Results folder:", OUT)
    print("Saved: summary.json, predictions.csv, trades.csv, signals.csv,")
    print("equity.csv, feature_importance.csv, model.ubj, and three PNG graphs.")
    print("This run evaluates historical dates through December 2025;")
    print("it does not generate a forecast from today's latest market data.")


if __name__ == "__main__":
    main()
