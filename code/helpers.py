"""
Shared functions for the SMI volatility project.

Imported by 01_get_data.py, 02_clean.ipynb and the later notebooks, so every
stage uses the same sample dates, folders, estimators and checks.

Contents
  1. Settings: sample dates and project folders
  2. Daily variance estimators: Garman-Klass (1980) and Parkinson (1980)
  3. Data-quality checks on OHLC prices and on the FRED series
  4. Calendar alignment (each market's own calendar as master)
  5. Forecasting: HAR features and target, walk-forward splits, tuning of
     the boosted trees, losses, definitions of calm, high-volatility and
     shock weeks
  6. Diebold-Mariano tests with Newey-West (HAC) standard errors, and the
     regression test of whether a loss difference changes across regimes
  7. LSTM (PyTorch): input sequences, the network, the number of epochs
     chosen by early stopping on the same folds, the average of 5 seeds
  8. Further checks: summary statistics and autocorrelations, aggregated
     return features, Clark-West tests, the model confidence set, and the
     volatility-targeting portfolio
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import ParameterGrid, TimeSeriesSplit
from torch import nn

# ---------------------------------------------------------------
# 1. Settings
# ---------------------------------------------------------------
# Sample dates shared by every stage
SAMPLE_START = "1999-01-01"   # SMI opens are unreliable before 1999
SAMPLE_END = "2026-10-31"     # fixed end (a Saturday): last trading day is 2026-10-30

# Project folders, located from this
# file's own position (code/helpers.py -> project root is one level up),
# so no absolute path is ever written in the code
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
CLEAN_DIR = ROOT / "data" / "clean"
TABLE_DIR = ROOT / "tables"
FIG_DIR = ROOT / "figures"

# One random seed for every model that has a random step
RANDOM_SEED = 42


# ---------------------------------------------------------------
# 2. Daily variance estimators
# ---------------------------------------------------------------
# Garman-Klass daily variance
def garman_klass_var(prices: pd.DataFrame) -> pd.Series:
    """
    Daily Garman-Klass (1980) variance from open, high, low and close:
        var = 0.5 * ln(H/L)^2 - (2*ln2 - 1) * ln(C/O)^2
    Needs a reliable open, because ln(C/O) uses it.
    """
    hl = np.log(prices["High"] / prices["Low"])
    co = np.log(prices["Close"] / prices["Open"])
    return 0.5 * hl**2 - (2 * np.log(2) - 1) * co**2


# Parkinson daily variance
def parkinson_var(prices: pd.DataFrame) -> pd.Series:
    """
    Daily Parkinson (1980) variance from the high and low only:
        var = ln(H/L)^2 / (4 * ln2)
    Used on days where the open is not reliable.
    """
    hl = np.log(prices["High"] / prices["Low"])
    return hl**2 / (4 * np.log(2))


# Choose the estimator day by day
def daily_variance(flagged: pd.DataFrame,
                   parkinson_only: bool = False) -> pd.DataFrame:
    """
    Daily variance and the estimator used each day.
      parkinson_only=False - Garman-Klass on normal days, Parkinson on days
                             whose open is a copy of the previous close
                             (column `copied_open`). Used for the SMI.
      parkinson_only=True  - Parkinson on every day. Used for the S&P 500,
                             whose open is unreliable for long periods.
    Returns two columns: `var_daily` and `estimator` (the name used that day).
    """
    if parkinson_only:
        use_parkinson = pd.Series(True, index=flagged.index)
    else:
        use_parkinson = flagged["copied_open"]
    var = garman_klass_var(flagged).where(~use_parkinson,
                                          parkinson_var(flagged))
    estimator = np.where(use_parkinson, "Parkinson", "Garman-Klass")
    return pd.DataFrame({"var_daily": var, "estimator": estimator},
                        index=flagged.index)


# Daily variance -> annualised volatility
def annualised_vol(var: pd.Series) -> pd.Series:
    """Annualised volatility in % (252 trading days): 100 * sqrt(252 * var).
    Only for reading and plotting; the models use the daily variance."""
    return 100 * np.sqrt(252 * var)


# ---------------------------------------------------------------
# 3. Data-quality checks
# ---------------------------------------------------------------
# Basic checks for any dataset
def basic_checks(df: pd.DataFrame, start: str, end: str) -> pd.Series:
    """
    Basic checks on one raw dataset:
      - duplicate dates and dates out of order (on the whole raw file)
      - missing values in each column and values <= 0 (inside the sample)
    Volume is not checked for <= 0: zero volume is common in old SMI data.
    """
    dates = df.index.to_series()
    out = {
        "duplicate dates": int(df.index.duplicated().sum()),
        "dates out of order": int((dates.diff() < pd.Timedelta(0)).sum()),
    }
    in_sample = df.sort_index().loc[start:end]
    out["rows in sample"] = len(in_sample)
    for col in in_sample.columns:
        out[f"missing: {col}"] = int(in_sample[col].isna().sum())
    values = in_sample.drop(columns=["Volume"], errors="ignore")
    out["values <= 0"] = int((values <= 0).sum().sum())
    return pd.Series(out)


# Flag suspicious days in OHLC data
def flag_problem_days(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Add three True/False columns:
      copied_open  - open equals the previous close (open probably filled in)
      flat_day     - high equals low (no intraday range)
      inconsistent - open or close outside the day's low-high range
    """
    df = prices.copy()
    df["copied_open"] = df["Open"] == df["Close"].shift(1)
    df["flat_day"] = df["High"] == df["Low"]
    df["inconsistent"] = (
        (df[["Open", "Close"]].max(axis=1) > df["High"])
        | (df[["Open", "Close"]].min(axis=1) < df["Low"])
    )
    return df


# Count flagged days per year
def checks_by_year(flagged: pd.DataFrame) -> pd.DataFrame:
    """Number of trading days and of flagged days in each year."""
    table = flagged.groupby(flagged.index.year).agg(
        trading_days=("Close", "size"),
        copied_open=("copied_open", "sum"),
        flat_day=("flat_day", "sum"),
        inconsistent=("inconsistent", "sum"),
    )
    table["copied_open_%"] = (100 * table["copied_open"]
                              / table["trading_days"]).round(1)
    table.index.name = "year"
    return table


# Gaps and implausible values in a FRED series
def check_fred_series(series: pd.Series, us_trading_days: pd.DatetimeIndex,
                      low: float, high: float) -> pd.Series:
    """
    Checks on a daily FRED series (the VIX) inside the sample:
      missing values            - FRED lists the date but has no value
      missing on US trading days - no value although the S&P 500 traded
                                  that day (a real gap, not a holiday)
      longest gap               - most calendar days between two values
      outside plausible range   - values below `low` or above `high`
    """
    available = series.dropna()
    gaps = available.index.to_series().diff().dt.days
    return pd.Series({
        "missing values": int(series.isna().sum()),
        "missing on US trading days": int(
            (~us_trading_days.isin(available.index)).sum()),
        "longest gap (calendar days)": int(gaps.max()),
        "longest gap ends on": gaps.idxmax().date(),
        "outside plausible range": int(((available < low)
                                        | (available > high)).sum()),
    })


# Largest day-to-day moves of a series
def largest_jumps(series: pd.Series, n: int = 5) -> pd.DataFrame:
    """The n largest daily changes in absolute value, as log changes in %."""
    available = series.dropna()
    change = 100 * np.log(available / available.shift(1))
    top = change.abs().sort_values(ascending=False).index[:n]
    return pd.DataFrame({"value": available.loc[top],
                         "previous value": available.shift(1).loc[top],
                         "log change %": change.loc[top].round(1)})


# Days with the widest high-low range
def largest_ranges(flagged: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """The n days with the largest daily range, ln(High/Low) in %."""
    df = flagged.copy()
    df["range_%"] = 100 * np.log(df["High"] / df["Low"])
    cols = ["range_%", "Open", "High", "Low", "Close", "copied_open"]
    return df.sort_values("range_%", ascending=False)[cols].head(n).round(2)


# ---------------------------------------------------------------
# 4. Calendar alignment
# ---------------------------------------------------------------
# Put a series on another calendar
def align_to_calendar(calendar: pd.DatetimeIndex,
                      series: pd.Series) -> pd.DataFrame:
    """
    For each date in `calendar`, take the value of `series` on that date.
    If there is none (US holiday), take the last earlier value: missing
    values are skipped, so the last value is carried forward automatically.
    Returns two columns: `value` and `obs_date`, the date the value was
    observed (kept for the checks).
    """
    obs = series.dropna().rename("value").to_frame()
    obs["obs_date"] = obs.index
    left = pd.DataFrame(index=pd.DatetimeIndex(calendar, name="date"))
    return pd.merge_asof(left, obs, left_index=True, right_index=True)


# ---------------------------------------------------------------
# 5. Forecasting: features, target, walk-forward splits, losses
# ---------------------------------------------------------------
# Forecast horizon shared by all models
HORIZON = 5   # forecast the mean variance of the next 5 trading days


# HAR features and the 5-day-ahead target
def har_dataset(var_daily: pd.Series, horizon: int = HORIZON) -> pd.DataFrame:
    """
    One row per forecast day t (forecast made after the close of day t):
      log_var_1d, log_var_5d, log_var_22d - log of the mean daily variance
          over days t, t-4..t and t-21..t (information known on day t)
      target     - log of the mean daily variance over days t+1..t+horizon
      target_end - date of day t+horizon, when the target is fully known
    Rows without 22 days of history or without a complete target are dropped.
    """
    df = pd.DataFrame(index=var_daily.index)
    df["log_var_1d"] = np.log(var_daily)
    df["log_var_5d"] = np.log(var_daily.rolling(5).mean())
    df["log_var_22d"] = np.log(var_daily.rolling(22).mean())
    # rolling(horizon).mean() on day t+horizon covers days t+1..t+horizon;
    # shift(-horizon) moves that value back to row t
    df["target"] = np.log(var_daily.rolling(horizon).mean().shift(-horizon))
    dates = pd.Series(var_daily.index, index=var_daily.index)
    df["target_end"] = dates.shift(-horizon)
    return df.dropna()


# Number of past days in the expanded feature set
N_LAGS = 22


# Expanded feature set for ridge, LASSO, boosted trees and the LSTM
def lag_features(clean: pd.DataFrame, n_lags: int = N_LAGS) -> pd.DataFrame:
    """
    Expanded feature set, the same for every model except HAR. For forecast
    day t and k = 0 .. n_lags-1 (k = 0 is day t itself):
      log_var_lag{k} - log daily variance of day t-k
      ret_lag{k}     - daily log return of day t-k, ln(Close / previous Close)
      neg_ret_lag{k} - the same return if it is negative, else 0. With both
                       columns a fall can move volatility differently from a
                       rise of the same size (leverage effect).
      log_vix        - log of the VIX on day t, used only by the "+ VIX" models
    Every column uses only information known on day t.
    """
    log_var = np.log(clean["var_daily"])
    ret = np.log(clean["Close"]).diff()
    neg_ret = ret.clip(upper=0)
    columns = {}
    for name, series in [("log_var", log_var), ("ret", ret), ("neg_ret", neg_ret)]:
        for k in range(n_lags):
            columns[f"{name}_lag{k}"] = series.shift(k)
    columns["log_vix"] = np.log(clean["vix"])
    return pd.DataFrame(columns, index=clean.index)


# Expanding-window walk-forward, one test year at a time
def walk_forward_splits(data: pd.DataFrame, first_test_year: int) -> list:
    """
    Expanding-window walk-forward with one test period per calendar year.
    For each year from `first_test_year` to the last year in `data`:
      test  - all forecast days in that year
      train - all earlier forecast days whose target was fully known before
              the first test day (column `target_end`). This removes the last
              rows before the test year, whose 5-day targets overlap it.
    Returns a list of (year, train, test).
    """
    splits = []
    for year in range(first_test_year, data.index.max().year + 1):
        test = data.loc[str(year)]
        train = data[data["target_end"] < test.index[0]]
        splits.append((year, train, test))
    return splits


# Number of cross-validation folds inside each training window
CV_SPLITS = 5


# The time-series cross-validation used for tuning and for s2
def time_series_cv() -> TimeSeriesSplit:
    """
    TimeSeriesSplit inside one training window: the window is cut into
    CV_SPLITS + 1 consecutive blocks, and each block from the second on is
    forecast by a model fitted on all earlier blocks. The HORIZON rows just
    before each validation block are left out of fitting, because their
    5-day targets reach into that block. The same folds tune every model's
    penalty and measure s2.
    """
    return TimeSeriesSplit(n_splits=CV_SPLITS, gap=HORIZON)


# Forecast-error variance from time-series cross-validation
def cv_error_variance(model, X: pd.DataFrame, y: pd.Series) -> float:
    """
    Mean squared forecast error of `model` over the validation blocks of
    time_series_cv() inside one training window. Used as s2 in the bias
    correction exp(forecast + s2/2), with the same rule for every model:
    s2 is measured on data the model has not been fitted on.
    """
    errors = []
    for fit_rows, val_rows in time_series_cv().split(X):
        fitted = clone(model).fit(X.iloc[fit_rows], y.iloc[fit_rows])
        errors.append(y.iloc[val_rows].to_numpy()
                      - fitted.predict(X.iloc[val_rows]))
    return float(np.mean(np.concatenate(errors) ** 2))


# Boosted trees tuned inside one training window, the number of trees read off the cross-validation curve
class TunedBoostedTrees:
    """
    Gradient-boosted trees (scikit-learn's HistGradientBoostingRegressor),
    tuned inside one training window. It is used like GridSearchCV, so that
    walk_forward_forecasts works with it unchanged. fit(X, y):
      1. For each combination of `param_grid` (e.g. max_depth and
         min_samples_leaf), grow trees on each fitting block of
         time_series_cv() and record the validation MSE after every tree,
         averaged over the folds (cv_curve). Trees are added `patience` at a
         time, and growing stops when the average validation MSE has not
         improved over the last `patience` trees, or at `max_trees`.
      2. Keep the combination and the number of trees with the lowest average
         validation MSE. This is early stopping on the same folds, with the
         same 5-day gap, that tune every other model.
      3. Refit that model on the whole window: best_estimator_, with its
         settings in best_params_ and its validation MSE in best_score_.
    scikit-learn's built-in early stopping is switched off: it holds out a
    random 10% of the rows, whose overlapping 5-day targets share days with
    the training rows next to them, so it would stop too late.
    """

    def __init__(self, param_grid: dict, max_trees: int, patience: int,
                 seed: int = RANDOM_SEED):
        self.param_grid = param_grid
        self.max_trees = max_trees
        self.patience = patience
        self.seed = seed

    def _new_model(self, **params) -> HistGradientBoostingRegressor:
        """An unfitted model; no random hold-out, fixed seed."""
        return HistGradientBoostingRegressor(early_stopping=False,
                                             random_state=self.seed, **params)

    def cv_curve(self, X: pd.DataFrame, y: pd.Series, params: dict) -> np.ndarray:
        """
        Average validation MSE over the folds after 1, 2, 3, ... trees, for one
        combination of settings. With patience equal to max_trees, all
        max_trees trees are grown: the full curve, without early stopping.
        """
        folds = list(time_series_cv().split(X))
        # warm_start=True: each new fit() keeps the trees grown so far and adds trees up to max_iter
        models = [self._new_model(warm_start=True, **params) for _ in folds]
        n_trees = 0
        while n_trees < self.max_trees:
            n_trees = min(n_trees + self.patience, self.max_trees)
            fold_curves = []
            for model, (fit_rows, val_rows) in zip(models, folds):
                model.set_params(max_iter=n_trees)
                model.fit(X.iloc[fit_rows], y.iloc[fit_rows])
                y_val = y.iloc[val_rows].to_numpy()
                # staged_predict: the forecasts after 1, 2, ..., n_trees trees
                fold_curves.append([np.mean((y_val - pred) ** 2)
                                    for pred in model.staged_predict(X.iloc[val_rows])])
            curve = np.mean(fold_curves, axis=0)
            if curve.argmin() < n_trees - self.patience:   # no improvement in the last `patience` trees
                break
        return curve

    def fit(self, X: pd.DataFrame, y: pd.Series):
        combinations = list(ParameterGrid(self.param_grid))
        self.cv_curves_ = [self.cv_curve(X, y, params) for params in combinations]
        best = int(np.argmin([curve.min() for curve in self.cv_curves_]))
        n_trees = int(self.cv_curves_[best].argmin()) + 1
        self.best_params_ = {**combinations[best], "n_trees": n_trees}
        self.best_score_ = float(self.cv_curves_[best].min())
        self.best_estimator_ = self._new_model(max_iter=n_trees, **combinations[best])
        self.best_estimator_.fit(X, y)
        return self


# Fit a fresh model in each training window and forecast its test year
def walk_forward_forecasts(make_model, splits: list, features: list):
    """
    For each (year, train, test) in `splits`:
      1. make_model() returns a new, unfitted model. If it is a GridSearchCV,
         a TunedBoostedTrees or a TunedLSTM, fitting it tunes the model with
         time_series_cv() inside the training window, then refits the best
         model on the whole window.
      2. s2 = cv_error_variance of that final model in the training window.
         A TunedLSTM has already measured it on the same folds while it
         chose its number of epochs (cv_s2_), so it is not measured twice.
      3. The final model forecasts the log target of every test day.
    Returns (forecasts, fitted): `forecasts` has columns log_forecast and s2;
    `fitted` maps each test year to the fitted model (or the tuning object).
    """
    forecasts, fitted = [], {}
    for year, train, test in splits:
        X, y = train[features], train["target"]
        model = make_model().fit(X, y)
        # a GridSearchCV keeps the tuned model in best_estimator_; other models are used as they are
        final = getattr(model, "best_estimator_", model)
        # s2: taken from the tuner if it has already measured it on the same folds, else measured here
        s2 = getattr(model, "cv_s2_", None)
        if s2 is None:
            s2 = cv_error_variance(final, X, y)
        forecasts.append(pd.DataFrame(
            {"log_forecast": final.predict(test[features]), "s2": s2}, index=test.index))
        fitted[year] = model
    return pd.concat(forecasts), fitted


# Squared error on the log scale, one value per day
def mse_log(target_log: pd.Series, forecast_log: pd.Series) -> pd.Series:
    """Squared forecast error of log variance; its average is the MSE."""
    return (target_log - forecast_log) ** 2


# QLIKE loss on the variance level, one value per day
def qlike(var_true: pd.Series, var_forecast: pd.Series) -> pd.Series:
    """
    QLIKE loss (Patton, 2011), normalised so that a perfect forecast gives 0:
        L = var_true / var_forecast - log(var_true / var_forecast) - 1
    Under-predicting the variance costs more than over-predicting it.
    """
    ratio = var_true / var_forecast
    return ratio - np.log(ratio) - 1


# Both losses of one model's forecasts, one value per day
def forecast_losses(target_log: pd.Series, forecasts: pd.DataFrame) -> pd.DataFrame:
    """
    MSE (log) and QLIKE on each forecast day, for forecasts from
    walk_forward_forecasts (columns log_forecast and s2). QLIKE uses the
    bias-corrected variance forecast exp(log_forecast + s2 / 2), the same
    rule for every model.
    """
    var_forecast = np.exp(forecasts["log_forecast"] + 0.5 * forecasts["s2"])
    return pd.DataFrame({
        "MSE (log)": mse_log(target_log, forecasts["log_forecast"]),
        "QLIKE": qlike(np.exp(target_log), var_forecast)})


# Fixed definitions of turbulent weeks (set before any ML results)
HIGH_VOL_QUANTILE = 0.80   # high-volatility week: past-22-day volatility in the top 20%
SHOCK_QUANTILE = 0.90      # shock week: rise in volatility to next week in the top 10%


# Classify each test week as high-volatility, shock or calm
def turbulence_flags(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """
    Classify each forecast day t of the test year (it stands for the week
    t+1..t+5 that it forecasts). Thresholds come from the training window.
      high_vol - past-22-day volatility (log_var_22d, known on day t) above
                 the HIGH_VOL_QUANTILE of the training window
      shock    - log change in volatility from this week (t-4..t) to next
                 week (t+1..t+5), 0.5 * (target - log_var_5d), above the
                 SHOCK_QUANTILE of the training window. Known only after
                 t+5: used to group the evaluation, never as a model input.
      calm     - neither high_vol nor shock
    Also returns the two thresholds, which are the same for the whole year.
    """
    vol_change_train = 0.5 * (train["target"] - train["log_var_5d"])
    vol_change_test = 0.5 * (test["target"] - test["log_var_5d"])
    high_vol_threshold = train["log_var_22d"].quantile(HIGH_VOL_QUANTILE)
    shock_threshold = vol_change_train.quantile(SHOCK_QUANTILE)

    high_vol = test["log_var_22d"] > high_vol_threshold
    shock = vol_change_test > shock_threshold
    return pd.DataFrame({"high_vol": high_vol, "shock": shock,
                         "calm": ~high_vol & ~shock,
                         "high_vol_threshold": high_vol_threshold,
                         "shock_threshold": shock_threshold},
                        index=test.index)


# ---------------------------------------------------------------
# 6. Diebold-Mariano tests
# ---------------------------------------------------------------
# Number of Newey-West lags in the Diebold-Mariano tests
DM_LAGS = 22   # one trading month: covers the 5-day overlap (needs >= 4) and loss clustering


# Newey-West long-run variance of a series
def newey_west_variance(x, lags: int) -> float:
    """
    Long-run variance of x (Newey and West, 1987): the variance of x plus
    twice its autocovariances up to `lags`, with Bartlett weights
    1 - k / (lags + 1) that fall linearly to zero, which keeps it positive.
    """
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    n = len(x)
    long_run = x @ x / n
    for k in range(1, lags + 1):
        weight = 1 - k / (lags + 1)
        long_run += 2 * weight * (x[k:] @ x[:-k]) / n
    return float(long_run)


# Diebold-Mariano test of equal forecast accuracy
def diebold_mariano(loss_model: pd.Series, loss_benchmark: pd.Series,
                    lags: int = DM_LAGS) -> dict:
    """
    Diebold-Mariano (1995) test that two forecasts are equally accurate.
    d = loss_model - loss_benchmark on each forecast day, and
        DM = mean(d) / sqrt(newey_west_variance(d, lags) / n),
    approximately standard normal. Negative DM: the model has the lower
    loss. The p-value is two-sided: 2 * (1 - Phi(|DM|)) = erfc(|DM| / sqrt 2).
    Newey-West standard errors, because consecutive 5-day targets overlap
    and losses cluster in turbulent periods.
    """
    assert loss_model.index.equals(loss_benchmark.index)
    d = (loss_model - loss_benchmark).to_numpy()
    stat = d.mean() / math.sqrt(newey_west_variance(d, lags) / len(d))
    return {"DM statistic": stat, "p-value": math.erfc(abs(stat) / math.sqrt(2))}


# Regression test of whether a loss difference changes across regimes
def regime_test(d: pd.Series, high: pd.Series, shock: pd.Series,
                lags: int = DM_LAGS) -> dict:
    """
    OLS regression of the daily loss difference d = loss_model - loss_benchmark
    on two dummies, with calm weeks as the base:
        d_t = a + b_high * HIGH_t + b_shock * SHOCK_t + e_t.
    a is the mean difference on calm days (approximately: a day that is both
    high-volatility and shock has both dummies equal to 1, and the model adds
    the two effects). b_high and b_shock are how much the difference changes
    on high-volatility and shock days; negative b: the model gains relative to
    the benchmark in that regime.
    Newey-West (HAC) covariance of the coefficients, with the same Bartlett
    weights, lags and division by n as newey_west_variance:
        V = (X'X)^-1 (n S) (X'X)^-1,  S = G_0 + sum_k w_k (G_k + G_k'),
        G_k = sum_t u_t u_{t-k}' / n,  u_t = x_t e_t,  w_k = 1 - k / (lags + 1).
    With only the intercept this is exactly the Diebold-Mariano test. Each
    t = coefficient / standard error is approximately standard normal (p =
    erfc(|t| / sqrt 2), two-sided). The joint Wald test of b_high = b_shock = 0,
    W = b' V_b^-1 b, is chi-squared with 2 degrees of freedom: p = exp(-W / 2).
    """
    assert d.index.equals(high.index) and d.index.equals(shock.index)
    y = d.to_numpy(dtype=float)
    X = np.column_stack([np.ones(len(y)), high.to_numpy(dtype=float), shock.to_numpy(dtype=float)])
    n = len(y)
    xtx_inv = np.linalg.inv(X.T @ X)
    coef = xtx_inv @ X.T @ y
    u = X * (y - X @ coef)[:, None]          # x_t * e_t, one row per day
    S = u.T @ u / n
    for k in range(1, lags + 1):
        G = u[k:].T @ u[:-k] / n
        S += (1 - k / (lags + 1)) * (G + G.T)
    V = xtx_inv @ (n * S) @ xtx_inv
    result = {"days": n, "high-vol days": int(X[:, 1].sum()), "shock days": int(X[:, 2].sum())}
    for i, name in enumerate(["a (calm)", "b_high", "b_shock"]):
        t = coef[i] / math.sqrt(V[i, i])
        result.update({name: coef[i], f"t {name}": t, f"p {name}": math.erfc(abs(t) / math.sqrt(2))})
    b = coef[1:]
    wald = float(b @ np.linalg.solve(V[1:, 1:], b))
    result.update({"Wald b_high = b_shock = 0": wald, "p Wald": math.exp(-wald / 2)})
    return result


# ---------------------------------------------------------------
# 7. LSTM
# ---------------------------------------------------------------
# LSTM settings shared by every window (the hidden size is chosen in 03_model.ipynb on the first window)
LSTM_CHANNELS = ["log_var", "ret", "neg_ret"]   # the three daily inputs, named as in lag_features
LSTM_BATCH = 64                                 # days per mini-batch
LSTM_LEARNING_RATE = 0.001                      # Adam's default step size
LSTM_SEEDS = tuple(RANDOM_SEED + i for i in range(5))   # 42 .. 46: five networks, forecasts averaged


# Expanded features (one row per forecast day) -> sequences of 22 days for the LSTM
def lstm_sequences(X: pd.DataFrame) -> np.ndarray:
    """
    The same numbers as the 66 lag features (67 with log_vix), arranged as
    sequences: an array of shape (forecast days, N_LAGS time steps, channels).
    The time steps run from day t-21 (first) to day t (last), so the LSTM
    reads the past in calendar order and ends on the most recent day.
    Channels at each step: log variance, return and negative return of that
    day; in the "+ VIX" version a fourth channel holds the log VIX of day t
    at every step (the VIX enters only through its day-t value, as in ridge).
    """
    steps = []
    for k in range(N_LAGS - 1, -1, -1):          # k = 21 (day t-21) first, k = 0 (day t) last
        step = [X[f"{channel}_lag{k}"].to_numpy() for channel in LSTM_CHANNELS]
        if "log_vix" in X.columns:
            step.append(X["log_vix"].to_numpy())
        steps.append(np.column_stack(step))
    return np.stack(steps, axis=1)


# The network: one LSTM layer, then a linear output from the state after day t
class LSTMNet(nn.Module):
    """
    One LSTM layer (Hochreiter and Schmidhuber, 1997) with `hidden` units
    reads the 22 days one at a time and updates its hidden state after each
    day. A linear layer turns the hidden state after the last day (day t)
    into the forecast of the standardised target.
    """

    def __init__(self, n_channels: int, hidden: int):
        super().__init__()
        self.lstm = nn.LSTM(n_channels, hidden, batch_first=True)
        self.output = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        states, _ = self.lstm(x)                  # hidden state after every time step
        return self.output(states[:, -1]).squeeze(-1)   # forecast from the state after day t


# One network (one seed) trained on one block of data, one epoch at a time
class LSTMRun:
    """
    One LSTM fitted on the sequences `seq` and log targets `target`:
      - Inputs are standardised with one mean and one standard deviation per
        channel, computed on `seq` only (the fitting data). The target is
        standardised the same way; forecasts are converted back to log variance.
      - `seed` fixes the starting weights and the order of the mini-batches.
      - train_epoch() passes once through the data in random mini-batches of
        LSTM_BATCH days; after each mini-batch, Adam (Kingma and Ba, 2015)
        moves the weights a small step to reduce the mean squared error.
    """

    def __init__(self, seq: np.ndarray, target: np.ndarray, hidden: int, seed: int,
                 learning_rate: float = LSTM_LEARNING_RATE):
        n_channels = seq.shape[2]
        self.x_mean = seq.reshape(-1, n_channels).mean(axis=0)
        self.x_sd = seq.reshape(-1, n_channels).std(axis=0)
        self.y_mean, self.y_sd = target.mean(), target.std()
        self.x = self._inputs(seq)
        self.y = torch.tensor((target - self.y_mean) / self.y_sd, dtype=torch.float32)
        torch.manual_seed(seed)                                # starting weights
        self.net = LSTMNet(n_channels, hidden)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=learning_rate)
        self.shuffle = torch.Generator().manual_seed(seed)    # order of the mini-batches

    def _inputs(self, seq: np.ndarray) -> torch.Tensor:
        """Standardise with the fitting data's means and sds; 32-bit numbers for PyTorch."""
        return torch.tensor((seq - self.x_mean) / self.x_sd, dtype=torch.float32)

    def train_epoch(self):
        order = torch.randperm(len(self.y), generator=self.shuffle)
        for start in range(0, len(order), LSTM_BATCH):
            rows = order[start:start + LSTM_BATCH]
            self.optimizer.zero_grad()                 # clear the gradients of the previous step
            loss = torch.mean((self.net(self.x[rows]) - self.y[rows]) ** 2)
            loss.backward()                            # gradient of the loss for every weight
            self.optimizer.step()                      # one Adam step

    def predict(self, seq: np.ndarray) -> np.ndarray:
        with torch.no_grad():                          # forecasting only: no gradients needed
            z = self.net(self._inputs(seq)).numpy()
        return z * self.y_sd + self.y_mean             # back to log variance


# The final LSTM: one network per seed, each trained for n_epochs, forecasts averaged
class LSTMEnsemble(BaseEstimator):
    """
    One LSTMRun per seed in `seeds`, each trained for `n_epochs` epochs on
    the same data; the forecast is the average of their forecasts. Averaging
    over seeds removes most of the noise that comes from the random starting
    weights and mini-batch order. A scikit-learn estimator (fit, predict,
    clone), so cv_error_variance works with it.
    """

    def __init__(self, hidden: int, n_epochs: int,
                 learning_rate: float = LSTM_LEARNING_RATE, seeds: tuple = LSTM_SEEDS):
        self.hidden = hidden
        self.n_epochs = n_epochs
        self.learning_rate = learning_rate
        self.seeds = seeds

    def fit(self, X: pd.DataFrame, y: pd.Series):
        seq, target = lstm_sequences(X), np.asarray(y, dtype=float)
        self.runs_ = [LSTMRun(seq, target, self.hidden, seed, self.learning_rate)
                      for seed in self.seeds]
        for _ in range(self.n_epochs):
            for run in self.runs_:
                run.train_epoch()
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        seq = lstm_sequences(X)
        return np.mean([run.predict(seq) for run in self.runs_], axis=0)


# The LSTM tuned inside one training window: the number of epochs read off the cross-validation curve
class TunedLSTM:
    """
    The LSTM ensemble with its number of epochs chosen by early stopping
    inside one training window. Used like GridSearchCV, so that
    walk_forward_forecasts works with it. fit(X, y):
      1. On each fold of time_series_cv() (same folds and 5-day gap as every
         other model), train one LSTMRun per seed on the fitting block, one
         epoch at a time. After each epoch, forecast the validation block with
         the average over the seeds and record the mean squared error over all
         validation days of all folds (cv_curve_).
      2. Stop when that error has not improved for `patience` epochs, or at
         max_epochs.
      3. n_epochs = the epoch with the lowest validation error. That lowest
         error is cv_s2_, the s2 of the bias correction: it is exactly
         cv_error_variance of the final model (same folds, same seeds, same
         number of epochs), measured here so the 25 fold networks are not
         trained twice.
      4. Refit the ensemble on the whole window for n_epochs epochs:
         best_estimator_, with n_epochs and the number of epochs run in
         best_params_.
    """

    def __init__(self, hidden: int, max_epochs: int, patience: int,
                 learning_rate: float = LSTM_LEARNING_RATE, seeds: tuple = LSTM_SEEDS):
        self.hidden = hidden
        self.max_epochs = max_epochs
        self.patience = patience
        self.learning_rate = learning_rate
        self.seeds = seeds

    def cv_curve(self, X: pd.DataFrame, y: pd.Series) -> np.ndarray:
        """Validation MSE of the seed-averaged forecast after 1, 2, 3, ... epochs."""
        seq, target = lstm_sequences(X), np.asarray(y, dtype=float)
        folds = list(time_series_cv().split(X))
        fold_runs = [[LSTMRun(seq[fit_rows], target[fit_rows], self.hidden, seed, self.learning_rate)
                      for seed in self.seeds]
                     for fit_rows, _ in folds]
        curve = []
        while len(curve) < self.max_epochs:
            errors = []
            for runs, (_, val_rows) in zip(fold_runs, folds):
                for run in runs:
                    run.train_epoch()
                forecast = np.mean([run.predict(seq[val_rows]) for run in runs], axis=0)
                errors.append(target[val_rows] - forecast)
            curve.append(float(np.mean(np.concatenate(errors) ** 2)))
            if len(curve) - 1 - int(np.argmin(curve)) >= self.patience:   # no improvement in the last `patience` epochs
                break
        return np.array(curve)

    def fit(self, X: pd.DataFrame, y: pd.Series):
        self.cv_curve_ = self.cv_curve(X, y)
        n_epochs = int(np.argmin(self.cv_curve_)) + 1
        self.best_params_ = {"n_epochs": n_epochs, "epochs run": len(self.cv_curve_)}
        self.cv_s2_ = float(self.cv_curve_.min())
        self.best_estimator_ = LSTMEnsemble(self.hidden, n_epochs,
                                            self.learning_rate, self.seeds).fit(X, y)
        return self


# ---------------------------------------------------------------
# 8. Further checks
# ---------------------------------------------------------------
# Autocorrelations of a series at several lags
def autocorrelations(x: pd.Series, lags) -> pd.Series:
    """Sample autocorrelation of x at each lag in `lags` (pandas autocorr)."""
    x = pd.Series(x).dropna()
    return pd.Series({k: x.autocorr(k) for k in lags}, name=x.name)


# Summary statistics of several series, one row per series
def summary_statistics(series: dict) -> pd.DataFrame:
    """
    For each named series: number of observations, mean, standard deviation,
    skewness, excess kurtosis, minimum, maximum and the autocorrelations at
    lags 1, 5 and 22 (one day, one week, one month).
    """
    rows = {}
    for name, x in series.items():
        x = pd.Series(x).dropna()
        rows[name] = {"obs": len(x), "mean": x.mean(), "sd": x.std(),
                      "skewness": x.skew(), "excess kurtosis": x.kurt(),
                      "min": x.min(), "max": x.max(),
                      **{f"AC({k})": x.autocorr(k) for k in (1, 5, 22)}}
    return pd.DataFrame(rows).T


# Aggregated return features: the HAR windows (1, 5, 22 days) applied to returns
def aggregated_return_features(clean: pd.DataFrame) -> pd.DataFrame:
    """
    Past returns summarised over HAR's three windows, for forecast day t:
      ret_1d, ret_5d, ret_22d          - sum of the daily log returns over
                                         days t, t-4..t and t-21..t
      neg_ret_1d, neg_ret_5d, neg_ret_22d - the same sums of the negative
                                         parts min(r, 0)
    With HAR's three variance averages (log_var_1d, _5d, _22d) they carry the
    information of the 66 lag features in nine summary numbers, a form that
    trees can use with a single split. Every column uses only days up to t.
    """
    ret = np.log(clean["Close"]).diff()
    neg_ret = ret.clip(upper=0)
    columns = {}
    for name, series in [("ret", ret), ("neg_ret", neg_ret)]:
        for k in (1, 5, 22):
            columns[f"{name}_{k}d"] = series.rolling(k).sum()
    return pd.DataFrame(columns, index=clean.index)


# Clark-West test for nested models
def clark_west(target: pd.Series, forecast_small: pd.Series, forecast_large: pd.Series,
               lags: int = DM_LAGS) -> dict:
    """
    Clark and West (2007) test of equal MSE when the small model is nested in
    the large one. Under the null hypothesis the extra parameters of the large
    model are zero, but estimating them adds noise to its forecasts, so the
    plain MSE difference is biased against the large model and the
    Diebold-Mariano test is too conservative. The adjusted loss difference
        f_t = e_small^2 - [e_large^2 - (forecast_small - forecast_large)^2]
    removes that noise term. CW = mean(f) / sqrt(newey_west_variance(f) / n);
    the test is one-sided (the large model is better if CW is large), so
    p = 1 - Phi(CW) = erfc(CW / sqrt 2) / 2. On the log scale (MSE (log)).
    """
    assert target.index.equals(forecast_small.index) and target.index.equals(forecast_large.index)
    e_small = (target - forecast_small).to_numpy()
    e_large = (target - forecast_large).to_numpy()
    gap = (forecast_small - forecast_large).to_numpy()
    f = e_small ** 2 - (e_large ** 2 - gap ** 2)
    stat = f.mean() / math.sqrt(newey_west_variance(f, lags) / len(f))
    return {"CW statistic": stat, "p-value (one-sided)": 0.5 * math.erfc(stat / math.sqrt(2))}


# Circular block bootstrap: the rows of one resample
def circular_block_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """n row numbers made of blocks of `block` consecutive days, each block
    starting at a random day and wrapping around the end of the sample. Blocks
    keep the overlap of the 5-day targets and the clustering of losses."""
    starts = rng.integers(0, n, size=math.ceil(n / block))
    return ((starts[:, None] + np.arange(block)) % n).ravel()[:n]


# Model confidence set
def model_confidence_set(losses: pd.DataFrame, block: int = DM_LAGS, n_boot: int = 5000,
                         seed: int = RANDOM_SEED) -> pd.DataFrame:
    """
    Model confidence set of Hansen, Lunde and Nason (2011), T_max version.
    `losses` has one column per model and one row per forecast day. Starting
    from all models, each step tests whether every remaining model has the
    same expected loss: for model i, d_i = its mean loss minus the average of
    the remaining models' mean losses, t_i = d_i / its bootstrap standard
    error, T_max = max_i t_i, and the p-value is the share of bootstrap
    resamples (circular blocks of `block` days, recentred) whose T_max is at
    least as large. The model with the largest t_i is then removed. A model's
    MCS p-value is the largest p-value of the tests up to and including its
    removal; the last model gets 1. The models with an MCS p-value of at least
    alpha form the set that contains the best model with probability 1 - alpha.
    Every resample uses the same rows for all models, and the seed is fixed.
    Returns one row per model: MCS p-value and the step at which it left.
    """
    L = losses.to_numpy(dtype=float)
    n, m = L.shape
    rng = np.random.default_rng(seed)
    boot_means = np.empty((n_boot, m))
    for b in range(n_boot):
        boot_means[b] = L[circular_block_indices(n, block, rng)].mean(axis=0)
    means = L.mean(axis=0)

    alive, p_running, rows = list(range(m)), 0.0, {}
    for step in range(1, m):
        a = np.array(alive)
        d = means[a] - means[a].mean()
        d_boot = boot_means[:, a] - boot_means[:, a].mean(axis=1, keepdims=True) - d   # recentred
        se = np.sqrt((d_boot ** 2).mean(axis=0))
        t = d / se
        p = float(((d_boot / se).max(axis=1) >= t.max()).mean())
        p_running = max(p_running, p)
        worst = int(a[np.argmax(t)])
        rows[losses.columns[worst]] = {"MCS p-value": p_running, "eliminated at step": step}
        alive.remove(worst)
    rows[losses.columns[alive[0]]] = {"MCS p-value": 1.0, "eliminated at step": m}
    return pd.DataFrame(rows).T.loc[list(losses.columns)]


# Volatility targeting: the daily return of a portfolio scaled by a variance forecast
def volatility_targeting(next_return: pd.Series, var_forecast: pd.Series,
                         target_vol: float = 0.10, max_weight: float = 2.0) -> pd.DataFrame:
    """
    On forecast day t the portfolio holds the index with weight
        w_t = min(target daily volatility / sqrt(var_forecast_t), max_weight)
    and the rest in cash at zero return, so its return on day t+1 is
    w_t * next_return_t. var_forecast is the bias-corrected daily variance
    forecast for the next five days; target_vol is annualised (252 days).
    A forecast that is too high lowers the weight before a calm day, one
    that is too low raises it before a turbulent day, so better forecasts give
    a portfolio whose volatility is steadier over time. No transaction costs.
    """
    weight = np.minimum(target_vol / math.sqrt(252) / np.sqrt(var_forecast), max_weight)
    return pd.DataFrame({"weight": weight, "return": weight * next_return})


# Performance of a daily return series
def portfolio_statistics(returns: pd.Series, weight: pd.Series = None) -> dict:
    """
    Annualised mean and volatility (252 days), their ratio, maximum drawdown,
    and the standard deviation over time of the 63-day (three-month) rolling
    annualised volatility, the volatility of volatility: the smaller it is, the
    closer the portfolio stays to a constant risk. With `weight`, also the
    average weight and the average daily turnover, mean |w_t - w_t-1|.
    """
    wealth = (1 + returns).cumprod()
    rolling_vol = returns.rolling(63).std() * math.sqrt(252)
    out = {"mean return (%)": 100 * 252 * returns.mean(),
           "volatility (%)": 100 * math.sqrt(252) * returns.std(),
           "return / volatility": math.sqrt(252) * returns.mean() / returns.std(),
           "max drawdown (%)": 100 * (wealth / wealth.cummax() - 1).min(),
           "sd of 3-month volatility (%)": 100 * rolling_vol.std()}
    if weight is not None:
        out["mean weight"] = weight.mean()
        out["turnover per day"] = weight.diff().abs().mean()
    return out
