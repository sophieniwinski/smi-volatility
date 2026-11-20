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
  6. Diebold-Mariano tests with Newey-West (HAC) standard errors

Code drafted with Claude Code (Anthropic); declared in the paper's tools appendix.
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import ParameterGrid, TimeSeriesSplit

# ---------------------------------------------------------------
# 1. Settings
# ---------------------------------------------------------------
# Drafted with Claude Code (Anthropic): sample dates shared by every stage
SAMPLE_START = "1999-01-01"   # SMI opens are unreliable before 1999
SAMPLE_END = "2026-10-31"     # fixed end (a Saturday): last trading day is 2026-10-30

# Drafted with Claude Code (Anthropic): project folders, located from this
# file's own position (code/helpers.py -> project root is one level up),
# so no absolute path is ever written in the code
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
CLEAN_DIR = ROOT / "data" / "clean"
TABLE_DIR = ROOT / "tables"
FIG_DIR = ROOT / "figures"

# Drafted with Claude Code (Anthropic): one random seed for every model that has a random step
RANDOM_SEED = 42


# ---------------------------------------------------------------
# 2. Daily variance estimators
# ---------------------------------------------------------------
# Drafted with Claude Code (Anthropic): Garman-Klass daily variance
def garman_klass_var(prices: pd.DataFrame) -> pd.Series:
    """
    Daily Garman-Klass (1980) variance from open, high, low and close:
        var = 0.5 * ln(H/L)^2 - (2*ln2 - 1) * ln(C/O)^2
    Needs a reliable open, because ln(C/O) uses it.
    """
    hl = np.log(prices["High"] / prices["Low"])
    co = np.log(prices["Close"] / prices["Open"])
    return 0.5 * hl**2 - (2 * np.log(2) - 1) * co**2


# Drafted with Claude Code (Anthropic): Parkinson daily variance
def parkinson_var(prices: pd.DataFrame) -> pd.Series:
    """
    Daily Parkinson (1980) variance from the high and low only:
        var = ln(H/L)^2 / (4 * ln2)
    Used on days where the open is not reliable.
    """
    hl = np.log(prices["High"] / prices["Low"])
    return hl**2 / (4 * np.log(2))


# Drafted with Claude Code (Anthropic): choose the estimator day by day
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


# Drafted with Claude Code (Anthropic): daily variance -> annualised volatility
def annualised_vol(var: pd.Series) -> pd.Series:
    """Annualised volatility in % (252 trading days): 100 * sqrt(252 * var).
    Only for reading and plotting; the models use the daily variance."""
    return 100 * np.sqrt(252 * var)


# ---------------------------------------------------------------
# 3. Data-quality checks
# ---------------------------------------------------------------
# Drafted with Claude Code (Anthropic): basic checks for any dataset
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


# Drafted with Claude Code (Anthropic): flag suspicious days in OHLC data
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


# Drafted with Claude Code (Anthropic): count flagged days per year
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


# Drafted with Claude Code (Anthropic): gaps and implausible values in a FRED series
def check_fred_series(series: pd.Series, us_trading_days: pd.DatetimeIndex,
                      low: float, high: float) -> pd.Series:
    """
    Checks on a daily FRED series (VIX or CHF per USD) inside the sample:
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


# Drafted with Claude Code (Anthropic): largest day-to-day moves of a series
def largest_jumps(series: pd.Series, n: int = 5) -> pd.DataFrame:
    """The n largest daily changes in absolute value, as log changes in %."""
    available = series.dropna()
    change = 100 * np.log(available / available.shift(1))
    top = change.abs().sort_values(ascending=False).index[:n]
    return pd.DataFrame({"value": available.loc[top],
                         "previous value": available.shift(1).loc[top],
                         "log change %": change.loc[top].round(1)})


# Drafted with Claude Code (Anthropic): days with the widest high-low range
def largest_ranges(flagged: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """The n days with the largest daily range, ln(High/Low) in %."""
    df = flagged.copy()
    df["range_%"] = 100 * np.log(df["High"] / df["Low"])
    cols = ["range_%", "Open", "High", "Low", "Close", "copied_open"]
    return df.sort_values("range_%", ascending=False)[cols].head(n).round(2)


# ---------------------------------------------------------------
# 4. Calendar alignment
# ---------------------------------------------------------------
# Drafted with Claude Code (Anthropic): put a series on another calendar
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
# Drafted with Claude Code (Anthropic): forecast horizon shared by all models
HORIZON = 5   # forecast the mean variance of the next 5 trading days


# Drafted with Claude Code (Anthropic): HAR features and the 5-day-ahead target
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


# Drafted with Claude Code (Anthropic): number of past days in the expanded feature set
N_LAGS = 22


# Drafted with Claude Code (Anthropic): expanded feature set for ridge, LASSO, boosted trees and the LSTM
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


# Drafted with Claude Code (Anthropic): expanding-window walk-forward, one test year at a time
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


# Drafted with Claude Code (Anthropic): number of cross-validation folds inside each training window
CV_SPLITS = 5


# Drafted with Claude Code (Anthropic): the time-series cross-validation used for tuning and for s2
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


# Drafted with Claude Code (Anthropic): forecast-error variance from time-series cross-validation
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


# Drafted with Claude Code (Anthropic): boosted trees tuned inside one training window, the number of trees read off the cross-validation curve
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


# Drafted with Claude Code (Anthropic): fit a fresh model in each training window and forecast its test year
def walk_forward_forecasts(make_model, splits: list, features: list):
    """
    For each (year, train, test) in `splits`:
      1. make_model() returns a new, unfitted model. If it is a GridSearchCV
         or a TunedBoostedTrees, fitting it tunes the model with
         time_series_cv() inside the training window, then refits the best
         model on the whole window.
      2. s2 = cv_error_variance of that final model in the training window.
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
        forecasts.append(pd.DataFrame(
            {"log_forecast": final.predict(test[features]),
             "s2": cv_error_variance(final, X, y)}, index=test.index))
        fitted[year] = model
    return pd.concat(forecasts), fitted


# Drafted with Claude Code (Anthropic): squared error on the log scale, one value per day
def mse_log(target_log: pd.Series, forecast_log: pd.Series) -> pd.Series:
    """Squared forecast error of log variance; its average is the MSE."""
    return (target_log - forecast_log) ** 2


# Drafted with Claude Code (Anthropic): QLIKE loss on the variance level, one value per day
def qlike(var_true: pd.Series, var_forecast: pd.Series) -> pd.Series:
    """
    QLIKE loss (Patton, 2011), normalised so that a perfect forecast gives 0:
        L = var_true / var_forecast - log(var_true / var_forecast) - 1
    Under-predicting the variance costs more than over-predicting it.
    """
    ratio = var_true / var_forecast
    return ratio - np.log(ratio) - 1


# Drafted with Claude Code (Anthropic): both losses of one model's forecasts, one value per day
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


# Drafted with Claude Code (Anthropic): fixed definitions of turbulent weeks (set before any ML results)
HIGH_VOL_QUANTILE = 0.80   # high-volatility week: past-22-day volatility in the top 20%
SHOCK_QUANTILE = 0.90      # shock week: rise in volatility to next week in the top 10%


# Drafted with Claude Code (Anthropic): classify each test week as high-volatility, shock or calm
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
# Drafted with Claude Code (Anthropic): number of Newey-West lags in the Diebold-Mariano tests
DM_LAGS = 22   # one trading month: covers the 5-day overlap (needs >= 4) and loss clustering


# Drafted with Claude Code (Anthropic): Newey-West long-run variance of a series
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


# Drafted with Claude Code (Anthropic): Diebold-Mariano test of equal forecast accuracy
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
