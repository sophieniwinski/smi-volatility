"""
Shared functions for the SMI volatility project.

Imported by 01_get_data.py, 02_clean.ipynb and the later notebooks, so every
stage uses the same sample dates, folders, estimators and checks.

Contents
  1. Settings: sample dates and project folders
  2. Daily variance estimators: Garman-Klass (1980) and Parkinson (1980)
  3. Data-quality checks on OHLC prices and on the FRED series
  4. Calendar alignment (each market's own calendar as master)

Code drafted with Claude Code (Anthropic); declared in the paper's tools appendix.
"""

from pathlib import Path

import numpy as np
import pandas as pd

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
