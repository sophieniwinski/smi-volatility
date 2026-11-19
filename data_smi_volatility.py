"""
SMI volatility project - first look at the data.

What this script does:
  1. Downloads the raw data (skipped if the files already exist):
       - SMI daily open/high/low/close   (Yahoo Finance, ^SSMI)
       - S&P 500 daily open/high/low/close (Yahoo Finance, ^GSPC), robustness check
       - VIX daily close                 (FRED, VIXCLS)
       - CHF per USD exchange rate       (FRED, DEXSZUS)
  2. Prints an overview and the first/last rows of each dataset.
  3. Runs data-quality checks on the SMI.
  4. Applies the cleaning decisions (sample from 1999, drop suspicious days).
  5. Counts Swiss vs US calendar mismatches.
  6. Computes daily Garman-Klass volatility (preview of the target).
  7. Saves two figures in figures/ and the clean SMI sample in data/clean/.

Code drafted with Claude (Anthropic); declared in the paper's tools appendix.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
DOWNLOAD_START = "1990-01-01"   # raw data: keep the full history
SAMPLE_START = "1999-01-01"     # analysis sample (opens unreliable before 1999)
REFRESH = False                 # True = download again even if files exist

# Folders next to this script (relative paths, no absolute paths).
# When the script moves into code/ in the repository, use .parents[1] instead.
BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
CLEAN_DIR = BASE_DIR / "data" / "clean"
FIG_DIR = BASE_DIR / "figures"

YAHOO_TICKERS = {"smi": "^SSMI",    # Swiss Market Index (main analysis)
                 "spx": "^GSPC"}    # S&P 500 (robustness check)
FRED_SERIES = {"vix": "VIXCLS",     # CBOE Volatility Index, daily close
               "chfusd": "DEXSZUS"} # Swiss francs per US dollar, daily
SOURCES = {"smi": "Yahoo Finance (^SSMI)", "spx": "Yahoo Finance (^GSPC)",
           "vix": "FRED (VIXCLS)", "chfusd": "FRED (DEXSZUS)"}

# Wide terminal output for tables
pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 20)

# Plot style: thin lines, light grid, no top/right frame
plt.rcParams.update({
    "figure.figsize": (10, 3.6), "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e3",
    "grid.linewidth": 0.8, "axes.edgecolor": "#8a8984",
    "axes.labelcolor": "#52514e", "xtick.color": "#52514e",
    "ytick.color": "#52514e", "font.size": 10,
})
BLUE, BLUE_LIGHT, GREY = "#2a78d6", "#9ec5f4", "#52514e"


# ---------------------------------------------------------------
# Helper
# ---------------------------------------------------------------
def section(title: str) -> None:
    """Print a visible section header in the terminal."""
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


# ---------------------------------------------------------------
# 1. Download
# ---------------------------------------------------------------
def download_yahoo(ticker: str, start: str) -> pd.DataFrame:
    """Daily open/high/low/close/volume from Yahoo Finance."""
    df = yf.download(ticker, start=start, auto_adjust=False, progress=False)
    # Recent yfinance versions return two-level column names; keep the first level
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if df.empty:
        raise RuntimeError(
            f"Download of {ticker} returned no data. Check your internet "
            "connection, update yfinance (pip install -U yfinance) and retry."
        )
    df.index.name = "date"
    return df


def download_fred(series_id: str) -> pd.DataFrame:
    """Full history of a FRED series; FRED marks missing values with '.'"""
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    df = pd.read_csv(url, parse_dates=[0], index_col=0, na_values=".")
    df.index.name = "date"
    return df


def get_data(refresh: bool = REFRESH) -> dict:
    """Download missing raw files to data/raw/, then load all four datasets."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name, ticker in YAHOO_TICKERS.items():
        path = RAW_DIR / f"{name}_daily.csv"
        if refresh or not path.exists():
            download_yahoo(ticker, DOWNLOAD_START).to_csv(path)
    for name, series_id in FRED_SERIES.items():
        path = RAW_DIR / f"{name}_daily.csv"
        if refresh or not path.exists():
            download_fred(series_id).to_csv(path)
    return {name: pd.read_csv(RAW_DIR / f"{name}_daily.csv",
                              index_col=0, parse_dates=True)
            for name in SOURCES}


# ---------------------------------------------------------------
# 2. Overview and rows
# ---------------------------------------------------------------
def overview(data: dict) -> pd.DataFrame:
    """One row per dataset: source, size, date range, missing values."""
    return pd.DataFrame({
        name: {"Source": SOURCES[name],
               "Rows": len(df),
               "First date": df.index.min().date(),
               "Last date": df.index.max().date(),
               "Missing values": int(df.isna().sum().sum())}
        for name, df in data.items()
    }).T


def show_rows(data: dict, n: int = 5) -> None:
    """Print the first and last n rows of each dataset."""
    for name, df in data.items():
        print(f"\n{name.upper()}  ({SOURCES[name]})")
        print(pd.concat([df.head(n), df.tail(n)]).round(2).to_string())


# ---------------------------------------------------------------
# 3. Data-quality checks on the SMI
# ---------------------------------------------------------------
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


def checks_by_year(flagged: pd.DataFrame) -> pd.DataFrame:
    """Count problem days per year."""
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


def plot_copied_open(table: pd.DataFrame) -> Path:
    """Bar chart of the yearly share of copied opens; returns the file path."""
    share = table["copied_open_%"]
    fig, ax = plt.subplots()
    ax.bar(share.index, share.values, color=BLUE, width=0.7)
    ax.axvline(1998.5, color=GREY, linestyle="--", linewidth=1)
    ax.text(1998.7, share.max() * 0.9, "Sample starts 1999", color=GREY)
    ax.set_xlabel("Year")
    ax.set_ylabel("Share of trading days (%)")
    ax.set_title("SMI: days whose open equals the previous close", loc="left")
    ax.grid(axis="x", visible=False)
    path = FIG_DIR / "smi_copied_open.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


# ---------------------------------------------------------------
# 4. Cleaning decisions
# ---------------------------------------------------------------
def clean_smi(flagged: pd.DataFrame, start: str = SAMPLE_START):
    """Keep days from `start` and drop days failing any check."""
    in_sample = flagged.loc[start:]
    bad = (in_sample["copied_open"] | in_sample["flat_day"]
           | in_sample["inconsistent"])
    clean = in_sample.loc[~bad, ["Open", "High", "Low", "Close"]]

    log = pd.DataFrame({"Trading days": {
        "Raw SMI data": len(flagged),
        f"From {start}": len(in_sample),
        "Dropped: copied open": int(in_sample["copied_open"].sum()),
        "Dropped: flat day": int(in_sample["flat_day"].sum()),
        "Dropped: inconsistent day": int(in_sample["inconsistent"].sum()),
        "Clean SMI sample": len(clean),
    }})
    dropped = in_sample.loc[bad, ["Open", "High", "Low", "Close",
                                  "copied_open", "flat_day", "inconsistent"]]
    return clean, log, dropped


# ---------------------------------------------------------------
# 5. Calendar alignment: Swiss vs US trading days
# ---------------------------------------------------------------
def calendar_mismatches(smi_clean: pd.DataFrame, data: dict) -> pd.DataFrame:
    """Count Swiss days without US data and US days without SMI data."""
    end = min(data["vix"].index.max(), data["chfusd"].index.max())
    aligned = (smi_clean[["Close"]].join(data["vix"])
               .join(data["chfusd"]).loc[:end])
    us_dates = data["vix"].dropna().index
    us_only = us_dates[(us_dates >= smi_clean.index.min())
                       & (us_dates <= end)
                       & ~us_dates.isin(data["smi"].index)]
    return pd.DataFrame({"Days": {
        "Swiss trading days (clean sample)": len(aligned),
        "...with VIX missing (US holiday)": int(aligned["VIXCLS"].isna().sum()),
        "...with CHF/USD missing (US holiday)": int(aligned["DEXSZUS"].isna().sum()),
        "US trading days with no SMI (Swiss holiday)": len(us_only),
    }})


# ---------------------------------------------------------------
# 6. Preview of the target: Garman-Klass volatility
# ---------------------------------------------------------------
def garman_klass_vol(prices: pd.DataFrame) -> pd.Series:
    """
    Daily Garman-Klass (1980) variance, returned as annualised volatility in %:
      var = 0.5*ln(H/L)^2 - (2*ln2 - 1)*ln(C/O)^2,  vol = 100*sqrt(252*var)
    """
    var = (0.5 * np.log(prices["High"] / prices["Low"]) ** 2
           - (2 * np.log(2) - 1) * np.log(prices["Close"] / prices["Open"]) ** 2)
    return 100 * np.sqrt(252 * var)


def plot_volatility(vol: pd.Series) -> Path:
    """Daily volatility with a 22-day average; returns the file path."""
    fig, ax = plt.subplots()
    ax.plot(vol.index, vol, color=BLUE_LIGHT, linewidth=0.6, label="Daily")
    ax.plot(vol.index, vol.rolling(22).mean(), color=BLUE, linewidth=1.5,
            label="22-day average")
    ax.set_xlabel("Date")
    ax.set_ylabel("Annualised volatility (%)")
    ax.set_title("SMI daily Garman-Klass volatility", loc="left")
    ax.legend(frameon=False, loc="upper left")
    path = FIG_DIR / "smi_gk_volatility.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


# ---------------------------------------------------------------
# Run
# ---------------------------------------------------------------
if __name__ == "__main__":
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    data = get_data()

    section("1. Overview of the four datasets")
    print(overview(data).to_string())

    section("2. First and last rows of each dataset (one row = one trading day)")
    show_rows(data)

    section("3. SMI data-quality checks, by year")
    flagged = flag_problem_days(data["smi"])
    yearly = checks_by_year(flagged)
    print(yearly.to_string())
    print(f"\nFigure saved: {plot_copied_open(yearly)}")

    section("4. Cleaning decisions")
    smi_clean, log, dropped = clean_smi(flagged)
    print(log.to_string())
    print("\nDropped days after the sample start:")
    print(dropped.round(2).to_string() if len(dropped) else "None")
    smi_clean.to_csv(CLEAN_DIR / "smi_clean.csv")
    print(f"\nClean sample saved: {CLEAN_DIR / 'smi_clean.csv'}")

    section("5. Calendar alignment: Swiss vs US trading days")
    print(calendar_mismatches(smi_clean, data).to_string())

    section("6. Preview of the target: daily Garman-Klass volatility (%)")
    vol = garman_klass_vol(smi_clean)
    print(vol.describe().round(1).to_string())
    print(f"\nFigure saved: {plot_volatility(vol)}")

    plt.show()   # opens the two figures; close the windows to end the script