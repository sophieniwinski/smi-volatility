"""
Stage 1 of the SMI volatility project: download the raw data.

Downloads four daily series and saves them unchanged to data/raw/:
  smi_daily.csv     SMI open/high/low/close       Yahoo Finance (^SSMI)
  spx_daily.csv     S&P 500 open/high/low/close   Yahoo Finance (^GSPC), robustness check
  vix_daily.csv     VIX daily close               FRED (VIXCLS)
  chfusd_daily.csv  Swiss francs per US dollar    FRED (DEXSZUS)

The download starts in 1990 (full history, used by the data-quality checks)
and stops at helpers.SAMPLE_END, so every run returns the same sample.
Each run downloads again and overwrites the files in data/raw/.
No cleaning happens here: that is done in 02_clean.ipynb.

Run from the project root:   python code/01_get_data.py

Code drafted with Claude Code (Anthropic); declared in the paper's tools appendix.
"""

import pandas as pd
import yfinance as yf

import helpers as h   # sample dates and folders shared by all stages

# Drafted with Claude Code (Anthropic): what to download and from where
DOWNLOAD_START = "1990-01-01"       # raw data: keep the full history
YAHOO_TICKERS = {"smi": "^SSMI",    # Swiss Market Index (main analysis)
                 "spx": "^GSPC"}    # S&P 500 (robustness check)
FRED_SERIES = {"vix": "VIXCLS",     # CBOE Volatility Index, daily close
               "chfusd": "DEXSZUS"} # Swiss francs per US dollar, daily
SOURCES = {"smi": "Yahoo Finance (^SSMI)", "spx": "Yahoo Finance (^GSPC)",
           "vix": "FRED (VIXCLS)", "chfusd": "FRED (DEXSZUS)"}


# Drafted with Claude Code (Anthropic): download one Yahoo Finance ticker
def download_yahoo(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Daily open/high/low/close/volume from Yahoo Finance.
    yfinance excludes the `end` date itself: end="2026-10-31" returns data
    up to 2026-10-30."""
    df = yf.download(ticker, start=start, end=end,
                     auto_adjust=False, progress=False)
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


# Drafted with Claude Code (Anthropic): download one FRED series
def download_fred(series_id: str, start: str, end: str) -> pd.DataFrame:
    """Daily FRED series between `start` and `end`. FRED marks missing
    values with '.'. The `end` date is excluded, as in yfinance, so both
    sources stop on the same day."""
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    df = pd.read_csv(url, parse_dates=[0], index_col=0, na_values=".")
    df.index.name = "date"
    return df[(df.index >= start) & (df.index < end)]


# Drafted with Claude Code (Anthropic): download everything, save, print a summary
if __name__ == "__main__":
    h.RAW_DIR.mkdir(parents=True, exist_ok=True)

    data = {}
    for name, ticker in YAHOO_TICKERS.items():
        data[name] = download_yahoo(ticker, DOWNLOAD_START, h.SAMPLE_END)
    for name, series_id in FRED_SERIES.items():
        data[name] = download_fred(series_id, DOWNLOAD_START, h.SAMPLE_END)

    print(f"Saved to {h.RAW_DIR.relative_to(h.ROOT)}/")
    for name, df in data.items():
        path = h.RAW_DIR / f"{name}_daily.csv"
        df.to_csv(path)
        print(f"  {path.name:17s} {SOURCES[name]:22s} {len(df):5d} rows, "
              f"{df.index.min().date()} to {df.index.max().date()}")
