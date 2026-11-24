# Forecasting SMI volatility: HAR vs machine learning

Individual semester project, Advanced Data Analytics, HEC Lausanne (MSc Finance).

## What this project does

The project asks whether non-linear machine-learning models forecast next-week volatility of the Swiss Market Index (SMI) better than the HAR model (Corsi, 2009), and whether any gains are concentrated in turbulent periods. A negative result (HAR wins) is a valid finding.

- **Target:** log of the mean daily variance over the next five trading days.
- **Daily variance:** Garman–Klass (1980); Parkinson (1980) on SMI days whose open is unreliable, and on every S&P 500 day.
- **Design (2×2):** linear vs non-linear models, each with and without the VIX, so that gains from non-linearity are separated from gains from extra information. Models: HAR, HAR-X, ridge, LASSO, gradient-boosted trees, a small LSTM.
- **Evaluation:** expanding-window walk-forward forecasts, MSE and QLIKE losses, Diebold–Mariano tests, calm vs turbulent periods. The S&P 500 is used as a robustness check.

**Status:** data download and cleaning (stages 1–2) are done. Modelling (stage 3) has HAR, HAR-X, ridge, LASSO, gradient-boosted trees and an LSTM, with Diebold–Mariano tests on all weeks and on calm, high-volatility and shock weeks; the S&P 500 repeat and the figures (stage 4) are in progress.

## Repository structure

```
code/
  01_get_data.py      download the raw data
  02_clean.ipynb      data checks, daily variance, calendar alignment
  03_model.ipynb      models, walk-forward evaluation and tests (HAR, HAR-X, ridge, LASSO, boosted trees, LSTM)
  04_figures.ipynb    (in progress) figures for the paper
  helpers.py          shared functions: sample dates, estimators, checks, alignment, walk-forward, losses, tests
data/raw/             downloaded data (not in the repository, see "Data")
data/clean/           clean data written by 02_clean.ipynb (not in the repository, see "Data")
tables/               tables written by the code (e.g. cleaning_log.csv)
figures/              figures written by the code
data_smi_volatility.py  first exploration script; removed once 04_figures.ipynb reproduces its figures
```

## Install

Requires Python 3.12 (tested with 3.12.4). From the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The LSTM uses PyTorch on the CPU only. `requirements.txt` points pip to PyTorch's CPU-only package index, so on Linux (for example Nuvolos) it installs the CPU build of about 200 MB instead of the default build with GPU libraries.

To run the notebooks in JupyterLab (for example on Nuvolos), register the environment as a kernel once and choose it in the notebook:

```bash
python -m ipykernel install --user --name smi-volatility --display-name "Python (smi-volatility)"
```

In VS Code, select `.venv` as the notebook kernel.

## Run order

From the project root, with the environment activated:

```bash
python code/01_get_data.py                                                # 1. download
jupyter nbconvert --to notebook --execute --inplace code/02_clean.ipynb   # 2. clean
jupyter nbconvert --to notebook --execute --inplace code/03_model.ipynb   # 3. models and tests
```

Each notebook runs top to bottom in a freshly started kernel; opening it and choosing *Run All* gives the same result.

| Stage | Output | Running time |
|---|---|---|
| `01_get_data.py` | `data/raw/*.csv` | about 15 s (needs internet) |
| `02_clean.ipynb` | `data/clean/smi_clean.csv`, `data/clean/spx_clean.csv`, `tables/cleaning_log.csv` | about 5 s |
| `03_model.ipynb` | `tables/smi_losses.csv`, `tables/smi_dm_tests.csv`, `tables/smi_losses_by_group.csv`, `tables/smi_mean_error_by_group.csv`, `tables/smi_dm_by_group.csv`, `tables/smi_feature_check.csv`, `tables/smi_lasso_features.csv`; `tables/smi_lstm_forecasts.csv` and `tables/smi_lstm_architecture.csv` only when rerun (see below) | about 11 min with the saved LSTM forecasts (the default), of which about 10 min for the boosted trees; about 1 hour more to rerun the LSTMs |

Times measured on a MacBook Air (Apple M1), using one processor core.

`03_model.ipynb` has three switches, all off by default:
- `RUN_LSTM = False`: the LSTM forecasts are read from `tables/smi_lstm_forecasts.csv` instead of being recomputed. Set it to `True` to rerun them and rewrite the file (about 30 minutes for each of the two LSTMs). If the file does not exist, they are computed anyway.
- `RUN_LSTM_SELECTION = False`: the comparison of LSTM hidden sizes on the first training window is read from `tables/smi_lstm_architecture.csv`. `True` reruns it (about 6 minutes).
- `RUN_GRID_TESTS = False`: `True` reruns the preliminary tests behind the boosted-tree tuning grid and writes `tables/smi_gbt_grid_tests.csv` (about 10 minutes).

The saved LSTM forecasts in `tables/smi_lstm_forecasts.csv` were computed on a MacBook Air (Apple M1), using one processor core, in about 1 hour (about 30 minutes for each of the two LSTMs); by default the notebook reloads them from that file. The LSTM forecasts are reproducible on the same computer. On another computer the last digits of the calculations can be rounded differently, so a rerun can give slightly different LSTM forecasts; the saved file holds the forecasts reported in the paper.

## Data

The sample runs from 1999-01-01 to 2026-10-31 (last trading day 2026-10-30). The end date is fixed in `code/helpers.py`, so running `01_get_data.py` again returns the same data unless a provider revises its history. The download starts in 1990 so that the data checks can look at the earlier years.

| File | Series | Source | Terms |
|---|---|---|---|
| `smi_daily.csv` | SMI daily open, high, low, close | Yahoo Finance, ticker `^SSMI` | Yahoo Finance terms of use (personal, non-commercial use); index owned by SIX Swiss Exchange. Not redistributed. |
| `spx_daily.csv` | S&P 500 daily open, high, low, close | Yahoo Finance, ticker `^GSPC` | Yahoo Finance terms of use; index owned by S&P Dow Jones Indices. Not redistributed. |
| `vix_daily.csv` | CBOE Volatility Index, daily close | FRED, series `VIXCLS` (source: Cboe) | Copyrighted by Cboe, reprinted in FRED with permission; citation required. Not redistributed. |
| `chfusd_daily.csv` | Swiss francs per US dollar, New York noon rate | FRED, series `DEXSZUS` (source: Board of Governors of the Federal Reserve System, H.10) | Public domain; citation requested. |

Neither `data/raw/` nor `data/clean/` is in the repository (both are listed in `.gitignore`), because the clean files contain the same Yahoo Finance and Cboe values as the raw files. Running `code/01_get_data.py` and then `code/02_clean.ipynb` rebuilds both folders.

Main cleaning decisions (details in `02_clean.ipynb`, counts in `tables/cleaning_log.csv`):
- SMI days whose open equals the previous close are kept and use the Parkinson estimator. The S&P 500 uses Parkinson on every day, because its open is unreliable for long periods (about 97% of days in 1999–2005).
- Four SMI rows with no price movement and zero volume (24 and 31 December 2008 and 2009) are exchange holidays and are dropped.
- Extreme days are kept (2008, the SNB decision of 15 January 2015, March 2020).
- Each index's trading calendar is the master. The VIX and USD/CHF are used on the same day (forecasts are made after the US close), and carried forward on US holidays.

## Use of AI tools

Code optimized with Claude Code (Anthropic) and reviewed by the author. AI use is declared in the paper's tools appendix.

## References

- Corsi, F. (2009). A simple approximate long-memory model of realized volatility. *Journal of Financial Econometrics*, 7(2), 174–196.
- Corsi, F., & Renò, R. (2012). Discrete-time volatility forecasting with persistent leverage effect and the link with continuous-time volatility modeling. *Journal of Business & Economic Statistics*, 30(3), 368–380.
- Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263.
- Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *Annals of Statistics*, 29(5), 1189–1232.
- Garman, M. B., & Klass, M. J. (1980). On the estimation of security price volatilities from historical data. *Journal of Business*, 53(1), 67–78.
- Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780.
- Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *3rd International Conference on Learning Representations (ICLR)*.
- Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703–708.
- Parkinson, M. (1980). The extreme value method for estimating the variance of the rate of return. *Journal of Business*, 53(1), 61–65.
- Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics*, 160(1), 246–256.
