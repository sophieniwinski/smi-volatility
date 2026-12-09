# Forecasting SMI volatility: HAR vs machine learning

Individual semester project, Advanced Data Analytics, HEC Lausanne (MSc Finance).

## What this project does

The project asks whether non-linear machine-learning models forecast next-week volatility of the Swiss Market Index (SMI) better than the HAR model (Corsi, 2009), and whether any gains are concentrated in turbulent periods. A negative result (HAR wins) is a valid finding.

- **Target:** log of the mean daily variance over the next five trading days.
- **Daily variance:** Garman–Klass (1980); Parkinson (1980) on SMI days whose open is unreliable, and on every S&P 500 day.
- **Design (2×2):** linear vs non-linear models, each with and without the VIX, so that gains from non-linearity are separated from gains from extra information. Models: HAR, HAR-X, ridge, LASSO, gradient-boosted trees, a small LSTM.
- **Evaluation:** expanding-window walk-forward forecasts, MSE and QLIKE losses, Diebold–Mariano tests, calm vs turbulent periods. The S&P 500 is used as a robustness check.

**Status:** data download and cleaning (stages 1–2) are done. Modelling (stage 3) has HAR, HAR-X, ridge, LASSO, gradient-boosted trees and an LSTM, with Diebold–Mariano tests on all weeks and on calm, high-volatility and shock weeks, for the SMI and, as a robustness check, the S&P 500; it also checks the forecast errors, runs Clark–West tests for nested models and a model confidence set, refits ridge and the trees on aggregated inputs, compares tree depths, and evaluates a volatility-targeting portfolio. Stage 4 makes the figures and the LaTeX tables of the paper.

## Repository structure

```
code/
  01_get_data.py      download the raw data
  02_clean.ipynb      data checks, daily variance, calendar alignment
  03_model.ipynb      models, walk-forward evaluation and tests (HAR, HAR-X, ridge, LASSO, boosted trees, LSTM)
  04_figures.ipynb    figures and LaTeX tables for the paper (reads data/clean/ and tables/, fits no model)
  helpers.py          shared functions: sample dates, estimators, checks, alignment, walk-forward, losses, tests
data/raw/             downloaded data (not in the repository, see "Data")
data/clean/           clean data written by 02_clean.ipynb (not in the repository, see "Data")
tables/               tables written by the code (e.g. cleaning_log.csv); LaTeX versions in tables/latex/
figures/              figures written by the code
```

## Install

Requires Python 3.12 (tested with 3.12.4; check with `python3 --version`). On a fresh machine, for example in a Nuvolos terminal:

```bash
git clone https://github.com/sophieniwinski/smi-volatility.git
cd smi-volatility
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Every command below runs from the project root (`smi-volatility/`) with the environment activated; in a new terminal, run `cd smi-volatility` and `source .venv/bin/activate` again.

The LSTM uses PyTorch on the CPU only. `requirements.txt` points pip to PyTorch's CPU-only package index, so on Linux (for example Nuvolos) it installs the CPU build of about 200 MB instead of the default build with GPU libraries.

To run the notebooks in JupyterLab (for example on Nuvolos), register the environment as a kernel once and choose it in the notebook:

```bash
python -m ipykernel install --user --name smi-volatility --display-name "Python (smi-volatility)"
```

In VS Code, select `.venv` as the notebook kernel.

## Run order

From the project root, with the environment activated, in this order:

```bash
python code/01_get_data.py                                                # 1. download (needs internet)
jupyter nbconvert --to notebook --execute --inplace code/02_clean.ipynb   # 2. clean
jupyter nbconvert --to notebook --execute --inplace code/03_model.ipynb   # 3. models and tests, SMI
MARKET=spx jupyter nbconvert --to notebook --execute code/03_model.ipynb --output 03_model_spx.ipynb   # 3. S&P 500
jupyter nbconvert --to notebook --execute --inplace code/04_figures.ipynb # 4. figures and LaTeX tables
```

Each `jupyter nbconvert --execute` runs a notebook top to bottom in a freshly started kernel of the activated environment; `--inplace` saves the outputs into the notebook. Opening a notebook and choosing *Run All* gives the same result (for the SMI, the default). The S&P 500 run comes before stage 4, which uses the tables of both markets. To compare a run with the results in the repository, `git diff --stat tables/` lists the tables whose content changed.

| Stage | Output | Running time |
|---|---|---|
| `01_get_data.py` | `data/raw/*.csv` | about 15 s (needs internet) |
| `02_clean.ipynb` | `data/clean/smi_clean.csv`, `data/clean/spx_clean.csv`, `tables/cleaning_log.csv`, `tables/copied_open_by_year.csv` | about 5 s |
| `03_model.ipynb` | the `smi_` tables in `tables/` (listed below) | about 14 min with the saved LSTM forecasts (the default), of which about 10 min for the boosted trees of step 7 and about 2 min for steps 14–18; about 1 hour more to rerun the LSTMs |
| `03_model.ipynb` with `MARKET=spx` | the `spx_` tables in `tables/` (listed below) | about 18 min with the saved LSTM forecasts (the default), of which about 14 min for the boosted trees of step 7; about 70 min more to rerun the LSTMs |
| `04_figures.ipynb` | `figures/*.pdf` and `figures/*.png`, `tables/latex/*.tex`, `tables/smi_ridge_vs_har_by_year.csv` (listed below) | about 10 s |

Times measured on a MacBook Air (Apple M1), using one processor core.

**Tables written by `03_model.ipynb`**, in `tables/`. The SMI tables have the prefix `smi_`; with `MARKET=spx` the same tables are written with the prefix `spx_` (for example `tables/spx_dm_tests.csv`).

| Table | Content | Step |
|---|---|---|
| `smi_penalties_by_year.csv` | penalty α chosen each year for ridge and LASSO | 6 |
| `smi_lasso_features.csv` | features kept by LASSO each year | 6 |
| `smi_gbt_settings_by_year.csv` | tree depth, leaf size and number of trees chosen each year | 7 |
| `smi_lstm_forecasts.csv` | LSTM forecasts, with the epochs and s² of each year; reloaded by default (see the switches below) | 8 |
| `smi_lstm_epochs_by_year.csv` | number of epochs and s² chosen each year for the LSTMs | 8 |
| `smi_grid_edge_counts.csv` | number of years in which a chosen setting is at an edge of its grid or at a cap (ridge, LASSO, boosted trees, LSTMs) | 6–8 |
| `smi_losses.csv` | mean losses (MSE and QLIKE) over all weeks | 9 |
| `smi_dm_lag_choice.csv` | autocorrelation of the loss differences and DM statistics for 0 to 44 Newey–West lags, behind the choice of 22 lags | 10 |
| `smi_dm_tests.csv` | Diebold–Mariano tests | 10 |
| `smi_feature_check.csv` | ridge on growing feature sets: where the gain over HAR comes from | 11 |
| `smi_feature_drop.csv` | ridge + VIX with one block of features left out at a time | 11 |
| `smi_groups_by_year.csv` | thresholds and shares of high-volatility, shock and calm weeks in each test year | 12 |
| `smi_losses_by_group.csv`, `smi_mean_error_by_group.csv`, `smi_dm_by_group.csv` | losses, mean forecast errors and Diebold–Mariano tests on all, calm, high-volatility and shock weeks | 12 |
| `smi_regime_test.csv` | regression test of H2: daily loss difference of each non-linear model against ridge with the same features, regressed on the high-volatility and shock dummies, with Newey–West (HAC) t-tests and a joint Wald test | 12b |
| `smi_losses_by_year.csv` | losses of every model in each test year, with that year's realised volatility | 13 |
| `smi_error_acf.csv`, `smi_error_moments.csv` | autocorrelation of the out-of-sample errors of HAR and ridge + VIX; mean, spread, skewness, kurtosis and calibration of every model's errors | 14 |
| `smi_clark_west.csv` | Clark–West tests for nested models (MSE), with the DM p-value of the same pair | 15 |
| `smi_mcs.csv` | model confidence set of the ten models (MSE and QLIKE), circular block bootstrap of 22 days | 16 |
| `smi_aggregated_inputs.csv`, `smi_aggregated_dm.csv` | ridge and boosted trees on aggregated inputs (HAR's windows applied to variances and returns), and their Diebold–Mariano tests | 17 |
| `smi_gbt_depth_check.csv` | best validation MSE at depth 1 and depth 2 in every training window | 17 |
| `smi_vol_targeting.csv` | volatility-targeting portfolio of every model, and buy and hold | 18 |

Three more tables come from optional cells, written only when their switch is on (see below): `smi_lstm_architecture.csv` (the choice of the LSTM's hidden size, SMI only), `smi_gbt_grid_tests.csv` (the tests behind the boosted-tree grid, SMI only) and `spx_grid_edge_tests.csv` (tests beyond the edges of the grids, run for the S&P 500).

**Reproducing the S&P 500 results (robustness check).** The fourth command of the run order does it:

```bash
MARKET=spx jupyter nbconvert --to notebook --execute code/03_model.ipynb --output 03_model_spx.ipynb
```

`MARKET=spx` before the command sets the market for this command only; the first code cell of `03_model.ipynb` reads it, and without it the market is the SMI. The run writes every S&P 500 table listed above to `tables/` (prefix `spx_`), reading the LSTM forecasts from `tables/spx_lstm_forecasts.csv`, and saves the executed notebook with the S&P 500 outputs as `code/03_model_spx.ipynb`, a copy that is not part of the repository (it is listed in `.gitignore`). `code/03_model.ipynb` keeps its SMI outputs, and nothing has to be set back. In Windows PowerShell, run `$env:MARKET = "spx"` first, the command without `MARKET=spx`, then `Remove-Item Env:MARKET`. To see the S&P 500 run in Jupyter instead, change the default `"smi"` in `MARKET = os.environ.get("MARKET", "smi")` (first code cell) to `"spx"`, choose *Run All*, and change it back afterwards.

The SMI tables are not touched. Every setting stays the same as for the SMI: models, features, yearly refits, 5-day gap, tuning grids, bias correction, definitions of turbulent weeks, Diebold–Mariano tests and the LSTM's 64 hidden units. The S&P 500 daily variance uses the Parkinson estimator on every day, and the VIX is used on the same day. The tuning grids were designed on the SMI; on the S&P 500 the chosen settings are more often at a lower edge of the grid (`tables/spx_grid_edge_counts.csv`), and the optional edge tests (`RUN_EDGE_TESTS`, `tables/spx_grid_edge_tests.csv`) measure how much this matters (see the last cell of the notebook). The notebook in the repository shows the SMI run, and the numbers quoted in its text are SMI results.

`03_model.ipynb` has two settings given from the terminal, `MARKET` (above) and `LSTM_TEST_YEAR` (below), and four switches set in the notebook, all off by default:
- `RUN_LSTM = False`: the LSTM forecasts are read from `tables/smi_lstm_forecasts.csv` (`tables/spx_lstm_forecasts.csv` for the S&P 500) instead of being recomputed. Set it to `True` to rerun them and rewrite the file (about 30 minutes for each of the two LSTMs on the SMI, 30 to 40 minutes on the S&P 500). If the file does not exist, they are computed anyway.
- `RUN_LSTM_SELECTION = False`: the comparison of LSTM hidden sizes on the first training window is read from `tables/smi_lstm_architecture.csv`. `True` reruns it (about 6 minutes).
- `RUN_GRID_TESTS = False`: `True` reruns the preliminary tests behind the boosted-tree tuning grid and writes `tables/smi_gbt_grid_tests.csv` (about 10 minutes).
- `RUN_EDGE_TESTS = False`: `True` tests settings beyond the edges of the ridge, LASSO and boosted-tree grids, inside the training windows, and writes `tables/smi_grid_edge_tests.csv` (`tables/spx_grid_edge_tests.csv` for the S&P 500; about 7 minutes). The grids used for the forecasts are not changed.

The saved LSTM forecasts in `tables/smi_lstm_forecasts.csv` were computed on a MacBook Air (Apple M1), using one processor core, in about 1 hour (about 30 minutes for each of the two LSTMs), and those in `tables/spx_lstm_forecasts.csv` on the same computer in about 70 minutes (29 and 38 minutes for the two LSTMs); by default the notebook reloads them from these files. The LSTM forecasts are reproducible on the same computer. On another computer the last digits of the calculations can be rounded differently, so a rerun can give slightly different LSTM forecasts; the saved file holds the forecasts reported in the paper.

**LSTM test run (`LSTM_TEST_YEAR`).** To check that the LSTMs run on another computer (for example Nuvolos) and how long they take, without the full hour, train them for one test year only:

```bash
LSTM_TEST_YEAR=2005 jupyter nbconvert --to notebook --execute code/03_model.ipynb --output 03_model_lstm_test.ipynb
```

The notebook runs as usual on the saved LSTM forecasts and, in the cell after the LSTM walk-forward (step 8), also trains both LSTMs for that test year and prints their running time and the largest difference from the saved forecasts of that year. **A test run writes nothing to `tables/`**, so it cannot overwrite the saved results; the executed copy `code/03_model_lstm_test.ipynb` is not part of the repository (it is listed in `.gitignore`). On the MacBook Air, the two LSTMs of 2005 took about 1 minute each, and the largest difference was 0; on another computer a small difference is expected (see above). Later test years have longer training windows and take longer: over all 22 years the LSTMs average about 1.4 minutes per year each. The rest of the notebook takes its usual time (see the table above).

**Figures and LaTeX tables written by `04_figures.ipynb`.** The notebook only reads `data/clean/` and `tables/`; it fits no model. Each figure is saved to `figures/` as PDF (for LaTeX) and PNG, 6.3 inches wide (the text width of an A4 page with 2.5 cm margins), with colour-blind-safe colours (Okabe and Ito, 2008) and the same colour for each model family in every figure.

| Figure in the paper | File in `figures/` | Content |
|---|---|---|
| 1 | `walk_forward_design` | expanding training windows and yearly refits |
| 2 | `copied_open_share` | share of copied opens per year from 1990, SMI and S&P 500, with the start of the sample |
| 3 | `smi_volatility_log` | SMI daily volatility and its 22-day average (log scale), test period, largest episodes |
| 4 | `smi_autocorrelation` | autocorrelation of the SMI log variance, and of the out-of-sample errors of HAR and ridge + VIX |
| 5 | `losses_vs_har` | MSE and QLIKE of every model relative to HAR, with Diebold–Mariano significance |
| 6 | `smi_lasso_features` | features kept by LASSO in each training window |
| 7 | `smi_qlike_by_year` | QLIKE per test year of HAR, ridge, GBT and LSTM, with realised volatility |
| 8 | `loss_vs_ridge_by_group` | GBT and LSTM relative to ridge with the same features, by group of forecast days, SMI and S&P 500 |

The LaTeX tables in `tables/latex/` use the packages `booktabs` and, for the cleaning log, `longtable`:
- `smi_summary_stats.tex`: summary statistics of the SMI return, variance and target (also `tables/smi_summary_stats.csv`).
- `cleaning_log.tex`: the cleaning log (`longtable`, runs over pages).
- `smi_feature_check.tex`: the feature check.
- `smi_dm_tests.tex`, `spx_dm_tests.tex`: the Diebold–Mariano tests, SMI and S&P 500.
- `smi_cw_mcs.tex`: Clark–West tests and model confidence set p-values.
- `smi_vol_targeting.tex`: the volatility-targeting portfolios.
- `smi_regime_test.tex`: the regression test of H2 (calm-day difference, changes on high-volatility and shock days, joint Wald test), SMI.

Except the cleaning log, each file holds only the `tabular`: include it with `\input{tables/latex/smi_dm_tests.tex}` inside a `table` environment that holds the caption. The notebook also writes `tables/smi_ridge_vs_har_by_year.csv`, a check of where ridge gains over HAR: ridge's QLIKE relative to HAR in each test year, next to the past 5-day returns of that year.

## Data

The sample runs from 1999-01-01 to 2026-10-31 (last trading day 2026-10-30). The end date is fixed in `code/helpers.py`, so running `01_get_data.py` again returns the same data unless a provider revises its history. The download starts in 1990 so that the data checks can look at the earlier years.

| File | Series | Source | Terms |
|---|---|---|---|
| `smi_daily.csv` | SMI daily open, high, low, close | Yahoo Finance, ticker `^SSMI` | Yahoo Finance terms of use (personal, non-commercial use); index owned by SIX Swiss Exchange. Not redistributed. |
| `spx_daily.csv` | S&P 500 daily open, high, low, close | Yahoo Finance, ticker `^GSPC` | Yahoo Finance terms of use; index owned by S&P Dow Jones Indices. Not redistributed. |
| `vix_daily.csv` | CBOE Volatility Index, daily close | FRED, series `VIXCLS` (source: Cboe) | Copyrighted by Cboe, reprinted in FRED with permission; citation required. Not redistributed. |

Neither `data/raw/` nor `data/clean/` is in the repository (both are listed in `.gitignore`), because the clean files contain the same Yahoo Finance and Cboe values as the raw files. Running `code/01_get_data.py` and then `code/02_clean.ipynb` rebuilds both folders.

Main cleaning decisions (details in `02_clean.ipynb`, counts in `tables/cleaning_log.csv`):
- SMI days whose open equals the previous close are kept and use the Parkinson estimator. The S&P 500 uses Parkinson on every day, because its open is unreliable for long periods (about 97% of days in 1999–2005).
- Four SMI rows with no price movement and zero volume (24 and 31 December 2008 and 2009) are exchange holidays and are dropped.
- Extreme days are kept (2008, the SNB decision of 15 January 2015, March 2020).
- Each index's trading calendar is the master. The VIX is used on the same day (forecasts are made after the US close), and carried forward on US holidays.

## Use of AI tools

Code optimized with Claude Code (Anthropic) and reviewed by the author. AI use is declared in the paper's tools appendix.

## References

- Clark, T. E., & West, K. D. (2007). Approximately normal tests for equal predictive accuracy in nested models. *Journal of Econometrics*, 138(1), 291–311.
- Corsi, F. (2009). A simple approximate long-memory model of realized volatility. *Journal of Financial Econometrics*, 7(2), 174–196.
- Corsi, F., & Renò, R. (2012). Discrete-time volatility forecasting with persistent leverage effect and the link with continuous-time volatility modeling. *Journal of Business & Economic Statistics*, 30(3), 368–380.
- Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263.
- Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *Annals of Statistics*, 29(5), 1189–1232.
- Garman, M. B., & Klass, M. J. (1980). On the estimation of security price volatilities from historical data. *Journal of Business*, 53(1), 67–78.
- Granger, C. W. J., & Newbold, P. (1976). Forecasting transformed series. *Journal of the Royal Statistical Society: Series B (Methodological)*, 38(2), 189–203.
- Hansen, P. R., Lunde, A., & Nason, J. M. (2011). The model confidence set. *Econometrica*, 79(2), 453–497.
- Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780.
- Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *3rd International Conference on Learning Representations (ICLR)*.
- Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703–708.
- Okabe, M., & Ito, K. (2008). *Color Universal Design (CUD): How to make figures and presentations that are friendly to colorblind people*. https://jfly.uni-koeln.de/color/
- Parkinson, M. (1980). The extreme value method for estimating the variance of the rate of return. *Journal of Business*, 53(1), 61–65.
- Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics*, 160(1), 246–256.
