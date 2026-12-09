# quantitative-investment-research

Quantitative finance research using real-world data, statistical modeling, and reproducible Python workflows to evaluate investment strategies, portfolio allocation, and financial risk.

This BMGT347 project asks whether better ETF volatility forecasts improve portfolio performance. The comparison includes equal weighting, inverse-volatility weighting using trailing 60-day volatility, and inverse-volatility weighting using per-ETF OLS forecasts.

This README covers environment setup, source-data retrieval, daily predictor and target construction, OLS evaluation, portfolio backtests, performance tables, and figures. It also covers the exploratory research extensions, the five review notebooks, and the Portfolio Wind Tunnel browser app. The written report and presentation are maintained separately.

## Requirements

- Python 3.12 and Git.
- An individual WRDS account with access to CRSP US stock data, including the Version 2 daily tables.
- Completed WRDS Duo authentication setup.
- Internet access for installing dependencies and downloading the extract.
- Optional: Node.js 18 or newer, only for the Portfolio Wind Tunnel parity check.

The working environment uses Python 3.12. During development, Python 3.14 with pandas 2.2.3 crashed during datetime conversion. Recreating the environment with Python 3.12 resolved that crash and allowed the sample and full data pulls to complete.

## First-time setup

Clone the repository and enter its root directory.

```bash
git clone https://github.com/AhteshamAlvi/quantitative-investment-research.git
cd quantitative-investment-research
```

On macOS, install Python 3.12 if needed using Homebrew.

```bash
brew install python@3.12
```

Create and activate the project environment on macOS or Linux.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, use these commands instead.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies and verify their declared requirements.

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python --version
```

The Python version should be 3.12.x. The `-e .` entry in `requirements.txt` installs the local analysis package so scripts and notebooks can import it. In VS Code, select this repository's `.venv` interpreter and use the same environment for notebook kernels.

If an existing `.venv` was created with another Python version, deactivate it and remove that environment folder before recreating it. Removing `.venv` deletes its installed packages, so reinstall the requirements afterward.

## Run the complete workflow

Run the following from the repository root with `.venv` activated.

```bash
python main.py
```

On the first run, WRDS prompts for your own username and password. Approve the Duo request on your registered device. WRDS may offer to create a local `.pgpass` credential file. That file stores credentials for later connections and should remain private on your computer.

The command runs the following workflow in order. Ensure the updated root-level `main.py` and all listed scripts are included in your checkout.

| Step | Script | Result |
| --- | --- | --- |
| Retrieve | `scripts/pull_wrds_data.py` | Downloads all 11 ETFs and saves the original extract and query settings. |
| Prepare | `scripts/prepare_data.py` | Validates the extract and reshapes daily returns into a date-by-ETF panel. |
| Check sessions | `scripts/check_trading_calendar.py` | Compares panel dates against the XNYS exchange calendar. |
| Build predictors | `scripts/prepare_features.py` | Calculates trailing volatility and cumulative returns. |
| Build targets | `scripts/prepare_targets.py` | Calculates forward volatility targets, joins the predictors, and checks an example against an explicit return slice. |
| Split samples | `scripts/prepare_model_samples.py` | Creates chronological samples and excludes targets crossing evaluation cutoffs. |
| Retrieve risk-free returns | `scripts/pull_risk_free.py` | Downloads or reuses French daily factors and aligns decimal RF returns to the ETF panel. |
| Validate forecasts | `scripts/evaluate_validation.py` | Fits initial OLS models and compares validation RMSE with the historical baseline. |
| Inspect validation | `scripts/check_validation_predictions.py` | Reports forecast bias and ranges. |
| Evaluate test forecasts | `scripts/evaluate_test.py` | Refits annually using matured past targets and saves test forecasts and fitting records. |
| Calculate allocations | `scripts/prepare_allocations.py` | Constructs daily candidate weights for the three portfolios. |
| Select trading dates | `scripts/prepare_rebalance_schedule.py` | Builds the 21-session schedule and selects target weights. |
| Simulate gross portfolios | `scripts/run_gross_backtests.py` | Tracks holdings, weight drift, returns, and turnover before costs. |
| Simulate net portfolios | `scripts/run_net_backtests.py` | Applies proportional trading costs, including initial investment. |
| Report performance | `scripts/report_performance.py` | Saves the six-row gross/net performance comparison. |
| Match forecast dates | `scripts/report_scheduled_forecasts.py` | Measures forecast errors on the 71 scheduled signal dates. |
| Create figures | `scripts/create_figures.py` | Saves net cumulative-value, drawdown, and average-allocation figures. |
| Compare models | `scripts/run_model_comparison.py` | Extension: fits volatility-only and full OLS models and backtests all five portfolios. |
| Bootstrap differences | `scripts/run_statistical_analysis.py` | Extension: moving-block bootstrap intervals for forecast-loss and portfolio differences. |
| Diagnose allocations | `scripts/run_allocation_diagnostics.py` | Extension: risk-rank accuracy, oracle distances, and return attribution. |

The last three steps are the exploratory research extensions described below. They add several minutes, mostly from the bootstrap. To run only the original workflow, use `python main.py --skip-extensions`.

If both the raw extract and its query-settings file already exist, `main.py` reuses them. The risk-free script also reuses its saved source archive and metadata when present. Every run rebuilds processed files, model fits, backtests, tables, and figures. A failing script stops the workflow and prints its error. After fixing the cause, rerun the command.

To refresh both the CRSP extract and French factor archive and rerun the full workflow, run the following. This replaces the existing downloads and their metadata. Use this option after changing retrieval dates or the ETF universe, because existing caches are checked for file presence rather than configuration equivalence.

```bash
python main.py --refresh
```

In a new terminal session, activate `.venv` again before running project commands.

## Dataset and settings

Shared settings live in `src/quantitative_investment_research/config.py`.

| Setting | Current value |
| --- | --- |
| ETFs | SPY, IWM, EFA, EEM, AGG, TLT, LQD, HYG, VNQ, GLD, DBC |
| Retrieval period | January 1, 2006 through December 31, 2025 |
| Intended training period | 2008–2016 |
| Validation period | 2017–2019 |
| Test period | 2020–2025 |
| Predictor windows | 20, 60, and 252 trading sessions |
| Volatility annualization | Sample standard deviation multiplied by the square root of 252 |
| Forward horizon | 21 trading sessions |
| Execution lag | One trading session after the signal date |
| Rebalance interval | 21 trading sessions |
| Transaction cost | 0.0005 per dollar bought or sold |

The query joins `crsp.stkdlysecurityprimarydata` to `crsp.stksecurityinfohist` by PERMNO and the identifier record's effective dates. It retrieves ticker, PERMNO, historical security name, date, daily total return, and missing-return flag. Each extract's JSON file records the SQL, date range, tickers, row count, and retrieval timestamp.

We use CRSP `dlyret`, which accounts for splits and distributions, directly as a daily simple total return. Values are decimals, so `0.01` represents 1%. The pipeline preserves missing returns and CRSP's literal missing-return flags. Historical name changes are retained in the raw extract.

The predictor table contains daily examples. For a signal at session t, execution occurs at the close of t+1, and the target covers the 21 returns dated t+2 through t+22. Adjacent daily training examples therefore have overlapping target windows. Portfolio rebalancing uses a separate 21-session schedule anchored on April 10, 2008, the first common eligible signal date in the verified extract.

The combined dataset retains incomplete rows, early history, and target timing fields. Model-sample preparation applies chronological cutoffs. During test evaluation, models are refit before the first signal of each year using observations from 2008 onward whose target windows ended by the preceding December 31. The six predictors and log-volatility specification remain fixed. Predictions are exponentiated without a retransformation correction.

## Generated files

| Location | Contents |
| --- | --- |
| `data/raw/etf_daily_returns.csv` | Original full CRSP extract in long format. |
| `data/raw/etf_daily_returns_query.json` | Full-pull query settings and retrieval metadata. |
| `data/processed/etf_return_panel.csv` | One row per date and one column per ETF. |
| `data/processed/etf_trailing_features.csv` | Six predictors per date and ETF. |
| `data/processed/etf_model_dataset.csv` | Predictors, realized volatility, log realized volatility, and execution/target dates. |

Additional local outputs include `daily_risk_free.csv`, training/validation/test sample CSVs, validation and test predictions, candidate and scheduled portfolio weights, the rebalance schedule, and gross/net daily portfolio values and weights.

Key shareable research outputs are saved under `results/`.

| Location | Contents |
| --- | --- |
| `results/tables/validation_forecast_metrics.csv` | Initial validation forecast comparison. |
| `results/tables/test_forecast_metrics.csv` | Daily test forecast accuracy by ETF. |
| `results/tables/test_model_fits.csv` | Annual fitting cutoffs, training counts, and coefficients. |
| `results/tables/scheduled_forecast_metrics.csv` | Forecast accuracy on actual portfolio signal dates. |
| `results/tables/portfolio_performance.csv` | Gross/net CAGR, volatility, Sharpe, drawdown, turnover, and cumulative return. |
| `results/tables/average_daily_allocation.csv` | Average starting weights for daily holding returns. |
| `results/figures/net_cumulative_value.png` | Growth after trading costs. |
| `results/figures/net_drawdowns.png` | Drawdowns after trading costs. |
| `results/figures/average_allocation.png` | Average daily starting allocations, including weight drift. |

Performance CSVs use decimal units for returns, volatility, drawdown, and turnover. The printed performance table converts these to percentages. Initial trading costs are included in the first holding-period return and the original capital is included when measuring drawdown. CAGR and turnover are annualized using the number of holding sessions and 252 sessions per year. Sharpe uses the sample mean and standard deviation of daily excess returns with square-root-of-252 scaling. Recurring turnover excludes initial investment. Terminal liquidation costs are excluded.

The January 2024 diagnostic additionally creates `spy_hyg_2024_01.csv` and `spy_hyg_2024_01_query.json` under `data/raw/` when run separately.

Raw and processed datasets stay local and are excluded from Git. Teammates obtain their copies by running the retrieval workflow with their own authorized WRDS access. Keep credentials out of source files and commits.

## Reference results from the verified extract

The development extract contained 55,001 raw observations and produced a panel with 5,031 dates and 11 ETFs. Its dates matched the exchange calendar exactly. It contained two missing observed returns, on DBC's first recorded date of February 3, 2006 and HYG's first recorded date of April 11, 2007.

The panel also contains missing cells before those ETFs' available histories. With complete 252-session predictor windows required, April 10, 2008 was the first eligible signal date across all 11 ETFs. Individual ETFs with earlier histories have earlier complete examples. Refreshed CRSP releases may revise historical observations, so use these counts as comparison points and retain the query metadata.

The verified test backtest contains 71 complete windows and 1,491 holding sessions, from the January 15, 2020 execution close through December 19, 2025. Its net results were as follows.

| Portfolio | Total return | CAGR | Annualized volatility | Sharpe | Maximum drawdown |
| --- | --- | --- | --- | --- | --- |
| Equal weight | 47.3715% | 6.7737% | 11.9306% | 0.3727 | -22.1377% |
| Historical inverse volatility | 29.9459% | 4.5268% | 9.5445% | 0.2160 | -20.7897% |
| Forecast inverse volatility | 30.5560% | 4.6095% | 9.3802% | 0.2266 | -20.7840% |

OLS reduced test RMSE for 10 of 11 ETFs, both across daily forecasts and on the scheduled signal dates. TLT had higher forecast error. Forecast-based allocation modestly improved performance over historical inverse volatility. Equal weighting had the highest return and Sharpe, along with higher volatility and a deeper drawdown. These comparisons describe this sample and specification.

## Research extensions

Additional modules, scripts, and notebooks extend the original comparison. They are exploratory follow-ups to a test period that has already been inspected, so they explain mechanisms and limitations rather than provide new independent tests. They run after the original data, forecast, and backtest workflow and need no new dependencies.

### Modules

Located in `src/quantitative_investment_research/`.

- `forecast_diagnostics.py` — RMSE, bias, and QLIKE by ETF, year, and asset group; cross-sectional risk-rank accuracy; allocation distances; calibration summaries.
- `attribution.py` — exact asset and trading-fee contributions to backtest return, with reconciliation checks and portfolio-to-portfolio comparison.
- `experiments.py` — compares equal weight, historical inverse volatility, volatility-only OLS, full OLS, and an oracle inverse-volatility portfolio, gross and net. The oracle uses realized future volatility, so it is an untradeable diagnostic, not an upper bound.
- `inference.py` — paired moving-block bootstrap intervals for forecast loss and portfolio CAGR, volatility, and Sharpe differences. Intervals are exploratory and conditional on the existing forecasts; they are not confirmatory evidence.

`forecasting.py` and `reporting.py` gained optional arguments (`predictor_columns` for the OLS functions; `output_dir` and `filename_prefix` for `plot_portfolio_comparison`). Existing calls reproduce the original results.

### Scripts

`python main.py` runs these three scripts automatically after the original workflow. To rerun them alone, run the following from the repository root with `.venv` activated, after the original workflow has produced the local inputs.

| Script | Result | Output folder under `results/experiments/` |
| --- | --- | --- |
| `scripts/run_model_comparison.py` | Fits the volatility-only and full OLS models, evaluates forecasts by ETF, year, and asset group, and backtests all five portfolios. Writes `settings.json` and `COMPLETE.txt`. | `model_comparison/` |
| `scripts/run_statistical_analysis.py` | Bootstraps forecast-loss and net portfolio differences at several block lengths. Requires a finished model comparison. Accepts `--n-bootstrap` (default 2000, minimum 100) and `--seed` (default 347). | `statistical_analysis/` |
| `scripts/run_allocation_diagnostics.py` | Compares risk rankings and target weights with the hindsight oracle and attributes gross and net return differences between the historical and forecast portfolios. | `allocation_diagnostics/` |

```bash
python scripts/run_model_comparison.py
python scripts/run_statistical_analysis.py --n-bootstrap 2000
python scripts/run_allocation_diagnostics.py
```

Each script overwrites its own folder on a rerun. The statistical analysis refuses to start unless `model_comparison/COMPLETE.txt` exists, and its `settings.json` records input hashes, the seed, and block lengths.

Alternatively, one command runs all four modules and saves everything to a single folder.

```bash
python -m quantitative_investment_research.experiments --n-bootstrap 2000
```

That folder is `results/experiments/research_extensions/` and must be empty (hidden files are ignored). Results are built in a hidden `.research_extensions.partial` folder and moved into place only after every step succeeds, so a failed run leaves the destination untouched and can simply be rerun. Use `--output-dir` and `--seed` to repeat a run elsewhere. A run is complete only when `COMPLETE.txt` is present; `settings.json` records assumptions, input hashes, seed, and block lengths. The notebooks below look for the per-script folders first and fall back to `research_extensions/`.

### Tests

The tests read the saved files in `data/processed/` (gitignored) and `results/tables/`, so run the original workflow first; they cannot pass on a fresh clone. They use `unittest`, so `pytest` is not required.

```bash
python -m unittest discover -s tests -p 'test_research_extensions.py' -v
```

## Portfolio Wind Tunnel

`portfolio-wind-tunnel/` is a static, buildless browser app for exploring the results. It needs no npm install, build step, analytics, remote fonts, or runtime services. The browser receives only the test-period return panel, risk-free returns, scheduled forecasts and targets, and provenance hashes, with no credentials or raw WRDS data.

- **Historical replay** — the three original strategies with drifting daily allocations, a timeline, event shortcuts, and value and drawdown charts.
- **Hindsight dial** — interpolates log volatility between an original forecast and the realized next-window volatility, recomputing inverse-volatility weights and the full portfolio at every setting. It uses future information and is untradeable.
- **Forecast fragility** — seeded Gaussian log-volatility noise, 100/250/500 simulations in a Web Worker, and a histogram of annual returns. These are sensitivity scenarios, not bootstrap confidence intervals or return forecasts.
- **Research evidence** — the three original portfolios are recomputed in the browser. Volatility-only, oracle, rank-accuracy, and bootstrap figures are typed in from the research-extensions run and are not recomputed.
- **Data and methodology** — input inventory with SHA-256 hashes and a JSON export of inputs, settings, and outcomes.

### Open it

The site is hosted on GitHub Pages at **https://ahteshamalvi.github.io/quantitative-investment-research/**. It is redeployed by `.github/workflows/pages.yml` whenever `portfolio-wind-tunnel/dist/` changes on `main`.

### Run it locally

Serve the `dist/` folder over HTTP from the repository root. Opening `index.html` directly does not work because data loading and the simulation worker need a server.

```bash
python3 -m http.server 8000 --directory portfolio-wind-tunnel/dist
```

Open http://localhost:8000 in a current browser (Chrome, Edge, Firefox, or Safari). A local server adds no authentication; the site is public to anyone who can reach the port.

### Verify and regenerate

Node.js 18 or newer is needed only for the parity check, and pandas only for regenerating the data. Running the site needs neither.

```bash
# Re-export dist/data.json from data/processed/ and the source files (run after the main workflow)
python portfolio-wind-tunnel/scripts/prepare_data.py

# Check the browser engine against the archived net backtests
node portfolio-wind-tunnel/scripts/check_parity.cjs
```

The parity check compares all 1,492 daily portfolio values for each strategy with `data/processed/net_backtest_*.csv`, requiring agreement within 1e-10 (observed about 5e-14). It also tests the hindsight endpoint, seed reproducibility, distinct seeds, and weight normalization, then reports whether the bundled source hashes still match the files on disk. If it reports a hash difference, re-run `prepare_data.py`. Both scripts default to this repository as the archive root, and accept another root as an argument.

### Calculation contract

- Long-only, fully invested weights, rebalanced every 21 sessions, executed at the next session's close. Prior holdings earn the execution-day return before trades.
- Costs are 5 bp per dollar traded, with the post-cost target equation solved by bisection. The initial cost enters the first holding return, and initial trades are excluded from annual turnover.
- 252-session annualization, sample standard deviation, and daily risk-free excess returns for Sharpe. Drawdown includes original capital as a possible peak.
- The hindsight cost control changes costs for its three comparisons only. The perturbation experiment always uses 5 bp.
- Nothing is fitted or selected on the test results. A lower RMSE, or even perfect volatility knowledge, does not guarantee a better portfolio.

### Editing

`dist/index.html` and `dist/style.css` hold the interface, `dist/app.js` the interactions and charts, `dist/engine.js` the portfolio calculations, and `dist/worker.js` the perturbation simulations.

## Notebooks

The notebooks in `notebooks/` are meant to be run top to bottom with the project's Python 3.12 environment selected. They make no WRDS connections and read only local files.

| Notebook | Question | Run first |
| --- | --- | --- |
| `01_data_review.ipynb` | How does the CRSP extract become daily predictors, future targets, and chronological samples? | `python main.py` |
| `02_results_analysis.ipynb` | Does lower forecast error lead to better portfolio outcomes? It recomputes the core results with the existing modules. | `python main.py` |
| `03_forecasts_to_allocations.ipynb` | Why can a better forecast produce only a small portfolio improvement? Follows forecast, target weights, trading, asset returns, and costs, with the oracle diagnostic. | `scripts/run_allocation_diagnostics.py` |
| `04_forecast_model_comparison.ipynb` | Which predictors add useful information? Compares the historical baseline with volatility-only and full OLS under the same sample and allocation rule. | `scripts/run_model_comparison.py` |
| `05_statistical_reliability.ipynb` | How reliable are the apparent improvements? Shows bootstrap intervals and block-length sensitivity for forecast losses and net CAGR, volatility, and Sharpe. | `scripts/run_model_comparison.py`, then `scripts/run_statistical_analysis.py` |

Notebooks 03–05 save their figures to `results/figures/research_extensions/<notebook name>/`. Notebook 05 loads saved bootstrap draws; its optional cells can recompute the central settings.

## Diagnostics and troubleshooting

Run these individually when inspecting access or intermediate data.

```bash
python scripts/check_wrds.py
python scripts/pull_wrds_sample.py
python scripts/check_data_coverage.py
```

- **Import error for `quantitative_investment_research`** — Activate `.venv` and run `python -m pip install -r requirements.txt` from the repository root.
- **WRDS authentication or connection failure** — Confirm browser login works, complete WRDS Duo enrollment, and approve the authentication request triggered by the Python connection.
- **Segmentation fault during datetime conversion** — Check `python --version`. The verified fix for the development environment was recreating `.venv` with Python 3.12 and reinstalling dependencies.
- **Calendar comparison failure** — Inspect the reported dates before changing or filling observations. The calendar check compares dates across the entire requested retrieval period.
- **Unexpected missing returns, duplicates, or identifier changes** — Inspect the saved raw extract and query settings before using the data for model fitting.

To obtain additional Python crash diagnostics for the workflow, run the failing individual script with the fault handler enabled, for example the following.

```bash
python -X faulthandler -u scripts/pull_wrds_data.py
```

## Data documentation

- [CRSP US Stock and Indexes Database Guide, File Format 2.0](https://www.crsp.org/wp-content/uploads/guides/CRSP_US_Stock_%26_Indexes_Database_Guide_Flat_File_Format_2.0.pdf)
- [WRDS multi-factor authentication](https://wrds-www.wharton.upenn.edu/pages/about/log-in-to-wrds-using-two-factor-authentication/)
- [WRDS data download and analysis policy](https://wrds-www.wharton.upenn.edu/pages/about/data-download-and-analysis-policy/)


- [Kenneth French daily factor description](https://mba.tuck.dartmouth.edu/pages/Faculty/ken.french/Data_Library/f-f_factors.html)
