# quantitative-investment-research

Quantitative finance research using real-world data, statistical modeling, and reproducible Python workflows to evaluate investment strategies, portfolio allocation, and financial risk.

This BMGT347 project asks whether better ETF volatility forecasts improve portfolio performance. The planned comparison includes equal weighting, inverse-volatility weighting using trailing 60-day volatility, and inverse-volatility weighting using per-ETF OLS forecasts.

This README currently covers environment setup, WRDS access, data retrieval, and preparation of the modeling dataset. Forecasting, portfolio backtesting, and final reporting instructions will be added as those components are implemented.

## Requirements

- Python 3.12 and Git.
- An individual WRDS account with access to CRSP US stock data, including the Version 2 daily tables.
- Completed WRDS Duo authentication setup.
- Internet access for installing dependencies and downloading the extract.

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

## Obtain and prepare the data

Run the following from the repository root with `.venv` activated.

```bash
python main.py
```

On the first run, WRDS prompts for your own username and password. Approve the Duo request on your registered device. WRDS may offer to create a local `.pgpass` credential file. That file stores credentials for later connections and should remain private on your computer.

The command runs the following workflow in order.

| Step | Script | Result |
| --- | --- | --- |
| Retrieve | `scripts/pull_wrds_data.py` | Downloads all 11 ETFs and saves the original extract and query settings. |
| Prepare | `scripts/prepare_data.py` | Validates the extract and reshapes daily returns into a date-by-ETF panel. |
| Check sessions | `scripts/check_trading_calendar.py` | Compares panel dates against the XNYS exchange calendar. |
| Build predictors | `scripts/prepare_features.py` | Calculates trailing volatility and cumulative returns. |
| Build targets | `scripts/prepare_targets.py` | Calculates forward volatility targets, joins the predictors, and checks an example against an explicit return slice. |

If both the raw extract and its query-settings file already exist, `main.py` reuses them and rebuilds the processed files. A failing script stops the workflow and prints its error. After fixing the cause, rerun the command.

To download a fresh extract and rebuild all processed files, run the following. This replaces the existing raw extract and query settings.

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
| Planned rebalance interval | 21 trading sessions |
| Planned transaction cost | 0.0005 per dollar bought or sold |

The query joins `crsp.stkdlysecurityprimarydata` to `crsp.stksecurityinfohist` by PERMNO and the identifier record's effective dates. It retrieves ticker, PERMNO, historical security name, date, daily total return, and missing-return flag. Each extract's JSON file records the SQL, date range, tickers, row count, and retrieval timestamp.

We use CRSP `dlyret`, which accounts for splits and distributions, directly as a daily simple total return. Values are decimals, so `0.01` represents 1%. The pipeline preserves missing returns and CRSP's literal missing-return flags. Historical name changes are retained in the raw extract.

The predictor table contains daily examples. For a signal at session t, execution occurs at the close of t+1, and the target covers the 21 returns dated t+2 through t+22. Adjacent daily training examples therefore have overlapping target windows. Portfolio rebalancing will use a separate 21-session schedule.

The combined dataset retains incomplete rows, early history, and target timing fields. Model-sample preparation must apply chronological cutoffs and exclude training observations whose targets are unavailable by the fitting cutoff.

## Generated files

| Location | Contents |
| --- | --- |
| `data/raw/etf_daily_returns.csv` | Original full CRSP extract in long format. |
| `data/raw/etf_daily_returns_query.json` | Full-pull query settings and retrieval metadata. |
| `data/processed/etf_return_panel.csv` | One row per date and one column per ETF. |
| `data/processed/etf_trailing_features.csv` | Six predictors per date and ETF. |
| `data/processed/etf_model_dataset.csv` | Predictors, realized volatility, log realized volatility, and execution/target dates. |

The January 2024 diagnostic additionally creates `spy_hyg_2024_01.csv` and `spy_hyg_2024_01_query.json` under `data/raw/` when run separately.

Raw and processed datasets stay local and are excluded from Git. Teammates obtain their copies by running the retrieval workflow with their own authorized WRDS access. Keep credentials out of source files and commits.

## Reference results from the verified extract

The development extract contained 55,001 raw observations and produced a panel with 5,031 dates and 11 ETFs. Its dates matched the exchange calendar exactly. It contained two missing observed returns, on DBC's first recorded date of February 3, 2006 and HYG's first recorded date of April 11, 2007.

The panel also contains missing cells before those ETFs' available histories. With complete 252-session predictor windows required, April 10, 2008 was the first eligible signal date across all 11 ETFs. Individual ETFs with earlier histories have earlier complete examples. Refreshed CRSP releases may revise historical observations, so use these counts as comparison points and retain the query metadata.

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

