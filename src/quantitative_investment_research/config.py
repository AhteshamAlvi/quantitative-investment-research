"""Shared settings for the ETF forecasting and portfolio study."""

from pathlib import Path


# Repository paths for the current editable installation.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

RESULTS_DIR = PROJECT_ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"


# ETF universe.
TICKERS = (
    "SPY",
    "IWM",
    "EFA",
    "EEM",
    "AGG",
    "TLT",
    "LQD",
    "HYG",
    "VNQ",
    "GLD",
    "DBC",
)


# Retrieve earlier data to support trailing predictors.
DATA_START_DATE = "2006-01-01"
DATA_END_DATE = "2025-12-31"


# Research periods.
TRAIN_START_DATE = "2008-01-01"
TRAIN_END_DATE = "2016-12-31"

VALIDATION_START_DATE = "2017-01-01"
VALIDATION_END_DATE = "2019-12-31"

TEST_START_DATE = "2020-01-01"
TEST_END_DATE = "2025-12-31"


# Predictor and volatility calculations.
LOOKBACK_WINDOWS = (20, 60, 252)
HISTORICAL_VOLATILITY_WINDOW = 60
FORECAST_HORIZON = 21

TRADING_DAYS_PER_YEAR = 252
VOLATILITY_DDOF = 1


# Portfolio execution.
REBALANCE_INTERVAL = 21
EXECUTION_LAG = 1
INITIAL_PORTFOLIO_VALUE = 1.0

# Five basis points per dollar bought or sold.
TRANSACTION_COST_RATE = 0.0005