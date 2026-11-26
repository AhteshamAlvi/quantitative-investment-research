"""Retrieve the full CRSP ETF sample and report data coverage."""

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import wrds

from quantitative_investment_research import config
from quantitative_investment_research.data import (
    CRSP_DAILY_QUERY,
    fetch_daily_returns,
)


def main():
    connection = wrds.Connection()

    try:
        returns = fetch_daily_returns(
            connection,
            tickers=config.TICKERS,
            start_date=config.DATA_START_DATE,
            end_date=config.DATA_END_DATE,
        )
    finally:
        connection.close()

    config.RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    data_path = config.RAW_DATA_DIR / "etf_daily_returns.csv"
    returns.to_csv(data_path, index=False)

    metadata = {
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "tickers": list(config.TICKERS),
        "start_date": config.DATA_START_DATE,
        "end_date": config.DATA_END_DATE,
        "return_units": "decimal",
        "query": CRSP_DAILY_QUERY,
        "row_count": len(returns),
    }

    metadata_path = config.RAW_DATA_DIR / "etf_daily_returns_query.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print(f"\nSaved {len(returns):,} rows to {data_path}")
    print(f"Saved query settings to {metadata_path}")

    if returns.empty:
        raise ValueError("WRDS returned no observations.")

    problems = []

    actual_tickers = set(returns["ticker"].dropna())
    expected_tickers = set(config.TICKERS)

    if actual_tickers != expected_tickers:
        problems.append(
            f"Ticker mismatch. Missing: {sorted(expected_tickers - actual_tickers)}. "
            f"Unexpected: {sorted(actual_tickers - expected_tickers)}."
        )

    if returns[["ticker", "permno", "date"]].isna().any().any():
        problems.append("Some identifier or date values are missing.")

    duplicate_count = returns.duplicated(["permno", "date"]).sum()

    if duplicate_count:
        problems.append(
            f"Found {duplicate_count} duplicate PERMNO/date observations."
        )

    if returns.duplicated(["ticker", "date"]).any():
        problems.append("Some tickers have multiple observations on one date.")

    invalid_returns = (
        returns["total_return"].notna()
        & (
            ~np.isfinite(returns["total_return"])
            | (returns["total_return"] < -1)
        )
    )

    if invalid_returns.any():
        problems.append("Some returns are nonfinite or below -100%.")

    print("\nFund identities:")
    print(
        returns[["ticker", "permno", "security_name"]]
        .drop_duplicates()
        .sort_values(["ticker", "permno", "security_name"])
        .to_string(index=False)
    )

    coverage = returns.groupby("ticker").agg(
        rows=("date", "size"),
        first_date=("date", "min"),
        last_date=("date", "max"),
        permnos=("permno", "nunique"),
        missing_returns=("total_return", lambda values: values.isna().sum()),
    )

    print("\nCoverage summary:")
    print(coverage.to_string())

    print("\nMissing-return flag counts:")
    print(
        returns.groupby(
            ["ticker", "missing_return_flag"],
            dropna=False,
        ).size().to_string()
    )

    if (coverage["permnos"] != 1).any():
        problems.append("Some tickers map to multiple PERMNOs; review identities.")

    # Compare dates within each ETF's observed history against SPY.
    # This detects gaps relative to SPY, without treating pre-inception dates
    # as missing observations.
    reference_dates = pd.DatetimeIndex(
        returns.loc[returns["ticker"] == "SPY", "date"]
        .dropna()
        .unique()
    ).sort_values()

    print("\nDate gaps relative to SPY within each ETF's observed history:")

    for ticker, fund in returns.groupby("ticker"):
        fund_dates = pd.DatetimeIndex(
            fund["date"].dropna().unique()
        ).sort_values()

        if fund_dates.empty:
            problems.append(f"{ticker} has no valid dates.")
            continue

        expected_dates = reference_dates[
            (reference_dates >= fund_dates.min())
            & (reference_dates <= fund_dates.max())
        ]

        missing_dates = expected_dates.difference(fund_dates)
        print(f"{ticker}: {len(missing_dates)} missing dates")

        if len(missing_dates):
            print(missing_dates.strftime("%Y-%m-%d").tolist())

    print("\nAutomated structural checks:")

    if problems:
        raise ValueError("\n".join(problems))

    print("Passed.")
    print("Review coverage, missing returns, flags, and date gaps before proceeding.")


if __name__ == "__main__":
    main()