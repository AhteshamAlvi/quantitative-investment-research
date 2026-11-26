"""Download and validate SPY/HYG daily returns for January 2024."""

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import wrds

from quantitative_investment_research.data import (
    CRSP_DAILY_QUERY,
    fetch_daily_returns,
)


def main():
    tickers = ["SPY", "HYG"]
    start_date = "2024-01-01"
    end_date = "2024-01-31"

    project_root = Path(__file__).resolve().parents[1]
    output_directory = project_root / "data" / "raw"
    output_directory.mkdir(parents=True, exist_ok=True)

    connection = wrds.Connection()

    try:
        returns = fetch_daily_returns(
            connection,
            tickers=tickers,
            start_date=start_date,
            end_date=end_date,
        )
    finally:
        connection.close()

    data_path = output_directory / "spy_hyg_2024_01.csv"
    returns.to_csv(data_path, index=False)

    metadata = {
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "tickers": tickers,
        "start_date": start_date,
        "end_date": end_date,
        "return_units": "decimal",
        "query": CRSP_DAILY_QUERY,
        "row_count": len(returns),
    }

    metadata_path = output_directory / "spy_hyg_2024_01_query.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("\nFund identities:")
    print(
        returns[["ticker", "permno", "security_name"]]
        .drop_duplicates()
        .to_string(index=False)
    )

    print("\nCoverage summary:")
    print(
        returns.groupby("ticker").agg(
            rows=("date", "size"),
            first_date=("date", "min"),
            last_date=("date", "max"),
            permnos=("permno", "nunique"),
            missing_returns=("total_return", lambda values: values.isna().sum()),
        ).to_string()
    )

    print("\nMissing-return flag counts:")
    print(
        returns.groupby(
            ["ticker", "missing_return_flag"],
            dropna=False,
        ).size().to_string()
    )

    print("\nFirst five rows per ETF:")
    print(returns.groupby("ticker").head(5).to_string(index=False))

    expected_dates = pd.bdate_range(start_date, end_date).difference(
        pd.to_datetime(["2024-01-01", "2024-01-15"])
    )

    problems = []

    if set(returns["ticker"].dropna()) != set(tickers):
        problems.append("The result does not contain exactly SPY and HYG.")

    if returns[["ticker", "permno", "date"]].isna().any().any():
        problems.append("An identifier or date is missing.")

    if returns.duplicated(["permno", "date"]).any():
        problems.append("Duplicate PERMNO/date observations were returned.")

    if returns["total_return"].isna().any():
        problems.append("Daily total returns contain missing values.")

    if (returns["total_return"] < -1).any():
        problems.append("A daily simple return is below -100%.")

    for ticker in tickers:
        fund = returns.loc[returns["ticker"] == ticker]
        actual_dates = pd.DatetimeIndex(fund["date"]).sort_values()

        if fund["permno"].nunique() != 1:
            problems.append(f"{ticker} does not have exactly one PERMNO.")

        if not actual_dates.equals(expected_dates):
            problems.append(f"{ticker} does not have the expected 21 dates.")

    print(f"\nSaved data to {data_path}")
    print(f"Saved query settings to {metadata_path}")

    if problems:
        raise ValueError("\n".join(problems))

    print("\nSample passed the automated checks.")
    print("Review the printed fund names and return values as well.")


if __name__ == "__main__":
    main()