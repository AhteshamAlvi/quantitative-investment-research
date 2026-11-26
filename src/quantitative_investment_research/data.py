"""Retrieve CRSP daily total returns from WRDS."""

import numpy as np
import pandas as pd

CRSP_DAILY_QUERY = """
SELECT
    d.permno,
    h.ticker,
    h.securitynm AS security_name,
    d.dlycaldt AS date,
    d.dlyret AS total_return,
    d.dlyretmissflg AS missing_return_flag
FROM crsp.stkdlysecurityprimarydata AS d
JOIN crsp.stksecurityinfohist AS h
    ON d.permno = h.permno
    AND d.dlycaldt >= h.secinfostartdt
    AND (
        d.dlycaldt <= h.secinfoenddt
        OR h.secinfoenddt IS NULL
    )
WHERE h.ticker IN %(tickers)s
    AND d.dlycaldt BETWEEN %(start_date)s AND %(end_date)s
ORDER BY h.ticker, d.dlycaldt
"""


def fetch_daily_returns(connection, tickers, start_date, end_date):
    """Return daily total returns and identifiers for the requested ETFs."""

    parameters = {
        "tickers": tuple(tickers),
        "start_date": start_date,
        "end_date": end_date,
    }

    return connection.raw_sql(
        CRSP_DAILY_QUERY,
        params=parameters,
        date_cols=["date"],
    )

def load_return_panel(path, tickers):
    """Load and validate a saved CRSP extract, then build a return panel."""

    tickers = tuple(tickers)

    if not tickers or len(set(tickers)) != len(tickers):
        raise ValueError("Expected tickers must be nonempty and unique.")

    data = pd.read_csv(
        path,
        keep_default_na=False,
        na_values={"total_return": [""]},
        dtype={
            "ticker": "string",
            "permno": "Int64",
            "total_return": "float64",
        },
    )

    required_columns = {"date", "ticker", "permno", "total_return"}
    missing_columns = required_columns.difference(data.columns)

    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    if data.empty:
        raise ValueError("The return extract is empty.")

    data["date"] = pd.to_datetime(
        data["date"],
        format="%Y-%m-%d",
        errors="raise",
    )

    if data[["date", "ticker", "permno"]].isna().any().any():
        raise ValueError("An observation has a missing date or identifier.")

    if data["ticker"].str.strip().eq("").any():
        raise ValueError("An observation has an empty ticker.")

    if set(data["ticker"]) != set(tickers):
        raise ValueError("The extract does not match the expected ETF universe.")

    if data.duplicated(["ticker", "date"]).any():
        raise ValueError("Duplicate ticker/date observations found.")

    if data.duplicated(["permno", "date"]).any():
        raise ValueError("Duplicate PERMNO/date observations found.")

    identifiers_per_ticker = data.groupby("ticker")["permno"].nunique()

    if identifiers_per_ticker.ne(1).any():
        raise ValueError("A ticker maps to multiple PERMNOs.")

    tickers_per_identifier = data.groupby("permno")["ticker"].nunique()

    if tickers_per_identifier.ne(1).any():
        raise ValueError("A PERMNO maps to multiple requested tickers.")

    observed_returns = data["total_return"].dropna()

    if not np.isfinite(observed_returns).all():
        raise ValueError("Nonfinite return values found.")

    if observed_returns.lt(-1).any():
        raise ValueError("A daily simple return is below -100%.")

    panel = data.pivot(
        index="date",
        columns="ticker",
        values="total_return",
    )

    return panel.sort_index().reindex(columns=list(tickers))