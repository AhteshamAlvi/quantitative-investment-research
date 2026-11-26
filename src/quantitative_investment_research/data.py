"""Retrieve CRSP daily total returns from WRDS."""

import numpy as np
import pandas as pd

import csv
from io import StringIO
from zipfile import ZipFile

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

def load_french_risk_free(path):
    """Read daily risk-free returns from the French factor ZIP archive."""

    with ZipFile(path) as archive:
        csv_files = [
            name
            for name in archive.namelist()
            if name.lower().endswith(".csv")
        ]

        if len(csv_files) != 1:
            raise ValueError("Expected exactly one CSV in the factor archive.")

        text = archive.read(csv_files[0]).decode("utf-8-sig")

    rows = []
    header_found = False

    for row in csv.reader(StringIO(text)):
        if not row:
            continue

        fields = [value.strip() for value in row]

        if fields == ["", "Mkt-RF", "SMB", "HML", "RF"]:
            header_found = True
            continue

        date_text = fields[0]

        if len(date_text) == 8 and date_text.isdigit():
            if not header_found or len(fields) != 5:
                raise ValueError("Unexpected daily factor file format.")

            rows.append({
                "date": date_text,
                "risk_free": fields[4],
            })

    if not rows:
        raise ValueError("No daily factor observations found.")

    data = pd.DataFrame(rows)
    data["date"] = pd.to_datetime(
        data["date"],
        format="%Y%m%d",
        errors="raise",
    )

    data["risk_free"] = pd.to_numeric(
        data["risk_free"],
        errors="raise",
    )

    data = data.set_index("date").sort_index()

    if data.index.has_duplicates:
        raise ValueError("Duplicate risk-free dates found.")

    # French files use these values to indicate missing observations.
    if data["risk_free"].isin([-99.99, -999.0]).any():
        raise ValueError("The risk-free series contains missing-value codes.")

    if not np.isfinite(data["risk_free"]).all():
        raise ValueError("The risk-free series contains invalid values.")

    data["risk_free"] = data["risk_free"] / 100

    return data