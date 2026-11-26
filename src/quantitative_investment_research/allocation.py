"""Construct portfolio target weights from volatility estimates."""

import numpy as np
import pandas as pd


def inverse_volatility_weights(volatility):
    """Normalize inverse volatility into fully invested target weights.

    Rows represent signal dates.
    Columns represent ETFs.
    """

    if volatility.empty:
        raise ValueError("The volatility table is empty.")

    if volatility.index.has_duplicates:
        raise ValueError("Duplicate signal dates found.")

    if volatility.columns.has_duplicates:
        raise ValueError("Duplicate ETF columns found.")

    values = volatility.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Volatility estimates must be finite.")

    if (values <= 0).any():
        raise ValueError("Volatility estimates must be positive.")

    inverse_volatility = 1.0 / volatility

    weights = inverse_volatility.div(
        inverse_volatility.sum(axis=1),
        axis=0,
    )

    if not np.isfinite(weights.to_numpy()).all():
        raise ValueError("Allocation produced invalid weights.")

    if not np.allclose(weights.sum(axis=1), 1.0):
        raise ValueError("Portfolio weights do not sum to one.")

    return weights


def equal_weights(index, tickers):
    """Assign the same weight to every ETF on each supplied date."""

    tickers = tuple(tickers)

    if not tickers or len(set(tickers)) != len(tickers):
        raise ValueError("ETF tickers must be nonempty and unique.")

    return pd.DataFrame(
        1.0 / len(tickers),
        index=index,
        columns=list(tickers),
    )