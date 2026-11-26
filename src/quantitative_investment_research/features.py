"""Construct predictors and targets from daily ETF returns."""

import numpy as np
import pandas as pd

from quantitative_investment_research import config


def build_trailing_features(returns):
    """Calculate trailing volatility and cumulative-return predictors.

    Each row uses information available through its date.
    Every calculation requires a complete lookback window.
    """

    if not returns.index.is_monotonic_increasing:
        raise ValueError("Return dates must be sorted chronologically.")

    if returns.index.has_duplicates:
        raise ValueError("Return dates must be unique.")

    frames = []

    for ticker in returns.columns:
        daily_returns = returns[ticker]
        features = pd.DataFrame(index=returns.index)

        for window in config.LOOKBACK_WINDOWS:
            features[f"volatility_{window}"] = (
                daily_returns
                .rolling(window, min_periods=window)
                .std(ddof=config.VOLATILITY_DDOF)
                * np.sqrt(config.TRADING_DAYS_PER_YEAR)
            )

            features[f"return_{window}"] = (
                (1 + daily_returns)
                .rolling(window, min_periods=window)
                .apply(np.prod, raw=True)
                - 1
            )

        features["ticker"] = ticker
        frames.append(features)

    result = pd.concat(frames)
    result.index.name = "date"

    return result.reset_index().set_index(["date", "ticker"]).sort_index()


def build_forward_targets(returns):
    """Build forward realized-volatility targets for daily signal dates.

    With a one-session execution lag, the holding window begins at t+2.
    Incomplete windows remain missing.
    """

    if not returns.index.is_monotonic_increasing:
        raise ValueError("Return dates must be sorted chronologically.")

    if returns.index.has_duplicates:
        raise ValueError("Return dates must be unique.")

    horizon = config.FORECAST_HORIZON
    lag = config.EXECUTION_LAG
    window_end_offset = lag + horizon

    dates = pd.Series(returns.index, index=returns.index)

    execution_dates = dates.shift(-lag)
    target_start_dates = dates.shift(-(lag + 1))
    target_end_dates = dates.shift(-window_end_offset)

    frames = []

    for ticker in returns.columns:
        realized_volatility = (
            returns[ticker]
            .rolling(horizon, min_periods=horizon)
            .std(ddof=config.VOLATILITY_DDOF)
            .shift(-window_end_offset)
            * np.sqrt(config.TRADING_DAYS_PER_YEAR)
        )

        targets = pd.DataFrame(index=returns.index)

        targets["execution_date"] = execution_dates
        targets["target_start_date"] = target_start_dates
        targets["target_end_date"] = target_end_dates
        targets["realized_volatility"] = realized_volatility

        positive_volatility = realized_volatility.where(
            realized_volatility > 0
        )
        targets["log_realized_volatility"] = np.log(
            positive_volatility
        )

        targets["ticker"] = ticker
        frames.append(targets)

    result = pd.concat(frames)
    result.index.name = "date"

    return result.reset_index().set_index(["date", "ticker"]).sort_index()