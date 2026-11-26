"""Generate the core portfolio comparison figures."""

import numpy as np
import pandas as pd

from quantitative_investment_research import config
from quantitative_investment_research.reporting import (
    plot_portfolio_comparison,
)


def main():
    portfolios = {
        "equal_weight": "Equal weight",
        "historical": "Historical inverse volatility",
        "forecast": "Forecast inverse volatility",
    }

    value_series = {}
    allocation_series = {}
    reference_dates = None

    for name, label in portfolios.items():
        daily = pd.read_csv(
            config.PROCESSED_DATA_DIR / f"net_backtest_{name}.csv",
            index_col="date",
            parse_dates=["date"],
        )

        weights = pd.read_csv(
            config.PROCESSED_DATA_DIR / f"net_daily_weights_{name}.csv",
            index_col="date",
            parse_dates=["date"],
        ).loc[:, list(config.TICKERS)]

        if not daily.index.equals(weights.index):
            raise ValueError(f"{name}: value and weight dates differ.")

        if reference_dates is None:
            reference_dates = daily.index
        elif not daily.index.equals(reference_dates):
            raise ValueError("Portfolio evaluation dates differ.")

        if not np.isfinite(daily["portfolio_value"]).all():
            raise ValueError(f"{name}: portfolio values are invalid.")

        if not np.isfinite(weights.to_numpy()).all():
            raise ValueError(f"{name}: portfolio weights are invalid.")

        if not np.allclose(weights.sum(axis=1), 1.0):
            raise ValueError(f"{name}: portfolio weights do not sum to one.")

        value_series[label] = daily["portfolio_value"]

        # Each close supplies the starting weights for the next session.
        # The final close has no subsequent return in the backtest.
        allocation_series[label] = weights.iloc[:-1].mean()

    values = pd.DataFrame(value_series)
    average_weights = pd.DataFrame(allocation_series)
    average_weights.index.name = "ticker"

    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)

    average_weights.to_csv(
        config.TABLES_DIR / "average_daily_allocation.csv"
    )

    output_paths = plot_portfolio_comparison(
        values,
        average_weights,
    )

    print("\nAverage daily starting allocations (%):")
    print(
        (100 * average_weights).to_string(
            float_format=lambda value: f"{value:.2f}"
        )
    )

    print("\nSaved figures:")
    for path in output_paths:
        print(path)


if __name__ == "__main__":
    main()