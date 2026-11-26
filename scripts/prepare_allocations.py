"""Calculate daily candidate weights for the three test portfolios."""

import numpy as np
import pandas as pd

from quantitative_investment_research import config
from quantitative_investment_research.allocation import (
    equal_weights,
    inverse_volatility_weights,
)


def main():
    predictions = pd.read_csv(
        config.PROCESSED_DATA_DIR / "test_predictions.csv",
        parse_dates=["date"],
    )

    if set(predictions["ticker"]) != set(config.TICKERS):
        raise ValueError("Predictions do not match the expected ETF universe.")

    historical_volatility = predictions.pivot(
        index="date",
        columns="ticker",
        values="baseline_volatility",
    ).sort_index().reindex(columns=list(config.TICKERS))

    forecast_volatility = predictions.pivot(
        index="date",
        columns="ticker",
        values="forecast_volatility",
    ).sort_index().reindex(columns=list(config.TICKERS))

    portfolios = {
        "equal_weight": equal_weights(
            historical_volatility.index,
            config.TICKERS,
        ),
        "historical": inverse_volatility_weights(historical_volatility),
        "forecast": inverse_volatility_weights(forecast_volatility),
    }

    # Check the allocation formula against a simple known example.
    example_volatility = pd.DataFrame(
        {"ETF_A": [0.20], "ETF_B": [0.10]}
    )

    example_weights = inverse_volatility_weights(example_volatility)

    if not np.allclose(
        example_weights.iloc[0].to_numpy(),
        [1 / 3, 2 / 3],
    ):
        raise ValueError("The allocation example failed.")

    print("\nIndependent allocation example passed.")

    first_date = historical_volatility.index[0]
    first_date_weights = {}

    for name, weights in portfolios.items():
        output_path = (
            config.PROCESSED_DATA_DIR
            / f"test_candidate_weights_{name}.csv"
        )

        weights.to_csv(output_path, index_label="date")
        first_date_weights[name] = weights.loc[first_date]

        print(f"\n{name}: {len(weights):,} candidate dates")
        print(f"Saved to {output_path}")

    print(f"\nCandidate weights for {first_date.date()}:")
    print(
        pd.DataFrame(first_date_weights)
        .to_string(float_format=lambda value: f"{value:.6f}")
    )

    print("\nThese are candidate targets for each daily forecast date.")
    print("The backtest will trade only on the scheduled rebalance dates.")


if __name__ == "__main__":
    main()