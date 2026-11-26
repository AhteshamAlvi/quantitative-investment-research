"""Build forward targets and join them to the trailing predictors."""

import numpy as np
import pandas as pd

from quantitative_investment_research import config
from quantitative_investment_research.features import build_forward_targets


def main():
    returns = pd.read_csv(
        config.PROCESSED_DATA_DIR / "etf_return_panel.csv",
        index_col="date",
        parse_dates=["date"],
    )

    returns = returns.reindex(columns=list(config.TICKERS))

    features = pd.read_csv(
        config.PROCESSED_DATA_DIR / "etf_trailing_features.csv",
        index_col=["date", "ticker"],
        parse_dates=["date"],
    )

    targets = build_forward_targets(returns)
    dataset = features.join(targets, how="left", validate="one_to_one")

    output_path = config.PROCESSED_DATA_DIR / "etf_model_dataset.csv"
    dataset.to_csv(output_path)

    # Independently check one target against its explicit return slice.
    eligible = dataset.xs("SPY", level="ticker").dropna()
    eligible = eligible.loc[
        config.TRAIN_START_DATE:config.TRAIN_END_DATE
    ]

    if eligible.empty:
        raise ValueError("No complete SPY training examples found.")

    signal_date = eligible.index[0]
    example = eligible.iloc[0]

    signal_position = returns.index.get_loc(signal_date)
    first_position = signal_position + config.EXECUTION_LAG + 1
    stop_position = first_position + config.FORECAST_HORIZON

    holding_returns = returns["SPY"].iloc[
        first_position:stop_position
    ]

    manual_volatility = (
        holding_returns.std(ddof=config.VOLATILITY_DDOF)
        * np.sqrt(config.TRADING_DAYS_PER_YEAR)
    )

    if len(holding_returns) != config.FORECAST_HORIZON:
        raise ValueError("The example has an incorrect holding-window length.")

    if holding_returns.index[0] != example["target_start_date"]:
        raise ValueError("The target start date is misaligned.")

    if holding_returns.index[-1] != example["target_end_date"]:
        raise ValueError("The target end date is misaligned.")

    if not np.isclose(
        manual_volatility,
        example["realized_volatility"],
        rtol=1e-10,
        atol=1e-12,
    ):
        raise ValueError("The forward target failed the independent check.")

    print("\nExample SPY training observation:")
    print("Signal date:", signal_date.date())
    print(example.to_string())

    print("\nIndependent target check:")
    print("Returns in holding window:", len(holding_returns))
    print("Volatility from explicit slice:", manual_volatility)
    print("Passed.")

    print("\nComplete examples per ETF across the retrieved history:")
    print(dataset.dropna().groupby(level="ticker").size().to_string())

    print(f"\nSaved model dataset to {output_path}")


if __name__ == "__main__":
    main()