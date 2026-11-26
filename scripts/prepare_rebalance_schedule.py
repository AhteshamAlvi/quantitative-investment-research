"""Select scheduled test-period target weights for all portfolios."""

import pandas as pd

from quantitative_investment_research import config
from quantitative_investment_research.backtest import (
    build_rebalance_schedule,
)


def main():
    returns = pd.read_csv(
        config.PROCESSED_DATA_DIR / "etf_return_panel.csv",
        index_col="date",
        parse_dates=["date"],
    )

    features = pd.read_csv(
        config.PROCESSED_DATA_DIR / "etf_trailing_features.csv",
        index_col=["date", "ticker"],
        parse_dates=["date"],
    )

    # Require all expected ETFs and all six predictors on the anchor date.
    wide_features = features.unstack("ticker")
    wide_features = wide_features.reindex(
        columns=pd.MultiIndex.from_product(
            [features.columns, config.TICKERS],
            names=wide_features.columns.names,
        )
    )

    complete_dates = wide_features.notna().all(axis=1)
    eligible_dates = complete_dates.loc[
        config.TRAIN_START_DATE:config.TRAIN_END_DATE
    ]

    eligible_dates = eligible_dates.loc[eligible_dates]

    if eligible_dates.empty:
        raise ValueError("No eligible schedule anchor found.")

    anchor_date = eligible_dates.index[0]

    schedule = build_rebalance_schedule(
        trading_dates=returns.index,
        first_signal_date=anchor_date,
        period_start=config.TEST_START_DATE,
        period_end=config.TEST_END_DATE,
    )

    selected_weights = {}

    for name in ("equal_weight", "historical", "forecast"):
        candidates = pd.read_csv(
            config.PROCESSED_DATA_DIR
            / f"test_candidate_weights_{name}.csv",
            index_col="date",
            parse_dates=["date"],
        )

        weights = candidates.reindex(
            index=schedule.index,
            columns=list(config.TICKERS),
        )

        if weights.isna().any().any():
            raise ValueError(
                f"{name} is missing scheduled target weights."
            )

        selected_weights[name] = weights

    schedule.to_csv(
        config.PROCESSED_DATA_DIR / "test_rebalance_schedule.csv"
    )

    for name, weights in selected_weights.items():
        weights.to_csv(
            config.PROCESSED_DATA_DIR
            / f"test_target_weights_{name}.csv",
            index_label="signal_date",
        )

    print("\nGlobal schedule anchor:", anchor_date.date())
    print("Test-period holding windows:", len(schedule))

    print("\nFirst five scheduled windows:")
    print(schedule.head().to_string())

    print("\nLast five scheduled windows:")
    print(schedule.tail().to_string())

    print("\nSaved schedule and target weights for all three portfolios.")


if __name__ == "__main__":
    main()