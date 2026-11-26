"""Run the three portfolios before transaction costs."""

import numpy as np
import pandas as pd

from quantitative_investment_research import config
from quantitative_investment_research.backtest import run_gross_backtest


def main():
    returns = pd.read_csv(
        config.PROCESSED_DATA_DIR / "etf_return_panel.csv",
        index_col="date",
        parse_dates=["date"],
    )

    schedule = pd.read_csv(
        config.PROCESSED_DATA_DIR / "test_rebalance_schedule.csv",
        index_col="signal_date",
        parse_dates=[
            "signal_date",
            "execution_date",
            "target_start_date",
            "target_end_date",
        ],
    )

    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)

    summary_records = []

    for name in ("equal_weight", "historical", "forecast"):
        targets = pd.read_csv(
            config.PROCESSED_DATA_DIR
            / f"test_target_weights_{name}.csv",
            index_col="signal_date",
            parse_dates=["signal_date"],
        )

        daily, daily_weights = run_gross_backtest(
            returns,
            schedule,
            targets,
        )

        # Independently verify the first earned portfolio return.
        first_holding_date = schedule["target_start_date"].iloc[0]

        expected_return = (
            targets.iloc[0] * returns.loc[first_holding_date]
        ).sum()

        actual_return = daily.loc[
            first_holding_date, "portfolio_return"
        ]

        if not np.isclose(
            actual_return,
            expected_return,
            rtol=1e-10,
            atol=1e-12,
        ):
            raise ValueError(f"{name}: first-return check failed.")

        if not np.allclose(daily_weights.sum(axis=1), 1.0):
            raise ValueError(f"{name}: closing weights do not sum to one.")

        if daily["rebalanced"].sum() != len(schedule):
            raise ValueError(f"{name}: incorrect number of executions.")

        daily.to_csv(
            config.PROCESSED_DATA_DIR / f"gross_backtest_{name}.csv"
        )

        daily_weights.to_csv(
            config.PROCESSED_DATA_DIR / f"gross_daily_weights_{name}.csv"
        )

        summary_records.append({
            "portfolio": name,
            "first_execution": daily.index[0],
            "final_date": daily.index[-1],
            "holding_sessions": len(daily) - 1,
            "executions": int(daily["rebalanced"].sum()),
            "ending_value": daily["portfolio_value"].iloc[-1],
            "total_return": (
                daily["portfolio_value"].iloc[-1]
                / config.INITIAL_PORTFOLIO_VALUE
                - 1
            ),
            "total_one_way_turnover": daily["one_way_turnover"].sum(),
        })

    summary = pd.DataFrame(summary_records).set_index("portfolio")
    summary.to_csv(config.TABLES_DIR / "gross_backtest_summary.csv")

    print("\nGross backtest summary:")
    print(summary.to_string(float_format=lambda value: f"{value:.6f}"))

    print("\nFirst-return, closing-weight, and execution-count checks passed.")
    print("Saved daily portfolio values and closing weights.")


if __name__ == "__main__":
    main()