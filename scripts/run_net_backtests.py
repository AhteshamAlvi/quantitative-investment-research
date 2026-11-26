"""Run all three portfolios with proportional transaction costs."""

import numpy as np
import pandas as pd

from quantitative_investment_research import config
from quantitative_investment_research.backtest import run_net_backtest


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

    summaries = []

    for name in ("equal_weight", "historical", "forecast"):
        targets = pd.read_csv(
            config.PROCESSED_DATA_DIR
            / f"test_target_weights_{name}.csv",
            index_col="signal_date",
            parse_dates=["signal_date"],
        )

        daily, daily_weights = run_net_backtest(
            returns,
            schedule,
            targets,
            transaction_cost_rate=config.TRANSACTION_COST_RATE,
        )

        initial_value = config.INITIAL_PORTFOLIO_VALUE
        rate = config.TRANSACTION_COST_RATE

        expected_initial_cost = initial_value * rate / (1 + rate)

        if not np.isclose(
            daily["transaction_cost"].iloc[0],
            expected_initial_cost,
            rtol=1e-10,
            atol=1e-12,
        ):
            raise ValueError(f"{name}: initial investment cost is incorrect.")

        if not np.allclose(
            daily["transaction_cost"],
            rate * daily["dollars_traded"],
        ):
            raise ValueError(f"{name}: trading costs do not match trade volume.")

        reconstructed_values = (
            initial_value * (1 + daily["portfolio_return"]).cumprod()
        )

        if not np.allclose(
            reconstructed_values,
            daily["portfolio_value"],
        ):
            raise ValueError(f"{name}: return compounding is inconsistent.")

        if (
            daily["portfolio_value"]
            > daily["gross_portfolio_value"] + 1e-10
        ).any():
            raise ValueError(f"{name}: net value exceeds gross value.")

        gross_return = (
            daily["gross_portfolio_value"].iloc[-1] / initial_value - 1
        )
        net_return = daily["portfolio_value"].iloc[-1] / initial_value - 1

        summaries.append({
            "portfolio": name,
            "gross_total_return": gross_return,
            "net_total_return": net_return,
            "cost_drag_percentage_points": 100 * (gross_return - net_return),
            "net_ending_value": daily["portfolio_value"].iloc[-1],
            "total_cash_cost": daily["transaction_cost"].sum(),
            "total_one_way_turnover": daily["one_way_turnover"].sum(),
        })

        daily.to_csv(
            config.PROCESSED_DATA_DIR / f"net_backtest_{name}.csv"
        )

        daily_weights.to_csv(
            config.PROCESSED_DATA_DIR / f"net_daily_weights_{name}.csv"
        )

    summary = pd.DataFrame(summaries).set_index("portfolio")

    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(config.TABLES_DIR / "net_backtest_summary.csv")

    print("\nGross and net portfolio comparison:")
    print(summary.to_string(float_format=lambda value: f"{value:.6f}"))

    print("\nInitial-cost, trade-cost, and return-compounding checks passed.")
    print("Initial investment is charged; terminal liquidation is excluded.")


if __name__ == "__main__":
    main()