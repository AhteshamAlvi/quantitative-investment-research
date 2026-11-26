"""Generate the gross/net portfolio performance table."""

import pandas as pd

from quantitative_investment_research import config
from quantitative_investment_research.reporting import portfolio_metrics


def main():
    risk_free = pd.read_csv(
        config.PROCESSED_DATA_DIR / "daily_risk_free.csv",
        index_col="date",
        parse_dates=["date"],
    )["risk_free"]

    records = []
    reference_dates = None

    for name in ("equal_weight", "historical", "forecast"):
        for variant in ("gross", "net"):
            daily = pd.read_csv(
                config.PROCESSED_DATA_DIR
                / f"{variant}_backtest_{name}.csv",
                index_col="date",
                parse_dates=["date"],
            )

            if reference_dates is None:
                reference_dates = daily.index
            elif not daily.index.equals(reference_dates):
                raise ValueError("Portfolio evaluation dates do not match.")

            metrics = portfolio_metrics(daily, risk_free)

            records.append({
                "portfolio": name,
                "variant": variant,
                **metrics,
            })

    performance = pd.DataFrame(records).set_index(
        ["portfolio", "variant"]
    )

    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)

    output_path = config.TABLES_DIR / "portfolio_performance.csv"
    performance.to_csv(output_path)

    # Save decimal units, but print percentage-based metrics as percentages.
    display = performance.copy()

    percentage_columns = {
        "total_return": "total_return_pct",
        "cagr": "cagr_pct",
        "annualized_volatility": "volatility_pct",
        "max_drawdown": "max_drawdown_pct",
        "annualized_one_way_turnover": "annual_turnover_pct",
    }

    for column in percentage_columns:
        display[column] = display[column] * 100

    display = display.rename(columns=percentage_columns)

    print("\nPortfolio performance:")
    print(display.to_string(float_format=lambda value: f"{value:.4f}"))

    print("\nInitial execution:", reference_dates[0].date())
    print("Final holding date:", reference_dates[-1].date())
    print("Maximum drawdown is displayed as a negative percentage.")
    print("Turnover excludes initial investment.")
    print("Saved CSV uses decimal units for percentage-based metrics.")
    print(f"\nSaved to {output_path}")


if __name__ == "__main__":
    main()