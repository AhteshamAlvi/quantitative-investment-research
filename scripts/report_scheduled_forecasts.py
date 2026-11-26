"""Compare forecast accuracy on actual portfolio signal dates."""

import numpy as np
import pandas as pd

from quantitative_investment_research import config


def main():
    predictions = pd.read_csv(
        config.PROCESSED_DATA_DIR / "test_predictions.csv",
        index_col=["date", "ticker"],
        parse_dates=[
            "date",
            "execution_date",
            "target_start_date",
            "target_end_date",
        ],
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

    records = []

    for ticker in config.TICKERS:
        fund = predictions.xs(ticker, level="ticker")
        scheduled = fund.reindex(schedule.index)

        required_columns = [
            "realized_volatility",
            "baseline_volatility",
            "forecast_volatility",
        ]

        if scheduled[required_columns].isna().any().any():
            raise ValueError(f"{ticker}: a scheduled forecast is missing.")

        for column in (
            "execution_date",
            "target_start_date",
            "target_end_date",
        ):
            if not scheduled[column].equals(schedule[column]):
                raise ValueError(
                    f"{ticker}: scheduled {column} values do not match."
                )

        actual = scheduled["realized_volatility"]
        baseline_error = scheduled["baseline_volatility"] - actual
        forecast_error = scheduled["forecast_volatility"] - actual

        baseline_rmse = np.sqrt((baseline_error ** 2).mean())
        forecast_rmse = np.sqrt((forecast_error ** 2).mean())

        improvement = (
            100 * (1 - forecast_rmse / baseline_rmse)
            if baseline_rmse > 0
            else np.nan
        )

        records.append({
            "ticker": ticker,
            "scheduled_forecasts": len(scheduled),
            "baseline_rmse": baseline_rmse,
            "forecast_rmse": forecast_rmse,
            "rmse_improvement_pct": improvement,
            "baseline_bias": baseline_error.mean(),
            "forecast_bias": forecast_error.mean(),
        })

    metrics = pd.DataFrame(records).set_index("ticker")

    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)

    output_path = (
        config.TABLES_DIR / "scheduled_forecast_metrics.csv"
    )
    metrics.to_csv(output_path)

    print("\nForecast accuracy on portfolio signal dates:")
    print(metrics.to_string(float_format=lambda value: f"{value:.6f}"))

    print(f"\nSaved to {output_path}")


if __name__ == "__main__":
    main()