"""Inspect validation forecast bias and prediction ranges."""

import pandas as pd

from quantitative_investment_research import config


def main():
    predictions = pd.read_csv(
        config.PROCESSED_DATA_DIR / "validation_predictions.csv",
        parse_dates=["date"],
    )

    predictions["baseline_error"] = (
        predictions["baseline_volatility"]
        - predictions["realized_volatility"]
    )

    predictions["forecast_error"] = (
        predictions["forecast_volatility"]
        - predictions["realized_volatility"]
    )

    summary = predictions.groupby("ticker").agg(
        actual_mean=("realized_volatility", "mean"),
        baseline_mean=("baseline_volatility", "mean"),
        forecast_mean=("forecast_volatility", "mean"),
        baseline_bias=("baseline_error", "mean"),
        forecast_bias=("forecast_error", "mean"),
        forecast_min=("forecast_volatility", "min"),
        forecast_max=("forecast_volatility", "max"),
        actual_min=("realized_volatility", "min"),
        actual_max=("realized_volatility", "max"),
    )

    print("\nValidation forecast diagnostics:")
    print(summary.to_string(float_format=lambda value: f"{value:.6f}"))

    print("\nPositive bias means volatility was overpredicted on average.")
    print("Negative bias means volatility was underpredicted on average.")

    output_path = config.TABLES_DIR / "validation_forecast_diagnostics.csv"
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_path)

    print(f"\nSaved diagnostics to {output_path}")


if __name__ == "__main__":
    main()