"""Evaluate annual walk-forward volatility forecasts on the test period."""

import numpy as np
import pandas as pd

from quantitative_investment_research import config
from quantitative_investment_research.forecasting import (
    generate_test_forecasts,
)


def main():
    dataset = pd.read_csv(
        config.PROCESSED_DATA_DIR / "etf_model_dataset.csv",
        index_col=["date", "ticker"],
        parse_dates=[
            "date",
            "execution_date",
            "target_start_date",
            "target_end_date",
        ],
    )

    predictions, fit_records = generate_test_forecasts(dataset)

    if (
        fit_records["last_training_target_end"]
        > fit_records["fit_cutoff"]
    ).any():
        raise ValueError("A model used a target beyond its fitting cutoff.")

    metrics = []

    for ticker in config.TICKERS:
        fund = predictions.xs(ticker, level="ticker")

        actual = fund["realized_volatility"]
        baseline_error = fund["baseline_volatility"] - actual
        forecast_error = fund["forecast_volatility"] - actual

        baseline_rmse = np.sqrt((baseline_error ** 2).mean())
        forecast_rmse = np.sqrt((forecast_error ** 2).mean())

        improvement = (
            100 * (1 - forecast_rmse / baseline_rmse)
            if baseline_rmse > 0
            else np.nan
        )

        metrics.append({
            "ticker": ticker,
            "test_examples": len(fund),
            "baseline_rmse": baseline_rmse,
            "forecast_rmse": forecast_rmse,
            "rmse_improvement_pct": improvement,
            "baseline_bias": baseline_error.mean(),
            "forecast_bias": forecast_error.mean(),
            "forecast_min": fund["forecast_volatility"].min(),
            "forecast_max": fund["forecast_volatility"].max(),
        })

    metrics = pd.DataFrame(metrics).set_index("ticker")

    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)

    predictions.to_csv(
        config.PROCESSED_DATA_DIR / "test_predictions.csv"
    )
    metrics.to_csv(
        config.TABLES_DIR / "test_forecast_metrics.csv"
    )
    fit_records.to_csv(
        config.TABLES_DIR / "test_model_fits.csv",
        index=False,
    )

    print("\nTest forecast comparison:")
    print(metrics.to_string(float_format=lambda value: f"{value:.6f}"))

    print("\nSPY annual fitting history:")
    print(
        fit_records.loc[
            fit_records["ticker"] == "SPY",
            [
                "model_year",
                "training_examples",
                "last_training_target_end",
                "first_prediction_signal",
                "prediction_examples",
            ],
        ].to_string(index=False)
    )

    print(f"\nFitted models: {len(fit_records)}")
    print("Saved test predictions, metrics, and fitting records.")


if __name__ == "__main__":
    main()