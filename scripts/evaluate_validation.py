"""Compare OLS and historical-volatility forecasts on validation data."""

import numpy as np
import pandas as pd

from quantitative_investment_research import config
from quantitative_investment_research.forecasting import (
    fit_ols_model,
    predict_volatility,
)


def main():
    date_columns = [
        "date",
        "execution_date",
        "target_start_date",
        "target_end_date",
    ]

    training = pd.read_csv(
        config.PROCESSED_DATA_DIR / "train_sample.csv",
        index_col=["date", "ticker"],
        parse_dates=date_columns,
    )

    validation = pd.read_csv(
        config.PROCESSED_DATA_DIR / "validation_sample.csv",
        index_col=["date", "ticker"],
        parse_dates=date_columns,
    )

    if training["target_end_date"].max() > pd.Timestamp(
        config.TRAIN_END_DATE
    ):
        raise ValueError("A training target crosses the training cutoff.")

    if validation.index.get_level_values("date").min() <= pd.Timestamp(
        config.TRAIN_END_DATE
    ):
        raise ValueError("Validation signals overlap the training period.")

    metrics = []
    predictions = []
    coefficients = {}

    baseline_column = (
        f"volatility_{config.HISTORICAL_VOLATILITY_WINDOW}"
    )

    for ticker in config.TICKERS:
        train_fund = training.xs(ticker, level="ticker")
        validation_fund = validation.xs(ticker, level="ticker")

        model = fit_ols_model(train_fund)
        forecasts = predict_volatility(model, validation_fund)

        actual = validation_fund["realized_volatility"]
        baseline = validation_fund[baseline_column]

        baseline_rmse = np.sqrt(((baseline - actual) ** 2).mean())
        forecast_rmse = np.sqrt(((forecasts - actual) ** 2).mean())

        improvement = (
            100 * (1 - forecast_rmse / baseline_rmse)
            if baseline_rmse > 0
            else np.nan
        )

        metrics.append({
            "ticker": ticker,
            "training_examples": len(train_fund),
            "validation_examples": len(validation_fund),
            "baseline_rmse": baseline_rmse,
            "forecast_rmse": forecast_rmse,
            "rmse_improvement_pct": improvement,
        })

        fund_predictions = validation_fund[
            [
                "execution_date",
                "target_start_date",
                "target_end_date",
                "realized_volatility",
            ]
        ].copy()

        fund_predictions["baseline_volatility"] = baseline
        fund_predictions["forecast_volatility"] = forecasts
        fund_predictions["ticker"] = ticker

        predictions.append(fund_predictions)
        coefficients[ticker] = model.params

    metrics = pd.DataFrame(metrics).set_index("ticker")

    predictions = (
        pd.concat(predictions)
        .reset_index()
        .set_index(["date", "ticker"])
        .sort_index()
    )

    coefficients = pd.DataFrame(coefficients).T
    coefficients.index.name = "ticker"

    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)

    metrics.to_csv(config.TABLES_DIR / "validation_forecast_metrics.csv")
    coefficients.to_csv(config.TABLES_DIR / "validation_ols_coefficients.csv")
    predictions.to_csv(
        config.PROCESSED_DATA_DIR / "validation_predictions.csv"
    )

    print("\nValidation forecast comparison:")
    print(metrics.to_string(float_format=lambda value: f"{value:.6f}"))

    print("\nOLS coefficients:")
    print(coefficients.to_string(float_format=lambda value: f"{value:.6f}"))

    print("\nPositive RMSE improvement means OLS had lower forecast error.")
    print("Saved validation metrics, coefficients, and predictions.")


if __name__ == "__main__":
    main()