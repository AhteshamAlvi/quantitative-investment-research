"""Compare model specifications using matched samples and trading rules."""

import json

from quantitative_investment_research import config
from quantitative_investment_research.experiments import (
    MODEL_SPECIFICATIONS,
    compare_models,
    load_inputs,
)
from quantitative_investment_research.forecast_diagnostics import (
    calibration_summary,
    summarize_forecasts,
)
from quantitative_investment_research.reporting import (
    plot_portfolio_comparison,
)

import pandas as pd


def main():
    output_dir = (
        config.RESULTS_DIR
        / "experiments"
        / "model_comparison"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    completion_file = output_dir / "COMPLETE.txt"

    # An interrupted rerun must not leave an old completion marker.
    completion_file.unlink(missing_ok=True)

    def save(name, table):
        table.to_csv(output_dir / f"{name}.csv")

    print("Loading the existing processed data...", flush=True)
    dataset, returns, schedule, risk_free = load_inputs()

    print(
        "Fitting validation and annual test models...",
        flush=True,
    )
    result = compare_models(
        dataset,
        returns,
        schedule,
        risk_free,
    )

    settings = {
        "status": "Exploratory follow-up analysis",
        "model_specifications": MODEL_SPECIFICATIONS,
        "baseline": (
            f"Trailing {config.HISTORICAL_VOLATILITY_WINDOW}"
            "-session volatility"
        ),
        "sample_rule": (
            "Both OLS models use the original complete "
            "six-predictor sample."
        ),
        "validation_fitting": "Frozen initial training fit",
        "test_fitting": (
            "Annual expanding-window refits; training targets "
            "must end by the previous December 31."
        ),
        "target_horizon_sessions": config.FORECAST_HORIZON,
        "execution_lag_sessions": config.EXECUTION_LAG,
        "rebalance_interval_sessions": config.REBALANCE_INTERVAL,
        "transaction_cost_rate": config.TRANSACTION_COST_RATE,
        "scheduled_windows": len(schedule),
        "oracle": "Untradeable hindsight diagnostic",
    }

    (output_dir / "settings.json").write_text(
        json.dumps(settings, indent=2) + "\n",
        encoding="utf-8",
    )

    save("rebalance_schedule", schedule)
    save("test_predictions", result["predictions"])
    save(
        "validation_predictions",
        result["validation_predictions"],
    )
    save(
        "scheduled_predictions",
        result["scheduled_predictions"],
    )
    save("portfolio_performance", result["metrics"])

    for name, records in result["fit_records"].items():
        save(f"annual_fitting_records_{name}", records)

    forecast_columns = [
        "baseline_volatility",
        "volatility_only",
        "full_ols",
    ]

    phases = {
        "validation": result["validation_predictions"],
        "test_daily": result["predictions"],
        "test_scheduled": result["scheduled_predictions"],
    }

    for phase, predictions in phases.items():
        for grouping in [
            "ticker",
            "year",
            "ticker_year",
            "asset_group",
        ]:
            summary = summarize_forecasts(
                predictions,
                forecast_columns=forecast_columns,
                by=grouping,
            )
            save(
                f"{phase}_accuracy_by_{grouping}",
                summary,
            )

        save(
            f"{phase}_calibration",
            calibration_summary(
                predictions,
                forecast_columns=forecast_columns,
            ),
        )

    # Save all portfolio paths so later analyses can reuse them
    # without fitting the models again.
    for name, targets in result["weights"].items():
        save(f"target_weights_{name}", targets)

        for variant in ["gross", "net"]:
            key = (name, variant)

            save(
                f"{variant}_backtest_{name}",
                result["daily"][key],
            )
            save(
                f"{variant}_closing_weights_{name}",
                result["closing_weights"][key],
            )

    names = list(result["weights"])

    values = pd.DataFrame({
        name: result["daily"][(name, "net")]["portfolio_value"]
        for name in names
    })

    average_weights = pd.DataFrame({
        name: result["closing_weights"][(name, "net")]
        .iloc[:-1]
        .mean()
        for name in names
    })

    labels = {
        "oracle": "oracle (hindsight, untradeable)",
    }

    plot_portfolio_comparison(
        values.rename(columns=labels),
        average_weights.rename(columns=labels),
        output_dir=output_dir / "figures",
    )

    scheduled_summary = summarize_forecasts(
        result["scheduled_predictions"],
        forecast_columns=forecast_columns,
        by="ticker",
    )

    print("\nForecast accuracy on scheduled signal dates:")
    print(scheduled_summary.to_string())

    print("\nPortfolio performance:")
    print(result["metrics"].to_string())

    completion_file.write_text(
        "Model comparison completed successfully.\n",
        encoding="utf-8",
    )

    print(f"\nSaved model comparison to {output_dir}")
    print(
        "These comparisons are exploratory because the "
        "original test results have already been inspected."
    )


if __name__ == "__main__":
    main()