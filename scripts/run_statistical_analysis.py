"""Estimate uncertainty in forecast and portfolio performance differences."""

import argparse
import hashlib
import json

import pandas as pd

from quantitative_investment_research import config
from quantitative_investment_research.inference import (
    block_length_sensitivity,
    forecast_loss_bootstrap,
    holding_returns,
    portfolio_difference_bootstrap,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=2000,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=347,
    )
    args = parser.parse_args()

    if args.n_bootstrap < 100:
        parser.error("--n-bootstrap must be at least 100.")

    source_dir = (
        config.RESULTS_DIR
        / "experiments"
        / "model_comparison"
    )
    output_dir = (
        config.RESULTS_DIR
        / "experiments"
        / "statistical_analysis"
    )

    if not (source_dir / "COMPLETE.txt").is_file():
        raise FileNotFoundError(
            "Run scripts/run_model_comparison.py successfully "
            "before running this script."
        )

    required_files = [
        source_dir / "test_predictions.csv",
        source_dir / "scheduled_predictions.csv",
        source_dir / "net_backtest_forecast.csv",
        source_dir / "net_backtest_historical.csv",
        config.PROCESSED_DATA_DIR / "daily_risk_free.csv",
    ]

    for path in required_files:
        if not path.is_file():
            raise FileNotFoundError(
                f"Required input file is missing: {path}"
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    completion_file = output_dir / "COMPLETE.txt"
    completion_file.unlink(missing_ok=True)

    def save(name, table):
        table.to_csv(output_dir / f"{name}.csv")

    def load_predictions(filename):
        return (
            pd.read_csv(
                source_dir / filename,
                parse_dates=["date"],
            )
            .set_index(["date", "ticker"])
            .sort_index()
        )

    daily_predictions = load_predictions(
        "test_predictions.csv"
    )
    scheduled_predictions = load_predictions(
        "scheduled_predictions.csv"
    )

    settings = {
        "status": "Exploratory conditional uncertainty analysis",
        "bootstrap_method": (
            "Paired noncircular moving-block bootstrap"
        ),
        "confidence": 0.95,
        "n_bootstrap": args.n_bootstrap,
        "seed": args.seed,
        "scheduled_block_lengths": [2, 3, 6],
        "daily_forecast_block_lengths": [21, 42, 63],
        "portfolio_block_lengths": [21, 42, 63],
        "forecast_difference": (
            "Historical baseline loss minus full OLS loss"
        ),
        "portfolio_difference": (
            "Forecast portfolio metric minus historical "
            "portfolio metric"
        ),
        "scope": (
            "Existing fitted forecasts and strategy outputs "
            "are held fixed; models and trades are not "
            "re-estimated within bootstrap samples."
        ),
        "multiple_comparisons": (
            "Intervals are marginal; no multiplicity correction."
        ),
        "input_sha256": {
            str(path): hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            for path in required_files
        },
    }

    (output_dir / "settings.json").write_text(
        json.dumps(settings, indent=2) + "\n",
        encoding="utf-8",
    )

    forecast_samples = [
        (
            "scheduled",
            scheduled_predictions,
            [2, 3, 6],
        ),
        (
            "daily",
            daily_predictions,
            [21, 42, 63],
        ),
    ]

    for sample_name, predictions, lengths in forecast_samples:
        for loss in ["squared_error", "qlike"]:
            print(
                f"Bootstrapping {sample_name} "
                f"{loss} differences...",
                flush=True,
            )

            arguments = {
                "predictions": predictions,
                "baseline": "baseline_volatility",
                "forecast": "full_ols",
                "loss": loss,
                "n_bootstrap": args.n_bootstrap,
                "confidence": 0.95,
                "seed": args.seed,
            }

            sensitivity = block_length_sensitivity(
                forecast_loss_bootstrap,
                lengths,
                **arguments,
            )

            save(
                f"{sample_name}_{loss}_ci_sensitivity",
                sensitivity,
            )

            # Retain full draws for the central block-length
            # setting, for notebook distribution figures.
            central = forecast_loss_bootstrap(
                block_length=lengths[1],
                **arguments,
            )

            save(
                f"{sample_name}_{loss}_bootstrap_draws",
                central["draws"],
            )
            save(
                f"{sample_name}_{loss}_paired_differences",
                central["paired_loss_differences"],
            )

    print(
        "Bootstrapping net portfolio metric differences...",
        flush=True,
    )

    forecast_daily = pd.read_csv(
        source_dir / "net_backtest_forecast.csv",
        index_col=0,
        parse_dates=True,
    )
    historical_daily = pd.read_csv(
        source_dir / "net_backtest_historical.csv",
        index_col=0,
        parse_dates=True,
    )

    forecast_returns = holding_returns(forecast_daily)
    historical_returns = holding_returns(historical_daily)

    risk_free = (
        pd.read_csv(
            config.PROCESSED_DATA_DIR / "daily_risk_free.csv",
            parse_dates=["date"],
        )
        .set_index("date")["risk_free"]
        .reindex(forecast_returns.index)
    )

    portfolio_arguments = {
        "forecast_returns": forecast_returns,
        "historical_returns": historical_returns,
        "risk_free": risk_free,
        "n_bootstrap": args.n_bootstrap,
        "confidence": 0.95,
        "seed": args.seed,
    }

    portfolio_sensitivity = block_length_sensitivity(
        portfolio_difference_bootstrap,
        [21, 42, 63],
        **portfolio_arguments,
    )

    save(
        "net_portfolio_ci_sensitivity",
        portfolio_sensitivity,
    )

    central_portfolio = portfolio_difference_bootstrap(
        block_length=42,
        **portfolio_arguments,
    )

    save(
        "net_portfolio_bootstrap_draws",
        central_portfolio["draws"],
    )
    save(
        "net_portfolio_ci",
        central_portfolio["summary"],
    )

    print("\nNet portfolio differences with 95% intervals:")
    print(central_portfolio["summary"].to_string())

    print(
        "\nPortfolio differences are forecast minus historical. "
        "A positive volatility difference means higher volatility."
    )
    print(
        "Forecast loss differences are historical minus forecast. "
        "Positive values favor OLS. Squared-error intervals "
        "measure MSE differences, not RMSE differences."
    )
    print(
        "Intervals condition on the existing fitted outputs "
        "and are exploratory."
    )

    completion_file.write_text(
        "Statistical analysis completed successfully.\n",
        encoding="utf-8",
    )

    print(f"\nSaved statistical analysis to {output_dir}")


if __name__ == "__main__":
    main()