"""Investigate how forecasts affect allocations and portfolio outcomes."""

from quantitative_investment_research import config
from quantitative_investment_research.attribution import (
    attribute_backtest,
    compare_attributions,
)
from quantitative_investment_research.experiments import (
    compare_models,
    load_inputs,
)
from quantitative_investment_research.forecast_diagnostics import (
    allocation_diagnostics,
    allocation_distance,
    risk_rank_accuracy,
)
from quantitative_investment_research.reporting import (
    plot_portfolio_comparison,
)

import pandas as pd


def main():
    output_dir = (
        config.RESULTS_DIR
        / "experiments"
        / "allocation_diagnostics"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    def save(name, table):
        table.to_csv(output_dir / f"{name}.csv")

    print("Loading the existing processed data...", flush=True)
    dataset, returns, schedule, risk_free = load_inputs()

    print(
        "Preparing matched forecasts and portfolio backtests...",
        flush=True,
    )
    result = compare_models(
        dataset,
        returns,
        schedule,
        risk_free,
    )

    # Focus this investigation on the original three portfolios
    # plus the hindsight diagnostic.
    names = [
        "equal_weight",
        "historical",
        "forecast",
        "oracle",
    ]

    weights = {
        name: result["weights"][name]
        for name in names
    }

    save("rebalance_schedule", schedule)
    save("oracle_realized_volatility", result["oracle_volatility"])

    # Compare predicted and observed cross-sectional risk rankings.
    ranks = risk_rank_accuracy(
        result["scheduled_predictions"],
        forecast_columns=[
            "baseline_volatility",
            "forecast_volatility",
        ],
    )

    save("risk_rank_accuracy", ranks)
    save(
        "risk_rank_accuracy_summary",
        ranks.agg(["mean", "median", "count"]).T,
    )

    # Compare target allocations against hindsight inverse-volatility
    # weights. These distances are distinct from actual trading turnover.
    diagnostics = allocation_diagnostics(
        weights,
        reference="oracle",
    )

    save(
        "allocation_distances_to_oracle",
        diagnostics["distances"],
    )
    save(
        "allocation_summary_to_oracle",
        diagnostics["summary"],
    )

    for name, difference in diagnostics["differences"].items():
        save(
            f"{name}_target_difference_from_oracle",
            difference,
        )

    save(
        "forecast_historical_allocation_distance",
        allocation_distance(
            weights["forecast"],
            weights["historical"],
        ),
    )

    save(
        "forecast_minus_historical_target_weights",
        weights["forecast"] - weights["historical"],
    )

    for name, targets in weights.items():
        save(f"target_weights_{name}", targets)

    # Attribute both gross and net performance. Costs are a separate
    # contribution, including the initial investment fee.
    attributions = {}

    for variant in ["gross", "net"]:
        for name in ["historical", "forecast"]:
            key = (name, variant)

            attribution = attribute_backtest(
                returns,
                result["daily"][key],
                result["closing_weights"][key],
            )
            attributions[key] = attribution

            for label, table in attribution.items():
                save(
                    f"{variant}_{name}_{label}",
                    table,
                )

        comparison = compare_attributions(
            attributions[("forecast", variant)],
            attributions[("historical", variant)],
        )

        for label, table in comparison.items():
            save(
                f"{variant}_forecast_minus_historical_{label}",
                table,
            )

    metrics = result["metrics"].loc[
        result["metrics"].index
        .get_level_values("portfolio")
        .isin(names)
    ]
    save("portfolio_performance", metrics)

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

    print("\nPortfolio comparison:")
    print(metrics.to_string())

    print(
        "\nThe oracle uses future realized volatility. "
        "It is an untradeable diagnostic, not an upper bound "
        "on returns or Sharpe."
    )
    print(f"\nSaved allocation diagnostics to {output_dir}")


if __name__ == "__main__":
    main()