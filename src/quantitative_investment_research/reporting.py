"""Calculate performance statistics and generate research outputs."""

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from quantitative_investment_research import config


def portfolio_metrics(daily, risk_free):
    """Calculate performance statistics from a saved backtest.

    The first row is the initial execution close.
    Initial investment costs are included in the first holding return.
    """

    if len(daily) < 3:
        raise ValueError("At least two holding sessions are required.")

    if daily.index.has_duplicates:
        raise ValueError("Backtest dates must be unique.")

    if not daily.index.is_monotonic_increasing:
        raise ValueError("Backtest dates must be chronological.")

    values = daily["portfolio_value"]

    if not np.isfinite(values).all() or values.le(0).any():
        raise ValueError("Portfolio values must be finite and positive.")

    initial_value = config.INITIAL_PORTFOLIO_VALUE

    holding_returns = values.pct_change(fill_method=None).iloc[1:].copy()

    # Measure the first holding return from the original invested capital,
    # including the fee paid at the initial execution close.
    holding_returns.iloc[0] = values.iloc[1] / initial_value - 1

    aligned_risk_free = risk_free.reindex(holding_returns.index)

    if not np.isfinite(aligned_risk_free.to_numpy()).all():
        raise ValueError("Risk-free returns are missing or invalid.")

    reconstructed_ending_value = (
        initial_value * (1 + holding_returns).prod()
    )

    if not np.isclose(
        reconstructed_ending_value,
        values.iloc[-1],
        rtol=1e-10,
        atol=1e-12,
    ):
        raise ValueError("Holding returns do not reconstruct ending value.")

    sessions = len(holding_returns)
    annualization = config.TRADING_DAYS_PER_YEAR

    total_return = values.iloc[-1] / initial_value - 1
    cagr = (values.iloc[-1] / initial_value) ** (
        annualization / sessions
    ) - 1

    annualized_volatility = (
        holding_returns.std(ddof=1) * np.sqrt(annualization)
    )

    excess_returns = holding_returns - aligned_risk_free
    excess_standard_deviation = excess_returns.std(ddof=1)

    sharpe_ratio = (
        np.sqrt(annualization)
        * excess_returns.mean()
        / excess_standard_deviation
        if excess_standard_deviation > 0
        else np.nan
    )

    # Include original capital as a possible peak, so the initial fee
    # is represented in drawdown.
    running_peak = values.cummax().clip(lower=initial_value)
    drawdown = values / running_peak - 1

    recurring_turnover = daily["one_way_turnover"].iloc[1:]

    if (
        not np.isfinite(recurring_turnover).all()
        or recurring_turnover.lt(0).any()
    ):
        raise ValueError("Turnover values are invalid.")

    annualized_turnover = (
        recurring_turnover.sum() * annualization / sessions
    )

    return {
        "holding_sessions": sessions,
        "total_return": total_return,
        "cagr": cagr,
        "annualized_volatility": annualized_volatility,
        "sharpe_ratio": sharpe_ratio,
        "max_drawdown": drawdown.min(),
        "annualized_one_way_turnover": annualized_turnover,
    }

def plot_portfolio_comparison(values, average_weights):
    """Save net portfolio value, drawdown, and allocation figures."""

    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    colors = ["#2563eb", "#d97706", "#15803d"]
    output_paths = []

    with plt.rc_context({
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.figsize": (10, 5),
    }):
        # Cumulative net value.
        figure, axis = plt.subplots()

        values.plot(ax=axis, color=colors, linewidth=1.8)

        axis.axhline(
            config.INITIAL_PORTFOLIO_VALUE,
            color="gray",
            linewidth=0.8,
            linestyle="--",
        )
        axis.set_title("ETF portfolio growth after trading costs")
        axis.set_xlabel("")
        axis.set_ylabel("Value of an initial investment of 1")
        axis.grid(axis="y", alpha=0.2)
        axis.legend(frameon=False)

        path = config.FIGURES_DIR / "net_cumulative_value.png"
        figure.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(figure)
        output_paths.append(path)

        # Drawdown relative to each portfolio's running peak.
        peaks = values.cummax().clip(
            lower=config.INITIAL_PORTFOLIO_VALUE
        )
        drawdowns = values / peaks - 1

        figure, axis = plt.subplots()

        drawdowns.plot(ax=axis, color=colors, linewidth=1.4)

        axis.set_title("ETF portfolio drawdowns after trading costs")
        axis.set_xlabel("")
        axis.set_ylabel("Decline from previous peak")
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        axis.grid(axis="y", alpha=0.2)
        axis.legend(frameon=False)

        path = config.FIGURES_DIR / "net_drawdowns.png"
        figure.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(figure)
        output_paths.append(path)

        # Average weights at the beginning of daily return intervals.
        figure, axis = plt.subplots()

        average_weights.plot.bar(
            ax=axis,
            color=colors,
            width=0.8,
        )

        axis.set_title("Average daily starting allocation")
        axis.set_xlabel("")
        axis.set_ylabel("Share of portfolio value")
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        axis.tick_params(axis="x", labelrotation=0)
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
        axis.legend(frameon=False)

        path = config.FIGURES_DIR / "average_allocation.png"
        figure.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(figure)
        output_paths.append(path)

    return output_paths