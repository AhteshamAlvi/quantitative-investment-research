"""Portfolio scheduling and backtesting."""

import pandas as pd
import numpy as np

from quantitative_investment_research import config


def build_rebalance_schedule(
    trading_dates,
    first_signal_date,
    period_start,
    period_end,
):
    """Build a fixed schedule with complete holding windows."""

    trading_dates = pd.DatetimeIndex(trading_dates)

    if trading_dates.has_duplicates:
        raise ValueError("Trading dates must be unique.")

    if not trading_dates.is_monotonic_increasing:
        raise ValueError("Trading dates must be chronological.")

    first_signal_date = pd.Timestamp(first_signal_date)
    period_start = pd.Timestamp(period_start)
    period_end = pd.Timestamp(period_end)

    if first_signal_date not in trading_dates:
        raise ValueError("The first signal date is not a trading session.")

    anchor_position = trading_dates.get_loc(first_signal_date)

    records = []

    for signal_position in range(
        anchor_position,
        len(trading_dates),
        config.REBALANCE_INTERVAL,
    ):
        signal_date = trading_dates[signal_position]

        execution_position = signal_position + config.EXECUTION_LAG
        target_start_position = execution_position + 1
        target_end_position = (
            execution_position + config.FORECAST_HORIZON
        )

        if target_end_position >= len(trading_dates):
            break

        target_end_date = trading_dates[target_end_position]

        if signal_date < period_start:
            continue

        if target_end_date > period_end:
            break

        records.append({
            "signal_date": signal_date,
            "execution_date": trading_dates[execution_position],
            "target_start_date": trading_dates[target_start_position],
            "target_end_date": target_end_date,
        })

    if not records:
        raise ValueError("No complete holding windows found.")

    return pd.DataFrame(records).set_index("signal_date")

def run_gross_backtest(returns, schedule, target_weights):
    """Simulate portfolio holdings before transaction costs.

    Existing holdings earn the execution-day return before rebalancing.
    The initial portfolio is invested at the first execution close.
    """

    tickers = list(config.TICKERS)

    if returns.index.has_duplicates:
        raise ValueError("Return dates must be unique.")

    if not returns.index.is_monotonic_increasing:
        raise ValueError("Return dates must be chronological.")

    if schedule.empty or schedule.index.has_duplicates:
        raise ValueError("The schedule must contain unique signal dates.")

    if not schedule.index.is_monotonic_increasing:
        raise ValueError("The schedule must be chronological.")

    if not target_weights.index.equals(schedule.index):
        raise ValueError("Target weights must match the schedule exactly.")

    weights = target_weights.loc[:, tickers]
    weight_values = weights.to_numpy(dtype=float)

    if not np.isfinite(weight_values).all():
        raise ValueError("Target weights contain invalid values.")

    if (weight_values < 0).any():
        raise ValueError("Target weights must be nonnegative.")

    if not np.allclose(weights.sum(axis=1), 1.0):
        raise ValueError("Target weights must sum to one.")

    execution_dates = pd.DatetimeIndex(schedule["execution_date"])

    if execution_dates.has_duplicates:
        raise ValueError("Execution dates must be unique.")

    first_execution = execution_dates[0]
    final_date = schedule["target_end_date"].iloc[-1]

    required_dates = pd.DatetimeIndex(
        list(schedule.index)
        + schedule["execution_date"].tolist()
        + schedule["target_start_date"].tolist()
        + schedule["target_end_date"].tolist()
    )

    if not required_dates.isin(returns.index).all():
        raise ValueError("A scheduled date is absent from the return panel.")

    panel = returns.loc[first_execution:final_date, tickers]

    if panel.empty:
        raise ValueError("No returns found for the backtest period.")

    # The first row establishes holdings at the execution close.
    earned_returns = panel.iloc[1:]

    if not np.isfinite(earned_returns.to_numpy()).all():
        raise ValueError("A held ETF has a missing or invalid return.")

    if earned_returns.lt(-1).any().any():
        raise ValueError("A daily simple return is below -100%.")

    execution_to_signal = dict(zip(execution_dates, schedule.index))

    holdings = pd.Series(0.0, index=tickers)
    previous_value = config.INITIAL_PORTFOLIO_VALUE

    daily_records = []
    weight_records = []

    for date, daily_returns in panel.iterrows():
        initial_execution = date == first_execution

        if initial_execution:
            portfolio_value = config.INITIAL_PORTFOLIO_VALUE
            portfolio_return = 0.0
        else:
            holdings = holdings * (1 + daily_returns)
            portfolio_value = holdings.sum()

            if portfolio_value <= 0:
                raise ValueError("Portfolio value is no longer positive.")

            portfolio_return = portfolio_value / previous_value - 1

        rebalanced = date in execution_to_signal
        one_way_turnover = 0.0

        if rebalanced:
            signal_date = execution_to_signal[date]
            desired_weights = weights.loc[signal_date]

            if not initial_execution:
                drifted_weights = holdings / portfolio_value
                one_way_turnover = (
                    (desired_weights - drifted_weights).abs().sum() / 2
                )

            holdings = desired_weights * portfolio_value

        closing_weights = holdings / portfolio_value

        daily_records.append({
            "date": date,
            "portfolio_value": portfolio_value,
            "portfolio_return": portfolio_return,
            "rebalanced": rebalanced,
            "initial_execution": initial_execution,
            "one_way_turnover": one_way_turnover,
        })

        weight_records.append(closing_weights.rename(date))
        previous_value = portfolio_value

    daily = pd.DataFrame(daily_records).set_index("date")
    daily_weights = pd.DataFrame(weight_records)
    daily_weights.index.name = "date"

    return daily, daily_weights

def run_net_backtest(
    returns,
    schedule,
    target_weights,
    transaction_cost_rate,
):
    """Apply proportional trading costs to the gross portfolio strategy.

    Fully invested portfolios with identical targets have the same ETF
    weights after each execution. Costs reduce their total invested value.
    """

    rate = float(transaction_cost_rate)

    if not np.isfinite(rate) or not 0 <= rate < 1:
        raise ValueError("Transaction cost rate must be between zero and one.")

    gross, daily_weights = run_gross_backtest(
        returns,
        schedule,
        target_weights,
    )

    tickers = list(config.TICKERS)
    cost_fractions = pd.Series(0.0, index=gross.index)
    traded_fractions = pd.Series(0.0, index=gross.index)

    for signal_date, window in schedule.iterrows():
        execution_date = window["execution_date"]
        position = gross.index.get_loc(execution_date)

        desired_weights = target_weights.loc[signal_date, tickers]

        if position == 0:
            # Initial investment starts entirely in cash.
            current_weights = pd.Series(0.0, index=tickers)
        else:
            current_holdings = (
                daily_weights.iloc[position - 1]
                * (1 + returns.loc[execution_date, tickers])
            )
            current_weights = current_holdings / current_holdings.sum()

        # Solve q = rate * sum(abs((1-q)*target - current)),
        # where q is cost as a fraction of pre-trade portfolio value.
        cost_fraction = 0.0

        if rate > 0:
            lower = 0.0
            upper = 1.0

            for _ in range(60):
                midpoint = (lower + upper) / 2

                implied_cost = rate * (
                    (1 - midpoint) * desired_weights - current_weights
                ).abs().sum()

                if midpoint > implied_cost:
                    upper = midpoint
                else:
                    lower = midpoint

            cost_fraction = (lower + upper) / 2

        traded_fraction = (
            (1 - cost_fraction) * desired_weights - current_weights
        ).abs().sum()

        cost_fractions.loc[execution_date] = cost_fraction
        traded_fractions.loc[execution_date] = traded_fraction

    net = gross.copy()
    net["gross_portfolio_value"] = gross["portfolio_value"]

    cumulative_cost_factor = (1 - cost_fractions).cumprod()

    net["portfolio_value"] = (
        gross["portfolio_value"] * cumulative_cost_factor
    )

    previous_values = net["portfolio_value"].shift(
        1,
        fill_value=config.INITIAL_PORTFOLIO_VALUE,
    )

    net["portfolio_return"] = (
        net["portfolio_value"] / previous_values - 1
    )

    pre_trade_values = net["portfolio_value"] / (1 - cost_fractions)

    net["transaction_cost"] = cost_fractions * pre_trade_values
    net["dollars_traded"] = traded_fractions * pre_trade_values

    net["one_way_turnover"] = traded_fractions / 2
    net.loc[net["initial_execution"], "one_way_turnover"] = 0.0

    return net, daily_weights