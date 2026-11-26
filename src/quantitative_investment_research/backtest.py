"""Portfolio scheduling and backtesting."""

import pandas as pd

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