"""Compare the return panel's dates against the NYSE session calendar."""

import exchange_calendars as xcals
import pandas as pd

from quantitative_investment_research import config


def main():
    panel = pd.read_csv(
        config.PROCESSED_DATA_DIR / "etf_return_panel.csv",
        index_col="date",
        parse_dates=["date"],
    )

    actual_dates = pd.DatetimeIndex(panel.index).sort_values()

    if actual_dates.has_duplicates:
        raise ValueError("The return panel contains duplicate dates.")

    calendar = xcals.get_calendar(
        "XNYS",
        start=config.DATA_START_DATE,
        end=config.DATA_END_DATE,
    )

    expected_dates = calendar.sessions.tz_localize(None)

    expected_dates = expected_dates[
        (expected_dates >= pd.Timestamp(config.DATA_START_DATE))
        & (expected_dates <= pd.Timestamp(config.DATA_END_DATE))
    ]

    missing_dates = expected_dates.difference(actual_dates)
    unexpected_dates = actual_dates.difference(expected_dates)

    print("\nCalendar comparison:")
    print(f"Expected exchange sessions: {len(expected_dates):,}")
    print(f"Dates in return panel:     {len(actual_dates):,}")

    print("\nExpected sessions absent from the panel:")
    print(missing_dates.strftime("%Y-%m-%d").tolist())

    print("\nPanel dates absent from the exchange calendar:")
    print(unexpected_dates.strftime("%Y-%m-%d").tolist())

    if len(missing_dates) or len(unexpected_dates):
        raise ValueError("Calendar differences require investigation.")

    print("\nTrading-calendar check passed.")


if __name__ == "__main__":
    main()