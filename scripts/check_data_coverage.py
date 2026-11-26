import pandas as pd

from quantitative_investment_research import config


data = pd.read_csv(
    config.RAW_DATA_DIR / "etf_daily_returns.csv",
    parse_dates=["date"],
    keep_default_na=False,
    na_values={"total_return": [""]},
)

missing_returns = data.loc[data["total_return"].isna()]

print("\nRows with missing returns:")
print(missing_returns.to_string(index=False))

returns = data.pivot(
    index="date",
    columns="ticker",
    values="total_return",
).sort_index()

valid_counts = returns.notna().rolling(252, min_periods=252).sum()
complete_history = valid_counts.eq(252).all(axis=1)

within_training = (
    (returns.index >= pd.Timestamp(config.TRAIN_START_DATE))
    & (returns.index <= pd.Timestamp(config.TRAIN_END_DATE))
)

eligible_dates = returns.index[complete_history & within_training]

print("\nFirst eligible training date:")
print(eligible_dates.min())

first_rows = (
    data.loc[data["ticker"].isin(["DBC", "HYG"])]
    .sort_values(["ticker", "date"])
    .groupby("ticker")
    .head(3)
)

print("\nFirst three observations for DBC and HYG:")
print(first_rows.to_string(index=False))