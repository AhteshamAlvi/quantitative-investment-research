"""Build and inspect trailing ETF predictors."""

import pandas as pd

from quantitative_investment_research import config
from quantitative_investment_research.features import build_trailing_features


def main():
    panel_path = config.PROCESSED_DATA_DIR / "etf_return_panel.csv"

    returns = pd.read_csv(
        panel_path,
        index_col="date",
        parse_dates=["date"],
    )

    returns = returns.reindex(columns=list(config.TICKERS))

    features = build_trailing_features(returns)

    output_path = config.PROCESSED_DATA_DIR / "etf_trailing_features.csv"
    features.to_csv(output_path)

    complete_rows = features.notna().all(axis=1)
    complete_dates = complete_rows.groupby(level="date").all()

    training_dates = complete_dates.loc[
        config.TRAIN_START_DATE:config.TRAIN_END_DATE
    ]

    print("\nFeature table dimensions:")
    print(f"{len(features):,} rows × {len(features.columns)} predictors")

    print("\nFirst complete predictor date per ETF:")
    for ticker in config.TICKERS:
        fund_features = features.xs(ticker, level="ticker")
        print(ticker, fund_features.dropna().index.min())

    print("\nFirst training date with complete predictors for all ETFs:")
    print(training_dates.loc[training_dates].index.min())

    print("\nFirst three complete SPY predictor rows:")
    print(
        features.xs("SPY", level="ticker")
        .dropna()
        .head(3)
        .to_string()
    )

    print(f"\nSaved trailing predictors to {output_path}")


if __name__ == "__main__":
    main()