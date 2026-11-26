"""Prepare the daily ETF return panel from the saved CRSP extract."""

from quantitative_investment_research import config
from quantitative_investment_research.data import load_return_panel


def main():
    source_path = config.RAW_DATA_DIR / "etf_daily_returns.csv"

    panel = load_return_panel(
        source_path,
        tickers=config.TICKERS,
    )

    config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    output_path = config.PROCESSED_DATA_DIR / "etf_return_panel.csv"
    panel.to_csv(output_path, index_label="date")

    print("\nReturn panel dimensions:")
    print(f"{len(panel):,} dates × {len(panel.columns)} ETFs")

    print("\nDate range:")
    print(panel.index.min().date(), "through", panel.index.max().date())

    print("\nMissing cells by ETF, including dates before available history:")
    print(panel.isna().sum().to_string())

    print("\nFirst five rows:")
    print(panel.head().to_string())

    print(f"\nSaved return panel to {output_path}")


if __name__ == "__main__":
    main()