"""Prepare and inspect chronological modeling samples."""

import pandas as pd

from quantitative_investment_research import config
from quantitative_investment_research.forecasting import split_model_samples


def main():
    dataset = pd.read_csv(
        config.PROCESSED_DATA_DIR / "etf_model_dataset.csv",
        index_col=["date", "ticker"],
        parse_dates=[
            "date",
            "execution_date",
            "target_start_date",
            "target_end_date",
        ],
    )

    samples = split_model_samples(dataset)

    for name, sample in samples.items():
        output_path = config.PROCESSED_DATA_DIR / f"{name}_sample.csv"
        sample.to_csv(output_path)

        summary = sample.reset_index().groupby("ticker").agg(
            examples=("date", "size"),
            first_signal=("date", "min"),
            last_signal=("date", "max"),
            first_target_end=("target_end_date", "min"),
            last_target_end=("target_end_date", "max"),
        )

        print(f"\n{name.upper()} SAMPLE")
        print(summary.to_string())
        print(f"\nSaved to {output_path}")

    print("\nChronological samples prepared successfully.")


if __name__ == "__main__":
    main()