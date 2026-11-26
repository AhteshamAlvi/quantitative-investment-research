"""Download and prepare the daily Kenneth French risk-free series."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from urllib.request import urlopen

import pandas as pd

from quantitative_investment_research import config
from quantitative_investment_research.data import load_french_risk_free


SOURCE_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "F-F_Research_Data_Factors_daily_CSV.zip"
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    arguments = parser.parse_args()

    config.RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    archive_path = (
        config.RAW_DATA_DIR / "french_daily_factors.zip"
    )

    metadata_path = (
        config.RAW_DATA_DIR / "french_daily_factors_source.json"
    )

    if arguments.refresh or not (
        archive_path.is_file() and metadata_path.is_file()
    ):
        print("Downloading daily factor archive...", flush=True)

        with urlopen(SOURCE_URL, timeout=60) as response:
            payload = response.read()

        # Confirm the downloaded archive can be parsed before saving it.
        from io import BytesIO

        load_french_risk_free(BytesIO(payload))
        archive_path.write_bytes(payload)

        metadata = {
            "source_url": SOURCE_URL,
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "source_units": "percent per trading session",
            "processed_units": "decimal per trading session",
        }

        metadata_path.write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )

    risk_free = load_french_risk_free(archive_path)

    panel = pd.read_csv(
        config.PROCESSED_DATA_DIR / "etf_return_panel.csv",
        index_col="date",
        parse_dates=["date"],
    )

    risk_free = risk_free.reindex(panel.index)

    if risk_free["risk_free"].isna().any():
        missing_dates = risk_free.index[
            risk_free["risk_free"].isna()
        ]
        raise ValueError(
            f"Missing risk-free observations: {missing_dates.tolist()}"
        )

    output_path = config.PROCESSED_DATA_DIR / "daily_risk_free.csv"
    risk_free.to_csv(output_path, index_label="date")

    print("\nPrepared daily risk-free series:")
    print("Observations:", len(risk_free))
    print("First date:", risk_free.index.min().date())
    print("Last date:", risk_free.index.max().date())

    print("\nFirst five observations:")
    print(risk_free.head().to_string())

    print("\nLast five observations:")
    print(risk_free.tail().to_string())

    print(f"\nSaved to {output_path}")


if __name__ == "__main__":
    main()