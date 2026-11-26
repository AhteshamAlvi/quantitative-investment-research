"""Run the project's data preparation workflow."""

import argparse
from pathlib import Path
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parent


def run_script(filename):
    """Run a preparation script using the active Python environment."""

    script_path = PROJECT_ROOT / "scripts" / filename

    print(f"\nRunning {filename}", flush=True)

    subprocess.run(
        [sys.executable, "-u", str(script_path)],
        cwd=PROJECT_ROOT,
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Download and prepare the ETF research dataset."
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Download a fresh WRDS extract, replacing the saved extract.",
    )
    arguments = parser.parse_args()

    raw_directory = PROJECT_ROOT / "data" / "raw"

    extract_exists = (
        (raw_directory / "etf_daily_returns.csv").is_file()
        and (raw_directory / "etf_daily_returns_query.json").is_file()
    )

    try:
        if arguments.refresh or not extract_exists:
            run_script("pull_wrds_data.py")
        else:
            print("Using the saved WRDS extract.", flush=True)

        preparation_scripts = [
            "prepare_data.py",
            "check_trading_calendar.py",
            "prepare_features.py",
            "prepare_targets.py",
            "prepare_model_samples.py",
        ]

        for filename in preparation_scripts:
            run_script(filename)

    except subprocess.CalledProcessError as error:
        print(
            f"\nPreparation stopped because a script failed "
            f"with exit code {error.returncode}.",
            file=sys.stderr,
        )
        return 1

    print(
        "\nData preparation completed successfully."
        "\nThe model dataset is in data/processed/etf_model_dataset.csv.",
        flush=True,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())