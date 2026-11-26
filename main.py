"""Run the complete ETF research workflow."""

import argparse
from pathlib import Path
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parent

WORKFLOW_SCRIPTS = (
    "prepare_data.py",
    "check_trading_calendar.py",
    "prepare_features.py",
    "prepare_targets.py",
    "prepare_model_samples.py",
    "pull_risk_free.py",
    "evaluate_validation.py",
    "check_validation_predictions.py",
    "evaluate_test.py",
    "prepare_allocations.py",
    "prepare_rebalance_schedule.py",
    "run_gross_backtests.py",
    "run_net_backtests.py",
    "report_performance.py",
    "report_scheduled_forecasts.py",
    "create_figures.py",
)


def run_script(filename, *arguments):
    """Run one stage with the active Python interpreter."""

    print(f"\nRunning {filename}", flush=True)

    subprocess.run(
        [
            sys.executable,
            "-X",
            "faulthandler",
            "-u",
            str(PROJECT_ROOT / "scripts" / filename),
            *arguments,
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Prepare data, evaluate forecasts, and backtest ETF portfolios."
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Replace both source downloads and rerun the complete analysis.",
    )
    arguments = parser.parse_args()

    required_scripts = ("pull_wrds_data.py", *WORKFLOW_SCRIPTS)
    missing_scripts = [
        filename
        for filename in required_scripts
        if not (PROJECT_ROOT / "scripts" / filename).is_file()
    ]

    if missing_scripts:
        print(
            "Missing workflow scripts: " + ", ".join(missing_scripts),
            file=sys.stderr,
        )
        return 1

    raw_directory = PROJECT_ROOT / "data" / "raw"
    extract_exists = (
        (raw_directory / "etf_daily_returns.csv").is_file()
        and (raw_directory / "etf_daily_returns_query.json").is_file()
    )

    try:
        if arguments.refresh or not extract_exists:
            run_script("pull_wrds_data.py")
        else:
            print("Using the saved CRSP extract.", flush=True)

        for filename in WORKFLOW_SCRIPTS:
            if filename == "pull_risk_free.py" and arguments.refresh:
                run_script(filename, "--refresh")
            else:
                run_script(filename)

    except subprocess.CalledProcessError as error:
        print(
            f"\nWorkflow stopped after a script failed with exit code "
            f"{error.returncode}. See its output above.",
            file=sys.stderr,
        )
        return 1

    print(
        "\nResearch workflow completed successfully."
        "\nProcessed data: data/processed/"
        "\nTables: results/tables/"
        "\nFigures: results/figures/",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
