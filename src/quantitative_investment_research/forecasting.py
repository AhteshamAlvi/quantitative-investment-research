"""Prepare model samples and fit volatility forecasts."""

import numpy as np
import pandas as pd
import statsmodels.api as sm

from quantitative_investment_research import config


PREDICTOR_COLUMNS = [
    f"{measure}_{window}"
    for window in config.LOOKBACK_WINDOWS
    for measure in ("volatility", "return")
]


def split_model_samples(dataset):
    """Create chronological samples using fully observed forward targets."""

    required_columns = PREDICTOR_COLUMNS + [
        "execution_date",
        "target_start_date",
        "target_end_date",
        "realized_volatility",
        "log_realized_volatility",
    ]

    missing_columns = set(required_columns).difference(dataset.columns)

    if missing_columns:
        raise ValueError(f"Missing columns: {sorted(missing_columns)}")

    if dataset.index.has_duplicates:
        raise ValueError("Duplicate date/ticker observations found.")

    complete = dataset.dropna(subset=required_columns).sort_index()

    numeric_columns = PREDICTOR_COLUMNS + [
        "realized_volatility",
        "log_realized_volatility",
    ]

    if not np.isfinite(complete[numeric_columns].to_numpy()).all():
        raise ValueError("Complete model rows contain nonfinite values.")

    if complete["realized_volatility"].le(0).any():
        raise ValueError("Log-volatility models require positive targets.")

    periods = {
        "train": (config.TRAIN_START_DATE, config.TRAIN_END_DATE),
        "validation": (
            config.VALIDATION_START_DATE,
            config.VALIDATION_END_DATE,
        ),
        "test": (config.TEST_START_DATE, config.TEST_END_DATE),
    }

    signal_dates = complete.index.get_level_values("date")
    samples = {}

    for name, (start_date, end_date) in periods.items():
        eligible = (
            (signal_dates >= start_date)
            & (signal_dates <= end_date)
            & (complete["target_end_date"] <= end_date)
        )

        sample = complete.loc[eligible].copy()

        actual_tickers = set(sample.index.get_level_values("ticker"))

        if actual_tickers != set(config.TICKERS):
            raise ValueError(f"{name} does not contain all expected ETFs.")

        samples[name] = sample

    return samples


def _predictor_columns(predictor_columns=None):
    """Validate an explicit specification; preserve the original default."""
    columns = list(PREDICTOR_COLUMNS if predictor_columns is None else predictor_columns)
    if not columns or len(columns) != len(set(columns)) or "const" in columns:
        raise ValueError("Predictors must be nonempty, unique, and exclude const.")
    return columns


def fit_ols_model(training_sample, predictor_columns=None):
    """Fit one ETF's log-volatility regression.

    predictor_columns=None preserves the original six-predictor model.
    """

    predictors = sm.add_constant(
        training_sample[_predictor_columns(predictor_columns)],
        has_constant="add",
    )

    target = training_sample["log_realized_volatility"]

    if len(training_sample) <= len(predictors.columns):
        raise ValueError("Insufficient observations for the regression.")

    if not np.isfinite(predictors.to_numpy()).all():
        raise ValueError("Training predictors contain invalid values.")

    if not np.isfinite(target.to_numpy()).all():
        raise ValueError("Training targets contain invalid values.")

    if np.linalg.matrix_rank(predictors.to_numpy()) < predictors.shape[1]:
        raise ValueError("The regression predictors are rank deficient.")

    return sm.OLS(target, predictors, missing="raise").fit()


def predict_volatility(model, sample, predictor_columns=None):
    """Exponentiate log predictions using the fitted column names and order.

    Omit predictor_columns to infer the specification from the fitted model;
    an explicitly supplied list must exactly match it.
    """

    fitted_columns = [name for name in model.model.exog_names if name != "const"]
    columns = fitted_columns if predictor_columns is None else _predictor_columns(predictor_columns)
    if columns != fitted_columns:
        raise ValueError("Prediction columns/order must match the fitted specification.")
    missing = [name for name in columns if name not in sample.columns]
    if missing:
        raise ValueError(
            f"Sample lacks the fitted predictors {missing}; fit the model on a "
            "DataFrame so its columns are named."
        )

    predictors = sm.add_constant(
        sample[columns],
        has_constant="add",
    )

    if not np.isfinite(predictors.to_numpy()).all():
        raise ValueError("Prediction inputs contain invalid values.")

    with np.errstate(over="raise", invalid="raise"):
        predictions = np.exp(model.predict(predictors))

    if not np.isfinite(predictions).all() or predictions.le(0).any():
        raise ValueError("The model produced invalid volatility forecasts.")

    return pd.Series(
        predictions,
        index=sample.index,
        name="forecast_volatility",
    )

def generate_test_forecasts(dataset, predictor_columns=None):
    """Generate test forecasts using annual expanding-window refits.

    Fit each year's models using only targets observed by the end
    of the previous calendar year.
    """

    columns = _predictor_columns(predictor_columns)
    # Keep the original complete six-predictor sample for matched comparisons.
    test_sample = split_model_samples(dataset)["test"]

    required_columns = PREDICTOR_COLUMNS + [
        "realized_volatility",
        "log_realized_volatility",
        "target_end_date",
    ]

    history = dataset.dropna(subset=required_columns).sort_index()
    history_dates = history.index.get_level_values("date")

    history = history.loc[
        history_dates >= pd.Timestamp(config.TRAIN_START_DATE)
    ]

    test_years = sorted(
        test_sample.index.get_level_values("date").year.unique()
    )

    prediction_frames = []
    fit_records = []

    baseline_column = (
        f"volatility_{config.HISTORICAL_VOLATILITY_WINDOW}"
    )

    for year in test_years:
        cutoff = pd.Timestamp(year=int(year), month=1, day=1)
        fitting_cutoff = cutoff - pd.Timedelta(days=1)

        available_history = history.loc[
            history["target_end_date"] <= fitting_cutoff
        ]

        test_dates = test_sample.index.get_level_values("date")
        yearly_test = test_sample.loc[test_dates.year == year]

        for ticker in config.TICKERS:
            training = available_history.xs(ticker, level="ticker")
            evaluation = yearly_test.xs(ticker, level="ticker")

            model = fit_ols_model(training, columns)
            forecasts = predict_volatility(model, evaluation, columns)

            predictions = evaluation[
                [
                    "execution_date",
                    "target_start_date",
                    "target_end_date",
                    "realized_volatility",
                ]
            ].copy()

            predictions["baseline_volatility"] = evaluation[
                baseline_column
            ]
            predictions["forecast_volatility"] = forecasts
            predictions["model_year"] = year
            predictions["fit_cutoff"] = fitting_cutoff
            predictions["ticker"] = ticker

            prediction_frames.append(predictions)

            record = {
                "model_year": year,
                "ticker": ticker,
                "fit_cutoff": fitting_cutoff,
                "training_examples": len(training),
                "first_training_signal": training.index.min(),
                "last_training_signal": training.index.max(),
                "last_training_target_end": (
                    training["target_end_date"].max()
                ),
                "prediction_examples": len(evaluation),
                "first_prediction_signal": evaluation.index.min(),
                "last_prediction_signal": evaluation.index.max(),
            }

            for parameter, value in model.params.items():
                record[f"coefficient_{parameter}"] = value

            fit_records.append(record)

    predictions = (
        pd.concat(prediction_frames)
        .reset_index()
        .set_index(["date", "ticker"])
        .sort_index()
    )

    if not predictions.index.equals(test_sample.sort_index().index):
        raise ValueError("Test forecasts do not match the expected sample.")

    fit_records = pd.DataFrame(fit_records)

    return predictions, fit_records
