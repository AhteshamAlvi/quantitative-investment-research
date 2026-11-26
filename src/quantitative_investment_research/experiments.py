"""Controlled research extensions using the existing forecast/backtest code.

Run after the original workflow:
    python -m quantitative_investment_research.experiments --n-bootstrap 2000

Outputs are exploratory follow-ups to an already inspected test sample. Oracle
weights use future observed volatility and are never a deployable strategy.
"""

import argparse
import hashlib
import json
import platform
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels

from quantitative_investment_research import config
from quantitative_investment_research.allocation import equal_weights, inverse_volatility_weights
from quantitative_investment_research.backtest import run_gross_backtest, run_net_backtest
from quantitative_investment_research.forecasting import (
    PREDICTOR_COLUMNS, fit_ols_model, generate_test_forecasts,
    predict_volatility, split_model_samples,
)
from quantitative_investment_research.attribution import attribute_backtest, compare_attributions
from quantitative_investment_research.forecast_diagnostics import (
    allocation_diagnostics, allocation_distance, calibration_summary,
    risk_rank_accuracy, summarize_forecasts,
)
from quantitative_investment_research.inference import (
    block_length_sensitivity, forecast_loss_bootstrap, holding_returns,
    portfolio_difference_bootstrap,
)
from quantitative_investment_research.reporting import portfolio_metrics, plot_portfolio_comparison


MODEL_SPECIFICATIONS = {
    'volatility_only': tuple(f'volatility_{w}' for w in config.LOOKBACK_WINDOWS),
    'full_ols': tuple(PREDICTOR_COLUMNS),
}


def select_scheduled_forecasts(predictions, schedule):
    """Select the complete scheduled cross section and verify target alignment."""
    expected = pd.MultiIndex.from_product(
        [schedule.index, config.TICKERS], names=['date', 'ticker'])
    if predictions.index.has_duplicates or not expected.isin(predictions.index).all():
        raise ValueError('Predictions are duplicated or a scheduled ETF forecast is missing.')
    selected = predictions.reindex(expected).sort_index()
    for column in ('execution_date', 'target_start_date', 'target_end_date'):
        expected_dates = schedule[column].reindex(selected.index.get_level_values('date'))
        if not np.array_equal(pd.to_datetime(selected[column]).to_numpy(),
                              pd.to_datetime(expected_dates).to_numpy()):
            raise ValueError(f'Prediction and portfolio windows disagree: {column}')
    return selected


def oracle_volatility(returns, schedule):
    """Compute hindsight sample volatility from exact scheduled holding returns."""
    if returns.index.has_duplicates or not returns.index.is_monotonic_increasing:
        raise ValueError('Returns must have unique chronological dates.')
    if schedule.empty or schedule.index.has_duplicates or not schedule.index.is_monotonic_increasing:
        raise ValueError('Schedule must have unique chronological dates.')
    rows = []
    for signal, window in schedule.iterrows():
        start, end, execution = [pd.Timestamp(window[c]) for c in
                                 ('target_start_date', 'target_end_date', 'execution_date')]
        required = pd.DatetimeIndex([signal, execution, start, end])
        if not required.isin(returns.index).all():
            raise ValueError('A schedule endpoint is absent from the return panel.')
        position = returns.index.get_loc(signal)
        execution_position = returns.index.get_loc(execution)
        if (execution_position != position + config.EXECUTION_LAG
                or returns.index.get_loc(start) != execution_position + 1
                or returns.index.get_loc(end) != execution_position + config.FORECAST_HORIZON):
            raise ValueError('Schedule violates the existing execution/target timing.')
        sample = returns.loc[start:end, list(config.TICKERS)]
        if (len(sample) != config.FORECAST_HORIZON
                or not np.isfinite(sample.to_numpy(dtype=float)).all()):
            raise ValueError('Oracle requires a complete exact holding window.')
        rows.append((sample.std(ddof=config.VOLATILITY_DDOF)
                     * np.sqrt(config.TRADING_DAYS_PER_YEAR)).rename(signal))
    panel = pd.DataFrame(rows)
    panel.index.name = 'signal_date'
    if (panel <= 0).any().any():
        raise ValueError('Oracle volatility must be positive.')
    return panel


def compare_models(dataset, returns, schedule, risk_free):
    """Generate matched validation/test predictions and all five portfolios.

    The original complete six-predictor samples are shared by both regressions.
    Validation uses the original frozen training fit. Test uses annual
    expanding refits with target-end cutoffs, delegated to forecasting.py.
    """
    samples = split_model_samples(dataset)
    test_predictions, fit_records, validation_predictions = {}, {}, {}
    for name, columns in MODEL_SPECIFICATIONS.items():
        test_predictions[name], fit_records[name] = generate_test_forecasts(dataset, columns)
        pieces = []
        for ticker in config.TICKERS:
            train = samples['train'].xs(ticker, level='ticker')
            val = samples['validation'].xs(ticker, level='ticker').copy()
            fit = fit_ols_model(train, columns)
            val['forecast_volatility'] = predict_volatility(fit, val, columns)
            val['baseline_volatility'] = val[f'volatility_{config.HISTORICAL_VOLATILITY_WINDOW}']
            val['ticker'] = ticker
            pieces.append(val)
        validation_predictions[name] = (pd.concat(pieces).reset_index()
                                       .set_index(['date', 'ticker']).sort_index())
    predictions = test_predictions['full_ols'].copy()
    validation = validation_predictions['full_ols'].copy()
    for output, source in ((predictions, test_predictions), (validation, validation_predictions)):
        output['volatility_only'] = source['volatility_only']['forecast_volatility']
        output['full_ols'] = source['full_ols']['forecast_volatility']
    scheduled = select_scheduled_forecasts(predictions, schedule)
    tickers = list(config.TICKERS)
    weights = {'equal_weight': equal_weights(schedule.index, tickers)}
    for name, column in [('historical', 'baseline_volatility'),
                         ('volatility_only', 'volatility_only'), ('forecast', 'full_ols')]:
        panel = scheduled[column].unstack('ticker').reindex(index=schedule.index, columns=tickers)
        weights[name] = inverse_volatility_weights(panel)
    oracle = oracle_volatility(returns, schedule)
    stored_targets = scheduled['realized_volatility'].unstack('ticker').reindex(
        index=schedule.index, columns=tickers)
    if not np.allclose(oracle, stored_targets, atol=1e-12, rtol=1e-9):
        raise ValueError('Explicit oracle holding windows disagree with saved targets.')
    weights['oracle'] = inverse_volatility_weights(oracle)
    daily, closing, metrics = {}, {}, []
    for name, targets in weights.items():
        for variant in ('gross', 'net'):
            if variant == 'gross':
                result, close = run_gross_backtest(returns, schedule, targets)
            else:
                result, close = run_net_backtest(returns, schedule, targets, config.TRANSACTION_COST_RATE)
            daily[(name, variant)], closing[(name, variant)] = result, close
            metrics.append({'portfolio': name, 'variant': variant,
                            **portfolio_metrics(result, risk_free)})
    return {'predictions': predictions, 'validation_predictions': validation,
            'scheduled_predictions': scheduled, 'fit_records': fit_records,
            'weights': weights, 'daily': daily, 'closing_weights': closing,
            'metrics': pd.DataFrame(metrics).set_index(['portfolio', 'variant']),
            'oracle_volatility': oracle}


def load_inputs():
    """Load the original workflow's local outputs; never download licensed data."""
    directory = config.PROCESSED_DATA_DIR
    dataset = pd.read_csv(directory / 'etf_model_dataset.csv', parse_dates=[
        'date', 'execution_date', 'target_start_date', 'target_end_date'
    ]).set_index(['date', 'ticker']).sort_index()
    returns = pd.read_csv(directory / 'etf_return_panel.csv', parse_dates=['date']).set_index('date')
    schedule = pd.read_csv(directory / 'test_rebalance_schedule.csv', parse_dates=[
        'signal_date', 'execution_date', 'target_start_date', 'target_end_date'
    ]).set_index('signal_date')
    risk_free = pd.read_csv(directory / 'daily_risk_free.csv', parse_dates=['date']).set_index('date')['risk_free']
    return dataset, returns, schedule, risk_free


def run_research_extensions(*, output_dir=None, n_bootstrap=2000, seed=347):
    """Run all four modules and save separate, reproducible experiment outputs.

    No original data/results are overwritten. Use a new output directory for
    a different specification. Default block grids are exploratory sensitivity
    settings, not claims of optimal block lengths.
    """
    if (isinstance(n_bootstrap, bool) or int(n_bootstrap) != n_bootstrap
            or n_bootstrap < 100):
        raise ValueError('Use at least 100 integer bootstrap repetitions (2000+ recommended).')
    final = (config.RESULTS_DIR / 'experiments' / 'research_extensions'
             if output_dir is None else Path(output_dir))
    if final.exists() and any(not p.name.startswith('.') for p in final.iterdir()):
        raise FileExistsError('Choose an empty output directory to preserve existing results.')
    # Work in a hidden staging folder; publish only after every step succeeds,
    # so a failed run never blocks the next one.
    output = final.parent / f'.{final.name}.partial'
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    dataset, returns, schedule, risk_free = load_inputs()
    settings = {
        'status': 'exploratory follow-up; test sample already inspected',
        'model_specifications': MODEL_SPECIFICATIONS,
        'train_start': config.TRAIN_START_DATE, 'train_end': config.TRAIN_END_DATE,
        'validation_start': config.VALIDATION_START_DATE, 'validation_end': config.VALIDATION_END_DATE,
        'test_start': config.TEST_START_DATE, 'test_end': config.TEST_END_DATE,
        'tickers': config.TICKERS, 'lookback_windows': config.LOOKBACK_WINDOWS,
        'baseline_window': config.HISTORICAL_VOLATILITY_WINDOW,
        'training_frequency': 'daily; overlapping forward targets',
        'target': 'sample daily-return standard deviation * sqrt(252)',
        'transformation': 'natural log target; plain exp predictions; no smearing',
        'validation_fit': 'frozen initial training fit',
        'test_refit': 'annual expanding; target_end <= previous December 31',
        'execution_lag_sessions': config.EXECUTION_LAG,
        'holding_horizon_sessions': config.FORECAST_HORIZON,
        'rebalance_interval_sessions': config.REBALANCE_INTERVAL,
        'first_signal': str(schedule.index.min()), 'last_signal': str(schedule.index.max()),
        'schedule_windows': len(schedule),
        'initial_value': config.INITIAL_PORTFOLIO_VALUE,
        'transaction_cost_rate': config.TRANSACTION_COST_RATE,
        'costs': 'per dollar bought/sold; initial investment included; no liquidation',
        'missing_data': 'original complete common six-predictor eligibility; no imputation',
        'oracle': 'untradeable future realized volatility; diagnostic, not a return upper bound',
        'n_bootstrap': n_bootstrap, 'seed': seed, 'confidence': 0.95,
        'scheduled_block_lengths': [2, 3, 6], 'daily_block_lengths': [21, 42, 63],
        'portfolio_block_lengths': [21, 42, 63],
        'bootstrap': 'paired noncircular moving blocks; percentile CIs; fitted outputs held fixed',
        'versions': {'python': platform.python_version(), 'pandas': pd.__version__,
                     'numpy': np.__version__, 'statsmodels': statsmodels.__version__},
    }
    # Hash exact input bytes and source files, never record credentials.
    settings['input_sha256'] = {name: hashlib.sha256((config.PROCESSED_DATA_DIR / name).read_bytes()).hexdigest()
        for name in ['etf_model_dataset.csv', 'etf_return_panel.csv',
                     'test_rebalance_schedule.csv', 'daily_risk_free.csv']}
    source_dir = Path(__file__).parent
    settings['source_sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(source_dir.glob('*.py'))}
    (output / 'settings.json').write_text(json.dumps(settings, indent=2) + '\n')
    result = compare_models(dataset, returns, schedule, risk_free)
    def save(name, table):
        table.to_csv(output / f'{name}.csv')
    save('portfolio_metrics', result['metrics'])
    save('schedule', schedule)
    save('test_predictions', result['predictions'])
    save('validation_predictions', result['validation_predictions'])
    save('scheduled_predictions', result['scheduled_predictions'])
    save('oracle_volatility', result['oracle_volatility'])
    for name, fits in result['fit_records'].items():
        save(f'fits_{name}', fits)
    columns = ['baseline_volatility', 'volatility_only', 'full_ols']
    for phase, predictions in [('validation', result['validation_predictions']),
                               ('test_daily', result['predictions']),
                               ('test_scheduled', result['scheduled_predictions'])]:
        for group in ['ticker', 'year', 'ticker_year', 'asset_group']:
            save(f'{phase}_accuracy_{group}', summarize_forecasts(predictions, columns, by=group))
        save(f'{phase}_calibration', calibration_summary(predictions, columns))
    ranks = risk_rank_accuracy(result['scheduled_predictions'], columns)
    save('scheduled_risk_rank_accuracy', ranks)
    save('rank_accuracy_summary', ranks.agg(['mean', 'median', 'count']).T)
    diagnostics = allocation_diagnostics(result['weights'])
    save('allocation_distances_to_oracle', diagnostics['distances'])
    save('allocation_summary_to_oracle', diagnostics['summary'])
    save('forecast_historical_allocation_distance', allocation_distance(
        result['weights']['forecast'], result['weights']['historical']))
    save('forecast_minus_historical_target_weights', result['weights']['forecast'] - result['weights']['historical'])
    for name, targets in result['weights'].items():
        save(f'target_weights_{name}', targets)
    for (name, variant), daily in result['daily'].items():
        save(f'{variant}_backtest_{name}', daily)
        save(f'{variant}_closing_weights_{name}', result['closing_weights'][(name, variant)])
    attributions = {}
    for name in ['forecast', 'historical']:
        for variant in ['gross', 'net']:
            key = (name, variant)
            attributions[key] = attribute_backtest(returns, result['daily'][key], result['closing_weights'][key])
            for label, table in attributions[key].items():
                save(f'{variant}_{name}_{label}', table)
    for variant in ['gross', 'net']:
        comparison = compare_attributions(attributions[('forecast', variant)],
                                           attributions[('historical', variant)])
        for label, table in comparison.items():
            save(f'{variant}_{label}', table)
    for name, predictions, lengths, calendar in [
            ('scheduled', result['scheduled_predictions'], [2, 3, 6], schedule.index),
            ('daily', result['predictions'], [21, 42, 63], returns.index)]:
        for loss in ['squared_error', 'qlike']:
            common = dict(predictions=predictions, baseline='baseline_volatility',
                          forecast='full_ols', loss=loss, n_bootstrap=n_bootstrap, seed=seed,
                          calendar=calendar)
            save(f'{name}_{loss}_ci_sensitivity', block_length_sensitivity(
                forecast_loss_bootstrap, lengths, **common))
            bootstrap = forecast_loss_bootstrap(block_length=lengths[1], **common)
            save(f'{name}_{loss}_bootstrap_draws', bootstrap['draws'])
    fore = holding_returns(result['daily'][('forecast', 'net')])
    hist = holding_returns(result['daily'][('historical', 'net')])
    common = dict(forecast_returns=fore, historical_returns=hist,
                  risk_free=risk_free.reindex(fore.index), n_bootstrap=n_bootstrap, seed=seed)
    save('net_portfolio_ci_sensitivity', block_length_sensitivity(
        portfolio_difference_bootstrap, [21, 42, 63], **common))
    save('net_portfolio_bootstrap_draws', portfolio_difference_bootstrap(
        block_length=42, **common)['draws'])
    values = pd.DataFrame({name: result['daily'][(name, 'net')]['portfolio_value']
                           for name in result['weights']})
    averages = pd.DataFrame({name: result['closing_weights'][(name, 'net')].iloc[:-1].mean()
                             for name in result['weights']})
    plot_portfolio_comparison(
        values.rename(columns={'oracle': 'oracle (hindsight, untradeable)'}),
        averages.rename(columns={'oracle': 'oracle (hindsight, untradeable)'}),
        output_dir=output / 'figures')
    (output / 'COMPLETE.txt').write_text('All calculations and reconciliation checks completed.\n')
    final.mkdir(parents=True, exist_ok=True)
    for item in output.iterdir():
        shutil.move(str(item), str(final / item.name))
    output.rmdir()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--n-bootstrap', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=347)
    args = parser.parse_args()
    result = run_research_extensions(output_dir=args.output_dir, n_bootstrap=args.n_bootstrap, seed=args.seed)
    print(result['metrics'].to_string())
    print('Exploratory extensions completed. Oracle is an untradeable diagnostic.')


if __name__ == '__main__':
    main()
