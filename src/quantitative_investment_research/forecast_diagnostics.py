"""Matched forecast and allocation diagnostics; all inputs use decimal units.

Forecast tables have a unique (date, ticker) MultiIndex. Wide volatility/weight
panels have a unique date index and ticker columns. No function fills missing
observations or silently intersects mismatched samples.
"""

import numpy as np
import pandas as pd


ASSET_GROUPS = {
    'SPY': 'Equity', 'IWM': 'Equity', 'EFA': 'Equity', 'EEM': 'Equity',
    'AGG': 'Bonds and credit', 'TLT': 'Bonds and credit',
    'LQD': 'Bonds and credit', 'HYG': 'Bonds and credit',
    'VNQ': 'Real estate', 'GLD': 'Commodities', 'DBC': 'Commodities',
}


def _forecast_table(predictions, forecast_columns):
    if (not isinstance(predictions.index, pd.MultiIndex)
            or list(predictions.index.names) != ['date', 'ticker']):
        raise ValueError('Forecast index must have levels named date, ticker.')
    if predictions.empty or predictions.index.has_duplicates or predictions.columns.has_duplicates:
        raise ValueError('Forecast table must be nonempty with unique rows/columns.')
    names = ['realized_volatility', *forecast_columns]
    values = predictions.loc[:, names].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError('Observed and predicted volatility must be finite and positive.')
    if not isinstance(predictions.index.levels[0], pd.DatetimeIndex):
        raise ValueError('The date index level must contain pandas timestamps.')
    return predictions.sort_index()


def forecast_losses(predictions, forecast_columns=('baseline_volatility', 'forecast_volatility')):
    """Return row-level squared volatility error, bias, and variance QLIKE.

    QLIKE = v/vhat - log(v/vhat) - 1, v = observed sigma squared.
    Squaring a log-volatility point prediction does not make it a conditional
    mean variance forecast; QLIKE is a secondary evaluation sensitivity check.
    """
    predictions = _forecast_table(predictions, forecast_columns)
    actual = predictions['realized_volatility'].astype(float)
    frames = []
    for name in forecast_columns:
        estimated = predictions[name].astype(float)
        error = estimated - actual
        log_ratio = 2 * (np.log(actual) - np.log(estimated))
        try:
            with np.errstate(over='raise', invalid='raise'):
                qlike = np.expm1(log_ratio) - log_ratio
        except FloatingPointError as error:
            raise ValueError('Forecast losses overflowed.') from error
        frame = pd.DataFrame({
            'squared_error': error ** 2, 'error': error,
            'qlike': qlike.clip(lower=0), 'model': name,
        })
        frames.append(frame)
    result = pd.concat(frames).set_index('model', append=True).sort_index()
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError('Forecast losses overflowed.')
    return result


def summarize_forecasts(predictions, forecast_columns=('baseline_volatility', 'forecast_volatility'),
                        *, by='ticker', asset_groups=None):
    """Summarize by ticker, year, ticker_year, or asset_group.

    Group RMSE pools individual errors within a group. Do not interpret pooled
    original-scale RMSE as an equal-risk-weighted cross-asset score.
    """
    losses = forecast_losses(predictions, forecast_columns).reset_index()
    losses['year'] = losses['date'].dt.year
    mapping = ASSET_GROUPS if asset_groups is None else asset_groups
    losses['asset_group'] = losses['ticker'].map(mapping)
    groups = {'ticker': ['ticker'], 'year': ['year'],
              'ticker_year': ['ticker', 'year'], 'asset_group': ['asset_group']}
    if by not in groups:
        raise ValueError(f'by must be one of {list(groups)}')
    if by == 'asset_group' and losses['asset_group'].isna().any():
        raise ValueError('Provide an asset group for every ticker.')
    result = losses.groupby([*groups[by], 'model']).agg(
        observations=('error', 'size'), mse=('squared_error', 'mean'),
        bias=('error', 'mean'), qlike=('qlike', 'mean'))
    result['rmse'] = np.sqrt(result.pop('mse'))
    return result[['observations', 'rmse', 'bias', 'qlike']]


def risk_rank_accuracy(predictions, forecast_columns=('baseline_volatility', 'forecast_volatility')):
    """Cross-sectional Spearman correlation per date; ties receive average ranks.

    A constant cross section has undefined rank correlation and returns NaN,
    with its count exposed by callers instead of treating it as zero accuracy.
    """
    predictions = _forecast_table(predictions, forecast_columns)
    tickers = predictions.index.get_level_values('ticker').unique()
    actual = predictions['realized_volatility'].unstack('ticker').reindex(columns=tickers)
    if actual.isna().any().any() or len(tickers) < 2:
        raise ValueError('Rank comparisons require a complete cross section of at least two ETFs.')
    actual_rank = actual.rank(axis=1)
    return pd.DataFrame({
        name: predictions[name].unstack('ticker').reindex(columns=tickers)
            .rank(axis=1).corrwith(actual_rank, axis=1)
        for name in forecast_columns
    })


def _matched_panels(left, right, *, weights=False):
    if (left.empty or left.index.has_duplicates or left.columns.has_duplicates
            or not left.index.equals(right.index) or not left.columns.equals(right.columns)):
        raise ValueError('Panels must have nonempty, identical, unique date and ETF axes.')
    for panel in (left, right):
        if not np.isfinite(panel.to_numpy(dtype=float)).all():
            raise ValueError('Panel contains nonfinite values.')
        if weights and ((panel < 0).any().any()
                        or not np.allclose(panel.sum(axis=1), 1, atol=1e-10, rtol=0)):
            raise ValueError('Weights must be long only and sum to one.')


def allocation_distance(left, right):
    """Half the L1 difference between target allocations, distinct from turnover."""
    _matched_panels(left, right, weights=True)
    return (0.5 * (left - right).abs().sum(axis=1)).rename('allocation_distance')


def allocation_diagnostics(weight_panels, *, reference='oracle'):
    """Return distances to hindsight weights, signed differences, and ETF summary."""
    if reference not in weight_panels:
        raise ValueError('Reference allocation is absent.')
    target = weight_panels[reference]
    distances, differences, summaries = {}, {}, []
    for name, weights in weight_panels.items():
        distances[name] = allocation_distance(weights, target)
        differences[name] = weights - target
        summary = pd.DataFrame({
            'mean_weight': weights.mean(),
            'mean_signed_difference': differences[name].mean(),
            'mean_absolute_difference': differences[name].abs().mean(),
            'portfolio': name,
        })
        summary.index.name = 'ticker'
        summaries.append(summary.reset_index())
    return {'distances': pd.DataFrame(distances),
            'differences': differences,
            'summary': pd.concat(summaries).set_index(['portfolio', 'ticker'])}


def calibration_summary(predictions, forecast_columns=('baseline_volatility', 'forecast_volatility')):
    """Descriptive levels/ranges, without assuming independent forecast errors."""
    predictions = _forecast_table(predictions, forecast_columns)
    rows = []
    for ticker, sample in predictions.groupby(level='ticker'):
        for name in forecast_columns:
            rows.append({'ticker': ticker, 'model': name, 'observations': len(sample),
                         'actual_mean': sample.realized_volatility.mean(),
                         'forecast_mean': sample[name].mean(),
                         'bias': (sample[name] - sample.realized_volatility).mean(),
                         'forecast_min': sample[name].min(), 'forecast_max': sample[name].max()})
    return pd.DataFrame(rows).set_index(['ticker', 'model'])
