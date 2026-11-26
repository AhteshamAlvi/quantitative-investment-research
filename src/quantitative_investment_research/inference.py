"""Paired moving-block bootstrap for conditional, exploratory uncertainty.

Blocks are noncircular, contiguous observations, drawn with replacement and
concatenated to the original sample size. The same indices are used for every
ETF/method and, for portfolio metrics, the risk-free return. Fitted models are
NOT re-estimated inside bootstrap samples. Percentile intervals therefore
condition on the existing forecasts/strategies, and assume the observed time
series is sufficiently representative for block resampling. They do not fix
structural breaks, model selection, or multiple-comparison uncertainty.
"""

import numpy as np
import pandas as pd

from quantitative_investment_research import config
from quantitative_investment_research.forecast_diagnostics import forecast_losses


def _settings(n, block_length, n_bootstrap, confidence):
    if (isinstance(block_length, bool) or int(block_length) != block_length
            or not 1 <= block_length < n):
        raise ValueError('block_length must be an integer >= 1 and < observations.')
    if isinstance(n_bootstrap, bool) or int(n_bootstrap) != n_bootstrap or n_bootstrap < 100:
        raise ValueError('Use at least 100 integer bootstrap repetitions (2000+ recommended).')
    if not np.isfinite(confidence) or not 0 < confidence < 1:
        raise ValueError('confidence must be strictly between zero and one.')


def moving_block_indices(n, block_length, rng):
    """Draw one noncircular bootstrap sample of n positions."""
    if n < 2 or isinstance(block_length, bool) or int(block_length) != block_length or not 1 <= block_length < n:
        raise ValueError('Require at least two rows and an integer block length < n.')
    length = int(block_length)
    starts = rng.integers(0, n - length + 1, size=(n + length - 1) // length)
    return (starts[:, None] + np.arange(length)).ravel()[:n]


def _intervals(draws, estimate, confidence):
    alpha = (1 - confidence) / 2
    result = pd.DataFrame({
        'estimate': estimate,
        'ci_lower': draws.quantile(alpha),
        'ci_upper': draws.quantile(1 - alpha),
    })
    result['valid_bootstrap_draws'] = draws.notna().sum()
    return result


def forecast_loss_bootstrap(predictions, *, baseline='baseline_volatility',
                            forecast='forecast_volatility', loss='squared_error',
                            block_length=3, n_bootstrap=2000, confidence=0.95, seed=347,
                            calendar=None):
    """Paired baseline-minus-forecast mean loss intervals, one column per ETF.

    Positive differences favor the forecast. For squared_error this is a
    difference in MSE, not RMSE. Use blocks in units of supplied forecast dates:
    e.g. 3 scheduled dates versus 42 daily dates. Keep complete ETF cross
    sections. Daily rows must be supplied on their full consecutive signal
    grid; scheduled rows must be supplied on their consecutive schedule.
    If calendar (a DatetimeIndex of ordered sessions) is given, the dates must be
    consecutive entries of it, so blocks never span missing dates.
    """
    if baseline == forecast or loss not in ('squared_error', 'qlike'):
        raise ValueError('Choose distinct models and squared_error or qlike.')
    losses = forecast_losses(predictions, [baseline, forecast])
    delta = (losses.xs(baseline, level='model')[loss]
             - losses.xs(forecast, level='model')[loss]).unstack('ticker').sort_index()
    if delta.isna().any().any():
        raise ValueError('Bootstrap requires the same ETF cross section on every date.')
    if calendar is not None:
        positions = pd.DatetimeIndex(calendar).get_indexer(delta.index)
        if (positions < 0).any() or not (np.diff(positions) == 1).all():
            raise ValueError('Forecast dates are not consecutive entries of the calendar.')
    _settings(len(delta), block_length, n_bootstrap, confidence)
    rng = np.random.default_rng(seed)
    data = delta.to_numpy()
    draws = np.empty((n_bootstrap, data.shape[1]))
    for b in range(n_bootstrap):
        draws[b] = data[moving_block_indices(len(data), block_length, rng)].mean(axis=0)
    draws = pd.DataFrame(draws, columns=delta.columns).rename_axis('replicate')
    summary = _intervals(draws, delta.mean(), confidence)
    summary['observations'] = len(delta)
    summary['block_length'] = block_length
    return {'summary': summary, 'draws': draws, 'paired_loss_differences': delta}


def holding_returns(daily, *, initial_value=None):
    """Match reporting.portfolio_metrics, including the initial fee once."""
    initial = config.INITIAL_PORTFOLIO_VALUE if initial_value is None else float(initial_value)
    if not np.isfinite(initial) or initial <= 0:
        raise ValueError('Initial capital must be finite and positive.')
    values = daily['portfolio_value'].astype(float)
    if (len(values) < 3 or values.index.has_duplicates or not values.index.is_monotonic_increasing
            or not np.isfinite(values).all() or (values <= 0).any()):
        raise ValueError('Provide at least three positive NAVs on unique chronological dates.')
    result = values.pct_change(fill_method=None).iloc[1:].copy()
    result.iloc[0] = values.iloc[1] / initial - 1
    return result.rename('holding_return')


def _return_metrics(returns, risk_free, annualization):
    excess = returns - risk_free
    sd = excess.std(ddof=1)
    return np.array([
        np.expm1(np.log1p(returns).mean() * annualization),
        returns.std(ddof=1) * np.sqrt(annualization),
        np.sqrt(annualization) * excess.mean() / sd if sd > 0 else np.nan,
    ])


def portfolio_difference_bootstrap(forecast_returns, historical_returns, risk_free, *,
                                   block_length=42, n_bootstrap=2000,
                                   confidence=0.95, seed=347, annualization=None):
    """Intervals for forecast-minus-historical CAGR, volatility and Sharpe.

    Supply holding_returns(backtest) rather than the raw portfolio_return
    column, which includes a separate initial execution row. Point estimates
    then match the existing report. This is a bootstrap of realized return
    paths; it does not rerun holdings/trades or claim independent test evidence.
    """
    series = [forecast_returns, historical_returns, risk_free]
    if any(not series[0].index.equals(s.index) for s in series[1:]):
        raise ValueError('Returns and risk-free series must have exactly matching dates.')
    frame = pd.concat(series, axis=1)
    if (frame.index.has_duplicates or not frame.index.is_monotonic_increasing
            or not np.isfinite(frame.to_numpy(dtype=float)).all()
            or (frame.iloc[:, :2] <= -1).any().any()):
        raise ValueError('Require ordered unique dates and finite returns, with portfolio returns > -1.')
    _settings(len(frame), block_length, n_bootstrap, confidence)
    annual = config.TRADING_DAYS_PER_YEAR if annualization is None else float(annualization)
    if not np.isfinite(annual) or annual <= 0:
        raise ValueError('annualization must be finite and positive.')
    data = frame.to_numpy(dtype=float)
    def difference(a):
        return _return_metrics(a[:, 0], a[:, 2], annual) - _return_metrics(a[:, 1], a[:, 2], annual)
    columns = ['cagr_difference', 'volatility_difference', 'sharpe_difference']
    estimate = pd.Series(difference(data), index=columns)
    rng = np.random.default_rng(seed)
    draws = pd.DataFrame([
        difference(data[moving_block_indices(len(data), block_length, rng)])
        for _ in range(n_bootstrap)
    ], columns=columns).rename_axis('replicate')
    summary = _intervals(draws, estimate, confidence)
    summary['observations'] = len(data)
    summary['block_length'] = block_length
    return {'summary': summary, 'draws': draws}


def block_length_sensitivity(function, block_lengths, **kwargs):
    """Run one bootstrap function at prespecified lengths, retaining summaries."""
    lengths = list(block_lengths)
    if not lengths or len(lengths) != len(set(lengths)):
        raise ValueError('Specify nonempty unique block lengths.')
    return pd.concat({length: function(block_length=length, **kwargs)['summary']
                      for length in lengths}, names=['block_length_setting'])
