"""Exact daily and compounded attribution from existing backtest outputs.

Asset return contributions use yesterday's post-trade closing weights. A trade
at today's close cannot change today's earned return. Costs are a separate
negative contribution, including the initial execution fee.
"""

import numpy as np
import pandas as pd

from quantitative_investment_research import config


def attribute_backtest(returns, daily, closing_weights, *, initial_value=None):
    """Return daily return contributions and contributions to cumulative return.

    Let V[d-1] be the previous post-cost NAV, with V[-1] = initial capital.
    Asset contribution to cumulative return at d is
      V[d-1]/V_initial * w[i,d-1] * r[i,d].
    Cost contribution is -cash_fee[d]/V_initial. Cumulative sums reconcile to
    V[d]/V_initial - 1 exactly. These are contributions to the strategy's
    return on initial capital, not stand-alone ETF compounded returns.

    Daily return contributions use the actual execution-day fee. Reporting's
    convention of folding the initial fee into the first holding return is
    reserved for summary statistics, not used for cash-flow attribution.
    """
    initial = config.INITIAL_PORTFOLIO_VALUE if initial_value is None else float(initial_value)
    if not np.isfinite(initial) or initial <= 0:
        raise ValueError('Initial value must be positive and finite.')
    if (daily.empty or daily.index.has_duplicates or not daily.index.is_monotonic_increasing
            or not daily.index.equals(closing_weights.index)
            or closing_weights.columns.has_duplicates):
        raise ValueError('Daily outputs and closing weights must have identical unique ordered dates.')
    if 'transaction_cost' in closing_weights.columns:
        raise ValueError('ETF names must not use the reserved transaction_cost label.')
    weights = closing_weights.astype(float)
    if (not np.isfinite(weights.to_numpy()).all() or (weights < 0).any().any()
            or not np.allclose(weights.sum(axis=1), 1, atol=1e-10, rtol=0)):
        raise ValueError('Closing weights must be finite, long only, and fully invested.')
    values = daily['portfolio_value'].astype(float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError('Portfolio values must be positive and finite.')
    if not daily.index.isin(returns.index).all():
        raise ValueError('A backtest date is absent from returns.')
    panel = returns.loc[daily.index, weights.columns].astype(float)
    if not np.isfinite(panel.iloc[1:].to_numpy()).all() or (panel.iloc[1:] < -1).any().any():
        raise ValueError('Held returns must be finite simple returns >= -1.')
    # Initial execution earns no ETF return; the row may contain unavailable returns.
    panel.iloc[0] = 0.0
    starting = weights.shift(1)
    starting.iloc[0] = 0.0
    asset = starting * panel
    fees = (daily['transaction_cost'].astype(float) if 'transaction_cost' in daily
            else pd.Series(0.0, index=daily.index))
    if not np.isfinite(fees).all() or (fees < 0).any():
        raise ValueError('Cash transaction costs must be finite and nonnegative.')
    previous = values.shift(1, fill_value=initial)
    daily_contributions = asset.copy()
    daily_contributions['transaction_cost'] = -fees / previous
    expected_daily = values / previous - 1
    if not np.allclose(daily_contributions.sum(axis=1), expected_daily, atol=1e-10, rtol=1e-9):
        raise ValueError('Contributions do not reconcile: check inputs, timing, and cost units.')
    capital_contributions = asset.mul(previous / initial, axis=0)
    capital_contributions['transaction_cost'] = -fees / initial
    cumulative = capital_contributions.cumsum()
    if not np.allclose(cumulative.sum(axis=1), values / initial - 1, atol=1e-10, rtol=1e-9):
        raise ValueError('Compounded attribution failed its reconciliation.')
    return {'daily_return_contributions': daily_contributions,
            'capital_contributions': capital_contributions,
            'cumulative_contributions': cumulative,
            'total_contributions': cumulative.iloc[-1].rename('contribution')}


def compare_attributions(left, right):
    """Return exact left-minus-right cumulative and terminal return contributions."""
    a = left['cumulative_contributions']
    b = right['cumulative_contributions']
    if not a.index.equals(b.index) or not a.columns.equals(b.columns):
        raise ValueError('Attribution comparisons require identical dates and assets.')
    difference = a - b
    return {'cumulative_difference': difference,
            'total_difference': difference.iloc[-1].rename('contribution_difference')}
