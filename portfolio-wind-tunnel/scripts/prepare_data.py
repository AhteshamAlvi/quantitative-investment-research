"""Export only the inputs the browser simulator needs; no credentials or raw WRDS files.

Usage (from the repository root, after the main research workflow has run):
    python portfolio-wind-tunnel/scripts/prepare_data.py

Optional arguments: a research-archive root (default: the repository root that
contains this folder) and --out for a different destination directory.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

TICKERS = ['SPY', 'IWM', 'EFA', 'EEM', 'AGG', 'TLT', 'LQD', 'HYG', 'VNQ', 'GLD', 'DBC']
HERE = Path(__file__).resolve().parent
PROVENANCE_FILES = (
    ['data/processed/' + x + '.csv' for x in [
        'etf_return_panel', 'test_rebalance_schedule', 'test_predictions',
        'daily_risk_free', 'test_target_weights_forecast', 'net_backtest_forecast']]
    + ['src/quantitative_investment_research/' + x + '.py' for x in [
        'allocation', 'backtest', 'config', 'reporting']]
)


def build_bundle(root):
    processed = root / 'data/processed'
    schedule = pd.read_csv(processed / 'test_rebalance_schedule.csv')
    returns = (pd.read_csv(processed / 'etf_return_panel.csv').set_index('date')
               .loc[schedule.execution_date.iloc[0]:schedule.target_end_date.iloc[-1], TICKERS])
    predictions = pd.read_csv(processed / 'test_predictions.csv')
    risk_free = (pd.read_csv(processed / 'daily_risk_free.csv').set_index('date')
                 .loc[returns.index, 'risk_free'])
    vols = {key: predictions.pivot(index='date', columns='ticker', values=column)
                 .loc[schedule.signal_date, TICKERS].values.tolist()
            for key, column in [('historical', 'baseline_volatility'),
                                ('forecast', 'forecast_volatility'),
                                ('oracle', 'realized_volatility')]}
    for name, table in [('returns', returns.to_numpy(float)), ('risk-free', risk_free.to_numpy(float)),
                        *[(f'{k} volatility', np.array(v, float)) for k, v in vols.items()]]:
        if not np.isfinite(table).all():
            raise ValueError(f'Non-finite values in exported {name}.')
    if schedule.execution_date.iloc[0] != returns.index[0]:
        raise ValueError('The first execution date must start the exported return panel.')
    return {
        'tickers': TICKERS, 'dates': list(returns.index),
        'returns': returns.values.tolist(), 'riskFree': risk_free.tolist(),
        'schedule': schedule.to_dict('records'), 'vols': vols,
        'provenance': [{'file': f, 'sha256': hashlib.sha256((root / f).read_bytes()).hexdigest()}
                       for f in PROVENANCE_FILES],
        'source': 'quantitative-investment-research archive, November 26, 2026',
        'costBps': 5,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('root', nargs='?', type=Path, default=HERE.parents[1],
                        help='research archive root (default: repository root)')
    parser.add_argument('--out', type=Path, default=HERE.parent / 'dist',
                        help='directory that receives data.json (default: dist/)')
    args = parser.parse_args()
    bundle = build_bundle(args.root)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'data.json').write_text(json.dumps(bundle, separators=(',', ':'), allow_nan=False))
    print(f'Wrote {args.out / "data.json"}: {len(bundle["dates"])} sessions, '
          f'{len(bundle["schedule"])} rebalances.')


if __name__ == '__main__':
    main()
