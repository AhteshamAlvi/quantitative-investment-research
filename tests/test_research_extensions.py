"""Run from the repository root: python -m unittest discover -s tests -p 'test_research_extensions.py'."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from quantitative_investment_research import config
from quantitative_investment_research.allocation import inverse_volatility_weights
from quantitative_investment_research.attribution import attribute_backtest, compare_attributions
from quantitative_investment_research.experiments import (
    compare_models, load_inputs, oracle_volatility, run_research_extensions,
)
from quantitative_investment_research.forecast_diagnostics import (
    allocation_distance, forecast_losses, risk_rank_accuracy,
)
from quantitative_investment_research.forecasting import fit_ols_model, predict_volatility
from quantitative_investment_research.inference import (
    forecast_loss_bootstrap, holding_returns, moving_block_indices,
    portfolio_difference_bootstrap,
)


class ResearchExtensionsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset, cls.returns, cls.schedule, cls.rf = load_inputs()
        cls.result = compare_models(cls.dataset, cls.returns, cls.schedule, cls.rf)

    def test_original_predictions_and_metrics_unchanged(self):
        saved = pd.read_csv(config.PROCESSED_DATA_DIR / 'test_predictions.csv',
                            parse_dates=['date']).set_index(['date', 'ticker']).sort_index()
        for column in ['baseline_volatility', 'forecast_volatility']:
            np.testing.assert_allclose(self.result['predictions'][column], saved[column], atol=1e-12, rtol=1e-10)
        saved = pd.read_csv(config.TABLES_DIR / 'portfolio_performance.csv').set_index(['portfolio', 'variant'])
        actual = self.result['metrics'].reindex(saved.index)
        np.testing.assert_allclose(actual[saved.columns], saved, atol=1e-12, rtol=1e-9)

    def test_specification_inference_and_wrong_order_rejected(self):
        sample = self.dataset.xs('SPY', level='ticker').dropna().iloc[:300]
        columns = ['volatility_20', 'volatility_60', 'volatility_252']
        model = fit_ols_model(sample, columns)
        np.testing.assert_allclose(predict_volatility(model, sample),
                                   predict_volatility(model, sample, columns))
        with self.assertRaises(ValueError):
            predict_volatility(model, sample, columns[::-1])

    def test_oracle_exact_window_and_bad_timing(self):
        oracle = oracle_volatility(self.returns, self.schedule)
        row = self.schedule.iloc[0]
        explicit = self.returns.loc[row.target_start_date:row.target_end_date, list(config.TICKERS)]
        self.assertEqual(len(explicit), 21)
        np.testing.assert_allclose(oracle.iloc[0], explicit.std(ddof=1) * np.sqrt(252))
        bad = self.schedule.copy()
        bad.loc[bad.index[0], 'target_start_date'] = row.execution_date
        with self.assertRaises(ValueError):
            oracle_volatility(self.returns, bad)

    def test_scale_invariance_and_distance(self):
        vol = self.result['oracle_volatility']
        a, b = inverse_volatility_weights(vol), inverse_volatility_weights(vol * 2)
        np.testing.assert_allclose(allocation_distance(a, b), 0, atol=1e-14)
        with self.assertRaises(ValueError):
            allocation_distance(a, b.iloc[::-1])

    def test_attribution_reconciles_every_strategy_and_cost(self):
        attrs = {}
        for key, daily in self.result['daily'].items():
            attr = attribute_backtest(self.returns, daily, self.result['closing_weights'][key])
            np.testing.assert_allclose(attr['cumulative_contributions'].sum(axis=1),
                                       daily.portfolio_value / config.INITIAL_PORTFOLIO_VALUE - 1,
                                       atol=1e-12)
            attrs[key] = attr
        delta = compare_attributions(attrs['forecast', 'net'], attrs['historical', 'net'])
        metrics = self.result['metrics']
        self.assertAlmostEqual(delta['total_difference'].sum(),
            metrics.loc[('forecast', 'net'), 'total_return'] - metrics.loc[('historical', 'net'), 'total_return'])
        initial_fee = attrs['forecast', 'net']['capital_contributions'].iloc[0]['transaction_cost']
        self.assertLess(initial_fee, 0)

    def test_rank_and_loss_known_answers(self):
        idx = pd.MultiIndex.from_product([pd.to_datetime(['2024-01-02', '2024-01-03']), ['A', 'B', 'C']], names=['date', 'ticker'])
        table = pd.DataFrame({'realized_volatility': [1., 2., 3.] * 2,
                              'baseline_volatility': [1., 2., 3.] * 2,
                              'forecast_volatility': [3., 2., 1.] * 2}, index=idx)
        rank = risk_rank_accuracy(table)
        np.testing.assert_allclose(rank.baseline_volatility, 1)
        np.testing.assert_allclose(rank.forecast_volatility, -1)
        loss = forecast_losses(table).xs('baseline_volatility', level='model')
        np.testing.assert_allclose(loss[['squared_error', 'qlike']], 0)

    def test_paired_bootstrap_identical_models_zero_and_seed(self):
        predictions = self.result['scheduled_predictions'].copy()
        predictions['identical'] = predictions['full_ols']
        out = forecast_loss_bootstrap(predictions, baseline='full_ols', forecast='identical', n_bootstrap=100)
        np.testing.assert_allclose(out['draws'], 0)
        first = moving_block_indices(100, 7, np.random.default_rng(347))
        second = moving_block_indices(100, 7, np.random.default_rng(347))
        np.testing.assert_array_equal(first, second)
        for start in range(0, 98, 7):
            np.testing.assert_array_equal(np.diff(first[start:start+7]), np.ones(6))
        with self.assertRaises(ValueError):
            forecast_loss_bootstrap(predictions.iloc[:-1], n_bootstrap=100)

    def test_bootstrap_point_estimates_match_report(self):
        fore = holding_returns(self.result['daily']['forecast', 'net'])
        hist = holding_returns(self.result['daily']['historical', 'net'])
        rf = self.rf.reindex(fore.index)
        out = portfolio_difference_bootstrap(fore, hist, rf, n_bootstrap=100)
        metrics = self.result['metrics']
        expected = metrics.loc[('forecast', 'net')] - metrics.loc[('historical', 'net')]
        np.testing.assert_allclose(out['summary']['estimate'],
            expected[['cagr', 'annualized_volatility', 'sharpe_ratio']], atol=1e-12)
        identical = portfolio_difference_bootstrap(fore, fore, rf, n_bootstrap=100)
        np.testing.assert_allclose(identical['draws'], 0)

    def test_bootstrap_rejects_gapped_dates(self):
        predictions = self.result['scheduled_predictions']
        calendar = self.schedule.index
        forecast_loss_bootstrap(predictions, baseline='baseline_volatility',
                                forecast='full_ols', n_bootstrap=100, calendar=calendar)
        dates = predictions.index.get_level_values('date').unique()
        gapped = predictions.drop(dates[10], level='date')
        with self.assertRaises(ValueError):
            forecast_loss_bootstrap(gapped, baseline='baseline_volatility',
                                    forecast='full_ols', n_bootstrap=100, calendar=calendar)

    def test_run_validates_early_and_ignores_hidden_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / 'out'
            with self.assertRaises(ValueError):
                run_research_extensions(output_dir=target, n_bootstrap=10)
            self.assertFalse(target.exists())
            target.mkdir()
            (target / 'keep.txt').write_text('x')
            with self.assertRaises(FileExistsError):
                run_research_extensions(output_dir=target, n_bootstrap=100)
            self.assertEqual([p.name for p in target.iterdir()], ['keep.txt'])


if __name__ == '__main__':
    unittest.main()
