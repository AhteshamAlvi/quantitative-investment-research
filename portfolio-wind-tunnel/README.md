# Portfolio Wind Tunnel

Private, static research application using the actual November 26, 2026 quantitative-investment-research archive. No external packages, analytics, remote fonts, or runtime services are required. The browser receives only the test-period return panel, risk-free returns, scheduled forecasts/targets, and provenance, not credentials or raw WRDS exports.

## Experience

- Historical replay: three original strategies, daily drifting closing allocations, timeline and event shortcuts, portfolio value and drawdown charts.
- Hindsight dial: log-volatility interpolation between an original estimate and observed next-window volatility, with fresh inverse-volatility weights and portfolio simulation at every setting. Future information is explicitly labeled untradeable.
- Forecast perturbations: seeded independent Gaussian log-volatility noise, 100/250/500 simulations in a Web Worker, annual return histogram and simulation percentiles. These are sensitivity scenarios, not bootstrap confidence intervals or forecasts of future returns.
- Research evidence: original portfolio figures are recomputed; later volatility-only and bootstrap statements are explicitly attributed to the supplied summary because that run's source outputs were unavailable.
- Sources: file inventory and content hashes, methodology, reproducible JSON export containing inputs and settings.

## Source inputs identified before calculation implementation

- `data/processed/etf_return_panel.csv`: realized daily simple ETF returns.
- `data/processed/test_rebalance_schedule.csv`: signal, execution, holding start/end dates.
- `data/processed/test_predictions.csv`: historical, full OLS, and realized volatility on signal dates.
- `data/processed/daily_risk_free.csv`: daily risk-free series for excess-return Sharpe.
- `src/quantitative_investment_research/allocation.py`, `backtest.py`, `config.py`, and `reporting.py`: original execution, cost, and statistical contracts.
- Saved `net_backtest_*.csv`: independent daily-value parity reference.

Regenerate `dist/data.json` with `python3 scripts/prepare_data.py /path/to/research/archive/root` (requires pandas). This exporter supports the inspected archive format, not arbitrary datasets.

## Validation

Run `node scripts/check_parity.cjs /path/to/research/archive/root`. All 1,492 daily values for all three strategies match the archived net backtests to less than 5e-14 absolute error. Metrics agree to rounding. Additional checks cover the oracle endpoint, deterministic seeds, distinct seeds, and weight normalization. Browser QA checked playback/pause, event jumps, the hindsight endpoint, and completion of 250 perturbation runs.

## Calculation contract

Long-only, fully invested weights; 21-session rebalance schedule; next-session close execution; prior holdings earn the execution-day return before trades. Costs are 5 bp per dollar traded, with the post-cost target equation solved by bisection. Initial costs enter the first holding return; initial trades are excluded from annual turnover. Annualization uses 252 sessions and sample standard deviation. Drawdown includes original capital as a possible peak. The hindsight cost control can change costs for its three comparisons only.

Original portfolio evidence is a finite historical sample. Neither a better RMSE nor realized-volatility oracle guarantees higher portfolio returns. Simulation assumptions are intentionally explicit. There is no new model fitting or strategy selection on the test results.

## Development

Buildless assets live in `dist/`. Serve that directory over HTTP; Web Workers do not work from `file://`. Sites' hosting manifest points to `dist`. The source repository holds code and packaged test data; no separate build is required.
