// Verify the browser engine against the archived Python backtests.
// Usage (from the repository root): node portfolio-wind-tunnel/scripts/check_parity.cjs [archive-root]
const fs = require('fs'), path = require('path'), crypto = require('crypto'), assert = require('assert');
const E = require('../dist/engine.js'), d = require('../dist/data.json');
const root = path.resolve(process.argv[2] || path.join(__dirname, '..', '..'));
const TOLERANCE = 1e-10;

for (const base of ['equal_weight', 'historical', 'forecast']) {
  const r = E.simulate(d, { base });
  const lines = fs.readFileSync(`${root}/data/processed/net_backtest_${base}.csv`, 'utf8').trim().split('\n');
  const head = lines.shift().split(','), vi = head.indexOf('portfolio_value');
  assert(vi >= 0, 'portfolio_value column not found');
  assert.equal(lines.length, r.values.length, `${base}: row count differs`);
  let max = 0;
  lines.forEach((l, i) => { max = Math.max(max, Math.abs(Number(l.split(',')[vi]) - r.values[i])); });
  assert(max < TOLERANCE, `${base}: maximum error ${max}`);
  console.log(base, `${lines.length} daily values matched; maximum error`, max, JSON.stringify(r.metrics));
}

const a = E.simulate(d, { accuracy: 1 }), b = E.simulate(d, { base: 'oracle' });
assert.deepStrictEqual(a.values, b.values);
const c = E.simulate(d, { noise: .2, seed: 42 }), e = E.simulate(d, { noise: .2, seed: 42 });
assert.deepStrictEqual(c.values, e.values);
assert.notDeepStrictEqual(c.values, E.simulate(d, { noise: .2, seed: 43 }).values);
assert(E.rmse(d, { base: 'forecast', accuracy: 1 }) < 1e-12);
for (const row of c.targets) assert(Math.abs(row.reduce((x, y) => x + y, 0) - 1) < 1e-12);
console.log('Hindsight endpoint, seed reproducibility, distinct seeds, and weight normalization passed.');

// Informational: do the bundled source hashes still match the files on disk?
const stale = d.provenance.filter(p => {
  const file = path.join(root, p.file);
  return !fs.existsSync(file) || crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex') !== p.sha256;
});
if (stale.length) console.log('NOTE: bundled hashes differ from files on disk (re-run prepare_data.py):', stale.map(p => p.file).join(', '));
else console.log('Bundled source hashes match the files on disk.');
