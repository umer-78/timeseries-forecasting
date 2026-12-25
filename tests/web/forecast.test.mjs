// The demo's forecasts against the Python package, on the project's own series. Run with: node --test tests/web/*.test.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import {
  MODELS,
  compare,
  echoes,
  futureDates,
  holtWinters,
  inferSeason,
  invent,
  mae,
  parseDate,
  parseSeries,
  rolling,
  search,
  seasonalNaive,
} from '../../docs/forecast.js';

const read = (p) => readFileSync(new URL(p, import.meta.url), 'utf8');
const want = JSON.parse(read('./expected.json'));
const close = (a, b, why) => assert.ok(Math.abs(a - b) <= 1e-9 * Math.max(1, Math.abs(b)), `${why}: ${a} is not ${b}`);
const same = (a, b, why) => {
  assert.equal(a.length, b.length, why);
  a.forEach((v, i) => close(v, b[i], `${why} ${i}`));
};
const series = Object.fromEntries(
  ['monthly-sales', 'daily-traffic'].map((n) => [n, parseSeries(read(`../../docs/data/${n}.csv`))]),
);

for (const [name, s] of Object.entries(series))
  test(`${name}: the same league table, forecasts and parts as Python`, () => {
    const w = want[name];
    const y = s.values;
    const o = { ...w.settings, m: s.season };
    assert.deepEqual([s.season, y.length], [w.season, w.count]);
    const league = compare(y, o);
    assert.deepEqual(
      league.map((r) => r.name),
      w.league.map((r) => r[0]),
    );
    league.forEach((r, i) => {
      for (const [k, v] of Object.entries(w.league[i][1])) close(r.scores[k], v, `${r.name} ${k}`);
      same(r.folds[1].predicted, w.league[i][2], `${r.name} fold`);
    });
    for (const [k, v] of Object.entries(w.ahead)) same(MODELS[k](y, s.season).predict(14), v, k);
    close(rolling(MODELS['holt-winters'], y, { ...o, expanding: false }).scores.mae, w.sliding, 'sliding');
    const f = MODELS['holt-winters'](y, s.season);
    close(f.level, w.level, 'level');
    close(f.trend, w.trend, 'trend');
    same(f.season, w.factors, 'season');
  });
test('the search picks the settings Python picks, near and far', () => {
  const y = series['monthly-sales'].values;
  const train = y.slice(0, 60);
  const out = y.slice(60);
  const check = (r, w) => {
    for (const [k, v] of Object.entries(w.parameters)) assert.equal(r.best[k], v, k);
    close(r.best.score, w.score, 'score');
  };
  const a = search(y, { m: 12, horizon: 12 });
  check(a, want.auto);
  assert.equal(a.tried.length, 216);
  assert.ok(!a.keep);
  same(a.make(y).predict(12), want.auto.forecast, 'forecast');
  for (const h of [1, 12]) {
    const r = search(train, { m: 12, horizon: h });
    check(r, want.tune[h]);
    close(mae(out, r.make(train).predict(12)), want.tune[h].held_out, `held out, tuned at ${h}`);
  }
  close(mae(out, holtWinters(train, 12).predict(12)), want.defaults_held_out, 'defaults');
  close(mae(out, seasonalNaive(train, 12).predict(12)), want.baseline_held_out, 'baseline');
  assert.ok(want.defaults_held_out < want.tune[12].held_out && want.tune[12].held_out < want.tune[1].held_out);
  check(search(train, { m: 1, horizon: 3 }), want.holt);
  const d = series['daily-traffic'].values.slice(-240);
  const w = search(d, { m: 7, horizon: 14 });
  check(w, want.daily_auto);
  same(w.make(d).predict(14), want.daily_auto.forecast, 'daily');
});
test('no cut-off ever sees past itself, and pure repetition keeps the baseline', () => {
  const y = Array.from({ length: 40 }, (_, i) => i);
  const seen = [];
  rolling(
    (h) => {
      seen.push(h);
      return { predict: (k) => Array(k).fill(0) };
    },
    y,
    { horizon: 4, initial: 20, step: 4 },
  );
  assert.deepEqual(
    seen.map((s) => s.length),
    [20, 24, 28, 32, 36],
  );
  seen.forEach((s) => assert.deepEqual(s, y.slice(0, s.length)));
  assert.ok(
    search(
      Array.from({ length: 48 }, (_, i) => [10, 20, 30, 40][i % 4]),
      { m: 4, horizon: 4 },
    ).keep,
  );
});
test('dates: formats, spacing and what comes next', () => {
  assert.equal(parseDate('2025-01-31'), Date.UTC(2025, 0, 31));
  assert.equal(parseDate('31/01/2025'), Date.UTC(2025, 0, 31));
  assert.equal(parseDate('2025-01'), Date.UTC(2025, 0, 1));
  assert.equal(parseDate('31-01-2025 09:30'), Date.UTC(2025, 0, 31));
  assert.equal(parseDate('01/31/2025'), null);
  assert.equal(parseDate('soon'), null);
  const q = [0, 3, 6, 9, 12].map((m) => Date.UTC(2024, m, 1));
  assert.equal(inferSeason(q), 4);
  assert.deepEqual(futureDates(q, 2), [Date.UTC(2025, 3, 1), Date.UTC(2025, 6, 1)]);
  assert.equal(inferSeason([0, 7, 14, 21].map((d) => d * 864e5)), 52);
  assert.equal(futureDates([Date.UTC(2025, 10, 1), Date.UTC(2025, 11, 1)], 1)[0], Date.UTC(2026, 0, 1));
});
test('files: other separators, money, repeats and gaps are handled, and refusals are clear', () => {
  const rows = Array.from(
    { length: 30 },
    (_, i) => `x;${String(1 + (i % 28)).padStart(2, '0')}/${i < 28 ? '01' : '02'}/2025;"$1,${100 + i}.50";${i}`,
  );
  const s = parseSeries(`Shop;Day;Takings;Visits\n${rows.join('\n')}\nx;01/01/2025;10;1\nx;;;\n`);
  assert.deepEqual(
    [s.name, s.dates.length, s.values[0], s.merged, s.skipped, s.columns.map((c) => c.name).join()],
    ['Takings', 30, 1110.5, 1, 1, 'Takings,Visits'],
  );
  assert.equal(
    parseSeries(
      `d,a,b\n${Array.from({ length: 30 }, (_, i) => `2025-01-${String(i + 1).padStart(2, '0')},1,${i}`).join('\n')}`,
      2,
    ).name,
    'b',
  );
  assert.throws(() => parseSeries('a,b\n1,2\n'), /column of dates/);
  assert.throws(() => parseSeries('d,b\n2025-01-01,hello\n'), /no column of numbers/);
  assert.throws(() => parseSeries('d,b\n2025-01-01,3\n'), /at least 24/);
  assert.throws(() => parseSeries('x'), /no rows/);
});
test('the rhythm shows up at the right distance', () => {
  const top = (y, from, to) => {
    const e = echoes(y, to);
    let k = from;
    for (let i = from; i <= to; i++) if (e[i - 1] > e[k - 1]) k = i;
    return k;
  };
  assert.equal(top(series['monthly-sales'].values, 2, 18), 12);
  assert.equal(top(series['daily-traffic'].values.slice(-200), 2, 10), 7);
  assert.equal(top(invent({ season: 9, noise: 3 }), 3, 14), 9);
  assert.deepEqual(invent({ seed: 5 }), invent({ seed: 5 }));
});
