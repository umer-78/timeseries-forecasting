// The forecast Python package, for the browser: baselines, exponential smoothing, honest backtests and the parameter search.
// tests/web checks every number against Python.
export const GRID = [0.05, 0.15, 0.3, 0.5, 0.7, 0.9];
const sum = (a) => {
  let s = 0;
  for (const v of a) s += v;
  return s;
};
const needs = (series, least, name) => {
  if (series.length < least) throw new Error(`${name} needs at least ${least} points, got ${series.length}`);
};

// ── models: each takes a history and returns { predict(h) } ──
export const naive = (y) => {
  needs(y, 1, 'naive');
  const last = y.at(-1);
  return { predict: (h) => Array(h).fill(last) };
};
export const seasonalNaive = (y, m) => {
  needs(y, m, 'seasonal naive');
  const s = y.slice(-m);
  return { predict: (h) => Array.from({ length: h }, (_, i) => s[i % m]) };
};
export const average = (y) => {
  needs(y, 1, 'mean');
  const v = sum(y) / y.length;
  return { predict: (h) => Array(h).fill(v) };
};
export const drift = (y) => {
  needs(y, 2, 'drift');
  const last = y.at(-1);
  const k = (last - y[0]) / (y.length - 1);
  return { predict: (h) => Array.from({ length: h }, (_, i) => last + k * (i + 1)) };
};
export const smoothing = (y, alpha = 0.3) => {
  needs(y, 1, 'ses');
  let l = y[0];
  for (let i = 1; i < y.length; i++) l = alpha * y[i] + (1 - alpha) * l;
  return { predict: (h) => Array(h).fill(l) };
};
export function holt(y, { alpha = 0.3, beta = 0.1, damped = 1 } = {}, trace) {
  needs(y, 2, 'holt');
  let level = y[0];
  let trend = y[1] - y[0];
  trace?.push([level, trend, 0]);
  for (let i = 1; i < y.length; i++) {
    const was = level;
    level = alpha * y[i] + (1 - alpha) * (level + damped * trend);
    trend = beta * (level - was) + (1 - beta) * damped * trend;
    trace?.push([level, trend, 0]);
  }
  return {
    level,
    trend,
    predict: (h) => {
      const out = [];
      let k = 0;
      for (let i = 1; i <= h; i++) {
        k += damped ** i;
        out.push(level + (damped < 1 ? k : i) * trend);
      }
      return out;
    },
  };
}
export function holtWinters(y, m, { alpha = 0.3, beta = 0.1, gamma = 0.2 } = {}, trace) {
  if (m < 2) throw new Error('season length must be at least 2');
  needs(y, 2 * m, 'holt-winters');
  const periods = Math.floor(y.length / m);
  const avg = [];
  const season = Array(m).fill(0);
  for (let p = 0; p < periods; p++) {
    let s = 0;
    for (let i = 0; i < m; i++) s += y[p * m + i];
    avg.push(s / m);
  }
  for (let i = 0; i < m; i++) {
    let s = 0;
    for (let p = 0; p < periods; p++) s += y[p * m + i] - avg[p];
    season[i] = s / periods;
  }
  const off = sum(season) / m;
  for (let i = 0; i < m; i++) season[i] -= off;
  let level = avg[0];
  let trend = (avg.at(-1) - avg[0]) / Math.max(periods - 1, 1) / m;
  for (let i = 0; i < y.length; i++) {
    const k = i % m;
    const was = level;
    level = alpha * (y[i] - season[k]) + (1 - alpha) * (level + trend);
    trend = beta * (level - was) + (1 - beta) * trend;
    season[k] = gamma * (y[i] - level) + (1 - gamma) * season[k];
    trace?.push([level, trend, season[k]]);
    if (k === m - 1) {
      const d = sum(season) / m;
      for (let j = 0; j < m; j++) season[j] -= d;
      level += d;
    } // factors that drift off zero compete with the level
  }
  return {
    level,
    trend,
    season,
    offset: y.length % m,
    predict: (h) => Array.from({ length: h }, (_, i) => level + (i + 1) * trend + season[((y.length % m) + i) % m]),
  };
}
// the eight that compete, baselines first, with the package's settings
export const MODELS = {
  naive: naive,
  'seasonal naive': seasonalNaive,
  mean: average,
  drift: drift,
  ses: (y) => smoothing(y, 0.3),
  holt: (y) => holt(y, { alpha: 0.4, beta: 0.1 }),
  'holt (damped)': (y) => holt(y, { alpha: 0.4, beta: 0.1, damped: 0.9 }),
  'holt-winters': (y, m) => holtWinters(y, m, { alpha: 0.3, beta: 0.05, gamma: 0.3 }),
};
export const entrants = (m) =>
  Object.keys(MODELS).filter((k) => m > 1 || (k !== 'seasonal naive' && k !== 'holt-winters'));

// ── how wrong ──
export const mae = (a, p) => sum(a.map((v, i) => Math.abs(v - p[i]))) / a.length;
export const rmse = (a, p) => Math.sqrt(sum(a.map((v, i) => (v - p[i]) ** 2)) / a.length);
export const smape = (a, p) =>
  (sum(
    a.map((v, i) => {
      const d = (Math.abs(v) + Math.abs(p[i])) / 2;
      return d ? Math.abs(v - p[i]) / d : 0;
    }),
  ) /
    a.length) *
  100;
// how far off "same as last season" was, inside the training data: the yardstick for MASE
export function yardstick(train, m) {
  if (train.length <= m) throw new Error(`need more than ${m} training points to scale MASE`);
  let s = 0;
  for (let i = m; i < train.length; i++) s += Math.abs(train[i] - train[i - m]);
  if (!s) throw new Error('the training series is perfectly seasonal; MASE would divide by zero');
  return s / (train.length - m);
}

// ── rolling origin: refit at every cut-off, look only at what came before it ──
export function rolling(model, y, { horizon = 6, initial, step = 1, expanding = true, m = 1 }) {
  initial ??= Math.max(2 * m, Math.floor(y.length / 2));
  if (initial + horizon > y.length)
    throw new Error(
      `a ${initial}-point training window plus a ${horizon}-point horizon needs more than ${y.length} observations`,
    );
  const folds = [];
  for (let o = initial; o + horizon <= y.length; o += step)
    folds.push({
      origin: o,
      actual: y.slice(o, o + horizon),
      predicted: model(y.slice(expanding ? 0 : o - initial, o), m).predict(horizon),
    });
  const a = folds.flatMap((f) => f.actual);
  const p = folds.flatMap((f) => f.predicted);
  const scores = { mae: mae(a, p), rmse: rmse(a, p), smape: smape(a, p) };
  try {
    scores.mase = scores.mae / yardstick(y.slice(0, initial), m);
  } catch {
    /* undefined for this series, so left out */
  }
  return { folds, scores, initial };
}
export function compare(y, o) {
  const all = entrants(o.m).flatMap((name) => {
    try {
      return [{ name, ...rolling(MODELS[name], y, o) }];
    } catch {
      return [];
    }
  });
  const key = all.every((r) => r.scores.mase !== undefined) ? 'mase' : 'mae';
  return all.sort((a, b) => a.scores[key] - b.scores[key]);
}

// ── the search: 216 settings for Holt-Winters, 36 for Holt. A generator, so a page can breathe between settings. ──
export function* searching(y, { m = 1, horizon = 1, initial, step = 1 }) {
  const seasonal = m > 1 && y.length >= 2 * m;
  const tried = [];
  initial ??= Math.max(2 * m, Math.floor(y.length / 2));
  if (initial + horizon > y.length) throw new Error('the series is too short to search at this distance ahead');
  const all = GRID.flatMap((alpha) =>
    GRID.flatMap((beta) => (seasonal ? GRID.map((gamma) => ({ alpha, beta, gamma })) : [{ alpha, beta }])),
  );
  for (const p of all) {
    let s = 0;
    let n = 0;
    for (let o = initial; o + horizon <= y.length; o += step) {
      const q = (seasonal ? holtWinters(y.slice(0, o), m, p) : holt(y.slice(0, o), p)).predict(horizon);
      for (let i = 0; i < horizon; i++) {
        s += Math.abs(y[o + i] - q[i]);
        n++;
      }
    }
    tried.push({ ...p, score: s / n });
    yield tried.length / all.length;
  }
  const best = tried.reduce((a, b) => (b.score < a.score ? b : a));
  const base = m > 1 && y.length > m ? rolling(seasonalNaive, y, { horizon, initial, step, m }).scores.mae : Infinity;
  return {
    seasonal,
    tried,
    best,
    baseline: base,
    keep: base <= best.score,
    make: (z, trace) => (seasonal ? holtWinters(z, m, best, trace) : holt(z, best, trace)),
  };
}
export const search = (y, o) => {
  const it = searching(y, o);
  let r;
  do r = it.next();
  while (!r.done);
  return r.value;
};

// ── reading a series ──
const FORMATS = [
  [/^(\d{4})-(\d{1,2})-(\d{1,2})$/, 1, 2, 3],
  [/^(\d{4})-(\d{1,2})$/, 1, 2, 0],
  [/^(\d{1,2})\/(\d{1,2})\/(\d{4})$/, 3, 2, 1],
  [/^(\d{4})\/(\d{1,2})\/(\d{1,2})$/, 1, 2, 3],
  [/^(\d{1,2})-(\d{1,2})-(\d{4})$/, 3, 2, 1],
];
export function parseDate(text) {
  const t = String(text)
    .trim()
    .replace(/[T ]\d{1,2}:\d{2}.*$/, '');
  for (const [re, y, m, d] of FORMATS) {
    const k = re.exec(t);
    if (!k) continue;
    const Y = Number(k[y]);
    const M = Number(k[m]);
    const D = d ? Number(k[d]) : 1;
    const at = Date.UTC(Y, M - 1, D);
    const w = new Date(at);
    if (w.getUTCMonth() === M - 1 && w.getUTCDate() === D) return at;
  }
  return null;
}
const DAY = 864e5;
export function inferSeason(dates) {
  if (dates.length < 3) return 1;
  const gaps = [];
  for (let i = 1; i < dates.length; i++) gaps.push(Math.round((dates[i] - dates[i - 1]) / DAY));
  gaps.sort((a, b) => a - b);
  const g = gaps[gaps.length >> 1];
  return g >= 28 && g <= 31 ? 12 : g >= 89 && g <= 92 ? 4 : g === 7 ? 52 : g === 1 ? 7 : 1;
}
export function futureDates(dates, h) {
  const last = new Date(dates.at(-1));
  const g = Math.round((dates.at(-1) - dates.at(-2)) / DAY);
  const months = g >= 28 && g <= 31 ? 1 : g >= 89 && g <= 92 ? 3 : 0;
  return Array.from({ length: h }, (_, i) =>
    months
      ? Date.UTC(last.getUTCFullYear(), last.getUTCMonth() + months * (i + 1), 1)
      : dates.at(-1) + g * DAY * (i + 1),
  );
}
function cells(line, sep) {
  const out = [];
  let c = '';
  let q = false;
  for (let i = 0; i < line.length; i++) {
    const k = line[i];
    if (q) {
      if (k === '"' && line[i + 1] === '"') {
        c += '"';
        i++;
      } else if (k === '"') q = false;
      else c += k;
    } else if (k === '"') q = true;
    else if (k === sep) {
      out.push(c.trim());
      c = '';
    } else c += k;
  }
  out.push(c.trim());
  return out;
}
const number = (t) => {
  const v = t
    .replace(/^[$€£₹]|(?:Rs\.?|PKR)\s*|%$/g, '')
    .replace(/,(?=\d{3}(\D|$))/g, '')
    .trim();
  return v === '' || !Number.isFinite(Number(v)) ? null : Number(v);
};
export function parseSeries(text, want) {
  const lines = text
    .replace(/^\uFEFF/, '')
    .split(/\r?\n/)
    .filter((l) => l.trim());
  if (lines.length < 2) throw new Error('That file has no rows to read.');
  const sep = [',', ';', '\t'].map((s) => [s, lines[0].split(s).length]).sort((a, b) => b[1] - a[1])[0][0];
  const head = cells(lines[0], sep);
  const rows = lines.slice(1).map((l) => cells(l, sep));
  const look = rows.slice(0, 50);
  const when = head.findIndex((_, c) => look.filter((r) => parseDate(r[c] ?? '') !== null).length >= look.length * 0.8);
  if (when < 0) throw new Error('I need a column of dates, written like 2025-01-31, 2025-01 or 31/01/2025.');
  const values = head
    .map((name, c) => ({ name: name || `Column ${c + 1}`, c }))
    .filter(({ c }) => c !== when && look.filter((r) => number(r[c] ?? '') !== null).length >= look.length * 0.8);
  if (!values.length) throw new Error('I found the dates, but no column of numbers to forecast.');
  const col = values.find((v) => v.c === want) || values[0];
  const kept = [];
  let skipped = 0;
  for (const r of rows) {
    const d = parseDate(r[when] ?? '');
    const v = number(r[col.c] ?? '');
    if (d === null || v === null) skipped++;
    else kept.push([d, v]);
  }
  kept.sort((a, b) => a[0] - b[0]);
  const seen = new Map();
  for (const [d, v] of kept) seen.set(d, (seen.get(d) ?? 0) + v); // several rows for one date are added up
  const dates = [...seen.keys()];
  if (dates.length < 24)
    throw new Error(`I need at least 24 dates to test a forecast on. This file has ${dates.length}.`);
  return {
    dates,
    values: [...seen.values()],
    name: col.name,
    columns: values,
    col: col.c,
    skipped,
    merged: kept.length - dates.length,
    season: inferSeason(dates),
  };
}

// ── how alike are values k steps apart, once the straight-line growth is taken out ──
export function echoes(y, max) {
  const n = y.length;
  const mx = (n - 1) / 2;
  const my = sum(y) / n;
  let a = 0;
  let b = 0;
  y.forEach((v, i) => {
    a += (i - mx) * (v - my);
    b += (i - mx) ** 2;
  });
  const e = y.map((v, i) => v - my - (a / b) * (i - mx));
  const v0 = sum(e.map((v) => v * v)) || 1;
  return Array.from({ length: max }, (_, k) => {
    let s = 0;
    for (let i = k + 1; i < n; i++) s += e[i] * e[i - k - 1];
    return (s / v0) * (n / (n - k - 1));
  });
}
// a made-up series: growth, a repeating shape and noise, from a seed
export function invent({ n = 96, growth = 4, season = 12, swing = 20, noise = 5, seed = 1 }) {
  let q = seed;
  const rnd = () => {
    q = (q + 0x6d2b79f5) | 0;
    let t = Math.imul(q ^ (q >>> 15), 1 | q);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const bell = () => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd());
  return Array.from({ length: n }, (_, i) => {
    const w = (2 * Math.PI * i) / season;
    return (
      1000 *
      (1 + (growth / 100) * (i / season)) *
      (1 + (swing / 100) * (0.8 * Math.sin(w) + 0.35 * Math.cos(2 * w)) + (noise / 100) * bell())
    );
  });
}
