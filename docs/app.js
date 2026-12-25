// The page: forecast a series, send the forecast back in time, find the rhythm, take the model apart and watch a search fool itself.
import {
  $,
  h,
  s,
  clamp,
  still,
  onSeen,
  onResize,
  tip,
  lineChart,
  stage,
  tween,
  dropFile,
  download,
  load as fetchData,
} from './viz.js';
import {
  MODELS,
  compare,
  echoes,
  futureDates,
  holt,
  holtWinters,
  invent,
  mae,
  naive,
  parseSeries,
  rolling,
  seasonalNaive,
  searching,
} from './forecast.js';

const live = (globalThis.fxLive ||= {});
let heroReady;
live.ready = new Promise((r) => {
  heroReady = r;
});
const num = (v) => {
  const a = Math.abs(v);
  return a < 1e-9 ? '0' : a >= 100 ? Math.round(v).toLocaleString('en-US') : a >= 10 ? v.toFixed(1) : v.toFixed(2);
};
const pct = (v) => `${Math.abs(v * 100) < 9.95 ? Math.abs(v * 100).toFixed(1) : Math.round(Math.abs(v * 100))}%`;
const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
const hit = (t) => h('mark', {}, t);
const say = (el, ...p) => $(el).replaceChildren(...p.filter((x) => x !== null && x !== false && x !== undefined));
const plural = (n, w) => `${n.toLocaleString('en-US')} ${w}${n === 1 ? '' : 's'}`;
const count = (n) =>
  ['no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten'][n] ?? String(n);
const seg = (el, items, get, set) => {
  const draw = () =>
    $(el).replaceChildren(
      ...items().map(([v, t]) =>
        h(
          'button',
          {
            type: 'button',
            'aria-pressed': String(get() === v),
            onclick: () => {
              set(v);
              draw();
            },
          },
          t,
        ),
      ),
    );
  draw();
  return draw;
};
const chart = (host) => {
  let c;
  return (o) => {
    c ? c.update(o) : (c = lineChart($(host), o));
  };
};
const NAMES = {
  naive: 'Same as today',
  'seasonal naive': 'Same as last season',
  mean: 'The average',
  drift: 'Straight line',
  ses: 'Smoothing',
  holt: 'Holt',
  'holt (damped)': 'Holt, damped',
  'holt-winters': 'Holt-Winters',
};

// ── the series everything on the page uses ──
const S = {};
const DAY = 864e5;
const stepWord = () => {
  const g = Math.round((S.dates.at(-1) - S.dates.at(-2)) / DAY);
  return g === 1
    ? 'day'
    : g === 7
      ? 'week'
      : g >= 28 && g <= 31
        ? 'month'
        : g >= 89 && g <= 92
          ? 'quarter'
          : g >= 365 && g <= 366
            ? 'year'
            : 'step';
};
const seasonWord = () =>
  (S.word === 'month' && S.season === 12) ||
  (S.word === 'week' && S.season === 52) ||
  (S.word === 'quarter' && S.season === 4)
    ? 'year'
    : S.word === 'day' && S.season === 7
      ? 'week'
      : S.season > 1
        ? `${S.season} ${S.word}s`
        : S.word;
const lastSeason = () => (S.season > 1 ? `repeating the last ${seasonWord()}` : 'assuming nothing changes');
const when = (i) => {
  const d = i < S.dates.length ? S.dates[i] : futureDates(S.dates, i - S.dates.length + 1).at(-1);
  const o = {
    timeZone: 'UTC',
    year: 'numeric',
    month: 'short',
    ...(S.word === 'month' || S.word === 'quarter' ? {} : { day: 'numeric' }),
  };
  return new Date(d).toLocaleDateString('en-GB', o);
};
const ticks = (from, to) => {
  const all = [];
  for (let i = from; i <= to; i++) {
    const d = new Date(i < S.dates.length ? S.dates[i] : futureDates(S.dates, i - S.dates.length + 1).at(-1));
    if (S.word === 'month' ? d.getUTCMonth() === 0 : S.word === 'day' ? d.getUTCDate() === 1 : (i - from) % 10 === 0)
      all.push(i);
  }
  const most = innerWidth < 620 ? 3 : 7;
  const k = Math.ceil(all.length / most);
  return all.filter((_, i) => i % k === 0);
};
const axis = (from, to) => ({
  fmt: when,
  tick: S.word === 'month' ? (i) => when(i).slice(-4) : when,
  ticks: ticks(from, to),
  domain: [from, to],
});
const up = (a, b) => Array.from({ length: b - a }, (_, i) => a + i);
const base = (y, h2) => (S.season > 1 && y.length >= S.season ? seasonalNaive(y, S.season) : naive(y)).predict(h2);

const FILES = {
  sales: [
    'data/monthly-sales.csv',
    'Monthly sales',
    'Six years of a shop’s monthly sales, generated for this project.',
    { h: 6, initial: 36, step: 3 },
    12,
    12,
  ],
  visits: [
    'data/daily-traffic.csv',
    'Daily visits',
    'Two years of a website’s daily visits, generated for this project.',
    { h: 7, initial: 180, step: 14 },
    14,
    14,
  ],
};
const cache = {};
const load = async (id) => (cache[id] ??= parseSeries(await fetchData(FILES[id][0], 'text')));
let source = 'sales';
let own = null;
let seed = 3;
function use(d, about, test, far, hold) {
  Object.assign(S, { dates: d.dates, values: d.values, season: d.season });
  S.word = stepWord();
  const n = S.values.length;
  S.hold = hold ?? clamp(S.season > 1 ? S.season : 6, 2, Math.floor(n / 5));
  S.test = test ?? { h: clamp(S.season > 1 ? Math.min(13, Math.ceil(S.season / 2)) : 6, 2, Math.floor(n / 6)) };
  S.test.initial ??= n - 2 * S.season - S.test.h >= 3 ? Math.max(2 * S.season, Math.floor(n / 2)) : Math.floor(n * 0.6);
  if (S.test.initial + S.test.h > n) S.test.initial = n - S.test.h;
  S.test.step ??= Math.max(1, Math.ceil((n - S.test.initial - S.test.h) / 24));
  S.about = about;
  $('#far').max = String(clamp(Math.max(S.season * 2, 14), 4, Math.floor(n / 4)));
  $('#far').value = String(
    far ??
      Math.min(
        Number($('#far').max),
        n - 2 * S.season - 8 >= 4 ? n - 2 * S.season - 8 : 99,
        S.season > 1 ? S.season : 6,
      ),
  );
  S.version = (S.version || 0) + 1;
  refresh();
}
function refresh() {
  $('#about').textContent =
    `${S.about} ${plural(S.values.length, S.word)}, ${when(0)} to ${when(S.values.length - 1)}${S.season > 1 ? `, with a rhythm of ${S.season}` : ', with no rhythm assumed'}.`;
  forecast();
  walkReady();
  spinReady();
  split();
  if (cloudSeen) tuneUp();
}
const drawSources = seg(
  '#sources',
  () => [
    ...Object.entries(FILES).map(([k, f]) => [k, f[1]]),
    ['made', 'Make one up'],
    ...(own ? [['own', 'Your file']] : []),
  ],
  () => source,
  (id) => pickSource(id),
);
async function pickSource(id) {
  source = id;
  problem('');
  $('#maker').hidden = id !== 'made';
  $('#colBox').hidden = id !== 'own';
  drawSources?.();
  if (id === 'made') return make();
  if (id === 'own') return use(own, ownAbout());
  const d = await load(id);
  const f = FILES[id];
  if (source === id) use(d, f[2], { ...f[3] }, f[4], f[5]);
}
function make(keep) {
  const g = Number($('#mGrow').value);
  const w = Number($('#mSwing').value);
  const z = Number($('#mNoise').value);
  $('#mGrowV').textContent = `${g > 0 ? '+' : g < 0 ? '−' : ''}${Math.abs(g)}%`;
  $('#mSwingV').textContent = `${w}%`;
  $('#mNoiseV').textContent = `${z}%`;
  use(
    {
      dates: up(0, 96).map((i) => Date.UTC(2018, i, 1)),
      values: invent({ n: 96, growth: g, season: 12, swing: w, noise: z, seed }),
      season: 12,
    },
    'A made-up series, drawn from your settings.',
    { h: 6, initial: 36, step: 3 },
    keep ? Number($('#far').value) : 12,
    12,
  );
}
let making;
for (const id of ['mGrow', 'mSwing', 'mNoise'])
  $(`#${id}`).addEventListener('input', () => {
    clearTimeout(making);
    making = setTimeout(() => make(true), 60);
    $(`#${id}V`).textContent = `${$(`#${id}`).value}%`;
  });
$('#mAgain').addEventListener('click', () => {
  seed++;
  make(true);
});
const problem = (t) => {
  $('#problem').hidden = !t;
  $('#problem').textContent = t || '';
};
const ownAbout = () =>
  `${own.name}. It’s read here in your browser and never uploaded.${own.merged ? ` Rows that share a date were added up.` : ''}${own.skipped ? ` I skipped ${plural(own.skipped, 'row')} I couldn’t read.` : ''}`;
let ownText = '';
const LIMIT = 1500;
function takeOwn(text, col) {
  own = parseSeries(text, col);
  if (own.dates.length > LIMIT) {
    own.dates = own.dates.slice(-LIMIT);
    own.values = own.values.slice(-LIMIT);
  }
  ownText = text;
  $('#col').replaceChildren(...own.columns.map((c) => h('option', { value: c.c, selected: c.c === own.col }, c.name)));
  pickSource('own');
}
dropFile($('#drop'), $('#pick'), (text) => {
  try {
    takeOwn(text);
  } catch (e) {
    problem(e.message);
  }
});
$('#col').addEventListener('change', (e) => {
  try {
    takeOwn(ownText, Number(e.target.value));
  } catch (err) {
    problem(err.message);
  }
});

// ── work through a search without freezing the page ──
const breathe = () => new Promise((r) => setTimeout(r));
async function patient(options, y, alive) {
  const it = searching(y, options);
  let t = performance.now();
  let r;
  for (;;) {
    r = it.next();
    if (r.done) return alive() ? r.value : null;
    if (performance.now() - t > 14) {
      await breathe();
      if (!alive()) return null;
      t = performance.now();
    }
  }
}
const stride = (n, initial, far) => Math.max(1, Math.ceil((n - initial - far) / 400));

// ── what comes next ──
const nextChart = chart('#nextChart');
let job = 0;
let answer = null;
function forecast() {
  const far = Number($('#far').value);
  $('#farV').textContent = plural(far, S.word);
  $('#next').classList.add('waiting');
  const mine = ++job;
  clearTimeout(forecast.t);
  forecast.t = setTimeout(() => predictIt(far, mine), 40);
}
$('#far').addEventListener('input', forecast);
async function predictIt(far, mine) {
  const y = S.values;
  const m = S.season;
  const n = y.length;
  const enough = n - far - 8 >= 2 * m;
  const initial = enough ? Math.max(2 * m, Math.floor(n / 2)) : Math.floor(n / 2);
  const step = stride(n, initial, far);
  let r;
  try {
    r = await patient({ m: enough ? m : 1, horizon: far, initial, step }, y, () => mine === job);
  } catch (e) {
    problem(e.message);
    $('#next').classList.remove('waiting');
    return;
  }
  if (!r) return;
  const plain = rolling((z) => ({ predict: () => base(z, far) }), y, { horizon: far, initial, step, m });
  if (!enough && plain.scores.mae <= r.best.score) r.keep = true;
  const model = r.keep ? (z) => ({ predict: () => base(z, far) }) : (z) => r.make(z);
  const ahead = model(y).predict(far);
  const past = rolling(model, y, { horizon: far, initial, step, m });
  const dates = futureDates(S.dates, far);
  // how wide the shade is at each distance: nine in ten past misses were smaller
  const wide =
    past.folds.length >= 10
      ? Array.from({ length: far }, (_, i) => {
          const e = past.folds.map((f) => Math.abs(f.actual[i] - f.predicted[i])).sort((a, b) => a - b);
          return e[Math.min(e.length - 1, Math.ceil(e.length * 0.9) - 1)];
        })
      : null;
  const same = base(y, far);
  answer = { far, ahead, wide, dates };
  const from = Math.max(0, n - (S.word === 'day' ? Math.max(90, far * 5) : 84));
  const xs = up(n, n + far);
  const join = [n - 1, ...xs];
  nextChart({
    height: innerWidth < 620 ? 260 : 340,
    series: [
      { name: 'What happened', color: 'var(--c1)', x: up(from, n), y: y.slice(from) },
      { name: 'What comes next', color: 'var(--c2)', x: join, y: [y[n - 1], ...ahead], width: 2.8 },
      {
        name: S.season > 1 ? `The last ${seasonWord()}, repeated` : 'Nothing changes',
        color: 'var(--c3)',
        x: xs,
        y: same,
        dash: '3 5',
      },
    ],
    bands: wide
      ? [
          {
            name: 'Nine in ten past tests',
            color: 'var(--c2)',
            x: xs,
            lo: ahead.map((v, i) => v - wide[i]),
            hi: ahead.map((v, i) => v + wide[i]),
          },
        ]
      : [],
    marks: [{ x: n - 1, name: 'today' }],
    x: axis(from, n + far - 1),
    y: { fmt: num },
    table: true,
    label: `Forecast of the next ${plural(far, S.word)}`,
  });
  const d = mean(ahead) / mean(same) - 1;
  const top = ahead.indexOf(Math.max(...ahead));
  if (far === 1) say('#nextSays', `The next ${S.word} should be about `, hit(num(ahead[0])), '.');
  else
    say(
      '#nextSays',
      `The next ${plural(far, S.word)} should average `,
      hit(num(mean(ahead))),
      Math.abs(d) < 0.005 || !Number.isFinite(d)
        ? ', about the same as before.'
        : `, ${pct(d)} ${d > 0 ? 'more' : 'less'} than ${lastSeason()} would give.`,
      S.season > 1 && far >= S.season / 2 ? ` The high point is ${when(n + top)}.` : '',
    );
  const g = r.best;
  const won = r.keep
    ? `None of the ${r.tried.length} settings beat ${lastSeason()}, so the page does just that.`
    : `${r.seasonal ? 'Holt-Winters' : 'Holt’s method'} was the closest of ${r.tried.length} settings.${enough || m === 1 ? '' : ` It can’t learn the rhythm here: that takes two full rounds of ${m} before the dates it’s tested on.`}`;
  $('#how').textContent =
    `${won} Tested from ${plural(past.folds.length, 'earlier date')}, it was off by ${num(past.scores.mae)} on average.${r.keep ? '' : ` ${lastSeason().replace(/^./, (c) => c.toUpperCase())} was off by ${num(plain.scores.mae)}.`}${wide ? ' The shade holds nine in ten of those past misses.' : ''}`;
  $('#next').classList.remove('waiting');
  S.best = g;
  drawPresets();
}
$('#save').addEventListener('click', () => {
  if (!answer) return;
  const iso = (d) => new Date(d).toISOString().slice(0, 10);
  const r = (v) => +v.toFixed(2);
  download(
    'forecast.csv',
    `date,forecast${answer.wide ? ',low,high' : ''}\n${answer.ahead.map((v, i) => [iso(answer.dates[i]), r(v), ...(answer.wide ? [r(v - answer.wide[i]), r(v + answer.wide[i])] : [])].join(',')).join('\n')}\n`,
    'text/csv',
  );
});

// ── back in time ──
const pastChart = chart('#pastChart');
const W = { slide: false, who: 'holt-winters', table: null };
let walking = 0;
function walkReady() {
  stopWalk();
  W.table = compare(S.values, { ...S.test, horizon: S.test.h, m: S.season, expanding: !W.slide });
  if (!W.table.some((r) => r.name === W.who)) W.who = W.table[0].name;
  const e = $('#stand');
  const folds = W.table[0].folds.length;
  e.max = String(folds - 1);
  if (W.version !== S.version) {
    e.value = String(Math.floor((folds - 1) * 0.6));
    W.version = S.version;
  }
  drawMemory();
  league();
  stand();
}
const drawMemory = seg(
  '#memory',
  () => [
    [false, 'Everything so far'],
    [true, `Only the last ${S.test ? plural(S.test.initial, S.word) : ''}`],
  ],
  () => W.slide,
  (v) => {
    W.slide = v;
    walkReady();
  },
);
function stand() {
  const k = Number($('#stand').value);
  const y = S.values;
  const r = W.table.find((q) => q.name === W.who);
  const f = r.folds[k];
  const o = f.origin;
  const H = S.test.h;
  const b = W.table.find((q) => q.name === (S.season > 1 ? 'seasonal naive' : 'naive')).folds[k];
  const room = S.word === 'day' ? 84 : y.length;
  const from = Math.max(0, o - room);
  const to = S.word === 'day' ? Math.min(y.length - 1, o + H + 14) : y.length - 1;
  const xs = up(o, o + H);
  const self = r.folds === b || W.who === 'seasonal naive' || (S.season === 1 && W.who === 'naive');
  $('#standV').textContent = when(o - 1);
  $('#standIn').textContent = S.word === 'day' || S.word === 'week' ? 'Standing on' : 'Standing in';
  pastChart({
    height: innerWidth < 620 ? 250 : 310,
    series: [
      { name: 'What it could see', color: 'var(--c1)', x: up(from, o), y: y.slice(from, o) },
      {
        name: 'What really happened',
        color: 'color-mix(in oklab, var(--w-ink) 42%, transparent)',
        x: up(o - 1, to + 1),
        y: y.slice(o - 1, to + 1),
        width: 1.6,
      },
      { name: NAMES[W.who], color: 'var(--c2)', x: xs, y: f.predicted, width: 2.8 },
      ...(self
        ? []
        : [
            {
              name: S.season > 1 ? `Last ${seasonWord()}, repeated` : 'Same as today',
              color: 'var(--c3)',
              x: xs,
              y: b.predicted,
              dash: '3 5',
            },
          ]),
    ],
    marks: [{ x: o - 1, name: 'you are here' }],
    x: axis(from, to),
    y: { fmt: num, domain: S.word === 'day' ? null : undefined },
    table: true,
    label: `Forecast made in ${when(o - 1)} against what happened`,
  });
  const a = mae(f.actual, f.predicted);
  const c = mae(f.actual, b.predicted);
  say(
    '#pastSays',
    `Standing ${S.word === 'day' || S.word === 'week' ? 'on' : 'in'} ${when(o - 1)}, ${NAMES[W.who]} missed the next ${plural(H, S.word)} by `,
    hit(num(a)),
    ' on average',
    self
      ? '.'
      : `. ${lastSeason().replace(/^./, (l) => l.toUpperCase())} missed by ${num(c)}, so it ${a < c * 0.995 ? 'would have helped' : a > c * 1.005 ? 'would have hurt' : 'made no difference'} here.`,
  );
}
function league() {
  const by = W.table[0].scores.mase !== undefined ? 'mase' : 'mae';
  const all = W.table.map((r) => r.scores[by]);
  const top = Math.max(...all, by === 'mase' ? 1.05 : 0);
  const host = $('#league');
  host.style.setProperty('--one', by === 'mase' ? `${100 / top}%` : '-9999px');
  const rows = W.table.map((r) => {
    const plain = !/holt|ses/.test(r.name);
    const old = host.querySelector(`[data-m="${r.name}"]`);
    const el =
      old ||
      h(
        'button',
        {
          type: 'button',
          'data-m': r.name,
          onclick: () => {
            W.who = r.name;
            league();
            stand();
          },
        },
        h('span', {}, NAMES[r.name]),
        h('i', {}, h('em', {})),
        h('b', {}),
      );
    el.className = `row${plain ? ' plain' : ''}`;
    el.setAttribute('aria-pressed', String(r.name === W.who));
    el.querySelector('em').style.width = `${(r.scores[by] / top) * 100}%`;
    el.lastChild.textContent = by === 'mase' ? r.scores[by].toFixed(2) : num(r.scores[by]);
    return el;
  });
  if ([...host.children].some((c, i) => c !== rows[i]) || host.children.length !== rows.length)
    host.replaceChildren(...rows);
  const f = W.table[0].folds.length;
  const win = W.table[0];
  const beat = win.scores.mase < 1;
  $('#leagueNote').textContent =
    `${plural(f, 'stop')}, ${plural(S.test.h, S.word)} each. ${by === 'mase' ? `The dashed line is 1.00: how far off ${lastSeason()} was while the models were learning. Shorter is better, and past the line isn’t worth running. The score is called MASE. ` : ''}${win.name === 'seasonal naive' || win.name === 'naive' ? 'Here the simplest guess wins.' : beat ? `${NAMES[win.name]} wins, but press any row to see how it did.` : 'Nobody clears the line here.'}`;
}
$('#stand').addEventListener('input', () => {
  stopWalk();
  stand();
});
function stopWalk() {
  clearInterval(walking);
  walking = 0;
  $('#walkIt').textContent = 'Walk through time';
}
$('#walkIt').addEventListener('click', () => {
  if (walking) return stopWalk();
  const e = $('#stand');
  if (Number(e.value) >= Number(e.max)) e.value = '0';
  $('#walkIt').textContent = 'Stop here';
  walking = setInterval(
    () => {
      if (Number(e.value) >= Number(e.max)) return stopWalk();
      e.value = String(Number(e.value) + 1);
      stand();
    },
    Number(e.max) > 14 ? 420 : 800,
  );
});

// ── wound round a post ──
const R = { turn: 12, at: 12, echo: [], version: 0 };
let view;
let stopTurn = () => {};
function spinReady() {
  const n = S.values.length;
  const most = clamp(Math.round(S.season * 1.5), 24, Math.max(4, Math.floor(n / 2) - 1));
  const top = Math.min(most, Math.floor(n / 2) - 1);
  R.y = S.values.slice(-Math.min(n, S.word === 'day' ? 126 : 144));
  R.echo = echoes(S.values, top);
  $('#turn').max = String(top);
  let k = 2;
  for (let i = 2; i <= top; i++) if (R.echo[i - 1] > R.echo[k - 1] && R.echo[i - 1] > (R.echo[i - 2] ?? -1)) k = i;
  R.best = k;
  R.strong = R.echo[k - 1] > 0.3;
  if (R.seen !== S.version) {
    R.seen = S.version;
    R.turn = R.at = S.season > 1 ? S.season : k;
    $('#turn').value = String(R.turn);
  }
  R.version++;
  drawTurn();
}
function drawTurn() {
  const t = R.turn;
  const e = R.echo[t - 1];
  const host = $('#echoes');
  const whole = R.strong && t % R.best === 0;
  $('#turnV').textContent = plural(t, S.word);
  if (host.children.length !== R.echo.length)
    host.replaceChildren(
      ...R.echo.map((_, i) => h('button', { type: 'button', onclick: () => turnTo(i + 1) }, h('i', {}))),
    );
  R.echo.forEach((v, i) => {
    const b = host.children[i];
    const g = b.firstChild;
    const k = clamp(v, -1, 1);
    b.className = `${k < 0 ? 'down' : ''}${R.strong && i + 1 === R.best ? ' top' : ''}`;
    b.setAttribute('aria-pressed', String(i + 1 === t));
    b.setAttribute('aria-label', `${i + 1} ${S.word}s apart: ${v.toFixed(2)}`);
    b.disabled = i === 0;
    g.style.height = `${Math.max(1.5, Math.abs(k) * 50)}%`;
    g.style.bottom = k >= 0 ? '50%' : `${50 - Math.max(1.5, Math.abs(k) * 50)}%`;
    b.onpointerenter = (ev) =>
      tip.show(ev.clientX, ev.clientY, plural(i + 1, S.word), [{ value: v.toFixed(2), label: 'alike' }]);
    b.onpointerleave = () => tip.hide();
  });
  say(
    '#turnSays',
    ...(whole
      ? [
          `At ${t} to a turn, `,
          hit('the peaks line up'),
          `. Values ${plural(t, S.word)} apart are ${e.toFixed(2)} alike, where 1 is identical.`,
        ]
      : R.strong
        ? [
            `At ${t}, the peaks `,
            hit('drift round the post'),
            `. These are ${e.toFixed(2)} alike, against ${R.echo[R.best - 1].toFixed(2)} at ${R.best}.`,
          ]
        : [
            hit('No number makes ridges here.'),
            ` The closest is ${R.best}, at ${R.echo[R.best - 1].toFixed(2)}. There may be no rhythm to use.`,
          ]),
  );
  const b = $('#useTurn');
  b.hidden = t === S.season || S.values.length < Math.max(2 * t + S.test.h, 3 * t);
  b.textContent = `Forecast with a rhythm of ${t}`;
  view?.wake();
}
function turnTo(t) {
  stopTurn();
  R.turn = t;
  $('#turn').value = String(t);
  drawTurn();
  const from = R.at;
  stopTurn = tween((u) => {
    R.at = from + (t - from) * u;
    view?.wake();
  }, 700);
}
$('#turn').addEventListener('input', (e) => turnTo(Number(e.target.value)));
$('#useTurn').addEventListener('click', () => {
  S.season = R.turn;
  S.test = { ...S.test, initial: Math.min(S.values.length - S.test.h, Math.max(S.test.initial, 2 * S.season)) };
  S.hold = clamp(S.season, 2, Math.floor(S.values.length / 5));
  $('#far').max = String(clamp(Math.max(S.season * 2, 14), 4, Math.floor(S.values.length / 4)));
  refresh();
  $('#next').scrollIntoView({ behavior: still() ? 'auto' : 'smooth', block: 'start' });
});
onSeen($('#post'), () => {
  view = stage(
    $('#post'),
    ({ THREE, root, colour, label }) => {
      const most = 150;
      const r0 = 0.7;
      const H = 4.3;
      const ink = colour('--w-ink');
      const low = colour('--w-panel').lerp(colour('--c1'), 0.28);
      const high = colour('--c1');
      const peak = colour('--c2');
      const M = new THREE.Matrix4();
      const Q = new THREE.Quaternion();
      const P = new THREE.Vector3();
      const V = new THREE.Vector3();
      const UP = new THREE.Vector3(0, 1, 0);
      const K = new THREE.Color();
      const bars = new THREE.InstancedMesh(
        new THREE.BoxGeometry(1, 1, 1),
        new THREE.MeshStandardMaterial({ roughness: 0.6 }),
        most,
      );
      bars.frustumCulled = false;
      root.add(bars);
      const post = new THREE.Mesh(
        new THREE.CylinderGeometry(r0, r0, H + 0.4, 48),
        new THREE.MeshStandardMaterial({ color: ink, transparent: true, opacity: 0.12 }),
      );
      root.add(post);
      const first = label('', 'soft');
      const last = label('', 'soft');
      let seen = -1;
      const now = new Float32Array(most);
      return {
        frame(t, dt) {
          const y = R.y;
          if (!y) return false;
          const n = y.length;
          const lo = Math.min(...y);
          const hi = Math.max(...y);
          const span = hi - lo || 1;
          const dy = H / n;
          const k = still() ? 1 : 1 - Math.exp(-dt * 8);
          let far = 0;
          for (let i = 0; i < most; i++) {
            const u = i < n ? (y[i] - lo) / span : 0;
            const goal = i < n ? 0.25 + u * 1.75 : 0;
            far = Math.max(far, Math.abs(goal - now[i]));
            now[i] += (goal - now[i]) * k;
            const a = (i / R.at) * Math.PI * 2;
            const r = r0 + now[i] / 2;
            bars.setMatrixAt(
              i,
              M.compose(
                P.set(Math.cos(a) * r, (i + 0.5) * dy - H / 2, -Math.sin(a) * r),
                Q.setFromAxisAngle(UP, a),
                V.set(
                  Math.max(1e-4, now[i]),
                  now[i] < 0.02 ? 1e-4 : Math.min(0.17, Math.max(0.03, dy * R.at * 0.42)),
                  0.2,
                ),
              ),
            );
            const near = y.slice(Math.max(0, i - (R.best >> 1)), i + (R.best >> 1) + 1);
            const crest = i < n && R.strong && y[i] === Math.max(...near);
            bars.setColorAt(i, crest ? K.copy(peak) : K.copy(low).lerp(high, u));
          }
          bars.instanceMatrix.needsUpdate = bars.instanceColor.needsUpdate = true;
          if (seen !== R.version) {
            seen = R.version;
            first.text(when(S.values.length - n));
            last.text(when(S.values.length - 1));
          }
          const z = ((n - 1) / R.at) * Math.PI * 2;
          first.set(r0 + 1.3, -H / 2 - 0.3, 0);
          last.set(Math.cos(z) * 1.7, H / 2 + 0.3, -Math.sin(z) * 1.7);
          return far > 0.003;
        },
      };
    },
    { distance: 8.6, pitch: 0.3, yaw: 0.35, minPitch: -0.1, maxPitch: 1.35, sway: 0.16, fov: 36 },
  );
});

// ── level, trend and season ──
const D = { alpha: 0.3, beta: 0.1, gamma: 0.2 };
const DIALS = {
  alpha: ['Level', 'How fast it follows where the series is'],
  beta: ['Trend', 'How fast it changes its mind about growth'],
  gamma: ['Season', 'How fast it redraws the repeating shape'],
};
const layer = {};
let preset = 'Package defaults';
const PRESETS = () => ({
  'Package defaults': { alpha: 0.3, beta: 0.1, gamma: 0.2 },
  'Slow to change': { alpha: 0.05, beta: 0.05, gamma: 0.05 },
  'Jumps at everything': { alpha: 0.95, beta: 0.9, gamma: 0.95 },
  ...(S.best ? { 'Winner of the search': { gamma: D.gamma, ...S.best } } : {}),
});
$('#dials').append(
  ...Object.entries(DIALS).map(([k, [name, what]]) =>
    h(
      'div',
      { class: 'field', id: `box-${k}` },
      h('label', { for: k }, `${name} `, h('output', { id: `${k}V` })),
      h('input', {
        id: k,
        type: 'range',
        min: 0.05,
        max: 1,
        step: 0.05,
        oninput: (e) => {
          D[k] = Number(e.target.value);
          preset = '';
          drawPresets();
          split();
        },
      }),
      h('small', {}, what),
    ),
  ),
  h('div', { class: 'seg', id: 'presets', role: 'group', 'aria-label': 'Settings to try' }),
);
const drawPresets = seg(
  '#presets',
  () => Object.keys(PRESETS()).map((k) => [k, k]),
  () => preset,
  (k) => {
    preset = k;
    const p = PRESETS()[k];
    for (const q of Object.keys(DIALS)) D[q] = p[q];
    split();
  },
);
$('#layers').append(
  ...[
    ['level', 'Level', 'where the series is, without the season'],
    ['trend', 'Trend', 'how much it adds each step'],
    ['season', 'Season', 'what this time of the cycle adds or takes away'],
  ].map(([k, a, b]) =>
    h('div', { id: `lay-${k}` }, h('h3', {}, a, ' ', h('span', {}, b)), h('div', { id: `ch-${k}` })),
  ),
);
for (const k of ['level', 'trend', 'season']) layer[k] = chart(`#ch-${k}`);
function split() {
  const y = S.values;
  const m = S.season;
  const n = y.length;
  const H = S.hold;
  const train = y.slice(0, n - H);
  const test = y.slice(n - H);
  const seasonal = m > 1 && train.length >= 2 * m;
  const trace = [];
  for (const k of Object.keys(DIALS)) {
    $(`#${k}`).value = String(D[k]);
    $(`#${k}V`).textContent = D[k].toFixed(2);
  }
  const f = seasonal ? holtWinters(train, m, D, trace) : holt(train, D, trace);
  const p = f.predict(H);
  const from = S.word === 'day' ? Math.max(0, n - 126) : 0;
  const xs = up(from, n - H);
  const ax = axis(from, n - 1);
  const at = up(n - H, n);
  const tall = innerWidth < 620 ? 190 : 230;
  $('#box-gamma').hidden = $('#lay-season').hidden = !seasonal;
  $('#partsLead').textContent = seasonal
    ? 'Holt-Winters keeps three running numbers and nudges them as each value arrives. Small settings remember a long time. Big settings chase the latest value. The last stretch is held back to test it.'
    : `${m > 1 ? `Learning a rhythm takes two full rounds of ${m}, and there aren’t two here. So` : 'With no rhythm to follow,'} Holt’s method keeps two running numbers and nudges them as each value arrives. The last stretch is held back to test it.`;
  layer.level({
    height: tall,
    series: [
      {
        name: 'The series',
        color: 'color-mix(in oklab, var(--w-ink) 42%, transparent)',
        x: up(from, n),
        y: y.slice(from),
        width: 1.6,
      },
      { name: 'Its level', color: 'var(--c1)', x: xs, y: xs.map((i) => trace[i][0]), width: 2.6 },
      { name: 'Forecast', color: 'var(--c2)', x: at, y: p, width: 2.6 },
    ],
    marks: [{ x: n - H - 1, name: 'held back from here' }],
    x: ax,
    y: { fmt: num },
    table: true,
    label: 'The series, its level and the forecast',
  });
  layer.trend({
    height: 120,
    series: [{ name: 'Trend', color: 'var(--c1)', x: xs, y: xs.map((i) => trace[i][1]) }],
    x: ax,
    y: { fmt: num },
    label: `Trend at each ${S.word}`,
  });
  if (seasonal)
    layer.season({
      height: 130,
      series: [{ name: 'Season', color: 'var(--c1)', x: xs, y: xs.map((i) => trace[i][2]) }],
      x: ax,
      y: { fmt: num },
      label: `Seasonal part at each ${S.word}`,
    });
  const a = mae(test, p);
  const b = mae(test, base(train, H));
  say(
    '#partsSay',
    `These settings miss the ${plural(H, S.word)} they never saw by `,
    hit(num(a)),
    ` on average. ${lastSeason().replace(/^./, (c) => c.toUpperCase())} misses by ${num(b)}.`,
    a > b ? ' They’re doing harm.' : a < b * 0.5 ? ' That’s less than half.' : '',
  );
}

// ── a search that fools itself ──
const T = { goal: 'far', done: {}, id: 0 };
let cloudSeen = false;
const drawGoal = seg(
  '#goal',
  () => [
    ['one', `One ${S.word || 'step'} ahead`],
    ['far', `${S.hold ? plural(S.hold, S.word) : 'Many steps'} ahead`],
  ],
  () => T.goal,
  (v) => {
    T.goal = v;
    tuneUp();
  },
);
async function tuneUp() {
  const y = S.values;
  const m = S.season;
  const H = S.hold;
  const n = y.length;
  const train = y.slice(0, n - H);
  const test = y.slice(n - H);
  const mine = ++T.id;
  const far = T.goal === 'one' ? 1 : H;
  const initial = Math.min(Math.max(2 * m, Math.floor(train.length / 2)), train.length - far - 1);
  drawGoal();
  $('#tuneLead').textContent =
    `The last ${plural(H, S.word)} are locked away. Every setting rehearses on what’s left, and the best one gets the part. Then the door opens. Each dot is one setting: left is a good rehearsal, low is a good night.`;
  if (!$('#cloud').children.length) $('#cloud').replaceChildren(h('p', { class: 'wait' }, 'Rehearsing…'));
  let r;
  try {
    r = await patient(
      { m, horizon: far, initial, step: stride(train.length, initial, far) },
      train,
      () => mine === T.id,
    );
  } catch {
    $('#cloud').replaceChildren(h('p', { class: 'wait' }, 'This series is too short to rehearse on.'));
    say('#tuneSays');
    return;
  }
  if (!r) return;
  const night = (p) => mae(test, (r.seasonal ? holtWinters(train, m, p) : holt(train, p)).predict(H));
  const dots = r.tried.map((p) => ({ ...p, night: night(p) }));
  const win = dots.find((d) => d.alpha === r.best.alpha && d.beta === r.best.beta && d.gamma === r.best.gamma);
  const std = { alpha: 0.3, beta: 0.1, gamma: 0.2 };
  const fold = rolling((z) => (r.seasonal ? holtWinters(z, m, std) : holt(z, std)), train, {
    horizon: far,
    initial,
    step: stride(train.length, initial, far),
    m,
  });
  T.show = {
    dots,
    win,
    std: { ...std, score: fold.scores.mae, night: night(std) },
    line: mae(test, base(train, H)),
    seasonal: r.seasonal,
  };
  cloud();
  const better = dots.filter((d) => d.night < win.night * 0.9999).length;
  const d0 = T.show.std;
  say(
    '#tuneSays',
    'The best in rehearsal missed the real thing by ',
    hit(num(win.night)),
    `. ${better ? `${count(better).replace(/^./, (c) => c.toUpperCase())} of the ${dots.length} did better on the night.` : 'Nothing beat it on the night either.'} The package’s own settings, never tuned, missed by `,
    hit(num(d0.night)),
    d0.night < win.night ? `, so tuning didn’t pay here.` : '.',
  );
}
function cloud() {
  const host = $('#cloud');
  const W2 = host.clientWidth;
  if (!W2 || !T.show) return;
  const { dots, win, std, line, seasonal } = T.show;
  const H = W2 < 620 ? 330 : 420;
  const L = 62;
  const B = 46;
  const R2 = 14;
  const top = 14;
  const lx = Math.log;
  const xs = dots.concat(std).map((d) => lx(d.score));
  const ys = dots
    .concat(std)
    .map((d) => lx(d.night))
    .concat(lx(line));
  const x0 = Math.min(...xs) - 0.04;
  const x1 = Math.max(...xs) + 0.04;
  const y0 = Math.min(...ys) - 0.08;
  const y1 = Math.max(...ys) + 0.06;
  const X = (v) => L + ((lx(v) - x0) / (x1 - x0)) * (W2 - L - R2);
  const Y = (v) => top + (1 - (lx(v) - y0) / (y1 - y0)) * (H - top - B);
  const marks = (a, b, k) => {
    const out = [];
    const lo = Math.exp(a);
    const hi = Math.exp(b);
    for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++)
      for (const u of [1, 1.5, 2, 3, 5, 7]) {
        const v = u * 10 ** e;
        if (v > lo && v < hi) out.push(v);
      }
    const s2 = Math.max(1, Math.ceil(out.length / k));
    return out.filter((_, i) => i % s2 === 0);
  };
  const svg = s('svg', {
    width: W2,
    height: H,
    viewBox: `0 0 ${W2} ${H}`,
    role: 'img',
    'aria-label': `Each of ${dots.length} settings, by its error in rehearsal and its error on the held-back stretch`,
  });
  const say2 = (d) => `Level ${d.alpha}, trend ${d.beta}${seasonal ? `, season ${d.gamma}` : ''}`;
  for (const v of marks(y0, y1, 6))
    svg.append(
      s('line', { x1: L, x2: W2 - R2, y1: Y(v), y2: Y(v), class: 'grid' }),
      s('text', { x: L - 8, y: Y(v) + 4, 'text-anchor': 'end' }, num(v)),
    );
  for (const v of marks(x0, x1, W2 < 620 ? 4 : 8))
    svg.append(s('text', { x: X(v), y: H - B + 18, 'text-anchor': 'middle' }, num(v)));
  svg.append(
    s('text', { x: (L + W2 - R2) / 2, y: H - 6, 'text-anchor': 'middle' }, 'Average miss in rehearsal'),
    s('text', { x: L, y: 4 }, 'Average miss on the night'),
    s('line', {
      x1: L,
      x2: W2 - R2,
      y1: Y(line),
      y2: Y(line),
      style: 'stroke:var(--c3);stroke-width:2;stroke-dasharray:3 5',
    }),
    s(
      'text',
      { x: W2 - R2, y: Y(line) - 8, 'text-anchor': 'end' },
      S.season > 1 ? `Repeating the last ${seasonWord()}` : 'Nothing changes',
    ),
  );
  const dot = (d, r, extra) => {
    const c = s('circle', { cx: X(d.score), cy: Y(d.night), r, ...extra });
    const on = (e) =>
      tip.show(e.clientX, e.clientY, say2(d), [
        { value: num(d.score), label: 'in rehearsal' },
        { value: num(d.night), label: 'on the night' },
      ]);
    c.addEventListener('pointermove', on);
    c.addEventListener('pointerdown', on);
    c.addEventListener('pointerleave', () => tip.hide());
    return c;
  };
  for (const d of dots) svg.append(dot(d, 4.5, { class: 't' }));
  const flag = (d, colour, text, below) => {
    const x = X(d.score);
    const right = x > W2 * 0.62;
    svg.append(
      dot(d, 7.5, { style: `fill:${colour};stroke:var(--w-panel);stroke-width:2.5` }),
      s(
        'text',
        {
          x: x + (right ? -13 : 13),
          y: Y(d.night) + (below ? 17 : -8),
          class: 'who',
          'text-anchor': right ? 'end' : 'start',
        },
        text,
      ),
    );
  };
  const low = std.night < win.night;
  flag(win, 'var(--c2)', 'Best in rehearsal', !low);
  flag(std, 'var(--c3)', 'Package defaults', low);
  const rows = [...dots].sort((a, b) => a.score - b.score).slice(0, 12);
  host.replaceChildren(
    svg,
    h(
      'details',
      { class: 'chart-table', open: host.querySelector('details')?.open },
      h('summary', {}, 'Show the numbers'),
      h(
        'div',
        { class: 'scroll', tabIndex: 0, role: 'group', 'aria-label': 'The 12 best settings in rehearsal' },
        h(
          'table',
          {},
          h(
            'thead',
            {},
            h(
              'tr',
              {},
              ['The 12 best in rehearsal', 'In rehearsal', 'On the night'].map((t) => h('th', {}, t)),
            ),
          ),
          h(
            'tbody',
            {},
            rows.map((d) => h('tr', {}, h('td', {}, say2(d)), h('td', {}, num(d.score)), h('td', {}, num(d.night)))),
          ),
        ),
      ),
    ),
  );
}
onSeen($('#tune'), () => {
  cloudSeen = true;
  if (S.values) tuneUp();
});
onResize($('#cloud'), cloud);

// ── the hero ──
async function hero() {
  const y = (await load('sales')).values;
  const ahead = 6;
  const first = 36;
  const folds = Array.from({ length: y.length - ahead + 1 }, (_, i) =>
    i < 24 ? y.slice(i, i + ahead) : MODELS['holt-winters'](y.slice(0, i), 12).predict(ahead),
  );
  const a = {};
  const dates = (await load('sales')).dates;
  live.sales = { y, folds, first, ahead };
  const miss = (i) =>
    (a[i] ??= [
      mae(y.slice(i, i + ahead), folds[i]),
      mae(y.slice(i, i + ahead), seasonalNaive(y.slice(0, i), 12).predict(ahead)),
    ]);
  let shown = -1;
  live.at = (i) => {
    if (i === shown) return;
    shown = i;
    const [p, q] = miss(i);
    $('#hNow').textContent = new Date(dates[i - 1]).toLocaleDateString('en-GB', {
      timeZone: 'UTC',
      month: 'short',
      year: 'numeric',
    });
    $('#hMiss').textContent = num(p);
    $('#hBase').textContent = num(q);
  };
  live.at(first);
  const acts = [
    ['Walk through time', undefined],
    ['Three years in', 36],
    ['Four and a half', 54],
    ['The last stretch', 66],
  ];
  const draw = () =>
    $('#hActs').replaceChildren(
      ...acts.map(([t, v]) =>
        h(
          'button',
          {
            type: 'button',
            class: 'fx-act',
            'aria-pressed': String(live.hold === v),
            onclick: () => {
              live.hold = v;
              if (v === undefined) live.restart = true;
              else if (still()) live.at(v);
              draw();
            },
          },
          t,
        ),
      ),
    );
  if (still()) live.hold = 54;
  draw();
  heroReady();
}
hero();
pickSource('sales');
