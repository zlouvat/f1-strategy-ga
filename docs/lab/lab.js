// lab.js -- the interactive Strategy Lab on the project page.
//
// Loads the calibrated model of a real race (docs/data/<race>.json, written by
// `python run_real_race.py --export-web`) and runs it in the browser with the
// JavaScript port in sim.js, which gives the same race times as the Python code.

import { COMPOUND_NAMES, FieldSimulator, GeneticAlgorithm, assignTyreSets, pitLaps, planText, setCounts, violations } from './sim.js';

const RACES = [
  { file: '2024_spanish_grand_prix.json', label: '2024 Spanish GP', sub: 'Barcelona' },
  { file: '2024_italian_grand_prix.json', label: '2024 Italian GP', sub: 'Monza' },
];

const $ = sel => document.querySelector(sel);
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const fmtTime = s => {
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = (s % 60).toFixed(3).padStart(6, '0');
  return `${h}:${String(m).padStart(2, '0')}:${sec}`;
};
const signed = (x, d = 2) => (x >= 0 ? '+' : '−') + Math.abs(x).toFixed(d);

const state = {
  race: null, cfg: null, sim: null, plan: [], run: null, gaRun: null, realRuns: [],
  replayGen: 0, replayTimer: null, live: null, liveTimer: null,
};
const dataCache = new Map();

// ---------------------------------------------------------------------------
// Tooltip (shares the page's #tooltip element)
// ---------------------------------------------------------------------------
const tooltip = document.getElementById('tooltip');
function showTip(e, html) {
  tooltip.innerHTML = html;
  tooltip.style.opacity = 1;
  const x = Math.min(e.clientX + 14, window.innerWidth - tooltip.offsetWidth - 8);
  tooltip.style.left = `${x}px`;
  tooltip.style.top = `${e.clientY + 14}px`;
}
const hideTip = () => { tooltip.style.opacity = 0; };

// ---------------------------------------------------------------------------
// A small line chart (SVG), with a hover crosshair
// ---------------------------------------------------------------------------
function niceStep(range, count) {
  const raw = range / count, p = 10 ** Math.floor(Math.log10(raw)), f = raw / p;
  return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 2.5 ? 2.5 : f <= 5 ? 5 : 10) * p;
}
function ticks(lo, hi, count, integer = false) {
  let step = niceStep(hi - lo || 1, count);
  if (integer) step = Math.max(1, Math.round(step));
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(6));
  return out;
}

function lineChart(svg, o) {
  // Drawn at the chart's real pixel width, so text is always 11-12 px (redrawn on resize).
  const W = Math.max(300, Math.round(svg.getBoundingClientRect().width) || 640);
  const H = o.height || 220, m = { l: 46, r: 104, t: 16, b: 32 };
  svg.style.height = `${H}px`;
  const [x0, x1] = o.x, [y0, y1] = o.y;
  const X = v => m.l + (v - x0) / ((x1 - x0) || 1) * (W - m.l - m.r);
  const Y = v => {
    const f = (Math.min(Math.max(v, y0), y1) - y0) / ((y1 - y0) || 1);
    return o.invert ? m.t + f * (H - m.t - m.b) : H - m.b - f * (H - m.t - m.b);
  };
  let s = '';
  for (const v of o.yTicks || ticks(y0, y1, 5, o.yInteger)) {
    s += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--line)"/>`;
    s += `<text x="${m.l - 8}" y="${Y(v) + 4}" text-anchor="end" font-size="11" fill="var(--muted)" font-family="var(--mono)">${o.yFormat ? o.yFormat(v) : v}</text>`;
  }
  for (const v of ticks(x0, x1, 6, true)) {
    s += `<text x="${X(v)}" y="${H - m.b + 18}" text-anchor="middle" font-size="11" fill="var(--muted)" font-family="var(--mono)">${o.xFormat ? o.xFormat(v) : v}</text>`;
  }
  s += `<line x1="${m.l}" x2="${W - m.r}" y1="${H - m.b}" y2="${H - m.b}" stroke="var(--text-2)" stroke-opacity="0.5"/>`;
  if (o.xLabel) s += `<text x="${W - m.r}" y="${H - 2}" text-anchor="end" font-size="11" fill="var(--muted)">${esc(o.xLabel)}</text>`;
  if (o.yLabel) s += `<text x="${m.l}" y="${m.t - 6}" font-size="11" fill="var(--muted)">${esc(o.yLabel)}</text>`;
  for (const mk of o.marks || []) {
    s += `<line x1="${X(mk.x)}" x2="${X(mk.x)}" y1="${m.t}" y2="${H - m.b}" stroke="${mk.color}" stroke-dasharray="3 4" stroke-opacity="0.7"/>`;
  }
  const labels = [];
  for (const ser of o.series) {
    const pts = ser.values.filter(([, y]) => y !== null && Number.isFinite(y));
    if (!pts.length) continue;
    const d = pts.map(([x, y], i) => `${i ? 'L' : 'M'}${X(x).toFixed(1)} ${Y(y).toFixed(1)}`).join('');
    s += `<path d="${d}" fill="none" stroke="${ser.color}" stroke-width="${ser.width || 2}" stroke-linejoin="round" ${ser.dash ? `stroke-dasharray="${ser.dash}"` : ''}/>`;
    const [lx, ly] = pts.at(-1);
    s += `<circle cx="${X(lx)}" cy="${Y(ly)}" r="3.5" fill="${ser.color}"/>`;
    labels.push({ x: X(lx) + 8, y: Y(ly) + 4, text: ser.label, color: ser.color });
  }
  // End-of-line labels: spread apart so two lines ending at the same value stay readable.
  labels.sort((a, b) => a.y - b.y);
  for (let i = 1; i < labels.length; i++) labels[i].y = Math.max(labels[i].y, labels[i - 1].y + 15);
  for (const lb of labels) {
    s += `<text x="${lb.x}" y="${lb.y}" font-size="12" font-weight="600" fill="var(--text)"><tspan fill="${lb.color}">●</tspan> ${esc(lb.text)}</text>`;
  }
  s += `<line class="xhair" x1="0" x2="0" y1="${m.t}" y2="${H - m.b}" stroke="var(--text-2)" stroke-opacity="0" />`;
  s += `<rect class="hit" x="${m.l}" y="${m.t}" width="${W - m.l - m.r}" height="${H - m.t - m.b}" fill="transparent"/>`;
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.innerHTML = s;
  const hit = svg.querySelector('.hit'), xh = svg.querySelector('.xhair');
  if (!o.tip) return;
  hit.addEventListener('mousemove', e => {
    const r = svg.getBoundingClientRect();
    const px = (e.clientX - r.left) / r.width * W;
    const xv = Math.round(x0 + (px - m.l) / (W - m.l - m.r) * (x1 - x0));
    const v = Math.min(Math.max(xv, x0), x1);
    xh.setAttribute('x1', X(v)); xh.setAttribute('x2', X(v)); xh.setAttribute('stroke-opacity', 0.6);
    showTip(e, o.tip(v));
  });
  hit.addEventListener('mouseleave', () => { xh.setAttribute('stroke-opacity', 0); hideTip(); });
}

// A small strategy bar (read-only)
function miniBar(plan, laps) {
  return `<div class="bar mini">${plan.map(([c, l, a]) =>
    `<div class="stint ${c}${a ? ' used' : ''}" style="flex:${l} 1 0">${l >= 6 ? `${c}${l}` : ''}</div>`).join('')}</div>`;
}

// ---------------------------------------------------------------------------
// Loading a race
// ---------------------------------------------------------------------------
async function loadRace(index) {
  const meta = RACES[index];
  document.querySelectorAll('#labRaces .race-tab').forEach((b, i) => b.setAttribute('aria-selected', i === index ? 'true' : 'false'));
  if (!dataCache.has(meta.file)) {
    const res = await fetch(`data/${meta.file}`);
    if (!res.ok) throw new Error(`could not load data/${meta.file}`);
    dataCache.set(meta.file, await res.json());
  }
  stopReplay();
  stopLive();
  const race = dataCache.get(meta.file);
  state.race = race;
  state.cfg = race.config;
  state.sim = new FieldSimulator(race.config);
  state.gaRun = state.sim.run(race.ga.plan, true);
  state.realRuns = race.real.filter(r => r.plan).map(r => ({ ...r, run: state.sim.run(r.plan) }));
  state.live = null;

  const ref = race.real.find(r => r.code === race.race.reference);
  $('#labCarNote').textContent = `${race.race.reference_name}'s car, against the real field (${race.race.laps} laps, data: ${race.race.source}).`;
  const sel = $('#labLoad');
  sel.innerHTML = '<option value="">Load a strategy…</option><option value="ga">The GA’s plan</option>'
    + race.real.filter(r => r.plan).map(r => `<option value="${esc(r.code)}">P${r.pos} ${esc(r.code)}’s real plan: ${esc(planText(r.plan))}</option>`).join('');
  setPlan((ref && ref.plan ? ref.plan : race.ga.plan).map(s => s.slice()));
  renderReplay(race.ga.history.length - 1);
  renderLive();
}

// ---------------------------------------------------------------------------
// The strategy builder
// ---------------------------------------------------------------------------
function withAges(plan) {
  const assigned = assignTyreSets(plan, state.cfg);
  return assigned || plan.map(([c, l]) => [c, l, 0]);
}

function setPlan(plan) {
  state.plan = withAges(plan);
  evaluate();
  renderBuilder();
}

let pending = false;
function scheduleEvaluate() {
  if (pending) return;
  pending = true;
  requestAnimationFrame(() => { pending = false; state.plan = withAges(state.plan); evaluate(); updateBar(); renderStints(); });
}

// Move the existing segments and handles in place (rebuilding them mid-drag
// would destroy the handle being dragged and end the drag).
function updateBar() {
  const bar = $('#lapBar'), N = state.cfg.total_laps;
  const segs = bar.querySelectorAll('.lapseg'), handles = bar.querySelectorAll('.handle');
  if (segs.length !== state.plan.length) return renderBar();
  const bounds = [0, ...pitLaps(state.plan), N];
  state.plan.forEach(([c, l, a], i) => {
    const seg = segs[i];
    seg.className = `lapseg ${c}${a ? ' used' : ''}`;
    seg.style.left = `${bounds[i] / N * 100}%`;
    seg.style.width = `${l / N * 100}%`;
    seg.textContent = l >= 5 ? `${c}${l}` : '';
  });
  pitLaps(state.plan).forEach((lap, j) => {
    const h = handles[j];
    h.style.left = `${lap / N * 100}%`;
    h.setAttribute('aria-valuenow', lap);
    h.setAttribute('aria-label', `Pit stop ${j + 1}, end of lap ${lap}`);
    h.querySelector('.tag').textContent = `L${lap}`;
  });
}

function evaluate() {
  state.run = state.sim.run(state.plan, true);
  renderResult();
  renderPositions();
}

function renderBuilder() { renderBar(); renderStints(); }

function renderBar() {
  const bar = $('#lapBar'), N = state.cfg.total_laps;
  const bounds = [0, ...pitLaps(state.plan), N];
  let html = '';
  state.plan.forEach(([c, l, a], i) => {
    const left = bounds[i] / N * 100, width = l / N * 100;
    html += `<div class="lapseg ${c}${a ? ' used' : ''}" style="left:${left}%;width:${width}%" data-i="${i}">${l >= 5 ? `${c}${l}` : ''}</div>`;
  });
  pitLaps(state.plan).forEach((lap, j) => {
    html += `<div class="handle" role="slider" tabindex="0" aria-label="Pit stop ${j + 1}, end of lap ${lap}" aria-valuemin="1" aria-valuemax="${N}" aria-valuenow="${lap}" data-j="${j}" style="left:${lap / N * 100}%"><span class="tag">L${lap}</span></div>`;
  });
  bar.innerHTML = html;
  bar.querySelectorAll('.lapseg').forEach(seg => {
    const i = +seg.dataset.i;
    seg.addEventListener('mousemove', e => {
      const b = [0, ...pitLaps(state.plan), N];                  // current bounds, not the ones at render time
      const [c, l, a] = state.plan[i], from = b[i] + 1, to = b[i] + l;
      showTip(e, `<b>Stint ${i + 1}</b><br>${COMPOUND_NAMES[c]}${a ? ` (used set, ${a} laps old)` : ' (new set)'}<br>laps ${from}–${to} (${l})`);
    });
    seg.addEventListener('mouseleave', hideTip);
  });
  bar.querySelectorAll('.handle').forEach(h => attachHandle(h, +h.dataset.j));
  $('#lapAxis').innerHTML = [1, Math.round(N / 4), Math.round(N / 2), Math.round(3 * N / 4), N].map(v => `<span>L${v}</span>`).join('');
}

function moveStop(j, lap) {
  const N = state.cfg.total_laps, ms = state.cfg.min_stint;
  const bounds = [0, ...pitLaps(state.plan), N];
  const lo = bounds[j] + ms, hi = bounds[j + 2] - ms;
  const target = Math.min(Math.max(lap, lo), hi);
  if (target === bounds[j + 1]) return;
  state.plan[j] = [state.plan[j][0], target - bounds[j], 0];
  state.plan[j + 1] = [state.plan[j + 1][0], bounds[j + 2] - target, 0];
  scheduleEvaluate();
}

function attachHandle(h, j) {
  const bar = $('#lapBar');
  h.addEventListener('pointerdown', e => {
    e.preventDefault();
    try { h.setPointerCapture(e.pointerId); } catch { /* synthetic or already-ended pointer */ }
    h.classList.add('dragging');
    const move = ev => {
      const r = bar.getBoundingClientRect();
      moveStop(j, Math.round((ev.clientX - r.left) / r.width * state.cfg.total_laps));
    };
    const up = () => {
      h.classList.remove('dragging');
      h.removeEventListener('pointermove', move);
      h.removeEventListener('pointerup', up);
      h.removeEventListener('pointercancel', up);
    };
    h.addEventListener('pointermove', move);
    h.addEventListener('pointerup', up);
    h.addEventListener('pointercancel', up);
  });
  h.addEventListener('keydown', e => {
    const step = e.key === 'ArrowRight' || e.key === 'ArrowUp' ? 1 : e.key === 'ArrowLeft' || e.key === 'ArrowDown' ? -1 : 0;
    if (!step) return;
    e.preventDefault();
    moveStop(j, pitLaps(state.plan)[j] + step);
  });
}

function renderStints() {
  const N = state.cfg.total_laps, bounds = [0, ...pitLaps(state.plan), N];
  const allowed = state.cfg.compounds;
  const rows = state.plan.map(([c, l, a], i) => {
    const btns = ['S', 'M', 'H'].map(x => `<button class="cbtn ${x}" aria-pressed="${x === c}" ${allowed.includes(x) ? '' : 'disabled title="not raced enough to calibrate"'} data-i="${i}" data-c="${x}">${x}</button>`).join('');
    const set = a ? `used set, ${a} laps old` : 'new set';
    const remove = state.plan.length > 1 ? `<button class="lab-btn small" data-remove="${i}" aria-label="Merge stint ${i + 1} into the next">×</button>` : '';
    return `<div class="stint-row"><span class="stint-name">Stint ${i + 1}</span><span class="stint-laps">L${bounds[i] + 1}–${bounds[i + 1]} · ${l} laps · ${set}</span><span class="cgroup">${btns}</span>${remove}</div>`;
  });
  $('#stintList').innerHTML = rows.join('');
  $('#stintList').querySelectorAll('.cbtn').forEach(b => b.addEventListener('click', () => {
    const i = +b.dataset.i;
    state.plan[i] = [b.dataset.c, state.plan[i][1], 0];
    setPlan(state.plan);
  }));
  $('#stintList').querySelectorAll('[data-remove]').forEach(b => b.addEventListener('click', () => {
    const i = +b.dataset.remove, j = i < state.plan.length - 1 ? i + 1 : i - 1, lo = Math.min(i, j);
    const merged = [state.plan[i][0], state.plan[i][1] + state.plan[j][1], 0];
    setPlan([...state.plan.slice(0, lo), merged, ...state.plan.slice(lo + 2)]);
  }));
  $('#addStop').disabled = state.plan.length >= state.cfg.max_pit_stops + 1;

  const problems = violations(state.plan, state.cfg);
  $('#violations').innerHTML = problems.length
    ? `<b>Not a legal strategy:</b> ${problems.map(esc).join('; ')}. It is still simulated, but cannot count as beating the GA.`
    : '';
}

function addStop() {
  const plan = state.plan;
  if (plan.length >= state.cfg.max_pit_stops + 1) return;
  let i = 0;
  plan.forEach((s, k) => { if (s[1] > plan[i][1]) i = k; });
  const [c, l] = plan[i], first = Math.floor(l / 2);
  // The new stint gets the compound with the most spare tyre sets (other than c if possible).
  const counts = setCounts(state.cfg), spare = x => (state.cfg.tyre_sets === null ? 99 : counts[x]) - plan.filter(s => s[0] === x).length;
  const options = state.cfg.compounds.filter(x => x !== c).sort((a, b) => spare(b) - spare(a));
  const other = options.find(x => spare(x) > 0) || options[0] || c;
  setPlan([...plan.slice(0, i), [c, first, 0], [other, l - first, 0], ...plan.slice(i + 1)]);
}

// ---------------------------------------------------------------------------
// Result, leaderboard and position chart
// ---------------------------------------------------------------------------
function renderResult() {
  const run = state.run, ga = state.gaRun, legal = !violations(state.plan, state.cfg).length;
  const delta = run.time - ga.time;
  $('#resTime').textContent = fmtTime(run.time);
  $('#resPos').textContent = `P${run.position}`;
  const beat = legal && delta < -0.0005;
  $('#resDelta').innerHTML = beat
    ? `<span class="better">${signed(delta, 3)} s: you beat the GA!</span>`
    : `<span class="${delta <= 0.0005 ? 'better' : 'worse'}">${signed(delta, 3)} s</span> vs the GA’s plan`;
  $('#resTraffic').textContent = `${run.trafficLoss.toFixed(1)} s`;
  $('#resStops').textContent = `${state.plan.length - 1}`;

  const rows = [
    { who: 'You', plan: state.plan, time: run.time, pos: run.position, you: true, legal },
    { who: 'GA', plan: state.race.ga.plan, time: ga.time, pos: ga.position, ga: true, legal: true },
    ...state.realRuns.map(r => ({ who: `P${r.pos} ${r.code}`, plan: r.plan, time: r.run.time, pos: r.run.position, legal: true })),
  ].sort((a, b) => a.time - b.time);
  $('#labBoard tbody').innerHTML = rows.map(r => `
    <tr class="${r.you ? 'you' : ''}${r.ga ? ' ga' : ''}">
      <td><b>${esc(r.who)}</b>${r.you && !r.legal ? ' <span class="team">(not legal)</span>' : ''}</td>
      <td><span class="team" style="font-family:var(--mono)">${esc(planText(r.plan))}</span></td>
      <td class="num">P${r.pos}</td>
      <td class="num">${r.ga ? '—' : signed(r.time - ga.time, 2)}</td>
    </tr>`).join('');
}

function renderPositions() {
  const N = state.cfg.total_laps, cars = state.cfg.traffic.rivals.length + 1;
  const you = state.run.laps, ga = state.gaRun.laps;
  const lowest = Math.max(...you.map(l => l.position), ...ga.map(l => l.position));
  const bottom = Math.min(cars, Math.max(lowest + 1, 6));
  const step = bottom <= 8 ? 1 : bottom <= 14 ? 2 : 4;
  const yTicks = [];
  for (let p = 1; p <= bottom; p += step) yTicks.push(p);         // always label P1
  lineChart($('#posChart'), {
    x: [1, N], y: [1, bottom], invert: true, yTicks, height: 230,
    yFormat: v => `P${v}`, xFormat: v => `L${v}`, xLabel: 'lap',
    marks: pitLaps(state.plan).map(x => ({ x, color: 'var(--red-soft)' })),
    series: [
      { values: ga.map(l => [l.lap, l.position]), color: 'var(--green)', label: 'GA', width: 2, dash: '5 4', labelDy: 12 },
      { values: you.map(l => [l.lap, l.position]), color: 'var(--red-soft)', label: 'You', width: 2.5, labelDy: -4 },
    ],
    tip: lap => {
      const y = you[lap - 1], g = ga[lap - 1];
      return `<b>Lap ${lap}</b><br>You: P${y.position}, ${COMPOUND_NAMES[y.compound]} (${y.age} laps old)${y.pitted ? ', pits' : ''}`
        + `<br>&nbsp;&nbsp;lap ${y.time.toFixed(3)} s${y.held > 0.05 ? `, ${y.held.toFixed(2)} s in traffic` : ''}`
        + `<br>GA: P${g.position}, ${COMPOUND_NAMES[g.compound]}${g.pitted ? ', pits' : ''}`;
    },
  });
}

// ---------------------------------------------------------------------------
// Watch the GA evolve (the recorded Python run)
// ---------------------------------------------------------------------------
function evoChart(svg, histories, upTo, base) {
  const all = histories.flatMap(h => h.values);
  const maxGen = Math.max(...all.map(v => v.gen), 10);
  lineChart(svg, {
    x: [0, maxGen], y: [0, 25], height: 210,
    yFormat: v => `+${v}`, xLabel: 'generation', yLabel: 'seconds slower than the GA’s final plan',
    series: histories.flatMap(h => [
      ...(h.mean ? [{ values: h.values.filter(v => v.gen <= upTo).map(v => [v.gen, v.mean - base]), color: 'var(--muted)', label: `${h.label} mean`, width: 1.5, labelDy: -2 }] : []),
      { values: h.values.filter(v => v.gen <= upTo).map(v => [v.gen, v.best - base]), color: h.color, label: `${h.label} best`, width: 2.5, labelDy: 10 },
    ]),
    tip: g => histories.map(h => {
      const v = h.values.find(x => x.gen === g);
      return v ? `<b>${esc(h.label)}</b> gen ${g}: best ${signed(v.best - base, 2)} s<br>${esc(planText(v.plan))}` : '';
    }).filter(Boolean).join('<br>') || `generation ${g}`,
  });
}

function renderReplay(gen) {
  const hist = state.race.ga.history, base = state.race.ga.plan_time;
  state.replayGen = Math.min(Math.max(gen, 0), hist.length - 1);
  const h = hist[state.replayGen];
  evoChart($('#evoChart'), [{ label: 'GA', values: hist, color: 'var(--green)', mean: true }], state.replayGen, base);
  const slider = $('#evoGen');
  slider.max = hist.length - 1;
  slider.value = state.replayGen;
  $('#evoLabel').innerHTML = `Generation <b>${h.gen}</b> of ${hist.length - 1} · best ${fmtTime(h.best)} (${signed(h.best - base, 2)} s)`;
  $('#evoPlan').innerHTML = miniBar(h.plan) + `<div class="plan-text">${esc(planText(h.plan))}</div>`;
  const s = state.race.ga.settings;
  $('#evoMeta').textContent = `Python run · pop ${s.population_size} · seed ${s.seed}`;
}

function stopReplay() {
  clearInterval(state.replayTimer);
  state.replayTimer = null;
  $('#evoPlay').textContent = '▶ Play';
}

function togglePlay() {
  if (state.replayTimer) return stopReplay();
  const last = state.race.ga.history.length - 1;
  if (state.replayGen >= last) renderReplay(0);
  $('#evoPlay').textContent = '❚❚ Pause';
  state.replayTimer = setInterval(() => {
    if (state.replayGen >= last) return stopReplay();
    renderReplay(state.replayGen + 1);
  }, 140);
}

// ---------------------------------------------------------------------------
// Run the GA yourself (live, in the browser)
// ---------------------------------------------------------------------------
function readControls() {
  return {
    populationSize: +$('#ctlPop').value,
    mutationRate: +$('#ctlMut').value,
    tournamentSize: +$('#ctlTour').value,
    seed: Math.max(0, Math.floor(+$('#ctlSeed').value || 0)),
  };
}

function syncControlLabels() {
  const c = readControls();
  $('#ctlPopVal').textContent = c.populationSize;
  $('#ctlMutVal').textContent = c.mutationRate.toFixed(2);
  $('#ctlTourVal').textContent = c.tournamentSize;
}

function renderLive() {
  const base = state.race.ga.plan_time, live = state.live;
  const histories = [{ label: 'Python GA', values: state.race.ga.history, color: 'var(--green)' }];
  if (live) histories.push({ label: 'Your GA', values: live.ga.history, color: 'var(--red-soft)' });
  evoChart($('#liveChart'), histories, Infinity, base);
  if (!live) {
    $('#liveStatus').innerHTML = 'Set the knobs and press <b>Run</b>. The green line is the recorded Python run, for comparison.';
    $('#livePlan').innerHTML = '';
    return;
  }
  const best = live.best;
  const gap = best.best - base;
  const done = live.done ? (live.stall >= 40 ? ' · stopped: no improvement for 40 generations' : ' · stopped') : '';
  $('#liveStatus').innerHTML = `Generation <b>${live.ga.generation}</b> · ${live.ga.evaluations} race simulations · best ${fmtTime(best.best)} `
    + `<span class="${gap <= 0.0005 ? 'better' : 'worse'}">(${gap <= 0.0005 ? 'matches the Python GA' : `${signed(gap, 2)} s`})</span>${done}`;
  $('#livePlan').innerHTML = miniBar(best.plan) + `<div class="plan-text">${esc(planText(best.plan))}</div>`;
}

function stopLive() {
  if (state.liveTimer) cancelAnimationFrame(state.liveTimer);
  state.liveTimer = null;
  if (state.live) state.live.done = true;
  $('#liveRun').textContent = 'Run';
}

function runLive() {
  if (state.liveTimer) { stopLive(); renderLive(); return; }
  const ga = new GeneticAlgorithm(state.cfg, readControls());
  state.live = { ga, best: ga.history[0], stall: 0, done: false };
  $('#liveRun').textContent = 'Stop';
  const tick = () => {
    const live = state.live;
    const t0 = performance.now();
    while (performance.now() - t0 < 30 && !live.done) {       // keep the page responsive
      const s = live.ga.step();
      if (s.best < live.best.best - 1e-3) { live.best = s; live.stall = 0; } else live.stall += 1;
      if (live.ga.generation >= 200 || live.stall >= 40) live.done = true;
    }
    renderLive();
    if (live.done) { stopLive(); renderLive(); return; }
    state.liveTimer = requestAnimationFrame(tick);
  };
  renderLive();
  state.liveTimer = requestAnimationFrame(tick);
}

// ---------------------------------------------------------------------------
// Wire up
// ---------------------------------------------------------------------------
function init() {
  const tabs = $('#labRaces');
  RACES.forEach((r, i) => {
    const b = document.createElement('button');
    b.className = 'race-tab';
    b.setAttribute('role', 'tab');
    b.innerHTML = `${r.label}<small>${r.sub}</small>`;
    b.addEventListener('click', () => loadRace(i).catch(showError));
    tabs.appendChild(b);
  });
  $('#addStop').addEventListener('click', addStop);
  $('#labLoad').addEventListener('change', e => {
    const v = e.target.value;
    if (!v) return;
    const plan = v === 'ga' ? state.race.ga.plan : state.race.real.find(r => r.code === v).plan;
    setPlan(plan.map(s => s.slice()));
    e.target.value = '';
  });
  $('#evoPlay').addEventListener('click', togglePlay);
  $('#evoGen').addEventListener('input', e => { stopReplay(); renderReplay(+e.target.value); });
  ['#ctlPop', '#ctlMut', '#ctlTour'].forEach(id => $(id).addEventListener('input', syncControlLabels));
  $('#liveRun').addEventListener('click', runLive);
  syncControlLabels();

  // Charts are drawn at their real width: redraw them when the layout changes.
  let resizeTimer = null;
  window.addEventListener('resize', () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      if (!state.race) return;
      renderPositions();
      renderReplay(state.replayGen);
      renderLive();
    }, 120);
  });

  loadRace(0).then(() => {
    // Testing aid: ?labtest adds a pit stop and starts the in-browser GA automatically.
    const params = new URLSearchParams(location.search);
    if (params.has('labtest')) { addStop(); runLive(); }
    // Testing aid: ?labdrag drags the first pit stop to lap 25 in five pointer moves.
    if (params.has('labdrag')) {
      const bar = $('#lapBar'), h = bar.querySelector('.handle'), r = bar.getBoundingClientRect();
      const at = lap => ({ clientX: r.left + lap / state.cfg.total_laps * r.width, clientY: r.top + 10, pointerId: 1, bubbles: true });
      h.dispatchEvent(new PointerEvent('pointerdown', at(17)));
      let n = 0;
      const step = () => {
        n += 1;
        h.dispatchEvent(new PointerEvent('pointermove', at(17 + n * 1.6)));
        if (n < 5) return setTimeout(step, 40);
        setTimeout(() => {
          h.dispatchEvent(new PointerEvent('pointerup', at(25)));
          document.body.dataset.dragResult = `${planText(state.plan)} | same handle: ${h.isConnected}`;
        }, 60);
      };
      setTimeout(step, 40);
    }
  }).catch(showError);
}

function showError(err) {
  $('#labCarNote').innerHTML = `<span class="worse">The Strategy Lab could not load its data (${esc(err.message)}). `
    + 'If you opened this file directly, serve the folder instead: <code>python -m http.server</code> in <code>docs/</code>.</span>';
}

init();
