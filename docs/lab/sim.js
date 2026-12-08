// sim.js -- JavaScript port of the project's simulator, tyre-set rules, repair and GA.
//
// It mirrors f1strategy/core/simulator.py, strategy.py and genetic_algorithm.py
// step by step (same order of floating-point additions, same stable sorting),
// so a plan gets the same race time here as in Python.  docs/lab/test_parity.mjs
// checks that against race times exported from Python.
//
// A plan is an array of stints [compound, laps, age], e.g. [['S',18,0],['M',24,0]].
// The configuration is the "config" object of docs/data/<race>.json.

export const COMPOUNDS = ['S', 'M', 'H'];
export const COMPOUND_NAMES = { S: 'Soft', M: 'Medium', H: 'Hard' };

// ---------------------------------------------------------------------------
// Physics of one car (CarState in simulator.py)
// ---------------------------------------------------------------------------
function cliffPenalty(m, age) {
  const over = age - m.cliff_lap;
  return over > 0 ? m.cliff_rate * over * over : 0.0;
}

export class CarState {
  constructor(cfg, paceOffset = 0, wearDelta = [0, 0, 0]) {
    this.cfg = cfg;
    this.pace = paceOffset;
    this.wearDelta = { S: wearDelta[0], M: wearDelta[1], H: wearDelta[2] };   // team tyre wear vs reference
    this.rate = 0.0;
    this.startFuel = cfg.use_fuel ? cfg.total_laps * cfg.fuel_per_lap_kg : 0.0;
    this.lapIndex = 0;
    this.stintIndex = -1;
    this.compound = null;
    this.model = null;
    this.age = 0;
    this.wear = 0.0;
    this.outLap = false;
  }
  fitSet([compound, , age]) {
    this.stintIndex += 1;
    this.compound = compound;
    this.model = this.cfg.tires[compound];
    this.rate = this.model.wear_rate + this.wearDelta[compound];
    this.age = age;
    this.wear = this.rate * age;
    this.outLap = this.stintIndex > 0;
  }
  get fuelKg() {
    return Math.max(this.startFuel - this.lapIndex * this.cfg.fuel_per_lap_kg, 0.0);
  }
  lapTime() {
    const cfg = this.cfg, m = this.model;
    let t = cfg.base_lap_time + this.pace + m.pace_offset + this.wear
      + m.curvature * this.age * this.age + cliffPenalty(m, this.age)
      + this.fuelKg * cfg.fuel_time_per_kg - cfg.track_evolution * this.lapIndex;
    if (this.lapIndex === 0) t += cfg.start_penalty;
    if (cfg.use_warmup && this.outLap) t += m.warmup_penalty;
    if (cfg.lap_offsets && cfg.lap_offsets.length) t += cfg.lap_offsets[this.lapIndex];   // track temperature
    return t;
  }
  finishLap() {
    const fuelFraction = this.startFuel > 0 ? this.fuelKg / this.startFuel : 0.0;
    this.wear += this.rate * (1.0 + this.cfg.fuel_wear_factor * fuelFraction);
    this.age += 1;
    this.lapIndex += 1;
    this.outLap = false;
  }
}

// One car in clean air, fixed plan (simulate_race). pitLosses: each stop's own
// cost (measured for real rivals); missing entries use cfg.pit_loss.
export function simulateRace(plan, cfg, paceOffset = 0, wearDelta = [0, 0, 0], pitLosses = []) {
  const car = new CarState(cfg, paceOffset, wearDelta);
  const lapTimes = [], pitFlags = [], pitTimes = [], laps = [];
  let total = 0.0;
  const last = plan.length - 1;
  plan.forEach((stint, si) => {
    car.fitSet(stint);
    for (let k = 0; k < stint[1]; k++) {
      let t = car.lapTime();
      const pitted = k === stint[1] - 1 && si < last;
      let loss = 0.0;
      if (pitted) {
        loss = si < pitLosses.length ? pitLosses[si] : cfg.pit_loss;
        t += loss;
      }
      total += t;
      lapTimes.push(t);
      pitFlags.push(pitted);
      pitTimes.push(loss);
      laps.push({ lap: car.lapIndex + 1, stint: si, compound: car.compound, age: car.age });
      car.finishLap();
    }
  });
  return { total, lapTimes, pitFlags, pitTimes, laps };
}

// ---------------------------------------------------------------------------
// The whole field, with traffic (FieldSimulator; plan only, no pit rules)
// ---------------------------------------------------------------------------
export class FieldSimulator {
  constructor(cfg) {
    this.cfg = cfg;
    const tc = cfg.traffic;
    this.rivals = tc.rivals;
    this.rivalFree = this.rivals.map(r => simulateRace(r.plan, cfg, r.pace_offset,
      r.wear_delta || [0, 0, 0], r.pit_losses || []));
    const slots = this.rivals.map((_, i) => i + 1);
    slots.splice(tc.our_grid_position - 1, 0, 0);
    this.grid = new Map(slots.map((car, pos) => [car, pos + 1]));
  }

  run(plan, record = false) {
    const cfg = this.cfg, tc = cfg.traffic;
    const free0 = simulateRace(plan, cfg, 0, [0, 0, 0], cfg.our_pit_losses || []);
    const times = [free0.lapTimes, ...this.rivalFree.map(f => f.lapTimes)];
    const pits = [free0.pitFlags, ...this.rivalFree.map(f => f.pitFlags)];
    const pitCost = [free0.pitTimes, ...this.rivalFree.map(f => f.pitTimes)];
    const n = times.length;
    const start = (tc.start_offsets.length && tc.our_start_offset !== null)
      ? [tc.our_start_offset, ...tc.start_offsets]
      : times.map((_, i) => tc.grid_gap * (this.grid.get(i) - 1));
    let cum = start.slice();
    const pressure = new Array(n).fill(0.0);
    const ourLaps = [];
    let trafficLoss = 0;

    for (let k = 0; k < cfg.total_laps; k++) {
      const order = [...Array(n).keys()].sort((a, b) => cum[a] - cum[b]);
      const ahead = [];
      const newCum = new Array(n).fill(0.0), held = new Array(n).fill(0.0), passes = new Array(n).fill(0);
      const noTraffic = k === 0 && !tc.lap1_traffic;
      for (const i of order) {
        const pitting = pits[i][k];
        const onTrack = times[i][k] - pitCost[i][k];
        const tFree = cum[i] + onTrack;
        let t = tFree;
        if (!noTraffic) {
          for (let a = ahead.length - 1; a >= 0; a--) {          // nearest car first
            const [tj, jPitting, jOnTrack] = ahead[a];
            if (jPitting || t > tj + tc.min_gap) continue;
            let advantage = jOnTrack - onTrack;
            if (tc.pressure_passing) advantage += pressure[i];
            if (advantage >= tc.overtake_threshold) {
              t += tc.overtake_cost;
              if (tc.pressure_passing) t = Math.min(t, tj - 0.05);
              passes[i] += 1;
              pressure[i] = 0.0;
            } else {
              t = tj + tc.min_gap;
              if (tc.pressure_passing) pressure[i] = Math.max(advantage, 0.0);
            }
          }
        }
        if (tc.pressure_passing && pressure[i] > 0.0) {
          let gap = Infinity;
          for (const [tj, jPitting] of ahead) if (!jPitting && tj <= t) gap = Math.min(gap, t - tj);
          if (gap > tc.pressure_range) pressure[i] = 0.0;
        }
        ahead.push([t, pitting, onTrack]);
        held[i] = t - tFree;
        newCum[i] = t + pitCost[i][k];
      }
      trafficLoss += held[0];
      if (record) {
        const ranked = [...Array(n).keys()].sort((a, b) => newCum[a] - newCum[b]);
        ourLaps.push({ lap: k + 1, time: newCum[0] - cum[0], held: held[0], passes: passes[0],
                       position: ranked.indexOf(0) + 1, pitted: pits[0][k],
                       compound: free0.laps[k].compound, age: free0.laps[k].age });
      }
      cum = newCum;
    }
    const finalOrder = [...Array(n).keys()].sort((a, b) => cum[a] - cum[b]);
    return {
      time: cum[0],
      position: finalOrder.indexOf(0) + 1,
      trafficLoss,
      laps: ourLaps,
      classification: finalOrder.map(i => ({ name: i === 0 ? 'YOU' : this.rivals[i - 1].name, time: cum[i] })),
    };
  }
}

export function makeFitness(cfg) {
  if (cfg.traffic.enabled) {
    const sim = new FieldSimulator(cfg);
    return plan => sim.run(plan).time;
  }
  return plan => simulateRace(plan, cfg).total;
}

// ---------------------------------------------------------------------------
// Random numbers (seeded, so a run can be repeated)
// ---------------------------------------------------------------------------
export function makeRng(seed) {
  let a = seed >>> 0;
  const random = () => {                       // mulberry32
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const randint = (lo, hi) => lo + Math.floor(random() * (hi - lo + 1));
  const choice = arr => arr[Math.floor(random() * arr.length)];
  const sample = (arr, k) => {
    const copy = arr.slice();
    for (let i = 0; i < k; i++) {
      const j = i + Math.floor(random() * (copy.length - i));
      [copy[i], copy[j]] = [copy[j], copy[i]];
    }
    return copy.slice(0, k);
  };
  const weighted = (items, weights) => {
    let r = random() * weights.reduce((s, w) => s + w, 0);
    for (let i = 0; i < items.length; i++) { r -= weights[i]; if (r < 0) return items[i]; }
    return items.at(-1);
  };
  return { random, randint, choice, sample, weighted };
}

// ---------------------------------------------------------------------------
// Representation: rules, tyre sets, repair (strategy.py)
// ---------------------------------------------------------------------------
export function stintCountRange(cfg) {
  let low = Math.ceil(cfg.total_laps / cfg.max_stint);
  if (cfg.require_two_compounds) low = Math.max(low, 2);
  const high = Math.min(cfg.max_pit_stops + 1, Math.floor(cfg.total_laps / cfg.min_stint));
  return [low, high];
}

export function setCounts(cfg) {
  const counts = { S: 0, M: 0, H: 0 };
  for (const [c] of cfg.tyre_sets || []) if (cfg.compounds.includes(c)) counts[c] += 1;
  return counts;
}

// Freshest set -> longest stint. Returns null if a compound has too few sets.
export function assignTyreSets(plan, cfg) {
  if (cfg.tyre_sets === null) return plan.map(([c, l]) => [c, l, 0]);
  const out = plan.map(s => s.slice());
  for (const c of new Set(plan.map(s => s[0]))) {
    const idx = plan.map((s, i) => i).filter(i => plan[i][0] === c);
    const ages = cfg.tyre_sets.filter(([cc]) => cc === c).map(([, a]) => a).sort((x, y) => x - y);
    if (idx.length > ages.length) return null;
    idx.sort((i, j) => (plan[j][1] - plan[i][1]) || (i - j));
    idx.forEach((i, r) => { out[i] = [c, plan[i][1], ages[r]]; });
  }
  return out;
}

export function violations(plan, cfg) {
  const problems = [];
  const total = plan.reduce((s, x) => s + x[1], 0);
  if (total !== cfg.total_laps) problems.push(`stints add up to ${total} laps, the race is ${cfg.total_laps}`);
  if (plan.length > cfg.max_pit_stops + 1) problems.push(`at most ${cfg.max_pit_stops} pit stops`);
  for (const [c, l] of plan) {
    if (l < cfg.min_stint || l > cfg.max_stint) problems.push(`a ${l}-lap stint is outside ${cfg.min_stint}-${cfg.max_stint} laps`);
  }
  if (cfg.require_two_compounds && new Set(plan.map(s => s[0])).size < 2) problems.push('a dry race must use at least two compounds');
  for (const [c] of plan) if (!cfg.compounds.includes(c)) { problems.push(`${COMPOUND_NAMES[c]} is not available in this race`); break; }
  if (cfg.tyre_sets !== null) {
    const counts = setCounts(cfg);
    for (const c of COMPOUNDS) {
      const used = plan.filter(s => s[0] === c).length;
      if (used > counts[c]) problems.push(`${used} ${COMPOUND_NAMES[c]} stints, but only ${counts[c]} ${COMPOUND_NAMES[c]} set${counts[c] === 1 ? '' : 's'}`);
    }
  }
  return [...new Set(problems)];
}

export function otherCompound(current, cfg, rng) {
  const options = cfg.compounds.filter(c => c !== current);
  return options.length ? rng.choice(options) : current;
}

function mergeWithNeighbour(st, i) {
  let j;
  if (i === 0) j = 1;
  else if (i === st.length - 1) j = i - 1;
  else j = st[i - 1][1] <= st[i + 1][1] ? i - 1 : i + 1;
  const a = st[i], b = st[j];
  const compound = a[1] >= b[1] ? a[0] : b[0];
  const lo = Math.min(i, j);
  return [...st.slice(0, lo), [compound, a[1] + b[1], 0], ...st.slice(lo + 2)];
}

function splitStint(st, i, cfg, rng) {
  const s = st[i], first = Math.floor(s[1] / 2);
  return [...st.slice(0, i), [s[0], first, 0], [otherCompound(s[0], cfg, rng), s[1] - first, 0], ...st.slice(i + 1)];
}

function balanceLengths(st, cfg, rng) {
  const laps = st.map(s => Math.min(Math.max(s[1], cfg.min_stint), cfg.max_stint));
  let diff = cfg.total_laps - laps.reduce((a, b) => a + b, 0);
  while (diff > 0) { const i = rng.choice(laps.map((n, k) => k).filter(k => laps[k] < cfg.max_stint)); laps[i] += 1; diff -= 1; }
  while (diff < 0) { const i = rng.choice(laps.map((n, k) => k).filter(k => laps[k] > cfg.min_stint)); laps[i] -= 1; diff += 1; }
  return st.map((s, k) => [s[0], laps[k], 0]);
}

function fixCompounds(st, cfg, rng) {
  st = st.map(s => cfg.compounds.includes(s[0]) ? s : [rng.choice(cfg.compounds), s[1], 0]);
  const available = cfg.tyre_sets !== null ? setCounts(cfg) : null;
  for (let it = 0; it < 4 * st.length + 4; it++) {
    if (cfg.require_two_compounds && new Set(st.map(s => s[0])).size < 2) {
      const i = rng.randint(0, st.length - 1);
      const choices = cfg.compounds.filter(c => c !== st[i][0] && (available === null || available[c] > 0));
      st[i] = [choices.length ? rng.choice(choices) : otherCompound(st[i][0], cfg, rng), st[i][1], 0];
      continue;
    }
    if (available === null) break;
    const used = { S: 0, M: 0, H: 0 };
    for (const s of st) used[s[0]] += 1;
    const over = COMPOUNDS.filter(c => used[c] > available[c]);
    if (!over.length) break;
    const c = over[0];
    let i = -1;
    st.forEach((s, k) => { if (s[0] === c && (i < 0 || s[1] < st[i][1])) i = k; });
    const spare = cfg.compounds.filter(d => available[d] - used[d] > 0);
    if (spare.length) {
      const best = Math.max(...spare.map(d => available[d] - used[d]));
      st[i] = [rng.choice(spare.filter(d => available[d] - used[d] === best)), st[i][1], 0];
    } else {
      st = balanceLengths(mergeWithNeighbour(st, i), cfg, rng);
    }
  }
  return st;
}

export function repair(plan, cfg, rng) {
  let st = plan.filter(s => s[1] > 0).map(s => [s[0], s[1], 0]);
  if (!st.length) st = [[rng.choice(cfg.compounds), cfg.total_laps, 0]];
  let [low, high] = stintCountRange(cfg);
  if (cfg.tyre_sets !== null) high = Math.min(high, Object.values(setCounts(cfg)).reduce((a, b) => a + b, 0));
  const shortest = () => st.reduce((m, s, k) => (s[1] < st[m][1] ? k : m), 0);
  const longest = () => st.reduce((m, s, k) => (s[1] > st[m][1] ? k : m), 0);
  while (st.length > 1) { const i = shortest(); if (st[i][1] >= cfg.min_stint) break; st = mergeWithNeighbour(st, i); }
  while (st.length > high) st = mergeWithNeighbour(st, shortest());
  while (st.length < low) st = splitStint(st, longest(), cfg, rng);
  st = balanceLengths(st, cfg, rng);
  st = fixCompounds(st, cfg, rng);
  return assignTyreSets(st, cfg) || st;
}

export function randomStrategy(cfg, rng) {
  const [low, high] = stintCountRange(cfg);
  const n = rng.randint(low, high);
  const cuts = rng.sample([...Array(cfg.total_laps - 1).keys()].map(i => i + 1), n - 1).sort((a, b) => a - b);
  const bounds = [0, ...cuts, cfg.total_laps];
  const st = [];
  for (let i = 0; i < n; i++) st.push([rng.choice(cfg.compounds), bounds[i + 1] - bounds[i], 0]);
  return repair(st, cfg, rng);
}

export const pitLaps = plan => plan.slice(0, -1).reduce((acc, s) => [...acc, (acc.at(-1) || 0) + s[1]], []);
export const planKey = plan => plan.map(s => `${s[0]}${s[1]}.${s[2]}`).join(' ');
export const planText = plan => plan.map(s => `${s[0]}${s[1]}${s[2] ? '*' : ''}`).join(' → ');

// ---------------------------------------------------------------------------
// The genetic algorithm (plan only), run one generation at a time
// ---------------------------------------------------------------------------
function sliceLaps(plan, start, end) {
  const out = [];
  let pos = 0;
  for (const s of plan) {
    const overlap = Math.min(pos + s[1], end) - Math.max(pos, start);
    if (overlap > 0) out.push([s[0], overlap, 0]);
    pos += s[1];
  }
  return out;
}

export function lapCutCrossover(a, b, cfg, rng) {
  const c = rng.randint(1, cfg.total_laps - 1);
  return [repair([...sliceLaps(a, 0, c), ...sliceLaps(b, c, cfg.total_laps)], cfg, rng),
          repair([...sliceLaps(b, 0, c), ...sliceLaps(a, c, cfg.total_laps)], cfg, rng)];
}

const MUTATIONS = {
  shift_pit(s, cfg, rng) {
    if (s.length < 2) return MUTATIONS.compound(s, cfg, rng);
    s = s.map(x => x.slice());
    const i = rng.randint(0, s.length - 2);
    const shifts = [-5, -4, -3, -2, -1, 1, 2, 3, 4, 5];
    const k = rng.choice(shifts);
    s[i][1] += k; s[i + 1][1] -= k;
    return s;
  },
  compound(s, cfg, rng) {
    s = s.map(x => x.slice());
    const i = rng.randint(0, s.length - 1);
    s[i][0] = otherCompound(s[i][0], cfg, rng);
    return s;
  },
  add_pit(s, cfg, rng) {
    const cand = s.map((x, i) => i).filter(i => s[i][1] >= 2);
    if (s.length >= cfg.max_pit_stops + 1 || !cand.length) return MUTATIONS.compound(s, cfg, rng);
    const i = rng.choice(cand), first = rng.randint(1, s[i][1] - 1);
    return [...s.slice(0, i), [s[i][0], first, 0], [rng.choice(cfg.compounds), s[i][1] - first, 0], ...s.slice(i + 1)];
  },
  remove_pit(s, cfg, rng) {
    if (s.length < 2) return MUTATIONS.add_pit(s, cfg, rng);
    const i = rng.randint(0, s.length - 2);
    return [...s.slice(0, i), [rng.choice([s[i][0], s[i + 1][0]]), s[i][1] + s[i + 1][1], 0], ...s.slice(i + 2)];
  },
};
const MUTATION_NAMES = ['shift_pit', 'compound', 'add_pit', 'remove_pit'];
const MUTATION_WEIGHTS = [0.40, 0.30, 0.15, 0.15];

export class GeneticAlgorithm {
  constructor(cfg, { populationSize = 80, tournamentSize = 3, crossoverRate = 0.9, mutationRate = 0.5,
                     elitism = 2, seed = 42 } = {}) {
    this.cfg = cfg;
    this.opts = { populationSize, tournamentSize, crossoverRate, mutationRate, elitism };
    this.rng = makeRng(seed);
    this.fitnessFn = makeFitness(cfg);
    this.cache = new Map();
    this.evaluations = 0;
    this.generation = 0;
    this.population = Array.from({ length: populationSize }, () => randomStrategy(cfg, this.rng));
    this.fitnesses = this.population.map(p => this.fitness(p));
    this.history = [this.stats()];
  }
  fitness(plan) {
    const key = planKey(plan);
    if (!this.cache.has(key)) { this.cache.set(key, this.fitnessFn(plan)); this.evaluations += 1; }
    return this.cache.get(key);
  }
  tournament() {
    const idx = this.rng.sample([...this.population.keys()], this.opts.tournamentSize);
    return this.population[idx.reduce((b, i) => (this.fitnesses[i] < this.fitnesses[b] ? i : b))];
  }
  mutate(plan) {
    if (this.rng.random() >= this.opts.mutationRate) return plan;
    const op = this.rng.weighted(MUTATION_NAMES, MUTATION_WEIGHTS);
    return repair(MUTATIONS[op](plan, this.cfg, this.rng), this.cfg, this.rng);
  }
  stats() {
    let best = 0;
    this.fitnesses.forEach((f, i) => { if (f < this.fitnesses[best]) best = i; });
    return { gen: this.generation, best: this.fitnesses[best], mean: this.fitnesses.reduce((a, b) => a + b, 0) / this.fitnesses.length,
             plan: this.population[best], unique: new Set(this.population.map(planKey)).size };
  }
  step() {
    const o = this.opts, n = this.population.length;
    const order = [...Array(n).keys()].sort((a, b) => this.fitnesses[a] - this.fitnesses[b]);
    const next = order.slice(0, o.elitism).map(i => this.population[i]);
    while (next.length < o.populationSize) {
      const p1 = this.tournament(), p2 = this.tournament();
      let [c1, c2] = this.rng.random() < o.crossoverRate ? lapCutCrossover(p1, p2, this.cfg, this.rng) : [p1, p2];
      next.push(this.mutate(c1));
      if (next.length < o.populationSize) next.push(this.mutate(c2));
    }
    this.population = next;
    this.fitnesses = next.map(p => this.fitness(p));
    this.generation += 1;
    const s = this.stats();
    this.history.push(s);
    return s;
  }
}
