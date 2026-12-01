// Checks that the JavaScript port gives the same race times as the Python simulator.
//
// Run from the project folder:   node docs/lab/test_parity.mjs
// (after `python run_real_race.py --export-web` has written docs/data/*.json)

import { readFileSync, readdirSync } from 'node:fs';
import { FieldSimulator, GeneticAlgorithm, makeRng, randomStrategy, repair, violations } from './sim.js';

let failures = 0;
const dataDir = new URL('../data/', import.meta.url);
for (const file of readdirSync(dataDir).filter(f => f.endsWith('.json'))) {
  const race = JSON.parse(readFileSync(new URL(file, dataDir), 'utf8'));
  const cfg = race.config;
  const sim = new FieldSimulator(cfg);

  // 1. Same race time as Python, for random legal plans and the real plans.
  let worst = 0;
  for (const { plan, time } of race.check) worst = Math.max(worst, Math.abs(sim.run(plan).time - time));
  const gaDiff = Math.abs(sim.run(race.ga.plan).time - race.ga.plan_time);
  const ok1 = worst < 1e-6 && gaDiff < 1e-6;
  console.log(`${file}: ${race.check.length} plans, largest difference ${worst.toExponential(2)} s, GA plan ${gaDiff.toExponential(2)} s ${ok1 ? 'OK' : 'FAIL'}`);
  failures += ok1 ? 0 : 1;

  // 2. Random plans and repaired junk are always legal.
  const rng = makeRng(7);
  let illegal = 0;
  for (let i = 0; i < 2000; i++) {
    if (violations(randomStrategy(cfg, rng), cfg).length) illegal++;
    const junk = Array.from({ length: rng.randint(0, 6) }, () => [rng.choice(['S', 'M', 'H']), rng.randint(0, 40), 0]);
    if (violations(repair(junk, cfg, rng), cfg).length) illegal++;
  }
  console.log(`  repair: ${illegal} illegal plans out of 4000 ${illegal ? 'FAIL' : 'OK'}`);
  failures += illegal ? 1 : 0;

  // 3. The JS GA reaches the Python GA's plan time (or better) from a few seeds.
  const results = [1, 2, 3].map(seed => {
    const ga = new GeneticAlgorithm(cfg, { seed });
    let stall = 0, best = Infinity;
    while (ga.generation < 200 && stall < 40) {
      const s = ga.step();
      if (s.best < best - 1e-3) { best = s.best; stall = 0; } else stall++;
    }
    return Math.min(best, ga.history[0].best);
  });
  const gap = Math.min(...results) - race.ga.plan_time;
  console.log(`  JS GA best of 3 seeds vs Python GA: ${gap >= 0 ? '+' : ''}${gap.toFixed(3)} s ${gap < 0.5 ? 'OK' : 'FAIL'}`);
  failures += gap < 0.5 ? 0 : 1;
}
process.exit(failures ? 1 : 0);
