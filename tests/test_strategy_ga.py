"""
Sanity tests for the representation, operators and simulator.

Run from the project folder:  python -m unittest tests.test_strategy_ga -v
(or all tests:  python -m unittest -v)
"""

from __future__ import annotations

import random
import unittest

from f1strategy.config import Compound, GAConfig, RaceConfig, RivalCar
from f1strategy.core.genetic_algorithm import (
    GeneticAlgorithm,
    lap_cut_crossover,
    mutate_add_pit,
    mutate_compound,
    mutate_remove_pit,
    mutate_shift_pit,
)
from f1strategy.core.simulator import FieldSimulator, make_fitness, simulate_race
from f1strategy.core.strategy import Stint, random_strategy, repair, violations


class TestRepairAndOperators(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = RaceConfig()
        self.rng = random.Random(0)

    def assertLegal(self, s) -> None:
        self.assertEqual(violations(s, self.cfg), [], msg=str(s))

    def test_random_strategies_are_legal(self) -> None:
        for _ in range(2000):
            self.assertLegal(random_strategy(self.cfg, self.rng))

    def test_repair_fixes_garbage(self) -> None:
        for _ in range(2000):
            n = self.rng.randint(0, 8)
            junk = [Stint(self.rng.choice(list(Compound)), self.rng.randint(0, 70)) for _ in range(n)]
            self.assertLegal(repair(junk, self.cfg, self.rng))

    def test_repair_leaves_legal_strategy_unchanged(self) -> None:
        s = [Stint(Compound.MEDIUM, 25), Stint(Compound.HARD, 32)]
        self.assertEqual(repair(s, self.cfg, self.rng), s)

    def test_operators_produce_legal_children(self) -> None:
        ops = [mutate_compound, mutate_shift_pit, mutate_add_pit, mutate_remove_pit]
        for _ in range(1000):
            a = random_strategy(self.cfg, self.rng)
            b = random_strategy(self.cfg, self.rng)
            for child in lap_cut_crossover(a, b, self.cfg, self.rng):
                self.assertLegal(child)
            for op in ops:
                self.assertLegal(repair(op(a, self.cfg, self.rng), self.cfg, self.rng))


class TestSimulator(unittest.TestCase):
    def test_pit_loss_applied_on_in_lap_only(self) -> None:
        cfg = RaceConfig(total_laps=40)
        r = simulate_race([Stint(Compound.MEDIUM, 15), Stint(Compound.HARD, 25)], cfg, record_laps=True)
        self.assertEqual(r.pit_stops, 1)
        self.assertEqual([x.lap for x in r.laps if x.pitted], [15])
        self.assertAlmostEqual(r.total_time, sum(x.lap_time for x in r.laps))
        # In-lap is roughly one pit loss slower than the lap before it.
        self.assertAlmostEqual(r.laps[14].lap_time - r.laps[13].lap_time, cfg.pit_loss, delta=1.0)

    def test_softs_faster_when_new_but_degrade_faster(self) -> None:
        cfg = RaceConfig(total_laps=30, use_fuel=False, require_two_compounds=False)
        soft = simulate_race([Stint(Compound.SOFT, 30)], cfg, record_laps=True).laps
        hard = simulate_race([Stint(Compound.HARD, 30)], cfg, record_laps=True).laps
        self.assertLess(soft[0].lap_time, hard[0].lap_time)
        self.assertGreater(soft[-1].lap_time - soft[0].lap_time, hard[-1].lap_time - hard[0].lap_time)


class TestTraffic(unittest.TestCase):
    """The multi-car race: being held up, overtaking, and the fitness switch."""

    def _cfg(self, rival_pace: float) -> RaceConfig:
        # One rival on pole with exactly our strategy; we start right behind it.
        cfg = RaceConfig(total_laps=30)
        cfg.traffic.rivals = (RivalCar("Ahead", rival_pace, "MH", (0.5,)),)
        cfg.traffic.our_grid_position = 2
        return cfg

    def our_plan(self) -> list:
        return [Stint(Compound.MEDIUM, 15), Stint(Compound.HARD, 15)]

    def test_stuck_behind_slightly_slower_car(self) -> None:
        cfg = self._cfg(rival_pace=0.2)          # 0.2 s/lap slower: below the 0.5 s threshold
        res = FieldSimulator(cfg).run(self.our_plan())
        us, rival = res.us, res.cars[1]
        self.assertEqual(us.finish_position, 2)
        self.assertAlmostEqual(us.result.total_time, rival.result.total_time + cfg.traffic.min_gap, places=6)
        self.assertGreater(us.time_in_traffic, 1.0)

    def test_passes_much_slower_car(self) -> None:
        cfg = self._cfg(rival_pace=1.5)          # 1.5 s/lap slower: easy pass
        res = FieldSimulator(cfg).run(self.our_plan())
        self.assertEqual(res.us.finish_position, 1)
        self.assertGreaterEqual(sum(l.overtakes for l in res.us.result.laps), 1)

    def test_traffic_off_matches_single_car(self) -> None:
        cfg = RaceConfig()
        cfg.traffic.enabled = False
        s = [Stint(Compound.MEDIUM, 25), Stint(Compound.HARD, 32)]
        self.assertAlmostEqual(make_fitness(cfg)(s), simulate_race(s, cfg).total_time)

    def test_fast_path_matches_recorded_run(self) -> None:
        cfg = RaceConfig()
        sim = FieldSimulator(cfg)
        s = [Stint(Compound.MEDIUM, 21), Stint(Compound.SOFT, 18), Stint(Compound.SOFT, 18)]
        self.assertAlmostEqual(sim.run(s, record=False).us.result.total_time,
                               sim.run(s, record=True).us.result.total_time)


class TestGA(unittest.TestCase):
    def test_ga_is_reproducible_and_improves(self) -> None:
        cfg = RaceConfig()
        ga_cfg = GAConfig(population_size=40, generations=30, seed=123)
        r1 = GeneticAlgorithm(cfg, ga_cfg).run(verbose=False)
        r2 = GeneticAlgorithm(cfg, ga_cfg).run(verbose=False)
        self.assertEqual(r1.best_strategy, r2.best_strategy)
        self.assertLessEqual(r1.best_time, r1.history[0].best_time)
        # Elitism => best-in-generation never gets worse.
        bests = [h.best_time for h in r1.history]
        self.assertTrue(all(b2 <= b1 + 1e-9 for b1, b2 in zip(bests, bests[1:])))


if __name__ == "__main__":
    unittest.main()
