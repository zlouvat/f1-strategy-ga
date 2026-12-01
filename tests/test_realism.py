"""
Tests for the realism features: tyre sets, the richer tyre model, the real
field (traffic, pressure passing, lap-1 offsets) and the reactive pit rules.

Each scenario is built by hand so that the expected answer is known exactly.

Run from the project folder:  python -m unittest tests.test_realism -v
"""

from __future__ import annotations

import random
import unittest
from dataclasses import replace

import numpy as np

from f1strategy.config import Compound, GAConfig, RaceConfig, RivalCar, TireModel, TrafficConfig
from f1strategy.core.genetic_algorithm import GeneticAlgorithm
from f1strategy.core.simulator import CarState, FieldSimulator, simulate_race
from f1strategy.core.strategy import (
    Policy,
    Stint,
    assign_tyre_sets,
    mutate_policy,
    random_strategy,
    repair,
    violations,
)
from f1strategy.realdata.calibration import fit_start, fuel_weighted_age

S, M, H = Compound.SOFT, Compound.MEDIUM, Compound.HARD


def flat_tyres(**kw) -> dict[Compound, TireModel]:
    """Identical compounds (so only what a test changes matters)."""
    base = dict(pace_offset=0.0, wear_rate=0.05, cliff_lap=99, cliff_rate=0.0)
    base.update(kw)
    return {c: TireModel(**base) for c in Compound}


class TestTyreSets(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = RaceConfig(tyre_sets=((S, 3), (S, 0), (M, 0), (H, 0)))
        self.rng = random.Random(1)

    def test_freshest_set_goes_to_longest_stint(self) -> None:
        plan = [Stint(S, 10), Stint(M, 20), Stint(S, 27)]
        assigned = assign_tyre_sets(plan, self.cfg)
        self.assertEqual([s.age for s in assigned], [3, 0, 0])   # the 27-lap Soft gets the new set

    def test_overuse_is_illegal_and_repaired(self) -> None:
        plan = [Stint(H, 20), Stint(H, 20), Stint(M, 17)]          # only one Hard set exists
        self.assertIsNone(assign_tyre_sets(plan, self.cfg))
        self.assertTrue(violations(plan, self.cfg))
        for _ in range(300):
            junk = [Stint(self.rng.choice(list(Compound)), self.rng.randint(0, 40)) for _ in range(self.rng.randint(0, 6))]
            fixed = repair(junk, self.cfg, self.rng)
            self.assertEqual(violations(fixed, self.cfg), [], msg=str(fixed))

    def test_random_strategies_respect_inventory(self) -> None:
        for _ in range(300):
            self.assertEqual(violations(random_strategy(self.cfg, self.rng), self.cfg), [])

    def test_used_set_starts_worn(self) -> None:
        cfg = RaceConfig(total_laps=20, use_fuel=False, start_penalty=0.0, track_evolution=0.0,
                         require_two_compounds=False, tire_models=flat_tyres(wear_rate=0.1))
        new = simulate_race([Stint(S, 20, 0)], cfg).lap_times
        used = simulate_race([Stint(S, 20, 5)], cfg).lap_times
        self.assertAlmostEqual(used[0] - new[0], 0.5)              # 5 laps x 0.1 s/lap


class TestTyreModel(unittest.TestCase):
    def test_simulator_wear_matches_calibration_formula(self) -> None:
        """Wear accumulated lap by lap == the closed form used in the fit."""
        N, phi, rate, start_age, start_lap = 50, 0.6, 0.08, 3, 11
        cfg = RaceConfig(total_laps=N, fuel_wear_factor=phi, tire_models=flat_tyres(wear_rate=rate))
        car = CarState(cfg)
        car.fit_set(Stint(S, 40, start_age))
        for lap in range(1, start_lap):                            # drive to the stint start
            car.lap_index += 1
        for lap in range(start_lap, start_lap + 20):
            expected = rate * fuel_weighted_age(car.age, lap, start_lap, N, phi)
            self.assertAlmostEqual(car.wear, expected, places=9)
            car.finish_lap()

    def test_curvature_makes_wear_accelerate(self) -> None:
        cfg = RaceConfig(total_laps=30, use_fuel=False, start_penalty=0.0, track_evolution=0.0,
                         require_two_compounds=False, tire_models=flat_tyres(wear_rate=0.0, curvature=0.01))
        t = simulate_race([Stint(S, 30)], cfg).lap_times
        self.assertAlmostEqual(t[10] - t[0], 0.01 * 100)
        self.assertGreater(t[20] - t[19], t[10] - t[9])

    def test_warmup_only_on_out_lap(self) -> None:
        cfg = RaceConfig(total_laps=20, use_fuel=False, start_penalty=0.0, track_evolution=0.0,
                         pit_loss=20.0, tire_models=flat_tyres(wear_rate=0.0, warmup_penalty=1.0))
        t = simulate_race([Stint(S, 10), Stint(M, 10)], cfg).lap_times
        self.assertAlmostEqual(t[10] - t[11], 1.0)                 # out-lap vs next lap
        self.assertAlmostEqual(t[0], t[1])                         # no warm-up at the start

    def test_lap1_line_fit(self) -> None:
        samples = [(g, 3.0 + 0.4 * (g - 1)) for g in range(1, 21)] + [(7, 30.0)]   # one spin
        penalty, gap = fit_start(samples)
        self.assertAlmostEqual(penalty, 3.0, places=6)
        self.assertAlmostEqual(gap, 0.4, places=6)


def two_car_cfg(rival: RivalCar, our_offset: float, rival_offset: float, *, laps: int = 30,
                threshold: float = 5.0, pressure: bool = False, reactive: bool = True) -> RaceConfig:
    traffic = TrafficConfig(enabled=True, rivals=(rival,), our_name="US", our_grid_position=1,
                            start_offsets=(rival_offset,), our_start_offset=our_offset,
                            lap1_traffic=False, overtake_threshold=threshold, pressure_passing=pressure)
    return RaceConfig(total_laps=laps, use_fuel=False, start_penalty=0.0, track_evolution=0.0,
                      pit_loss=20.0, use_warmup=False, tire_models=flat_tyres(wear_rate=0.0),
                      traffic=traffic, reactive=reactive, max_stint=25)


class TestReactiveRules(unittest.TestCase):
    def test_cover_rule_pits_the_lap_after_a_close_rival(self) -> None:
        # Rival starts 0.8 s behind us, same pace, and pits at the end of lap 10.
        rival = RivalCar("B", 0.0, "MH", stint_laps=(10, 20))
        cfg = two_car_cfg(rival, our_offset=0.0, rival_offset=0.8)
        plan = [Stint(M, 12), Stint(H, 18)]
        res = FieldSimulator(cfg).run(plan, policy=Policy(cover_window=3, cover_gap=1.0))
        self.assertEqual(res.us.reactions, [(11, "cover")])
        self.assertEqual([s.laps for s in res.us.strategy], [11, 19])
        # Too far behind to matter -> plan followed.
        res = FieldSimulator(cfg).run(plan, policy=Policy(cover_window=3, cover_gap=0.5))
        self.assertEqual(res.us.reactions, [])
        self.assertEqual([s.laps for s in res.us.strategy], [12, 18])

    def test_undercut_rule_when_stuck(self) -> None:
        # A slower rival right ahead that we can never pass (threshold 5 s/lap).
        rival = RivalCar("SLOW", 0.3, "MH", stint_laps=(20, 10))
        cfg = two_car_cfg(rival, our_offset=0.4, rival_offset=0.0)
        plan = [Stint(M, 15), Stint(H, 15)]
        res = FieldSimulator(cfg).run(plan, policy=Policy(undercut_window=3, undercut_patience=2))
        self.assertEqual(res.us.reactions, [(12, "undercut")])
        self.assertLess(res.us.result.total_time,
                        FieldSimulator(cfg).run(plan).us.result.total_time)   # it pays off here

    def test_rules_never_shorten_a_stint_below_minimum(self) -> None:
        rival = RivalCar("B", 0.0, "MH", stint_laps=(3, 27))      # rival pits very early
        cfg = two_car_cfg(rival, our_offset=0.0, rival_offset=0.8)
        res = FieldSimulator(cfg).run([Stint(M, 8), Stint(H, 22)], policy=Policy(cover_window=6, cover_gap=1.0))
        self.assertGreaterEqual(res.us.strategy[0].laps, cfg.min_stint)

    def test_policy_mutation_stays_in_bounds(self) -> None:
        rng, p = random.Random(3), Policy()
        for _ in range(2000):
            p = mutate_policy(p, rng)
            self.assertTrue(0 <= p.cover_window <= 6 and 0 <= p.undercut_window <= 6)
            self.assertTrue(1 <= p.undercut_patience <= 5)

    def test_reactive_ga_is_reproducible(self) -> None:
        rival = RivalCar("B", -0.1, "MH", stint_laps=(14, 16))
        cfg = two_car_cfg(rival, our_offset=0.0, rival_offset=0.8, threshold=1.0, pressure=True)
        cfg.compounds = (M, H)
        ga = GAConfig(population_size=30, generations=15, seed=5)
        r1 = GeneticAlgorithm(cfg, ga).run(verbose=False)
        r2 = GeneticAlgorithm(cfg, ga).run(verbose=False)
        self.assertEqual((r1.best_strategy, r1.best_policy), (r2.best_strategy, r2.best_policy))


class TestTraffic(unittest.TestCase):
    def test_start_offsets_reproduce_lap1_order(self) -> None:
        rival = RivalCar("B", 0.0, "MH", stint_laps=(15, 15))
        cfg = two_car_cfg(rival, our_offset=2.0, rival_offset=0.0, reactive=False)
        laps = FieldSimulator(cfg).run([Stint(M, 15), Stint(H, 15)]).us.result.laps
        self.assertEqual(laps[0].position, 2)       # we start 2 s behind: P2 after lap 1, no traffic

    def test_pressure_passing_gets_a_slightly_faster_car_by(self) -> None:
        # We are 0.2 s/lap faster than the car just ahead.
        rival = RivalCar("B", 0.2, "MH", stint_laps=(15, 15))
        plan = [Stint(M, 15), Stint(H, 15)]
        old_rule = two_car_cfg(rival, 0.4, 0.0, threshold=0.5, pressure=False, reactive=False)
        pressure = two_car_cfg(rival, 0.4, 0.0, threshold=0.5, pressure=True, reactive=False)
        self.assertEqual(FieldSimulator(old_rule).run(plan).us.finish_position, 2)   # stuck forever
        laps = FieldSimulator(pressure).run(plan).us.result.laps
        self.assertEqual(laps[-1].position, 1)
        first_pass = next(l.lap for l in laps if l.overtakes)
        self.assertLessEqual(first_pass, 5)          # ~0.5 s of pressure after 2-3 laps


if __name__ == "__main__":
    unittest.main()
