"""
Tests for the real-data layer (no internet needed).

A synthetic race is generated from KNOWN parameters in the same lap-table
format that f1_data.py produces. The calibration must recover those
parameters, which shows that the fitting method works before we trust it
on real data.

Run from the project folder:  python -m unittest tests.test_calibration -v
(or all tests:  python -m unittest -v)
"""

from __future__ import annotations

import random
import unittest

import numpy as np
import pandas as pd

from f1strategy.realdata.calibration import calibrate, select_clean_laps
from f1strategy.config import Compound, RealRaceSettings
from f1strategy.realdata.f1_data import DriverRace, RaceData, _openf1_track_status, stints_from_laps
from f1strategy.core.simulator import simulate_race
from f1strategy.core.strategy import Stint, repair, violations

TRUE = {
    "intercept": 90.0,
    "k": -0.06,
    "offset": {"SOFT": 0.0, "MEDIUM": 0.4, "HARD": 0.8},
    "deg": {"SOFT": 0.10, "MEDIUM": 0.05, "HARD": 0.03},
    "pit_in": 12.0,
    "pit_out": 10.0,       # true pit loss = 22 s
    "start": 4.0,
}
N_LAPS = 50
SC_LAP = 30                # one safety-car lap: everybody 25 s slower


def synthetic_race(seed: int = 1) -> RaceData:
    rng = np.random.default_rng(seed)
    plans = [("SOFT", "MEDIUM"), ("MEDIUM", "HARD"), ("SOFT", "HARD"), ("HARD", "MEDIUM"),
             ("MEDIUM", "SOFT"), ("SOFT", "MEDIUM", "SOFT")]
    rows = []
    drivers = []
    for i in range(12):
        name = f"D{i:02d}"
        effect = 0.0 if i == 0 else float(rng.normal(0, 0.4))
        plan = plans[i % len(plans)]
        n = len(plan)
        cuts = sorted(rng.choice(range(12, N_LAPS - 12), size=n - 1, replace=False)) if n > 1 else []
        bounds = [0, *cuts, N_LAPS]
        for stint, compound in enumerate(plan):
            for age, lap in enumerate(range(bounds[stint] + 1, bounds[stint + 1] + 1)):
                t = (TRUE["intercept"] + effect + TRUE["offset"][compound]
                     + TRUE["deg"][compound] * age + TRUE["k"] * lap + rng.normal(0, 0.15))
                pit_in = lap == bounds[stint + 1] and stint < n - 1
                pit_out = age == 0 and stint > 0
                t += TRUE["pit_in"] * pit_in + TRUE["pit_out"] * pit_out
                t += TRUE["start"] * (lap == 1)
                status = "4" if lap == SC_LAP else "1"
                # Disturbances the simulator does not model (recorded for the test):
                disturbance = 25.0 * (lap == SC_LAP)          # safety-car lap
                if rng.random() < 0.02:
                    disturbance += 5.0                        # stuck in traffic
                t += disturbance
                rows.append({"Driver": name, "LapNumber": lap, "LapTimeS": t, "Compound": compound,
                             "Stint": stint + 1, "TyreAge": float(age), "TrackStatus": status,
                             "PitIn": pit_in, "PitOut": pit_out, "Disturbance": disturbance})
        drivers.append((name, effect))
    laps = pd.DataFrame(rows)
    stints = stints_from_laps(laps)
    race = [DriverRace(name, name, "Team", pos + 1, "Finished", N_LAPS,
                       float(laps.loc[laps.Driver == name, "LapTimeS"].sum()), stints[name])
            for pos, (name, _) in enumerate(drivers)]
    race.sort(key=lambda d: d.race_time)
    for pos, d in enumerate(race):
        d.position = pos + 1
    return RaceData(2099, "Synthetic GP", "Nowhere", "test", N_LAPS, laps, race)


class TestCalibrationRecoversKnownParameters(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = synthetic_race()
        cls.settings = RealRaceSettings(min_laps_per_compound=20)
        cls.cal = calibrate(cls.data, cls.settings, reference_driver="D00")

    def test_degradation_rates(self) -> None:
        for name, c in (("SOFT", Compound.SOFT), ("MEDIUM", Compound.MEDIUM), ("HARD", Compound.HARD)):
            self.assertAlmostEqual(self.cal.compounds[c].deg_rate, TRUE["deg"][name], delta=0.01, msg=name)

    def test_compound_offsets(self) -> None:
        self.assertEqual(self.cal.reference_compound, Compound.SOFT)
        self.assertAlmostEqual(self.cal.compounds[Compound.MEDIUM].pace_offset, 0.4, delta=0.12)
        self.assertAlmostEqual(self.cal.compounds[Compound.HARD].pace_offset, 0.8, delta=0.12)

    def test_progress_slope_and_intercept(self) -> None:
        self.assertAlmostEqual(self.cal.progress_slope, TRUE["k"], delta=0.01)
        self.assertAlmostEqual(self.cal.intercept, TRUE["intercept"], delta=0.3)

    def test_pit_loss_and_start(self) -> None:
        self.assertEqual(self.cal.pit_loss_source, "measured")
        self.assertAlmostEqual(self.cal.pit_loss, TRUE["pit_in"] + TRUE["pit_out"], delta=1.0)
        self.assertAlmostEqual(self.cal.start_penalty, TRUE["start"], delta=0.5)

    def test_safety_car_and_pit_laps_are_excluded(self) -> None:
        clean, excluded = select_clean_laps(self.data)
        self.assertFalse((clean["LapNumber"] == SC_LAP).any())
        self.assertFalse((clean["LapNumber"] == SC_LAP + 1).any())    # restart lap
        self.assertFalse((clean["PitIn"] | clean["PitOut"]).any())
        self.assertIn("not green (yellow / SC / VSC / red)", excluded)

    def test_simulator_reproduces_a_real_strategy(self) -> None:
        """The calibrated simulator should match a driver's (synthetic) race time.

        The synthetic race contains a safety-car lap and traffic outliers that
        the simulator does not model, so we remove them before comparing.
        """
        cfg = self.cal.to_race_config(N_LAPS, self.settings, event_label="test",
                                      min_stint=5, max_stint=45, max_pit_stops=3)
        laps = self.data.laps
        for d in self.data.top(4):
            s = d.as_strategy(N_LAPS)
            sim = simulate_race(s, cfg, pace_offset=self.cal.driver_effects[d.abbreviation]).total_time
            undisturbed = d.race_time - laps.loc[laps.Driver == d.abbreviation, "Disturbance"].sum()
            self.assertAlmostEqual(sim, undisturbed, delta=2.0, msg=d.abbreviation)


class TestDataHelpers(unittest.TestCase):
    def test_stints_and_strategy_conversion(self) -> None:
        data = synthetic_race(seed=3)
        for d in data.drivers:
            s = d.as_strategy(N_LAPS)
            self.assertIsNotNone(s)
            self.assertEqual(sum(x.laps for x in s), N_LAPS)
            self.assertEqual(len(s), d.pit_stops + 1)

    def test_openf1_track_status_from_messages(self) -> None:
        msgs = [
            {"date": "1", "lap_number": 10, "message": "SAFETY CAR DEPLOYED", "flag": None},
            {"date": "2", "lap_number": 13, "message": "SAFETY CAR IN THIS LAP", "flag": None},
            {"date": "3", "lap_number": 20, "message": "VIRTUAL SAFETY CAR DEPLOYED", "flag": None},
            {"date": "4", "lap_number": 21, "message": "VIRTUAL SAFETY CAR ENDING", "flag": None},
        ]
        status = _openf1_track_status(msgs, 30)
        self.assertEqual([lap for lap, s in status.items() if "4" in s], [10, 11, 12, 13])
        self.assertEqual([lap for lap, s in status.items() if "6" in s], [20, 21])
        self.assertEqual(status[5], "1")


class TestAllowedCompounds(unittest.TestCase):
    def test_repair_only_uses_allowed_compounds(self) -> None:
        from f1strategy.config import RaceConfig
        cfg = RaceConfig(compounds=(Compound.MEDIUM, Compound.HARD))
        rng = random.Random(0)
        for _ in range(500):
            junk = [Stint(rng.choice(list(Compound)), rng.randint(0, 40)) for _ in range(rng.randint(0, 6))]
            fixed = repair(junk, cfg, rng)
            self.assertEqual(violations(fixed, cfg), [], msg=str(fixed))


if __name__ == "__main__":
    unittest.main()
