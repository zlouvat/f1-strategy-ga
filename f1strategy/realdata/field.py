"""
field.py -- the real field as rival cars, and how hard it is to overtake
=======================================================================

The GA's car (the reference driver's car) races the *real* field:

* every other classified driver becomes a ``RivalCar`` with
  - their fitted car+driver pace (from calibration.py),
  - their actual stints, including the real age of every tyre set,
  - their real starting grid slot;
* a lapped driver's last stint is stretched to the full distance so they are
  still there as traffic; drivers who retired are left out (the simulator has
  no retirements), and so is anyone without a pace estimate.

Lap 1 is taken from reality
---------------------------
The first lap is chaos (starts, Turn 1, position swaps), not strategy. So the
simulation starts every car with a time offset chosen so that, after a
traffic-free lap 1, the order and gaps are exactly the real ones. From lap 2
on, pace, tyres, pit stops and traffic decide. The GA's car starts from the
reference driver's real lap-1 position; only its lap-1 tyre choice changes
its lap-1 time.

How hard is it to overtake here?
--------------------------------
The traffic model (simulator.py, with pressure passing) says: a car stuck
behind another adds up its pace advantage lap after lap and passes once the
total reaches ``overtake_threshold`` seconds. A car 1 s/lap faster passes at
once; one 0.2 s/lap faster needs a few laps of DRS pressure. Monaco needs a
huge build-up, Monza a small one. We calibrate the threshold from the race
itself: for every candidate value we replay the whole race with
*everybody's real strategy* (the reference driver included) and compare each
driver's simulated race time with their real one. The threshold with the
smallest mean absolute error wins. The replay at that threshold doubles as the
model check shown in the report.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from f1strategy.config import RaceConfig, RealRaceSettings, RivalCar, TrafficConfig
from f1strategy.core.simulator import FieldSimulator, simulate_race
from f1strategy.core.strategy import Strategy, rival_strategy
from f1strategy.realdata.calibration import Calibration
from f1strategy.realdata.f1_data import DriverRace, RaceData


@dataclass
class CheckRow:
    """One driver in the replay of the real race (everyone on their real strategy)."""

    driver: DriverRace
    sim_time: float
    sim_position: int
    sim_laps: tuple[float, ...] = ()    # simulated lap times (traffic and pit loss included)


@dataclass
class FieldSetup:
    traffic: TrafficConfig                     # ready for the GA (our car = reference car)
    reference_strategy: Strategy               # the reference driver's real strategy
    grid_order: list[str]                      # simulated cars in grid order
    excluded: dict[str, str]                   # driver -> why they are not in the field
    threshold_profile: list[tuple[float, float]]   # (threshold, mean abs error in s)
    check: list[CheckRow] = field(default_factory=list)
    grid_source: str = "real grid"

    @property
    def mae(self) -> float:
        return min(e for _, e in self.threshold_profile)


def _grid_order(data: RaceData) -> tuple[list[DriverRace], str]:
    """Drivers in starting order (pit-lane starters last)."""
    if any(d.grid for d in data.drivers):
        order = sorted(data.drivers, key=lambda d: (d.grid is None, d.grid or 99, d.position or 99))
        return order, "real grid"
    # No grid in the data: fall back to the finishing order (stated in the report).
    return sorted(data.drivers, key=lambda d: (d.position is None, d.position or 99)), "finishing order (no grid data)"


def real_pit_losses(cal: Calibration, driver: str, strategy: Strategy) -> tuple[float, ...]:
    """The pit loss the simulator should charge for each of this driver's real stops.

    A measured stop cost (in-lap + out-lap vs the model) includes the out-lap
    warm-up, which the simulator adds separately, so it is subtracted here.
    Stops that could not be measured (e.g. under a safety car) get the team's
    median, or the field's.
    """
    measured = {s["lap"]: s for s in cal.stops if s["driver"] == driver}
    team = cal.team_of.get(driver)
    default = cal.pit_loss + (cal.team_pit[team] - cal.field_pit if team in cal.team_pit else 0.0)
    out, lap = [], 0
    for stint, nxt in zip(strategy[:-1], strategy[1:]):
        lap += stint.laps
        s = measured.get(lap)
        out.append(s["loss"] - cal.compounds[nxt.compound].warmup if s else default)
    return tuple(out)


def _wear_delta(cal: Calibration, driver: str, reference: str) -> tuple[float, float, float]:
    """This driver's team wear relative to the reference team (whose wear our car's tyres carry)."""
    mine, ref = cal.team_wear_delta(driver), cal.team_wear_delta(reference)
    return tuple(a - b for a, b in zip(mine, ref))


def build_rivals(data: RaceData, cal: Calibration, reference: str
                 ) -> tuple[list[RivalCar], int, list[str], dict[str, str], str]:
    """(rivals in grid order, our grid slot, grid order, excluded drivers, grid source)."""
    order, source = _grid_order(data)
    rivals: list[RivalCar] = []
    names: list[str] = []
    excluded: dict[str, str] = {}
    our_slot = None
    for d in order:
        if d.abbreviation == reference:
            our_slot = len(rivals) + 1
            names.append(d.abbreviation)
            continue
        if d.position is None:
            excluded[d.abbreviation] = "did not finish"
            continue
        strategy = d.as_strategy(data.total_laps, extend=True)
        if strategy is None:
            excluded[d.abbreviation] = "strategy cannot be simulated (wet/unknown tyres or many laps down)"
            continue
        if d.abbreviation not in cal.driver_effects:
            excluded[d.abbreviation] = "too few clean laps to estimate their pace"
            continue
        rivals.append(RivalCar(
            name=d.abbreviation,
            pace_offset=cal.driver_effects[d.abbreviation],
            plan="".join(s.compound.value for s in strategy),
            stint_laps=tuple(s.laps for s in strategy),
            start_ages=tuple(s.age for s in strategy),
            pit_losses=real_pit_losses(cal, d.abbreviation, strategy),
            wear_delta=_wear_delta(cal, d.abbreviation, reference),
        ))
        names.append(d.abbreviation)
    if our_slot is None:
        raise ValueError(f"{reference} is not in the race data")
    return rivals, our_slot, names, excluded, source


def calibrate_field(data: RaceData, cal: Calibration, base_cfg: RaceConfig,
                    settings: RealRaceSettings, reference: str) -> FieldSetup:
    """Build the real field and pick the overtaking threshold that best replays the race."""
    rivals, our_slot, names, excluded, source = build_rivals(data, cal, reference)
    ref_strategy = data.driver(reference).as_strategy(data.total_laps)
    if ref_strategy is None:
        raise ValueError(f"{reference}'s real strategy cannot be simulated")
    real = {d.abbreviation: d for d in data.drivers}

    # Start every car so that after (traffic-free) lap 1 it is exactly where
    # it really was: offset = real lap-1 time - simulated free-air lap-1 time.
    lap1 = (data.laps[data.laps["LapNumber"] == 1].set_index("Driver")["LapTimeS"].dropna().to_dict())

    def offset(code: str, strategy: Strategy, pace: float, wear_delta=(0.0, 0.0, 0.0)) -> float | None:
        if code not in lap1:
            return None
        free = simulate_race(strategy, base_cfg, pace_offset=pace, wear_delta=wear_delta)
        return float(lap1[code]) - free.lap_times[0]

    our_offset = offset(reference, ref_strategy, 0.0)
    rival_offsets = [offset(r.name, rival_strategy(r, base_cfg), r.pace_offset, r.wear_delta) for r in rivals]
    if our_offset is None or any(o is None for o in rival_offsets):
        start_offsets, our_offset, lap1_traffic = (), None, True   # fall back to grid slots
        source += "; lap-1 times missing, so cars start from grid slots"
    else:
        start_offsets, lap1_traffic = tuple(rival_offsets), False
        source += ", real order and gaps after lap 1"

    def replay(threshold: float, record: bool):
        traffic = TrafficConfig(enabled=True, rivals=tuple(rivals), our_name=reference,
                                our_grid_position=our_slot, overtake_threshold=threshold,
                                grid_gap=cal.grid_gap, start_offsets=start_offsets,
                                our_start_offset=our_offset, lap1_traffic=lap1_traffic,
                                pressure_passing=True)
        # The model check replays the reference car's real stops too.
        cfg = replace(base_cfg, traffic=traffic, tyre_sets=None, reactive=False,
                      our_pit_losses=real_pit_losses(cal, reference, ref_strategy))
        return traffic, FieldSimulator(cfg).run(ref_strategy, record=record)

    def error(result) -> float:
        errs = [c.result.total_time - real[c.name].race_time
                for c in result.cars if real[c.name].race_time is not None]
        return float(np.mean(np.abs(errs))) if errs else float("inf")

    profile = [(t, error(replay(t, record=False)[1])) for t in settings.overtake_grid]
    best = min(profile, key=lambda p: p[1])[0]
    traffic, result = replay(best, record=False)
    # Lap 1 is timed from the start signal, so it includes the car's start offset.
    check = [CheckRow(real[c.name], c.result.total_time, c.finish_position,
                      (c.result.lap_times[0] + c.start_offset, *c.result.lap_times[1:]))
             for c in result.classification()]
    return FieldSetup(
        traffic=replace(traffic, our_name="GA"),
        reference_strategy=ref_strategy,
        grid_order=names,
        excluded=excluded,
        threshold_profile=profile,
        check=check,
        grid_source=source,
    )
