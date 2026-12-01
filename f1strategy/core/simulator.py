"""
simulator.py -- lap-by-lap race simulator (the fitness function)
================================================================

This module knows nothing about genetic algorithms. It has two layers:

1. ``simulate_race`` -- ONE car in clean air. Given a strategy, it drives the
   race lap by lap using the physics model below and returns every lap time.

2. ``FieldSimulator`` -- the whole field. It runs ``simulate_race`` for our
   car and every rival to get their *free-air* lap times, then replays the
   race lap by lap in track order and applies the traffic rules (being held
   up, overtaking). This is where undercuts and "pitting into traffic" come
   from.

The GA only ever calls the function returned by ``make_fitness(cfg)``: our
car's total race time (lower is better), with or without traffic.

Free-air lap-time model (see config.py for the reasoning behind each term):

    lap_time = base_lap_time + car_pace_offset
             + pace_offset[compound]
             + wear                                   (accumulated, see below)
             + cliff_rate * max(0, age - cliff_lap)^2
             + fuel_kg * fuel_time_per_kg
             + start_penalty                          (lap 1 only)
             + warmup_penalty[compound]               (first lap of a new set)
             - track_evolution * lap_index
             + pit_loss                               (only on an in-lap)

    after each lap:  wear += wear_rate * (1 + fuel_wear_factor * fuel_fraction)

``age`` is the number of laps the current set has already completed, so a
brand-new set (age 0) has zero wear and zero cliff penalty.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable

from f1strategy.config import Compound, RaceConfig, TireModel
from f1strategy.core.strategy import Strategy, rival_strategy


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------
@dataclass
class LapRecord:
    """What happened on a single lap (used for reports and plots)."""

    lap: int              # 1-based lap number
    stint: int            # 0-based stint index
    compound: Compound
    tire_age: int         # laps completed on this set before this lap
    fuel_kg: float
    lap_time: float       # includes pit loss on an in-lap (and traffic, if any)
    pitted: bool          # True if the car pits at the end of this lap
    held_up: float = 0.0  # s lost to traffic on this lap (incl. overtaking cost)
    overtakes: int = 0    # cars passed on track on this lap
    position: int = 0     # race position at the end of this lap (0 = n/a)


@dataclass
class RaceResult:
    total_time: float
    pit_stops: int
    laps: list[LapRecord] = field(default_factory=list)   # filled only if recorded
    lap_times: list[float] = field(default_factory=list)  # always filled (fast path)
    pit_flags: list[bool] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Layer 1: one car in clean air
# ---------------------------------------------------------------------------
def cliff_penalty(model: TireModel, tire_age: int) -> float:
    """Quadratic penalty once a tire is used beyond its useful life."""
    over = tire_age - model.cliff_lap
    return model.cliff_rate * over * over if over > 0 else 0.0


def simulate_race(
    strategy: Strategy,
    cfg: RaceConfig,
    record_laps: bool = False,
    pace_offset: float = 0.0,
) -> RaceResult:
    """Simulate one car's race in clean air (no other cars).

    ``pace_offset`` makes the whole car faster (negative) or slower (positive)
    per lap -- used for rivals. The strategy must already be valid (stint
    lengths summing to the race distance); the GA guarantees this.
    """
    if sum(s.laps for s in strategy) != cfg.total_laps:
        raise ValueError(
            f"Strategy covers {sum(s.laps for s in strategy)} laps, "
            f"race is {cfg.total_laps}"
        )

    start_fuel = cfg.start_fuel_kg
    total_time = 0.0
    lap_index = 0                       # 0-based lap counter for the whole race
    records: list[LapRecord] = []
    lap_times: list[float] = []
    pit_flags: list[bool] = []
    last_stint = len(strategy) - 1

    for stint_idx, stint in enumerate(strategy):
        model = cfg.tire_models[stint.compound]
        wear = 0.0                      # fresh set of tires -> no wear yet

        for age in range(stint.laps):
            # Fuel at the start of this lap (fixed burn rate).
            fuel_kg = max(start_fuel - lap_index * cfg.fuel_per_lap_kg, 0.0)
            fuel_fraction = fuel_kg / start_fuel if start_fuel > 0 else 0.0

            lap_time = (
                cfg.base_lap_time
                + pace_offset
                + model.pace_offset
                + wear
                + cliff_penalty(model, age)
                + fuel_kg * cfg.fuel_time_per_kg
                - cfg.track_evolution * lap_index
            )
            if lap_index == 0:
                lap_time += cfg.start_penalty
            if cfg.use_warmup and age == 0 and stint_idx > 0:
                lap_time += model.warmup_penalty       # cold tires on the out-lap

            # Pit at the end of the last lap of every stint except the final one.
            pitted = age == stint.laps - 1 and stint_idx < last_stint
            if pitted:
                lap_time += cfg.pit_loss

            total_time += lap_time
            lap_times.append(lap_time)
            pit_flags.append(pitted)

            # Tires wear a little faster while the car is heavy with fuel.
            wear += model.wear_rate * (1.0 + cfg.fuel_wear_factor * fuel_fraction)

            if record_laps:
                records.append(
                    LapRecord(lap_index + 1, stint_idx, stint.compound, age,
                              fuel_kg, lap_time, pitted)
                )
            lap_index += 1

    return RaceResult(total_time, len(strategy) - 1, records, lap_times, pit_flags)


# ---------------------------------------------------------------------------
# Layer 2: the whole field, with traffic
# ---------------------------------------------------------------------------
@dataclass
class CarResult:
    name: str
    strategy: Strategy
    pace_offset: float
    grid_position: int
    is_us: bool
    start_offset: float          # s behind the leader when crossing the start line
    result: RaceResult           # lap times include traffic; total includes start_offset
    finish_position: int = 0

    @property
    def time_in_traffic(self) -> float:
        return sum(l.held_up for l in self.result.laps)


@dataclass
class FieldResult:
    cars: list[CarResult]        # index 0 is always our car

    @property
    def us(self) -> CarResult:
        return self.cars[0]

    def classification(self) -> list[CarResult]:
        return sorted(self.cars, key=lambda c: c.finish_position)


class FieldSimulator:
    """Simulates our car against the rivals in ``cfg.traffic``.

    Rival free-air laps never change, so they are computed once here and
    reused for every strategy the GA evaluates.
    """

    def __init__(self, cfg: RaceConfig) -> None:
        self.cfg = cfg
        tc = cfg.traffic
        self.rivals = list(tc.rivals)
        self.rival_strategies = [rival_strategy(r, cfg) for r in self.rivals]
        self.rival_free = [
            simulate_race(s, cfg, record_laps=True, pace_offset=r.pace_offset)
            for r, s in zip(self.rivals, self.rival_strategies)
        ]
        # Grid: rivals in listed order, our car inserted at our_grid_position.
        slots = list(range(1, len(self.rivals) + 1))       # car indices (0 = us)
        slots.insert(tc.our_grid_position - 1, 0)
        self.grid = {car: pos + 1 for pos, car in enumerate(slots)}

    def run(self, strategy: Strategy, record: bool = True) -> FieldResult:
        """Race our ``strategy`` against the field.

        ``record=False`` is the fast path used as the GA fitness: it skips
        building per-lap records (totals and positions are still computed).
        """
        cfg, tc = self.cfg, self.cfg.traffic
        free = [simulate_race(strategy, cfg, record_laps=record)] + self.rival_free
        n = len(free)
        times = [f.lap_times for f in free]
        pits = [f.pit_flags for f in free]
        start = [tc.grid_gap * (self.grid[i] - 1) for i in range(n)]
        cum = list(start)                                    # race time at the line
        laps_out: list[list[LapRecord]] = [[] for _ in range(n)]

        for k in range(cfg.total_laps):
            # Cars are handled in the order they started this lap. Each car is
            # compared with the cars ahead of it, which are already resolved.
            order = sorted(range(n), key=cum.__getitem__)
            ahead: list[tuple[float, bool, float]] = []      # (line time, pitting, free on-track time)
            new_cum = [0.0] * n
            held = [0.0] * n
            passes = [0] * n

            for i in order:
                pitting = pits[i][k]
                on_track = times[i][k] - (cfg.pit_loss if pitting else 0.0)
                t_free = cum[i] + on_track
                t = t_free
                for t_j, j_pitting, j_on_track in reversed(ahead):   # nearest car first
                    if j_pitting or t > t_j + tc.min_gap:
                        continue                                    # no fight with this car
                    if j_on_track - on_track >= tc.overtake_threshold:
                        t += tc.overtake_cost                       # clean pass
                        passes[i] += 1
                    else:
                        t = t_j + tc.min_gap                        # stuck behind
                ahead.append((t, pitting, on_track))
                held[i] = t - t_free
                new_cum[i] = t + (cfg.pit_loss if pitting else 0.0)

            if record:
                ranked = sorted(range(n), key=new_cum.__getitem__)
                positions = {car: p + 1 for p, car in enumerate(ranked)}
                for i in range(n):
                    laps_out[i].append(replace(
                        free[i].laps[k], lap_time=new_cum[i] - cum[i], held_up=held[i],
                        overtakes=passes[i], position=positions[i],
                    ))
            cum = new_cum

        final = {car: p + 1 for p, car in enumerate(sorted(range(n), key=cum.__getitem__))}
        names = [tc.our_name] + [r.name for r in self.rivals]
        strategies = [strategy] + self.rival_strategies
        paces = [0.0] + [r.pace_offset for r in self.rivals]
        cars = [
            CarResult(
                name=names[i], strategy=strategies[i], pace_offset=paces[i],
                grid_position=self.grid[i], is_us=(i == 0), start_offset=start[i],
                result=RaceResult(cum[i], len(strategies[i]) - 1, laps_out[i]),
                finish_position=final[i],
            )
            for i in range(n)
        ]
        return FieldResult(cars)


# ---------------------------------------------------------------------------
# Fitness
# ---------------------------------------------------------------------------
def make_fitness(cfg: RaceConfig) -> Callable[[Strategy], float]:
    """Return the fitness function: our total race time in seconds (lower = better).

    With traffic on, this is our time in the full multi-car race; otherwise
    it is the clean-air single-car time.
    """
    if cfg.traffic.enabled:
        sim = FieldSimulator(cfg)
        return lambda s: sim.run(s, record=False).us.result.total_time
    return lambda s: simulate_race(s, cfg).total_time


def race_time(strategy: Strategy, cfg: RaceConfig) -> float:
    """Convenience one-off fitness call (builds a fresh simulator each time)."""
    return make_fitness(cfg)(strategy)
