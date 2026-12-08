"""
simulator.py -- lap-by-lap race simulator (the fitness function)
================================================================

This module knows nothing about genetic algorithms. It has three parts:

1. ``CarState`` -- the physics of ONE car: given its tyre set, fuel and lap
   number, how long does the next lap take? Every other part uses it, so the
   lap-time model lives in exactly one place.

2. ``simulate_race`` -- one car in clean air following a fixed plan.

3. ``FieldSimulator`` -- the whole field. Rivals' free-air laps are computed
   once; then the race is replayed lap by lap in track order with the
   traffic rules (being held up, overtaking). Undercuts and "pitting into
   traffic" come from this. In *reactive* mode our car is driven lap by lap
   by ``PlanFollower``, which can bring a planned stop forward when its pit
   rules (a ``Policy``) fire.

The GA only ever calls the function returned by ``make_fitness(cfg)``: our
car's total race time (lower is better).

Free-air lap-time model (see config.py and calibration.py):

    lap_time = base_lap_time + car_pace_offset
             + pace_offset[compound]
             + wear                                   (accumulated, see below)
             + curvature[compound] * age^2            (non-linear wear)
             + cliff_rate * max(0, age - cliff_lap)^2
             + fuel_kg * fuel_time_per_kg
             + start_penalty                          (lap 1 only)
             + warmup_penalty[compound]               (out-lap on a new set)
             - track_evolution * lap_index
             + pit_loss                               (only on an in-lap)

    at the start of a stint:  wear = wear_rate * set_age   (used sets start worn)
    after each lap:           wear += wear_rate * (1 + fuel_wear_factor * fuel_fraction)

``age`` is the number of laps the current set has already completed
(including laps from before the race for a used set).

Background: writing a lap time as a base time plus separate losses (compound,
tyre wear, fuel, pit stop) is the fitness model in Bonomi et al. (2023),
Eq. 1, which they take from the Royal Academy of Engineering's "Formula One
Race Strategy" (2010). This project adds terms for traffic, warm-up, the
standing start and track evolution.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable

from f1strategy.config import Compound, RaceConfig, TireModel
from f1strategy.core.strategy import Policy, Stint, Strategy, pit_laps, rival_strategy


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
    note: str = ""        # e.g. "cover" / "undercut" when a pit rule fired


@dataclass
class RaceResult:
    total_time: float
    pit_stops: int
    laps: list[LapRecord] = field(default_factory=list)   # filled only if recorded
    lap_times: list[float] = field(default_factory=list)  # always filled (fast path)
    pit_flags: list[bool] = field(default_factory=list)
    pit_times: list[float] = field(default_factory=list)  # pit loss added on each lap (0 if no stop)


# ---------------------------------------------------------------------------
# Part 1: the physics of one car
# ---------------------------------------------------------------------------
def cliff_penalty(model: TireModel, tire_age: int) -> float:
    """Quadratic penalty once a tire is used beyond its useful life."""
    over = tire_age - model.cliff_lap
    return model.cliff_rate * over * over if over > 0 else 0.0


class CarState:
    """One car's tyres, fuel and lap counter. Call ``lap_time`` then ``finish_lap``."""

    def __init__(self, cfg: RaceConfig, pace_offset: float = 0.0,
                 wear_delta: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> None:
        self.cfg = cfg
        self.pace_offset = pace_offset
        self.wear_delta = dict(zip((Compound.SOFT, Compound.MEDIUM, Compound.HARD), wear_delta))
        self.start_fuel = cfg.start_fuel_kg
        self.lap_index = 0            # 0-based lap counter for the whole race
        self.stint_index = -1
        self.compound: Compound | None = None
        self.model: TireModel | None = None
        self.rate = 0.0               # this car's wear rate on the current compound
        self.age = 0
        self.wear = 0.0
        self.out_lap = False

    def fit_set(self, stint: Stint) -> None:
        """Bolt on the set for ``stint`` (a used set starts with its existing wear)."""
        self.stint_index += 1
        self.compound = stint.compound
        self.model = self.cfg.tire_models[stint.compound]
        self.rate = self.model.wear_rate + self.wear_delta[stint.compound]
        self.age = stint.age
        self.wear = self.rate * stint.age
        self.out_lap = self.stint_index > 0          # first lap after a pit stop

    @property
    def fuel_kg(self) -> float:
        """Fuel at the start of the current lap (fixed burn rate)."""
        return max(self.start_fuel - self.lap_index * self.cfg.fuel_per_lap_kg, 0.0)

    def lap_time(self) -> float:
        """Free-air time of the current lap (no pit loss, no traffic)."""
        cfg, m = self.cfg, self.model
        t = (
            cfg.base_lap_time
            + self.pace_offset
            + m.pace_offset
            + self.wear
            + m.curvature * self.age * self.age
            + cliff_penalty(m, self.age)
            + self.fuel_kg * cfg.fuel_time_per_kg
            - cfg.track_evolution * self.lap_index
        )
        if self.lap_index == 0:
            t += cfg.start_penalty                   # standing start
        if cfg.use_warmup and self.out_lap:
            t += m.warmup_penalty                    # cold tyres on the out-lap
        if cfg.lap_offsets:
            t += cfg.lap_offsets[self.lap_index]     # e.g. track temperature on this lap
        return t

    def record(self, lap_time: float, pitted: bool) -> LapRecord:
        return LapRecord(self.lap_index + 1, self.stint_index, self.compound, self.age,
                         self.fuel_kg, lap_time, pitted)

    def finish_lap(self) -> None:
        """Advance one lap: tyres wear (faster while heavy with fuel), fuel burns."""
        fuel_fraction = self.fuel_kg / self.start_fuel if self.start_fuel > 0 else 0.0
        self.wear += self.rate * (1.0 + self.cfg.fuel_wear_factor * fuel_fraction)
        self.age += 1
        self.lap_index += 1
        self.out_lap = False


# ---------------------------------------------------------------------------
# Part 2: one car in clean air, fixed plan
# ---------------------------------------------------------------------------
def simulate_race(
    strategy: Strategy,
    cfg: RaceConfig,
    record_laps: bool = False,
    pace_offset: float = 0.0,
    wear_delta: tuple[float, float, float] = (0.0, 0.0, 0.0),
    pit_losses: tuple[float, ...] = (),
) -> RaceResult:
    """Simulate one car's race in clean air (no other cars).

    ``pace_offset`` makes the whole car faster (negative) or slower (positive)
    per lap; ``wear_delta`` changes its wear rate per compound; ``pit_losses``
    gives each stop its own cost (default: ``cfg.pit_loss``) -- used for real
    rivals. The strategy must cover the race distance.
    """

    # Reflection: switching from the hand-picked Bahrain numbers to a tire model
    # fitted to real races made the simulator fit real life much better. The
    # goal of the simulator is to get as close to real life as possible, so the
    # GA optimizes something meaningful, and the best way to do that is to add
    # as much real data as possible that benefits the simulator.
    if sum(s.laps for s in strategy) != cfg.total_laps:
        raise ValueError(
            f"Strategy covers {sum(s.laps for s in strategy)} laps, "
            f"race is {cfg.total_laps}"
        )

    car = CarState(cfg, pace_offset, wear_delta)
    total_time = 0.0
    records: list[LapRecord] = []
    lap_times: list[float] = []
    pit_flags: list[bool] = []
    pit_times: list[float] = []
    last_stint = len(strategy) - 1

    for stint_idx, stint in enumerate(strategy):
        car.fit_set(stint)
        for k in range(stint.laps):
            lap_time = car.lap_time()
            # Pit at the end of the last lap of every stint except the final one.
            pitted = k == stint.laps - 1 and stint_idx < last_stint
            loss = 0.0
            if pitted:
                loss = pit_losses[stint_idx] if stint_idx < len(pit_losses) else cfg.pit_loss
                lap_time += loss
            total_time += lap_time
            lap_times.append(lap_time)
            pit_flags.append(pitted)
            pit_times.append(loss)
            if record_laps:
                records.append(car.record(lap_time, pitted))
            car.finish_lap()

    return RaceResult(total_time, len(strategy) - 1, records, lap_times, pit_flags, pit_times)


# ---------------------------------------------------------------------------
# Part 3: the whole field, with traffic (and optional pit rules)
# ---------------------------------------------------------------------------
class PlanFollower:
    """Drives OUR car lap by lap: follows the plan, but lets the Policy pit early.

    The decision for lap ``L`` is taken at the start of the lap, using only
    what happened up to the end of lap ``L - 1`` (who pitted, whether we were
    stuck), as a real pit wall would.
    """

    def __init__(self, strategy: Strategy, policy: Policy, cfg: RaceConfig) -> None:
        self.plan = strategy
        self.policy = policy
        self.cfg = cfg
        self.car = CarState(cfg)
        self.car.fit_set(strategy[0])
        self.stops = pit_laps(strategy)    # planned in-laps
        self.next_stop = 0
        self.last_stop_lap = 0
        self.stuck_laps = 0                # consecutive laps held up behind a car
        self.pit_laps_driven: list[int] = []
        self.records: list[LapRecord] = []
        self.reactions: list[tuple[int, str]] = []

    def _decide(self, lap: int, rival_behind_pitted: bool) -> str | None:
        """Return why we pit at the end of ``lap`` ("plan", "cover", "undercut") or None."""
        if self.next_stop >= len(self.stops):
            return None
        planned = self.stops[self.next_stop]
        if lap >= planned:
            return "plan"
        if lap < self.last_stop_lap + self.cfg.min_stint:
            return None                    # never make a stint shorter than allowed
        to_go = planned - lap
        p = self.policy
        if p.cover_window and to_go <= p.cover_window and rival_behind_pitted:
            return "cover"
        if p.undercut_window and to_go <= p.undercut_window and self.stuck_laps >= p.undercut_patience:
            return "undercut"
        return None

    def drive_lap(self, lap: int, rival_behind_pitted: bool) -> tuple[float, bool]:
        reason = self._decide(lap, rival_behind_pitted)
        pit = reason is not None
        t = self.car.lap_time() + (self.cfg.pit_loss if pit else 0.0)
        rec = self.car.record(t, pit)
        if reason in ("cover", "undercut"):
            rec.note = reason
            self.reactions.append((lap, reason))
        self.records.append(rec)
        self.car.finish_lap()
        if pit:
            self.pit_laps_driven.append(lap)
            self.last_stop_lap = lap
            self.next_stop += 1
            self.car.fit_set(self.plan[self.next_stop])
        return t, pit

    def after_traffic(self, held_up: float) -> None:
        self.stuck_laps = self.stuck_laps + 1 if held_up > 0.05 else 0

    def driven_strategy(self) -> Strategy:
        """The stints actually driven (pit laps may differ from the plan)."""
        bounds = [0, *self.pit_laps_driven, self.cfg.total_laps]
        return [replace(s, laps=bounds[i + 1] - bounds[i]) for i, s in enumerate(self.plan)]


@dataclass
class CarResult:
    name: str
    strategy: Strategy           # the stints actually driven
    pace_offset: float
    grid_position: int
    is_us: bool
    start_offset: float          # s behind the leader when crossing the start line
    result: RaceResult           # lap times include traffic; total includes start_offset
    finish_position: int = 0
    planned: Strategy | None = None                          # our plan (reactive mode)
    reactions: list[tuple[int, str]] = field(default_factory=list)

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
            simulate_race(s, cfg, record_laps=True, pace_offset=r.pace_offset,
                          wear_delta=r.wear_delta, pit_losses=r.pit_losses)
            for r, s in zip(self.rivals, self.rival_strategies)
        ]
        # Grid: rivals in listed order, our car inserted at our_grid_position.
        slots = list(range(1, len(self.rivals) + 1))       # car indices (0 = us)
        slots.insert(tc.our_grid_position - 1, 0)
        self.grid = {car: pos + 1 for pos, car in enumerate(slots)}

    def run(self, strategy: Strategy, record: bool = True, policy: Policy | None = None) -> FieldResult:
        """Race our ``strategy`` (and pit rules, if any) against the field.

        ``record=False`` is the fast path used as the GA fitness: it skips
        building per-lap records (totals and positions are still computed).
        """
        cfg, tc = self.cfg, self.cfg.traffic
        reactive = cfg.reactive and policy is not None and policy.active
        if reactive:
            driver = PlanFollower(strategy, policy, cfg)
            our_times: list[float] = []
            our_pits: list[bool] = []
            our_pit_times: list[float] = []
            our_records = driver.records
        else:
            free0 = simulate_race(strategy, cfg, record_laps=record, pit_losses=cfg.our_pit_losses)
            our_times, our_pits, our_records = free0.lap_times, free0.pit_flags, free0.laps
            our_pit_times = free0.pit_times

        times = [our_times] + [f.lap_times for f in self.rival_free]
        pits = [our_pits] + [f.pit_flags for f in self.rival_free]
        pit_cost = [our_pit_times] + [f.pit_times for f in self.rival_free]
        n = len(times)
        if tc.start_offsets and tc.our_start_offset is not None:
            start = [tc.our_start_offset, *tc.start_offsets]     # real lap-1 order and gaps
        else:
            start = [tc.grid_gap * (self.grid[i] - 1) for i in range(n)]
        cum = list(start)                                    # race time at the line
        prev_cum = list(start)                               # ... one lap earlier
        pressure = [0.0] * n                                 # built-up advantage while stuck
        laps_out: list[list[LapRecord]] = [[] for _ in range(n)]
        lap_hist: list[list[float]] = [[] for _ in range(n)]   # lap times with traffic

        for k in range(cfg.total_laps):
            if reactive:
                # Did a rival that was close behind us pit at the end of the last lap?
                behind_pitted = k > 0 and any(
                    pits[j][k - 1] and 0.0 < prev_cum[j] - prev_cum[0] <= policy.cover_gap
                    for j in range(1, n)
                )
                t, p = driver.drive_lap(k + 1, behind_pitted)
                our_times.append(t)
                our_pits.append(p)
                our_pit_times.append(cfg.pit_loss if p else 0.0)

            # Cars are handled in the order they started this lap. Each car is
            # compared with the cars ahead of it, which are already resolved.
            order = sorted(range(n), key=cum.__getitem__)
            ahead: list[tuple[float, bool, float]] = []      # (line time, pitting, free on-track time)
            new_cum = [0.0] * n
            held = [0.0] * n
            passes = [0] * n

            no_traffic = k == 0 and not tc.lap1_traffic
            for i in order:
                pitting = pits[i][k]
                on_track = times[i][k] - pit_cost[i][k]
                t_free = cum[i] + on_track
                t = t_free
                for t_j, j_pitting, j_on_track in (() if no_traffic else reversed(ahead)):   # nearest car first
                    if j_pitting or t > t_j + tc.min_gap:
                        continue                                    # no fight with this car
                    advantage = j_on_track - on_track
                    if tc.pressure_passing:
                        advantage += pressure[i]                    # laps of pressure so far
                    if advantage >= tc.overtake_threshold:
                        t += tc.overtake_cost                       # clean pass
                        if tc.pressure_passing:
                            # A pass built up over several laps can come with a
                            # small per-lap advantage; the passer still ends up
                            # (just) ahead of the car it passed, never behind it.
                            t = min(t, t_j - 0.05)
                        passes[i] += 1
                        pressure[i] = 0.0
                    else:
                        t = t_j + tc.min_gap                        # stuck behind
                        if tc.pressure_passing:
                            pressure[i] = max(advantage, 0.0)       # keeps building up
                if tc.pressure_passing and pressure[i] > 0.0:
                    # Pressure survives while we stay within attacking range
                    # of the car ahead; it is lost once we drop further back.
                    gap = min((t - t_j for t_j, j_pitting, _ in ahead if not j_pitting and t_j <= t),
                              default=float("inf"))
                    if gap > tc.pressure_range:
                        pressure[i] = 0.0
                ahead.append((t, pitting, on_track))
                held[i] = t - t_free
                new_cum[i] = t + pit_cost[i][k]
                lap_hist[i].append(new_cum[i] - cum[i])

            if reactive:
                driver.after_traffic(held[0])
            if record:
                ranked = sorted(range(n), key=new_cum.__getitem__)
                positions = {car: p + 1 for p, car in enumerate(ranked)}
                for i in range(n):
                    base = our_records[k] if i == 0 else self.rival_free[i - 1].laps[k]
                    laps_out[i].append(replace(
                        base, lap_time=new_cum[i] - cum[i], held_up=held[i],
                        overtakes=passes[i], position=positions[i],
                    ))
            prev_cum, cum = cum, new_cum

        final = {car: p + 1 for p, car in enumerate(sorted(range(n), key=cum.__getitem__))}
        names = [tc.our_name] + [r.name for r in self.rivals]
        ours = driver.driven_strategy() if reactive else strategy
        strategies = [ours] + self.rival_strategies
        paces = [0.0] + [r.pace_offset for r in self.rivals]
        cars = [
            CarResult(
                name=names[i], strategy=strategies[i], pace_offset=paces[i],
                grid_position=self.grid[i], is_us=(i == 0), start_offset=start[i],
                result=RaceResult(cum[i], len(strategies[i]) - 1, laps_out[i], lap_hist[i]),
                finish_position=final[i],
            )
            for i in range(n)
        ]
        if reactive:
            cars[0].planned = strategy
            cars[0].reactions = driver.reactions
        return FieldResult(cars)


# ---------------------------------------------------------------------------
# Fitness
# ---------------------------------------------------------------------------
Fitness = Callable[..., float]


def make_fitness(cfg: RaceConfig) -> Fitness:
    """Return the fitness function ``f(strategy, policy=None) -> race time (s)``.

    With traffic on, this is our time in the full multi-car race (the policy
    only matters in reactive mode); otherwise the clean-air single-car time.
    """
    if cfg.traffic.enabled:
        sim = FieldSimulator(cfg)
        return lambda s, p=None: sim.run(s, record=False, policy=p).us.result.total_time
    return lambda s, p=None: simulate_race(s, cfg).total_time


def race_time(strategy: Strategy, cfg: RaceConfig) -> float:
    """Convenience one-off fitness call (builds a fresh simulator each time)."""
    return make_fitness(cfg)(strategy)
