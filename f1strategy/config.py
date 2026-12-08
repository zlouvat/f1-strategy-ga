"""
config.py -- every tunable parameter in one place
=================================================

This module holds the *data* that defines an experiment:

* ``Compound``      -- the three dry tire compounds (Soft / Medium / Hard).
* ``TireModel``     -- the degradation parameters for one compound.
* ``RaceConfig``    -- the track/race: distance, base lap time, pit loss,
                       fuel model, and the strategy rules (constraints).
* ``GAConfig``      -- the genetic-algorithm hyper-parameters.

Nothing in here *does* anything; the simulator, the representation and the GA
all read their settings from these dataclasses. To try a different track or a
different tire behaviour, change the defaults below (or build the dataclasses
yourself in ``run_synthetic.py``) -- no other file needs to be touched.

Modelling assumptions (simplified, dry race, single car, no traffic)
-------------------------------------------------------------------
lap_time = base_lap_time
         + car pace offset              (rivals can be faster/slower cars)
         + compound pace offset         (Medium/Hard are slower when new)
         + accumulated tire wear        (grows every lap the set is used)
         + "cliff" penalty              (quadratic, once the set is past its life)
         + fuel-weight penalty          (car gets lighter as fuel burns)
         + start penalty                (lap 1 only: standing start)
         + tire warm-up penalty         (out-lap on a new set)
         - track evolution              (track gets grippier every lap)
         + pit loss                     (only on the lap the car pits)
         + time lost in traffic         (multi-car race only, see TrafficConfig)

* Soft tires are the fastest when new but wear the fastest and fall off the
  "cliff" earliest. Hards are the slowest but most durable. Medium is between.
* Wear per lap is slightly larger when the car is heavy with fuel
  (``fuel_wear_factor``) -- this gives the start-of-race stint a different
  character from the end-of-race stint, so stint order matters a little.
* Fuel load is fixed (not evolved): the car starts with exactly enough fuel
  for the race and burns a constant amount per lap.
* A pit stop costs a fixed ``pit_loss`` seconds (pit-lane drive-through plus
  the stationary time). New tires are assumed to be at full grip immediately
  (no warm-up lap).
* Our car races a field of rivals with fixed strategies (``TrafficConfig``).
  Being stuck behind a slower car costs time; passing needs a clear pace
  advantage. Set ``traffic.enabled = False`` for the original single-car race.
* No safety cars, weather, or driver variance -- the simulation is fully
  deterministic, so a strategy always gets the same race time.

The race-level numbers (distance, lap time, pit loss, fuel load) follow the
real Bahrain Grand Prix. The tire-degradation numbers are not official data;
they are chosen to be believable and to make one-, two- and three-stop
strategies genuinely competitive with each other.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

from f1strategy.paths import CACHE_DIR


# ---------------------------------------------------------------------------
# Tire compounds
# ---------------------------------------------------------------------------
class Compound(Enum):
    """The three dry-weather compounds. The value is a one-letter code."""

    SOFT = "S"
    MEDIUM = "M"
    HARD = "H"

    def __str__(self) -> str:  # "Soft", "Medium", "Hard"
        return self.name.capitalize()


@dataclass(frozen=True)
class TireModel:
    """Degradation parameters for one compound.

    Attributes:
        pace_offset: Seconds per lap slower than a *new* Soft (Soft = 0.0).
        wear_rate:   Seconds of lap time lost per lap of use (linear wear).
        cliff_lap:   Tire age (in laps) after which grip drops off sharply.
        cliff_rate:  Extra penalty = cliff_rate * (age - cliff_lap)^2 seconds.
        warmup_penalty: Extra seconds on the out-lap after a pit stop, while
                     the new set comes up to temperature (harder = slower).
        curvature:   Non-linear wear, ``curvature * age^2`` seconds. The
                     real-data calibration measures it; the synthetic race
                     uses 0 (purely linear wear until the cliff).
    """

    pace_offset: float
    wear_rate: float
    cliff_lap: int
    cliff_rate: float
    warmup_penalty: float = 0.0
    curvature: float = 0.0


# Edit these to change how the tires behave. Softs: quick but short-lived.
# (At Bahrain, Pirelli usually brings its hardest compounds: C1 = Hard,
# C2 = Medium, C3 = Soft. The numbers below are illustrative, not Pirelli data.)
DEFAULT_TIRE_MODELS: dict[Compound, TireModel] = {
    Compound.SOFT: TireModel(pace_offset=0.00, wear_rate=0.100, cliff_lap=16, cliff_rate=0.12, warmup_penalty=0.4),
    Compound.MEDIUM: TireModel(pace_offset=0.60, wear_rate=0.060, cliff_lap=27, cliff_rate=0.08, warmup_penalty=0.7),
    Compound.HARD: TireModel(pace_offset=1.10, wear_rate=0.035, cliff_lap=40, cliff_rate=0.05, warmup_penalty=1.1),
}


# ---------------------------------------------------------------------------
# The other cars (multi-car race with traffic)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RivalCar:
    """One opponent with a fixed strategy.

    Attributes:
        name:          Display name (fictional teams, or real driver codes).
        pace_offset:   Seconds per lap slower than our car (negative = faster).
        plan:          Compound for each stint, e.g. "SHS" = Soft, Hard, Soft.
        pit_fractions: When each stop happens, as a fraction of race distance
                       (one per stop), so the plan scales with ``total_laps``.
        stint_laps:    Exact stint lengths instead of ``pit_fractions`` (used
                       for real drivers, whose actual stints are known).
        start_ages:    Tyre age of each stint's set at the start (0 = new set).
        pit_losses:    Seconds each of this car's stops cost (real races: the
                       measured loss of each real stop). Empty = ``pit_loss``.
        wear_delta:    Extra wear rate (s/lap per lap) on Soft, Medium, Hard
                       for this car, relative to our car (team-specific wear).
    """

    name: str
    pace_offset: float
    plan: str
    pit_fractions: tuple[float, ...] = ()
    stint_laps: tuple[int, ...] = ()
    start_ages: tuple[int, ...] = ()
    pit_losses: tuple[float, ...] = ()
    wear_delta: tuple[float, float, float] = (0.0, 0.0, 0.0)


# A plausible Bahrain field: a mix of 1- and 2-stop plans, listed in grid
# order (fastest cars at the front). Our car slots in at ``our_grid_position``.
DEFAULT_RIVALS: tuple[RivalCar, ...] = (
    RivalCar("Aurora", -0.35, "SHS", (0.30, 0.68)),
    RivalCar("Bolt", -0.20, "SHH", (0.28, 0.62)),
    RivalCar("Cobalt", -0.10, "MSS", (0.36, 0.68)),
    RivalCar("Dune", 0.05, "MH", (0.45,)),
    RivalCar("Ember", 0.15, "SMM", (0.33, 0.66)),
    RivalCar("Falcon", 0.25, "SH", (0.33,)),
    RivalCar("Granite", 0.40, "SMS", (0.30, 0.65)),
    RivalCar("Halo", 0.55, "HS", (0.62,)),
    RivalCar("Ion", 0.70, "MHS", (0.30, 0.70)),
)


@dataclass
class TrafficConfig:
    """Settings for racing against other cars.

    Traffic model (resolved once per lap, in track order):
      * A car that would cross the line less than ``min_gap`` seconds behind
        the car ahead has caught it.
      * If its pace advantage on this lap (difference in free-air lap times)
        is at least ``overtake_threshold`` it passes, losing ``overtake_cost``.
      * Otherwise it is stuck: it crosses the line ``min_gap`` behind.
      * Cars on their in-lap are heading into the pit lane, so they never
        block anyone.
    Undercuts, overcuts and "pitting into traffic" all emerge from these rules.
    """

    enabled: bool = True
    rivals: tuple[RivalCar, ...] = DEFAULT_RIVALS
    our_name: str = "You (GA)"
    our_grid_position: int = 4        # 1 = pole position
    grid_gap: float = 0.25            # s between grid slots crossing the start line
    min_gap: float = 0.5              # s; how close a car can follow without passing
    overtake_threshold: float = 0.5   # s/lap pace advantage needed to pass (DRS helps)
    overtake_cost: float = 0.4        # s the passing car loses on that lap
    # Real-race mode: start each car with its own time offset (instead of
    # grid_gap per slot) and skip traffic on lap 1, so that the simulated
    # order and gaps after lap 1 are exactly the real ones.
    start_offsets: tuple[float, ...] = ()       # one per rival, same order as ``rivals``
    our_start_offset: float | None = None
    lap1_traffic: bool = True
    # Pressure passing: a car stuck behind another adds up its pace advantage
    # lap after lap and passes once the total reaches ``overtake_threshold``
    # (then measured in seconds, not s/lap). So a slightly faster car gets by
    # after a few laps of DRS pressure instead of never. Used for real races.
    # The pressure is kept while the car stays within ``pressure_range`` s of
    # the car ahead and lost once it drops further back.
    pressure_passing: bool = False
    pressure_range: float = 1.5


# ---------------------------------------------------------------------------
# Race / track configuration
# ---------------------------------------------------------------------------
@dataclass
class RaceConfig:
    """Everything about the race itself, plus the legal-strategy rules."""

    # --- Track & race ---------------------------------------------------
    # Defaults model the Bahrain Grand Prix (Bahrain International Circuit,
    # Sakhir): 57 laps of 5.412 km. Race fastest laps there are ~1:32-1:33,
    # and a stop costs roughly 22-24 s. Bahrain's abrasive surface makes it a
    # high-degradation track, so two-stop races are common.
    track_name: str = "Bahrain International Circuit"
    track_length_km: float = 5.412    # informational (used in reports)
    total_laps: int = 57              # race distance in laps
    base_lap_time: float = 91.8       # s, empty-tank lap on a perfect new Soft
    pit_loss: float = 23.0            # s lost for every pit stop
    tire_models: dict[Compound, TireModel] = field(
        default_factory=lambda: dict(DEFAULT_TIRE_MODELS)
    )

    # --- Fuel (fixed load, not evolved) ---------------------------------
    use_fuel: bool = True
    fuel_per_lap_kg: float = 1.85     # kg/lap -> ~105 kg at the start (max is 110)
    fuel_time_per_kg: float = 0.03    # s of lap time per kg carried (the ~0.03 s/kg
                                      # figure quoted in Bonomi et al. 2023, from the
                                      # Royal Academy of Engineering 2010)
    fuel_wear_factor: float = 0.30    # +30% tire wear with a full tank

    # --- Extra realism --------------------------------------------------
    start_penalty: float = 4.5        # s; lap 1 is slower (standing start + Turn 1 scramble)
    track_evolution: float = 0.012    # s/lap the track gets faster as rubber is laid down
    use_warmup: bool = True           # apply TireModel.warmup_penalty on out-laps
    # Real races: seconds added to every car's lap k (k = 0..N-1), e.g. the
    # measured effect of that lap's track temperature. Empty = none.
    lap_offsets: tuple[float, ...] = ()
    # Real races, model check only: the reference car's measured loss per stop.
    our_pit_losses: tuple[float, ...] = ()

    # --- Other cars -----------------------------------------------------
    traffic: TrafficConfig = field(default_factory=TrafficConfig)

    # --- Strategy rules (constraints enforced by the repair function) ---
    min_stint: int = 5                # shortest legal stint, in laps
    max_stint: int = 45               # longest legal stint, in laps
    max_pit_stops: int = 3            # i.e. at most 4 stints
    require_two_compounds: bool = True  # F1 rule: use >= 2 dry compounds
    # Compounds the GA may choose from. The real-data runner restricts this
    # to the compounds it could calibrate from the race (see calibration.py).
    compounds: tuple[Compound, ...] = tuple(Compound)
    # Tyre sets available for the race, as (compound, age in laps) pairs.
    # None = unlimited new sets (synthetic mode). With an inventory, each
    # stint needs its own set and a used set starts at its real age.
    tyre_sets: tuple[tuple[Compound, int], ...] | None = None

    # --- Reactive strategy ------------------------------------------------
    # If True (and traffic is on), the GA also evolves pit *rules* (a
    # Policy, see strategy.py) that can bring a planned stop forward in
    # reaction to rivals: covering an undercut, or undercutting when stuck.
    reactive: bool = False

    # --- Derived values -------------------------------------------------
    @property
    def max_stints(self) -> int:
        return self.max_pit_stops + 1

    @property
    def start_fuel_kg(self) -> float:
        return self.total_laps * self.fuel_per_lap_kg if self.use_fuel else 0.0

    @property
    def stint_count_range(self) -> tuple[int, int]:
        """Smallest and largest number of stints that can be legal.

        The lower bound comes from ``max_stint`` (you need enough stints to
        cover the distance) and the two-compound rule (needs >= 2 stints).
        The upper bound comes from ``max_pit_stops`` and ``min_stint``.
        """
        low = math.ceil(self.total_laps / self.max_stint)
        if self.require_two_compounds:
            low = max(low, 2)
        high = min(self.max_stints, self.total_laps // self.min_stint)
        return low, high

    def validate(self) -> None:
        """Raise ``ValueError`` if no legal strategy could possibly exist."""
        if self.total_laps < 1:
            raise ValueError("total_laps must be positive")
        if not 1 <= self.min_stint <= self.max_stint:
            raise ValueError("need 1 <= min_stint <= max_stint")
        if self.max_stint < 2 * self.min_stint:
            # Guarantees that splitting a too-long stint never creates a
            # too-short one (keeps the repair function simple).
            raise ValueError("max_stint must be at least 2 * min_stint")
        low, high = self.stint_count_range
        if low > high:
            raise ValueError(
                f"No legal strategy exists: need at least {low} stints but at most "
                f"{high} are allowed. Relax min_stint/max_stint/max_pit_stops."
            )
        missing = set(Compound) - set(self.tire_models)
        if missing:
            raise ValueError(f"tire_models is missing compounds: {missing}")
        if not self.compounds:
            raise ValueError("compounds (the GA's allowed compounds) is empty")
        if self.require_two_compounds and len(set(self.compounds)) < 2:
            raise ValueError("the two-compound rule needs at least two allowed compounds")
        if self.tyre_sets is not None:
            usable = [c for c, _ in self.tyre_sets if c in self.compounds]
            if len(usable) < low:
                raise ValueError(f"only {len(usable)} usable tyre sets, but at least {low} stints are needed")
            if self.require_two_compounds and len(set(usable)) < 2:
                raise ValueError("the tyre inventory needs sets of at least two allowed compounds")
        if self.traffic.enabled:
            n_cars = len(self.traffic.rivals) + 1
            if not 1 <= self.traffic.our_grid_position <= n_cars:
                raise ValueError(f"our_grid_position must be between 1 and {n_cars}")


# ---------------------------------------------------------------------------
# Genetic-algorithm configuration
# ---------------------------------------------------------------------------
@dataclass
class GAConfig:
    """Hyper-parameters of the genetic algorithm."""

    population_size: int = 80
    generations: int = 200            # hard upper limit on generations
    tournament_size: int = 3          # bigger = stronger selection pressure
    crossover_rate: float = 0.9       # probability two parents are recombined
    mutation_rate: float = 0.5        # probability a child is mutated
    max_pit_shift: int = 5            # max laps a pit stop moves in one mutation
    elitism: int = 2                  # best N copied unchanged each generation
    patience: int = 40                # stop after N generations w/o improvement
    min_improvement: float = 1e-3     # s; smaller gains count as "no improvement"
    policy_mutation_share: float = 0.3  # share of mutations that edit the pit rules (reactive mode)
    seed: int | None = 42             # None = different run every time

    def validate(self) -> None:
        if self.population_size < 2:
            raise ValueError("population_size must be >= 2")
        if not 0 <= self.elitism < self.population_size:
            raise ValueError("elitism must be in [0, population_size)")
        if not 1 <= self.tournament_size <= self.population_size:
            raise ValueError("tournament_size must be in [1, population_size]")
        for name in ("crossover_rate", "mutation_rate"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")


# ---------------------------------------------------------------------------
# Real-race mode (FastF1 data + calibration), used by run_real_race.py
# ---------------------------------------------------------------------------
@dataclass
class RealRaceSettings:
    """Which real race to load, and how to turn its data into model parameters.

    Change ``year`` / ``event`` to study another race. ``event`` is anything
    ``fastf1.get_session`` accepts: a name ("Spanish Grand Prix", "Monza",
    "Italy") or a round number. Pick a *dry* race with few or no safety cars:
    the calibration ignores neutralised laps, but a race with many of them
    leaves little clean data.

    The calibration is explained in calibration.py; every number that is a
    *prior* (an assumption, not measured from this race) is marked below.
    """

    # --- Which race -----------------------------------------------------
    year: int = 2024
    event: str | int = "Spanish Grand Prix"
    session: str = "R"                     # "R" = the race itself
    cache_dir: str = str(CACHE_DIR)        # FastF1/OpenF1 downloads (see paths.py)

    # --- Comparison -----------------------------------------------------
    reference_driver: str | None = None    # whose car we simulate; None = race winner
    top_n: int = 5                         # real drivers to compare against

    # --- Calibration: what counts as data -------------------------------
    min_laps_per_compound: int = 30        # fewer clean laps -> compound not fitted
    outlier_sigma: float = 3.0             # drop laps with |residual| > this * robust std
    use_unfitted_compounds: bool = False   # let the GA use compounds nobody raced on (priors)

    # --- Calibration: priors / fallbacks (NOT measured) -----------------
    start_fuel_kg: float = 100.0           # prior: typical race start fuel load
    cliff_rate: float = 0.05               # prior: s/lap^2 penalty beyond the longest real stint
    progress_slope_bounds: tuple[float, float] = (-0.15, 0.0)  # plausible fuel+track s/lap
    prior_progress_slope: float = -0.06    # prior if the fitted slope is implausible
    fallback_pit_loss: float = 22.0        # prior if no clean pit stop can be measured
    fallback_start_penalty: float = 4.0    # prior if lap 1 cannot be measured
    pit_loss_override: float | None = None  # set to force a pit loss instead of measuring it

    # --- Tyre model shape (fitted; these only set the search) -----------
    fuel_wear_grid: tuple[float, ...] = tuple(round(0.1 * i, 1) for i in range(11))  # 0.0 .. 1.0
    fit_curvature: bool = True             # fit a non-linear (age^2) wear term per compound
    min_stops_for_warmup: int = 3          # stops per compound needed to measure its warm-up

    # --- Tyre sets ---------------------------------------------------------
    # The reference driver's race inventory = every set they actually used in
    # the race (at its real age) + enough NEW sets to reach these counts.
    # Prior: typical sets left on race day from Pirelli's 13-set allocation.
    new_sets: dict[str, int] = field(default_factory=lambda: {"SOFT": 1, "MEDIUM": 2, "HARD": 2})
    tyre_sets_override: str | None = None  # e.g. "S3 S0 M0 M0 H0" (compound letter + age)

    # --- The field (traffic) -------------------------------------------------
    use_traffic: bool = True               # race against the real field (False = clean air)
    dirty_air_gap: float = 1.5             # s; laps closer than this to the car ahead get a
                                           # fitted dirty-air term, so pace = free-air pace
    overtake_grid: tuple[float, ...] = tuple(round(0.25 * i, 2) for i in range(0, 21))  # 0 .. 5 s of pressure
    reactive: bool = True                  # evolve reactive pit rules (needs traffic)
