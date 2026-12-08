"""
calibration.py -- derive the simulator's parameters from real lap times
=======================================================================

Input: the normalised lap table from f1_data.py (one row per driver per lap).
Output: a ``Calibration`` object that can build a ``RaceConfig`` for the
simulator. Nothing here knows about the genetic algorithm. (How hard it is to
overtake is calibrated separately, in field.py, because it needs the whole
simulated field.)

Step 1 -- choose "clean" laps
-----------------------------
A lap time only tells us about tyres if nothing else disturbed it, so we drop:
  * lap 1 (standing start),
  * in-laps and out-laps (pit-lane time),
  * laps that were not fully green (yellow, safety car, VSC, red flag), and
    the lap right after a neutralisation (restart),
  * laps on wet or unknown compounds, laps with no time or tyre age,
  * laps slower than 107% of the fastest clean lap (traffic, mistakes),
  * after a first fit: outliers whose residual is more than
    ``outlier_sigma`` robust standard deviations from the model.

Step 2 -- fit one model to all clean laps (NumPy least squares)
---------------------------------------------------------------
    lap_time = a                                      intercept
             + driver_effect[driver]                  car + driver pace (reference driver = 0)
             + compound_offset[compound]              pace of a *new* set (reference compound = 0)
             + deg_rate[compound] * W(phi)            wear, fuel-weighted (see below)
             + curvature[compound] * tyre_age^2       non-linear wear
             + dirty_air * [within 1.5 s of a car]    time lost following another car
             + k * lap_number                         race progress (fuel burn + track grip)

Why these terms:
  * **Driver effects.** A Red Bull on Hards and a Williams on Softs differ
    mainly because of the car. Without a per-driver term, car speed would
    leak into the compound estimates.
  * **Dirty air.** Laps that crossed the line within ``dirty_air_gap`` of
    another car are slower (turbulent air, or simply stuck). A 0/1 term
    measures that cost, so the driver effects are *free-air* pace; the
    traffic simulation then adds the time lost behind other cars back in.
  * **One race-progress slope k.** Fuel burn and track rubbering-in both
    change linearly with lap number, so lap times alone cannot tell them
    apart. We fit their combined effect as one slope.
  * **Fuel-weighted wear W(phi).** A heavy car works its tyres harder. Each
    lap adds ``1 + phi * fuel_fraction`` "units" of wear instead of 1, where
    fuel_fraction goes from 1 (full tank) to 0 (empty). ``phi`` = 0 is plain
    linear wear. ``phi`` enters the model non-linearly, so we *profile* it:
    refit the model for phi = 0.0, 0.1, ..., 1.0 and keep the phi with the
    smallest squared error. Laps a used set did before the race (e.g. in
    qualifying, on low fuel) count as 1 unit each.
  * **Curvature.** Real tyres do not wear perfectly linearly. A positive
    ``curvature`` means the drop-off accelerates as the set ages. A negative
    fit would mean tyres get *faster* with age; that is not physical, so such
    a term is removed and the model refitted.

Step 3 -- pit loss, warm-up and start penalty
---------------------------------------------
  * **Pit loss** per stop = (real in-lap + real out-lap) - (model's prediction
    for those two laps without a stop). Using the model's prediction (instead
    of nearby laps) means a Hard's slower pace is not counted as pit loss.
  * **Warm-up** per compound: a cold Hard takes longer to come up to
    temperature than a Soft. The stop losses are grouped by the compound
    fitted at the stop; the cheapest compound's median is the pit loss and
    every other compound's extra median is its out-lap warm-up penalty.
  * **Lap 1**: real lap-1 time - the model's prediction, for every driver.
    A straight line through (grid slot, loss) gives the *start penalty* (what
    pole loses to a standing start) and the *grid gap* (how much more each
    slot further back loses: distance to the line plus the first-lap pack).
    The grid gap sets how far apart the cars start in the traffic simulation.

Step 4 -- map into the simulator (``to_race_config``)
-----------------------------------------------------
The simulator's free-air lap time (simulator.py) is

    base + pace_offset[c] + wear + curvature[c]*age^2 + cliff + fuel_kg * fuel_time_per_kg
    with wear += wear_rate[c] * (1 + fuel_wear_factor * fuel_fraction) every lap

so we set ``pace_offset = compound_offset``, ``wear_rate = deg_rate``,
``curvature = curvature``, ``fuel_wear_factor = phi`` and model k as fuel:
with ``fuel_per_lap = start_fuel / N``, ``fuel_time_per_kg = -k / fuel_per_lap``
makes the fuel term fall by exactly |k| per lap. Matching the equations gives
``base_lap_time = a + k * (N + 1)`` (an empty-tank lap on a new set of the
reference compound, for the reference driver's car).

The data only tells us about tyre ages that drivers actually reached. Beyond
the longest real stint on a compound, the model would be pure extrapolation,
so ``cliff_lap`` is set to that age and a quadratic penalty (``cliff_rate``,
a prior) discourages the GA from relying on untested stints.

Values that are *not* measured (priors) live in ``RealRaceSettings`` in
config.py and are marked "(prior)" in the printed report.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from f1strategy.config import (
    DEFAULT_TIRE_MODELS,
    Compound,
    RaceConfig,
    RealRaceSettings,
    TireModel,
    TrafficConfig,
)
from f1strategy.realdata.f1_data import DRY_COMPOUNDS, NEUTRALISED_CODES, DriverRace, RaceData, is_green

COMPOUND_ORDER = (Compound.SOFT, Compound.MEDIUM, Compound.HARD)
CODE_TO_COMPOUND = {c.value: c for c in Compound}


class CalibrationError(RuntimeError):
    """Not enough usable data to calibrate the model."""


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------
@dataclass
class CompoundFit:
    """Calibrated (or prior) parameters for one compound."""

    compound: Compound
    pace_offset: float       # s/lap slower than a new set of the reference compound
    deg_rate: float          # s/lap lost per (fuel-weighted) lap of tyre age
    clean_laps: int          # clean laps used in the fit
    drivers: int             # drivers who contributed clean laps
    max_age_seen: int        # oldest tyre age (laps) anyone reached on this compound
    source: str              # "fitted" or "prior"
    note: str = ""
    curvature: float = 0.0   # s per lap^2 of age (non-linear wear)
    warmup: float = 0.0      # extra out-lap time on a cold set of this compound, s
    warmup_stops: int = 0    # pit stops the warm-up was measured from


@dataclass
class Calibration:
    """Everything measured from the race, ready to build a ``RaceConfig``."""

    reference_driver: str
    reference_compound: Compound
    total_laps: int
    intercept: float                     # a in the model (reference driver/compound)
    progress_slope: float                # k, s per lap number (fuel + track)
    progress_source: str
    fuel_wear_factor: float              # phi, fitted by profiling
    phi_profile: list[tuple[float, float]]   # (phi, residual sum of squares)
    compounds: dict[Compound, CompoundFit]
    driver_effects: dict[str, float]     # s/lap relative to the reference driver
    residual_std: float                  # robust std of the residuals, s
    pit_loss: float
    pit_loss_samples: list[float]
    pit_loss_source: str
    start_penalty: float
    start_penalty_source: str
    fit_laps: pd.DataFrame               # clean laps used, with model columns
    excluded: dict[str, int]             # why laps were dropped -> count
    notes: list[str] = field(default_factory=list)
    grid_gap: float = 0.25               # extra lap-1 time per grid slot further back, s
    grid_gap_source: str = "prior"
    dirty_air: float = 0.0               # s/lap lost within dirty_air_gap of another car
    dirty_air_laps: int = 0
    start_samples: list[tuple[int, float]] = field(default_factory=list)   # (grid slot, lap-1 loss)
    # --- data beyond tyres and fuel ---
    blue_flag: float = 0.0               # s lost on a lap with blue flags (being lapped)
    blue_flag_laps: int = 0
    track_temp: float = 0.0              # s per deg C of track temperature above the race mean
    track_temp_se: float = 0.0
    track_temp_kept: bool = False        # only kept when |estimate| > 2 standard errors
    temp_lap_corr: float = 0.0           # correlation of track temperature with lap number
    lap_temp: list[float] = field(default_factory=list)   # track temp - mean, per lap (simulation)
    team_of: dict[str, str] = field(default_factory=dict)
    team_wear: dict[str, dict[Compound, float]] = field(default_factory=dict)   # wear deviation by team
    team_lambda: float = 0.0             # ridge strength chosen by cross-validation
    team_cv: list[tuple[float, float]] = field(default_factory=list)            # (lambda, held-out MSE)
    stops: list[dict] = field(default_factory=list)       # every stop: driver, lap, compound, loss
    team_pit: dict[str, float] = field(default_factory=dict)                     # median stop loss by team
    field_pit: float = 0.0               # median stop loss over the field (same filter)
    temp_mean: float = 0.0               # race-average track temperature over the clean laps, deg C

    def team_wear_delta(self, driver: str) -> tuple[float, float, float]:
        """(Soft, Medium, Hard) wear deviation of this driver's team, s/lap per lap."""
        dev = self.team_wear.get(self.team_of.get(driver, ""), {})
        return tuple(dev.get(c, 0.0) for c in COMPOUND_ORDER)

    @property
    def fitted_compounds(self) -> tuple[Compound, ...]:
        return tuple(c for c in COMPOUND_ORDER
                     if c in self.compounds and self.compounds[c].source == "fitted")

    def base_lap_time(self, total_laps: int) -> float:
        """Empty-tank lap on a new reference-compound set (see module docstring)."""
        return self.intercept + self.progress_slope * (total_laps + 1)

    def wear_units(self, tyre_age: float, lap_number: int, stint_start: int) -> float:
        return fuel_weighted_age(tyre_age, lap_number, stint_start, self.total_laps, self.fuel_wear_factor)

    def predict(self, driver: str, compound: Compound, tyre_age: float, lap_number: int,
                stint_start: int, temp_delta: float = 0.0) -> float:
        """The fitted model's clean-air lap time (team wear and temperature included)."""
        fit = self.compounds[compound]
        dev = dict(zip(COMPOUND_ORDER, self.team_wear_delta(driver)))[compound]
        return (self.intercept + self.driver_effects.get(driver, 0.0) + fit.pace_offset
                + (fit.deg_rate + dev) * self.wear_units(tyre_age, lap_number, stint_start)
                + fit.curvature * tyre_age * tyre_age
                + (self.track_temp * temp_delta if self.track_temp_kept else 0.0)
                + self.progress_slope * lap_number)

    def to_race_config(
        self,
        total_laps: int,
        settings: RealRaceSettings,
        *,
        event_label: str,
        min_stint: int,
        max_stint: int,
        max_pit_stops: int,
        traffic: TrafficConfig | None = None,
        tyre_sets: tuple[tuple[Compound, int], ...] | None = None,
        reactive: bool = False,
    ) -> RaceConfig:
        """Build the simulator configuration for the reference driver's car.

        The car gets its team's wear rates and its team's median pit-stop
        loss (things that hold for any strategy), and every lap gets the
        measured track-temperature effect if it was significant.
        """
        fuel_per_lap = settings.start_fuel_kg / total_laps
        own_dev = dict(zip(COMPOUND_ORDER, self.team_wear_delta(self.reference_driver)))
        team = self.team_of.get(self.reference_driver)
        pit_loss = self.pit_loss + (self.team_pit[team] - self.field_pit
                                    if team in self.team_pit and self.pit_loss_source == "measured" else 0.0)
        lap_offsets = (tuple(self.track_temp * d for d in self.lap_temp)
                       if self.track_temp_kept and len(self.lap_temp) == total_laps else ())
        tire_models = {
            c: TireModel(
                pace_offset=f.pace_offset,
                wear_rate=f.deg_rate + own_dev.get(c, 0.0),
                cliff_lap=f.max_age_seen,
                cliff_rate=settings.cliff_rate,
                warmup_penalty=f.warmup,
                curvature=f.curvature,
            )
            for c, f in self.compounds.items()
        }
        allowed = self.fitted_compounds
        if settings.use_unfitted_compounds or len(allowed) < 2:
            allowed = COMPOUND_ORDER
        return RaceConfig(
            track_name=event_label,
            track_length_km=0.0,
            total_laps=total_laps,
            base_lap_time=self.base_lap_time(total_laps),
            pit_loss=pit_loss,
            lap_offsets=lap_offsets,
            tire_models=tire_models,
            use_fuel=True,
            fuel_per_lap_kg=fuel_per_lap,
            fuel_time_per_kg=-self.progress_slope / fuel_per_lap,
            fuel_wear_factor=self.fuel_wear_factor,
            start_penalty=self.start_penalty,
            track_evolution=0.0,         # folded into the fuel term (slope k)
            use_warmup=True,
            traffic=traffic or TrafficConfig(enabled=False),
            min_stint=min_stint,
            max_stint=max_stint,
            max_pit_stops=max_pit_stops,
            require_two_compounds=True,
            compounds=allowed,
            tyre_sets=tyre_sets,
            reactive=reactive and traffic is not None and traffic.enabled,
        )


# ---------------------------------------------------------------------------
# Fuel-weighted tyre age
# ---------------------------------------------------------------------------
def fuel_weighted_age(tyre_age, lap_number, stint_start, total_laps: int, phi: float):
    """Wear "units" on a set at the start of ``lap_number`` (works on arrays too).

    Each race lap ``l`` adds ``1 + phi * (N - l + 1) / N`` units (fuel fraction
    falls from 1 to 0 over the race); laps from before the race add 1 each.
    With ``m = lap_number - stint_start`` race laps done on the set:

        W = tyre_age + phi / N * sum_{l = s}^{L-1} (N + 1 - l)
          = tyre_age + phi / N * m * (N + 1 - (s + L - 1) / 2)

    which matches the simulator's ``wear += rate * (1 + phi * fuel_fraction)``.
    """
    m = lap_number - stint_start
    return tyre_age + phi / total_laps * m * (total_laps + 1 - (stint_start + lap_number - 1) / 2)


def _add_stint_start(laps: pd.DataFrame) -> pd.DataFrame:
    """Column ``StintStart``: first race lap of the stint each lap belongs to."""
    laps = laps.copy()
    laps["StintStart"] = laps.groupby(["Driver", "Stint"])["LapNumber"].transform("min")
    return laps


# ---------------------------------------------------------------------------
# Step 1: clean laps
# ---------------------------------------------------------------------------
def gap_to_car_ahead(laps: pd.DataFrame) -> pd.Series:
    """Seconds between each lap's line crossing and the previous car's crossing.

    Any car counts (also one being lapped): what matters for the tyres and
    the lap time is whether there is a car right in front, in dirty air.
    """
    t = laps["LapEndS"]
    order = t.sort_values()
    return order.diff().reindex(laps.index)


def select_clean_laps(data: RaceData, dirty_air_gap: float = 0.0) -> tuple[pd.DataFrame, dict[str, int]]:
    """Return (clean laps, {reason: number of laps dropped}).

    With ``dirty_air_gap`` > 0, laps that crossed the line less than that
    many seconds behind another car are flagged in a ``DirtyAir`` column.
    They are kept: the model fits a dirty-air term, so each driver's pace is
    their free-air pace (the traffic simulation adds traffic back). Dropping
    those laps instead would bias drivers who spent long spells following.
    """
    laps = _add_stint_start(data.laps)
    excluded: dict[str, int] = {}

    def drop(mask: pd.Series, reason: str) -> None:
        nonlocal laps
        n = int(mask.sum())
        if n:
            excluded[reason] = excluded.get(reason, 0) + n
            laps = laps[~mask]

    neutral_laps = {lap for lap, codes in data.track_status_by_lap().items()
                    if set(codes) & NEUTRALISED_CODES}
    drop(laps["LapNumber"] == 1, "lap 1 (standing start)")
    drop(laps["PitIn"] | laps["PitOut"], "in-lap or out-lap")
    drop(~laps["TrackStatus"].map(is_green), "not green (yellow / SC / VSC / red)")
    drop(laps["LapNumber"].isin({lap + 1 for lap in neutral_laps}), "restart lap after SC/VSC")
    drop(~laps["Compound"].isin(DRY_COMPOUNDS), "wet or unknown compound")
    drop(laps["LapTimeS"].isna() | laps["TyreAge"].isna(), "missing lap time or tyre age")
    laps["DirtyAir"] = False
    if dirty_air_gap > 0 and "LapEndS" in laps.columns and laps["LapEndS"].notna().any():
        gaps = gap_to_car_ahead(data.laps).reindex(laps.index)
        laps["DirtyAir"] = (gaps < dirty_air_gap).fillna(False).astype(bool)
    # Blue flags (being lapped), the car's team, and the lap's track temperature
    # relative to the race average.
    blue = data.blue_flags
    laps["BlueFlag"] = [(d, int(n)) in blue for d, n in zip(laps["Driver"], laps["LapNumber"])]
    team = {d.abbreviation: d.team for d in data.drivers}
    laps["Team"] = laps["Driver"].map(team).fillna("?")
    laps["TrackTemp"] = np.nan
    if "LapEndS" in laps.columns:
        mid = laps["LapEndS"] - laps["LapTimeS"].fillna(0) / 2
        temps = data.track_temp_at(mid.fillna(laps["LapEndS"]))
        if temps is not None:
            laps["TrackTemp"] = temps
    laps["TempDelta"] = np.nan_to_num(laps["TrackTemp"] - laps["TrackTemp"].mean()) if laps["TrackTemp"].notna().any() else 0.0
    if not laps.empty:
        drop(laps["LapTimeS"] > 1.07 * laps["LapTimeS"].min(), "slower than 107% of fastest")
    return laps.reset_index(drop=True), excluded


# ---------------------------------------------------------------------------
# Step 2: least-squares fit
# ---------------------------------------------------------------------------
@dataclass
class _Fit:
    coef: dict[str, float]
    keep: np.ndarray
    residuals: np.ndarray
    sigma: float
    sse: float
    se: dict[str, float] = field(default_factory=dict)   # standard errors


def _solve(X: np.ndarray, y: np.ndarray, penalised: np.ndarray, lam: float) -> np.ndarray:
    """Least squares with a ridge penalty ``lam * beta_j^2`` on the penalised columns.

    Done by appending one row per penalised column: sqrt(lam) in that column,
    0 everywhere else, target 0. With lam = 0 it is ordinary least squares.
    """
    if lam > 0 and penalised.any():
        k = int(penalised.sum())
        aug = np.zeros((k, X.shape[1]))
        aug[np.arange(k), np.where(penalised)[0]] = np.sqrt(lam)
        X, y = np.vstack([X, aug]), np.concatenate([y, np.zeros(k)])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def _design_matrix(
    laps: pd.DataFrame,
    drivers: list[str],
    reference_driver: str,
    compounds: list[Compound],
    curved: list[Compound],
    phi: float,
    total_laps: int,
    fixed_slope: float | None,
    teams: list[str] | None = None,
    use_temp: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build X (one column per model parameter) and y (lap times).

    Columns: intercept | one dummy per non-reference driver | one offset dummy
    per non-reference compound | W(phi) * [compound == c] for each compound |
    age^2 * [compound == c] for each curved compound | dirty air | blue flag |
    track temperature (optional) | W(phi) * [team == T] * [compound == c] for
    every team (optional; penalised, see fit_lap_model) | lap_number (unless
    the slope is fixed, then it is moved into y).
    """
    n = len(laps)
    comp = laps["Compound"].map(DRY_COMPOUNDS).to_numpy()
    age = laps["TyreAge"].to_numpy(float)
    lap_no = laps["LapNumber"].to_numpy(float)
    wear = fuel_weighted_age(age, lap_no, laps["StintStart"].to_numpy(float), total_laps, phi)
    y = laps["LapTimeS"].to_numpy(float).copy()

    columns: list[np.ndarray] = [np.ones(n)]
    names = ["intercept"]
    drv = laps["Driver"].to_numpy()
    for d in drivers:
        if d != reference_driver:
            columns.append((drv == d).astype(float))
            names.append(f"driver:{d}")
    for c in compounds[1:]:                       # compounds[0] is the reference
        columns.append((comp == c).astype(float))
        names.append(f"offset:{c.name}")
    for c in compounds:
        columns.append(wear * (comp == c))
        names.append(f"deg:{c.name}")
    for c in curved:
        columns.append(age * age * (comp == c))
        names.append(f"curv:{c.name}")
    if "DirtyAir" in laps.columns and laps["DirtyAir"].any():
        columns.append(laps["DirtyAir"].to_numpy(float))
        names.append("dirty_air")
    if "BlueFlag" in laps.columns and laps["BlueFlag"].sum() >= 5:
        columns.append(laps["BlueFlag"].to_numpy(float))
        names.append("blue_flag")
    if use_temp:
        columns.append(laps["TempDelta"].to_numpy(float))
        names.append("track_temp")
    if teams:
        team_col = laps["Team"].to_numpy()
        for t in teams:
            for c in compounds:
                columns.append(wear * (comp == c) * (team_col == t))
                names.append(f"teamdeg:{t}:{c.name}")
    if fixed_slope is None:
        columns.append(lap_no)
        names.append("progress")
    else:
        y -= fixed_slope * lap_no
    return np.column_stack(columns), y, names


def _robust_std(residuals: np.ndarray) -> float:
    """Standard deviation estimated from the median absolute deviation."""
    mad = np.median(np.abs(residuals - np.median(residuals)))
    return float(1.4826 * mad) if mad > 0 else float(np.std(residuals))


def fit_lap_model(
    laps: pd.DataFrame,
    reference_driver: str,
    compounds: list[Compound],
    outlier_sigma: float,
    *,
    total_laps: int,
    phi: float = 0.0,
    curved: list[Compound] | None = None,
    fixed_slope: float | None = None,
    keep: np.ndarray | None = None,
    max_iterations: int = 5,
    teams: list[str] | None = None,
    team_lambda: float = 0.0,
    use_temp: bool = False,
) -> _Fit:
    """Fit the model, iteratively dropping outliers and refitting.

    If ``keep`` is given, that set of laps is used as-is (no outlier
    iterations) -- used when comparing values of phi on the same data.
    Team wear deviations (``teams``) are shrunk towards 0 = the field's wear
    by a ridge penalty ``team_lambda`` (see choose_team_lambda).
    """
    drivers = sorted(laps["Driver"].unique())
    X, y, names = _design_matrix(laps, drivers, reference_driver, compounds, curved or [],
                                 phi, total_laps, fixed_slope, teams, use_temp)
    penalised = np.array([n.startswith("teamdeg:") for n in names])
    fixed_keep = keep is not None
    keep = keep.copy() if fixed_keep else np.ones(len(y), dtype=bool)
    for _ in range(1 if fixed_keep else max_iterations):
        beta = _solve(X[keep], y[keep], penalised, team_lambda)
        residuals = y - X @ beta
        if fixed_keep:
            break
        sigma = _robust_std(residuals[keep])
        new_keep = np.abs(residuals) <= outlier_sigma * sigma
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep
    coef = dict(zip(names, beta))
    if fixed_slope is not None:
        coef["progress"] = fixed_slope
    r = residuals[keep]
    sigma = _robust_std(r)
    # Standard errors (sigma^2 times the diagonal of the penalised normal matrix's inverse).
    Xk = X[keep]
    A = Xk.T @ Xk + np.diag(np.where(penalised, team_lambda, 0.0))
    try:
        se = dict(zip(names, np.sqrt(np.maximum(np.diag(np.linalg.pinv(A)), 0)) * sigma))
    except np.linalg.LinAlgError:
        se = {}
    return _Fit(coef, keep, residuals, sigma, float(r @ r), se)


def choose_team_lambda(laps: pd.DataFrame, keep: np.ndarray, fit_kwargs: dict, teams: list[str],
                       grid=(0.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 1e9), folds: int = 5
                       ) -> tuple[float, list[tuple[float, float]]]:
    """Pick the ridge strength for team wear by cross-validation over stints.

    Whole driver-stints are held out (5 folds) and predicted from the rest; the
    strength with the smallest held-out mean squared error wins. lambda = 1e9
    is "no team effects" (every team wears like the field), so the data
    decides whether team-specific wear helps at all.
    """
    stint_id = (laps["Driver"] + "#" + laps["Stint"].astype(str)).to_numpy()
    uniq = np.unique(stint_id[keep])
    rng = np.random.default_rng(0)
    fold_of = dict(zip(uniq, rng.permutation(len(uniq)) % folds))
    fold = np.array([fold_of.get(s, -1) for s in stint_id])
    scores = []
    for lam in grid:
        sq, n = 0.0, 0
        for f in range(folds):
            train = keep & (fold != f)
            test = keep & (fold == f)
            if not test.any():
                continue
            fit = fit_lap_model(laps, keep=train, teams=teams, team_lambda=lam, **fit_kwargs)
            sq += float((fit.residuals[test] ** 2).sum())
            n += int(test.sum())
        scores.append((lam, sq / max(n, 1)))
    return min(scores, key=lambda s: s[1])[0], scores


# ---------------------------------------------------------------------------
# Step 3: pit loss, warm-up and start penalty
# ---------------------------------------------------------------------------
def estimate_stop_losses(data: RaceData, cal: Calibration) -> list[dict]:
    """Every green-flag pit stop: time lost vs the model, with driver, lap and compound fitted.

    ``typical`` marks the stops used for the medians (10-45 s); slower ones are
    real (a slow stop, a penalty, damage) and are still replayed for that driver.
    """
    stops: list[dict] = []
    laps = _add_stint_start(data.laps)
    temp = data.track_temp_at(laps["LapEndS"] - laps["LapTimeS"].fillna(0) / 2) if "LapEndS" in laps else None
    laps["TempDelta"] = 0.0 if temp is None else np.nan_to_num(temp - cal.temp_mean)
    for driver, g in laps.groupby("Driver"):
        if driver not in cal.driver_effects:
            continue
        by_lap = g.set_index("LapNumber")
        for lap in by_lap.index[by_lap["PitIn"]]:
            if lap <= 1 or lap + 1 not in by_lap.index:
                continue
            in_lap, out_lap = by_lap.loc[lap], by_lap.loc[lap + 1]
            if not (is_green(in_lap["TrackStatus"]) and is_green(out_lap["TrackStatus"])):
                continue                    # cheap stops under SC/VSC are not typical
            c_in, c_out = DRY_COMPOUNDS.get(in_lap["Compound"]), DRY_COMPOUNDS.get(out_lap["Compound"])
            if c_in not in cal.compounds or c_out not in cal.compounds:
                continue
            if pd.isna(in_lap["LapTimeS"]) or pd.isna(out_lap["LapTimeS"]) or pd.isna(out_lap["TyreAge"]):
                continue
            expected = (cal.predict(driver, c_in, in_lap["TyreAge"], lap, int(in_lap["StintStart"]), in_lap["TempDelta"])
                        + cal.predict(driver, c_out, out_lap["TyreAge"], lap + 1, lap + 1, out_lap["TempDelta"]))
            loss = float(in_lap["LapTimeS"] + out_lap["LapTimeS"] - expected)
            stops.append({"driver": driver, "lap": int(lap), "compound": c_out, "loss": loss,
                          "typical": 10.0 <= loss <= 45.0})
    return stops


def lap1_losses(data: RaceData, cal: Calibration) -> dict[str, float]:
    """Real lap-1 time minus the model's clean-lap prediction, per driver."""
    losses: dict[str, float] = {}
    lap1 = data.laps[data.laps["LapNumber"] == 1]
    for _, row in lap1.iterrows():
        status = str(row["TrackStatus"])
        if set(status) & NEUTRALISED_CODES or pd.isna(row["LapTimeS"]):
            continue
        compound = DRY_COMPOUNDS.get(row["Compound"])
        if compound not in cal.compounds or row["Driver"] not in cal.driver_effects:
            continue
        age = row["TyreAge"] if pd.notna(row["TyreAge"]) else 0.0
        losses[row["Driver"]] = float(row["LapTimeS"] - cal.predict(row["Driver"], compound, age, 1, 1))
    return losses


def fit_start(samples: list[tuple[int, float]], outlier_sigma: float = 3.0) -> tuple[float, float]:
    """Straight line ``loss = penalty + gap * (grid - 1)`` through (grid slot, lap-1 loss).

    The penalty is what the car on pole loses to the standing start; ``gap``
    is how much more each slot further back loses (distance to the line plus
    the first-lap pack). One refit without outliers (e.g. a first-lap spin).
    """
    x = np.array([g - 1 for g, _ in samples], float)
    y = np.array([loss for _, loss in samples], float)
    gap, penalty = np.polyfit(x, y, 1)
    resid = y - (penalty + gap * x)
    keep = np.abs(resid) <= outlier_sigma * max(_robust_std(resid), 0.3)
    if keep.sum() >= 4:
        gap, penalty = np.polyfit(x[keep], y[keep], 1)
    return float(penalty), float(gap)


# ---------------------------------------------------------------------------
# Tyre-set inventory
# ---------------------------------------------------------------------------
def tyre_inventory(driver: DriverRace, settings: RealRaceSettings) -> tuple[tuple[Compound, int], ...]:
    """The sets the reference driver had for the race, as (compound, age) pairs.

    = every set they actually used in the race, at its real age, plus enough
    new sets to reach ``settings.new_sets`` per compound (a prior: timing data
    does not show sets that were never fitted). ``tyre_sets_override``
    ("S3 S0 M0 H0": compound letter + age) replaces all of this.
    """
    if settings.tyre_sets_override:
        sets = []
        for token in settings.tyre_sets_override.replace(",", " ").split():
            sets.append((CODE_TO_COMPOUND[token[0].upper()], int(token[1:] or 0)))
        return tuple(sets)
    sets = [(DRY_COMPOUNDS[s.compound], s.tyre_age_at_start)
            for s in driver.stints if s.compound in DRY_COMPOUNDS]
    new_seen = Counter(c for c, age in sets if age == 0)
    for name, count in settings.new_sets.items():
        c = DRY_COMPOUNDS[name.upper()]
        sets += [(c, 0)] * max(0, count - new_seen[c])
    return tuple(sorted(sets, key=lambda s: (COMPOUND_ORDER.index(s[0]), s[1])))


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def calibrate(data: RaceData, settings: RealRaceSettings, reference_driver: str) -> Calibration:
    """Run steps 1-3 and return the calibrated parameters."""
    notes: list[str] = []
    N = data.total_laps
    clean, excluded = select_clean_laps(data, settings.dirty_air_gap if settings.use_traffic else 0.0)

    # Drivers with very few clean laps would get a poorly determined effect.
    counts = clean["Driver"].value_counts()
    few = counts[counts < 5].index
    if len(few):
        excluded["driver with < 5 clean laps"] = int(clean["Driver"].isin(few).sum())
        clean = clean[~clean["Driver"].isin(few)]
    if reference_driver not in set(clean["Driver"]):
        raise CalibrationError(f"Reference driver {reference_driver} has no clean laps")

    # Which compounds have enough data to be fitted?
    per_compound = clean["Compound"].map(DRY_COMPOUNDS).value_counts()
    fitted = [c for c in COMPOUND_ORDER if per_compound.get(c, 0) >= settings.min_laps_per_compound]
    if not fitted:
        raise CalibrationError("No compound has enough clean laps to calibrate")
    unfitted_mask = ~clean["Compound"].map(DRY_COMPOUNDS).isin(fitted)
    if unfitted_mask.any():
        excluded["compound with too little data"] = int(unfitted_mask.sum())
        clean = clean[~unfitted_mask]
    clean = clean.reset_index(drop=True)
    temp_mean = float(clean["TrackTemp"].mean()) if clean["TrackTemp"].notna().any() else 0.0
    clean["TempDelta"] = np.nan_to_num(clean["TrackTemp"] - temp_mean) if clean["TrackTemp"].notna().any() else 0.0
    use_temp = bool(np.std(clean["TempDelta"]) > 0.2)          # needs some temperature variation

    curved = list(fitted) if settings.fit_curvature else []
    low, high = settings.progress_slope_bounds

    def fit(phi: float, fixed_slope: float | None, keep: np.ndarray | None = None, **extra) -> _Fit:
        return fit_lap_model(clean, reference_driver, fitted, settings.outlier_sigma, total_laps=N,
                             phi=phi, curved=curved, fixed_slope=fixed_slope, keep=keep,
                             use_temp=extra.get("use_temp", use_temp),
                             teams=extra.get("teams"), team_lambda=extra.get("team_lambda", 0.0))

    # (a) Robust fit with plain linear wear decides which laps are outliers.
    base = fit(0.0, None)
    fixed_slope = None
    if not low <= base.coef["progress"] <= high:
        notes.append(f"Fitted race-progress slope {base.coef['progress']:+.3f} s/lap is outside "
                     f"[{low}, {high}]; using the prior {settings.prior_progress_slope:+.3f} instead.")
        fixed_slope = settings.prior_progress_slope
        base = fit(0.0, fixed_slope)

    # (b) Profile phi on that same set of laps: smallest squared error wins.
    profile = [(phi, fit(phi, fixed_slope, keep=base.keep).sse) for phi in settings.fuel_wear_grid]
    phi = min(profile, key=lambda p: p[1])[0]
    if phi == max(settings.fuel_wear_grid) and len(profile) > 1:
        notes.append(f"Fuel-wear factor hit the top of its search range ({phi:g}). The data cannot "
                     f"separate fuel-driven wear from compound wear well here (for example when a "
                     f"compound was only run early in the race), so treat it with care.")

    # (c) Final robust fit; drop non-physical (negative) curvature terms.
    final = fit(phi, fixed_slope)
    for _ in range(len(fitted)):
        negative = [c for c in curved if final.coef[f"curv:{c.name}"] < 0]
        if not negative:
            break
        curved = [c for c in curved if c not in negative]
        final = fit(phi, fixed_slope)
    if fixed_slope is None and not low <= final.coef["progress"] <= high:
        notes.append(f"Race-progress slope {final.coef['progress']:+.3f} s/lap is implausible; "
                     f"using the prior {settings.prior_progress_slope:+.3f}.")
        fixed_slope = settings.prior_progress_slope
        final = fit(phi, fixed_slope)

    # (d) Team-specific wear: a deviation per team and compound, pulled towards the
    # field's wear by a ridge penalty whose strength is chosen by cross-validation.
    teams = sorted(t for t in clean["Team"].unique() if t != "?")
    keep = final.keep
    team_lambda, team_cv = choose_team_lambda(
        clean, keep, dict(reference_driver=reference_driver, compounds=fitted, outlier_sigma=settings.outlier_sigma,
                          total_laps=N, phi=phi, curved=curved, fixed_slope=fixed_slope, use_temp=use_temp), teams)
    if team_lambda >= 1e8:
        notes.append("Cross-validation found no benefit from team-specific wear; every team wears like the field.")
    final = fit(phi, fixed_slope, keep=keep, teams=teams, team_lambda=team_lambda)

    # (e) Track temperature: keep only if the estimate is at least 2 standard errors from 0.
    temp_kept = False
    if use_temp:
        est, se = final.coef.get("track_temp", 0.0), final.se.get("track_temp", np.inf)
        temp_kept = abs(est) > 2 * se
        if not temp_kept:
            notes.append(f"Track temperature effect {est:+.3f} +- {se:.3f} s/degC is not clearly non-zero; left out.")
            final = fit(phi, fixed_slope, keep=keep, teams=teams, team_lambda=team_lambda, use_temp=False)
    temp_fit = (final.coef.get("track_temp", 0.0), final.se.get("track_temp", 0.0)) if temp_kept else \
        ((est, se) if use_temp else (0.0, 0.0))
    coef = final.coef

    if (~final.keep).any():
        excluded[f"outlier (> {settings.outlier_sigma:g} sigma)"] = int((~final.keep).sum())
    fit_laps = clean[final.keep].copy()
    fit_laps["Residual"] = final.residuals[final.keep]

    # Oldest tyre age actually reached on each compound (all stints, not only clean laps).
    max_age: dict[Compound, int] = {}
    for d in data.drivers:
        for s in d.stints:
            c = DRY_COMPOUNDS.get(s.compound)
            if c is not None:
                max_age[c] = max(max_age.get(c, 0), s.tyre_age_at_start + s.laps - 1)

    reference_compound = fitted[0]
    compounds: dict[Compound, CompoundFit] = {}
    for c in fitted:
        rows = fit_laps["Compound"].map(DRY_COMPOUNDS) == c
        deg = float(coef[f"deg:{c.name}"])
        note = ""
        if deg < 0:
            note = f"fitted rate {deg:+.3f} < 0 clamped to 0"
            notes.append(f"{c}: {note} (fuel/track effects can hide wear on durable tyres).")
            deg = 0.0
        compounds[c] = CompoundFit(
            compound=c,
            pace_offset=float(coef.get(f"offset:{c.name}", 0.0)),
            deg_rate=deg,
            clean_laps=int(rows.sum()),
            drivers=int(fit_laps.loc[rows, "Driver"].nunique()),
            max_age_seen=max_age.get(c, DEFAULT_TIRE_MODELS[c].cliff_lap),
            source="fitted",
            note=note,
            curvature=float(coef.get(f"curv:{c.name}", 0.0)),
        )
    # Compounds nobody ran enough: fall back to the illustrative priors in config.py,
    # expressed relative to the reference compound.
    ref_prior = DEFAULT_TIRE_MODELS[reference_compound]
    for c in COMPOUND_ORDER:
        if c not in compounds:
            prior = DEFAULT_TIRE_MODELS[c]
            compounds[c] = CompoundFit(
                compound=c,
                pace_offset=prior.pace_offset - ref_prior.pace_offset,
                deg_rate=prior.wear_rate,
                clean_laps=int(per_compound.get(c, 0)),
                drivers=0,
                max_age_seen=max_age.get(c, prior.cliff_lap),
                source="prior",
                note="too few clean laps to fit",
            )

    driver_effects = {reference_driver: 0.0}
    driver_effects.update({name.split(":", 1)[1]: float(v)
                           for name, v in coef.items() if name.startswith("driver:")})

    cal = Calibration(
        reference_driver=reference_driver,
        reference_compound=reference_compound,
        total_laps=N,
        intercept=float(coef["intercept"]),
        progress_slope=float(coef["progress"]),
        progress_source="prior" if fixed_slope is not None else "fitted",
        fuel_wear_factor=phi,
        phi_profile=profile,
        compounds=compounds,
        driver_effects=driver_effects,
        residual_std=final.sigma,
        pit_loss=settings.fallback_pit_loss,
        pit_loss_samples=[],
        pit_loss_source="prior",
        start_penalty=settings.fallback_start_penalty,
        start_penalty_source="prior",
        fit_laps=fit_laps.reset_index(drop=True),
        excluded=excluded,
        notes=notes,
        dirty_air=float(coef.get("dirty_air", 0.0)),
        dirty_air_laps=int(fit_laps["DirtyAir"].sum()) if "DirtyAir" in fit_laps else 0,
        blue_flag=float(coef.get("blue_flag", 0.0)),
        blue_flag_laps=int(fit_laps["BlueFlag"].sum()) if "BlueFlag" in fit_laps else 0,
        track_temp=float(temp_fit[0]),
        track_temp_se=float(temp_fit[1]),
        track_temp_kept=temp_kept,
        team_of={d.abbreviation: d.team for d in data.drivers},
        team_wear={t: {c: float(coef.get(f"teamdeg:{t}:{c.name}", 0.0)) for c in fitted} for t in teams},
        team_lambda=float(team_lambda),
        team_cv=team_cv,
        temp_mean=temp_mean,
    )
    # Track temperature per lap (for the simulation) and its correlation with lap number.
    all_laps = data.laps
    if use_temp:
        mid = all_laps["LapEndS"] - all_laps["LapTimeS"].fillna(0) / 2
        t_all = pd.Series(data.track_temp_at(mid.fillna(all_laps["LapEndS"])) - temp_mean, index=all_laps.index)
        per_lap = t_all.groupby(all_laps["LapNumber"]).median()
        cal.lap_temp = [float(per_lap.get(k, 0.0)) for k in range(1, N + 1)]
        ok = clean["TempDelta"].notna()
        cal.temp_lap_corr = float(np.corrcoef(clean.loc[ok, "TempDelta"], clean.loc[ok, "LapNumber"])[0, 1])

    # Step 3a: pit loss and per-compound warm-up (typical stops), per-team medians,
    # and every stop kept so that rivals can replay their real stops.
    cal.stops = estimate_stop_losses(data, cal)
    stops = [s for s in cal.stops if s["typical"]]
    cal.pit_loss_samples = [s["loss"] for s in stops]
    if stops:
        by_compound: dict[Compound, list[float]] = {}
        for s in stops:
            by_compound.setdefault(s["compound"], []).append(s["loss"])
        enough = {c: float(np.median(v)) for c, v in by_compound.items()
                  if len(v) >= settings.min_stops_for_warmup}
        overall = float(np.median(cal.pit_loss_samples))
        base_loss = min(enough.values()) if enough else overall
        for c, f in compounds.items():
            f.warmup_stops = len(by_compound.get(c, []))
            f.warmup = (enough[c] - base_loss) if c in enough else max(0.0, overall - base_loss)
        cal.pit_loss, cal.pit_loss_source = base_loss, "measured"
        cal.field_pit = overall
        by_team: dict[str, list[float]] = {}
        for s in stops:
            by_team.setdefault(cal.team_of.get(s["driver"], "?"), []).append(s["loss"])
        cal.team_pit = {t: float(np.median(v)) for t, v in by_team.items() if len(v) >= 2}
    else:
        notes.append("No clean green-flag pit stop found; using the prior pit loss and no warm-up.")
    if settings.pit_loss_override is not None:
        cal.pit_loss, cal.pit_loss_source = settings.pit_loss_override, "override"

    # Step 3b: lap 1. With the grid known: a line through (grid slot, lap-1
    # loss) for the whole field. Without it: median of the top finishers.
    losses = lap1_losses(data, cal)
    grid = {d.abbreviation: d.grid for d in data.drivers if d.grid}
    cal.start_samples = sorted((grid[d], loss) for d, loss in losses.items() if d in grid)
    if len(cal.start_samples) >= 6:
        penalty, gap = fit_start(cal.start_samples, settings.outlier_sigma)
        cal.start_penalty = float(np.clip(penalty, 0.0, 15.0))
        cal.grid_gap = float(np.clip(gap, 0.0, 1.5))
        cal.start_penalty_source = cal.grid_gap_source = "measured"
    else:
        front = {d.abbreviation for d in data.top(max(settings.top_n, 3))} | {reference_driver}
        start = [loss for d, loss in losses.items() if d in front]
        if len(start) >= 3:
            cal.start_penalty = float(np.clip(np.median(start), 0.0, 15.0))
            cal.start_penalty_source = "measured"
        else:
            notes.append("Lap 1 could not be measured; using the prior start penalty.")
        notes.append("No starting grid in the data; the per-slot start gap is a prior.")
    return cal
