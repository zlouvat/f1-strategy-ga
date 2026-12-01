"""
calibration.py -- derive the simulator's parameters from real lap times
=======================================================================

Input: the normalised lap table from f1_data.py (one row per driver per lap).
Output: a ``Calibration`` object that can build a ``RaceConfig`` for the
simulator. Nothing here knows about the genetic algorithm.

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

Step 2 -- fit one linear model to all clean laps (NumPy least squares)
----------------------------------------------------------------------
    lap_time = a                               intercept
             + driver_effect[driver]           car + driver pace (reference driver = 0)
             + compound_offset[compound]       pace of a *new* set (reference compound = 0)
             + deg_rate[compound] * tyre_age   linear degradation, s per lap of tyre age
             + k * lap_number                  race progress (fuel burn + track rubbering in)

Why these terms:
  * **Driver effects.** A Red Bull on Hards and a Williams on Softs differ
    mainly because of the car. Without a per-driver term, car speed would
    leak into the compound estimates. With it, each compound is compared
    *within* drivers who ran it, and all 20 cars still contribute data.
  * **One race-progress slope k.** As fuel burns, the car gets lighter and
    faster. The track also gains grip. Both change linearly with lap number,
    so lap times alone cannot tell them apart. We fit their combined effect as
    one slope (typically -0.03 to -0.10 s/lap). Tyre age and lap number are
    separable because different drivers pit on different laps.
  * **Linear degradation.** The simplest model that captures "older tyres are
    slower". Real tyres can also drop off a "cliff" late in their life, but
    we cannot measure that from stints that were stopped before it happened
    (see step 4).

Step 3 -- pit loss and start penalty
------------------------------------
  * **Pit loss** = (in-lap + out-lap) - 2 x (median of that driver's clean laps
    within 6 laps of the stop). We take the median over every green-flag stop.
    It includes pit-lane speed limit, stationary time and cold tyres.
  * **Start penalty** = real lap 1 - the model's prediction for lap 1 (median
    over the top finishers, because the simulated car is a front-runner and
    midfield cars lose far more in the first-lap pack): the time lost to the
    standing start and the first-lap scramble. It is the same for every
    strategy, so it shifts race times but never changes the GA's choice.

Step 4 -- map into the simulator (``to_race_config``)
-----------------------------------------------------
The simulator's free-air lap time (simulator.py) is

    base + pace_offset[c] + wear_rate[c] * age + cliff + fuel_kg * fuel_time_per_kg

so we set ``pace_offset = compound_offset``, ``wear_rate = deg_rate`` and model
k as fuel: with ``fuel_per_lap = start_fuel / N`` we choose
``fuel_time_per_kg = -k / fuel_per_lap``, which makes the fuel term fall by
exactly |k| per lap. Matching the two equations gives
``base_lap_time = a + k * (N + 1)`` (an empty-tank lap on a new set of the
reference compound, for the reference driver's car).

The data only tells us about tyre ages that drivers actually reached. Beyond
the longest real stint on a compound, the linear model would be pure
extrapolation, so ``cliff_lap`` is set to that age and a quadratic penalty
(``cliff_rate``, a prior) discourages the GA from relying on untested stints.

Values that are *not* measured (priors) live in ``RealRaceSettings`` in
config.py and are marked "(prior)" in the printed report.
"""

from __future__ import annotations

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
from f1strategy.realdata.f1_data import DRY_COMPOUNDS, NEUTRALISED_CODES, RaceData, is_green

COMPOUND_ORDER = (Compound.SOFT, Compound.MEDIUM, Compound.HARD)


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
    deg_rate: float          # s/lap lost per lap of tyre age
    clean_laps: int          # clean laps used in the fit
    drivers: int             # drivers who contributed clean laps
    max_age_seen: int        # oldest tyre age (laps) anyone reached on this compound
    source: str              # "fitted" or "prior"
    note: str = ""


@dataclass
class Calibration:
    """Everything measured from the race, ready to build a ``RaceConfig``."""

    reference_driver: str
    reference_compound: Compound
    intercept: float                     # a in the model (reference driver/compound)
    progress_slope: float                # k, s per lap number (fuel + track)
    progress_source: str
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

    @property
    def fitted_compounds(self) -> tuple[Compound, ...]:
        return tuple(c for c in COMPOUND_ORDER
                     if c in self.compounds and self.compounds[c].source == "fitted")

    def base_lap_time(self, total_laps: int) -> float:
        """Empty-tank lap on a new reference-compound set (see module docstring)."""
        return self.intercept + self.progress_slope * (total_laps + 1)

    def predict(self, driver: str, compound: Compound, tyre_age: float, lap_number: int) -> float:
        """The fitted model's clean-air lap time."""
        fit = self.compounds[compound]
        return (self.intercept + self.driver_effects.get(driver, 0.0) + fit.pace_offset
                + fit.deg_rate * tyre_age + self.progress_slope * lap_number)

    def to_race_config(
        self,
        total_laps: int,
        settings: RealRaceSettings,
        *,
        event_label: str,
        min_stint: int,
        max_stint: int,
        max_pit_stops: int,
    ) -> RaceConfig:
        """Build the simulator configuration for the reference driver's car."""
        fuel_per_lap = settings.start_fuel_kg / total_laps
        tire_models = {
            c: TireModel(
                pace_offset=f.pace_offset,
                wear_rate=f.deg_rate,
                cliff_lap=f.max_age_seen,
                cliff_rate=settings.cliff_rate,
                warmup_penalty=0.0,      # cold out-laps are already inside pit_loss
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
            pit_loss=self.pit_loss,
            tire_models=tire_models,
            use_fuel=True,
            fuel_per_lap_kg=fuel_per_lap,
            fuel_time_per_kg=-self.progress_slope / fuel_per_lap,
            fuel_wear_factor=0.0,        # not identifiable from lap times
            start_penalty=self.start_penalty,
            track_evolution=0.0,         # folded into the fuel term (slope k)
            use_warmup=False,
            traffic=TrafficConfig(enabled=False),   # single car in clean air
            min_stint=min_stint,
            max_stint=max_stint,
            max_pit_stops=max_pit_stops,
            require_two_compounds=True,
            compounds=allowed,
        )


# ---------------------------------------------------------------------------
# Step 1: clean laps
# ---------------------------------------------------------------------------
def select_clean_laps(data: RaceData) -> tuple[pd.DataFrame, dict[str, int]]:
    """Return (clean laps, {reason: number of laps dropped})."""
    laps = data.laps.copy()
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
    if not laps.empty:
        drop(laps["LapTimeS"] > 1.07 * laps["LapTimeS"].min(), "slower than 107% of fastest")
    return laps.reset_index(drop=True), excluded


# ---------------------------------------------------------------------------
# Step 2: least-squares fit
# ---------------------------------------------------------------------------
def _design_matrix(
    laps: pd.DataFrame,
    drivers: list[str],
    reference_driver: str,
    compounds: list[Compound],
    fixed_slope: float | None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build X (one column per model parameter) and y (lap times).

    Columns: intercept | one dummy per non-reference driver | one offset dummy
    per non-reference compound | tyre_age * [compound == c] for each compound
    | lap_number (unless the slope is fixed, then it is moved into y).
    """
    n = len(laps)
    comp = laps["Compound"].map(DRY_COMPOUNDS).to_numpy()
    age = laps["TyreAge"].to_numpy(float)
    lap_no = laps["LapNumber"].to_numpy(float)
    y = laps["LapTimeS"].to_numpy(float).copy()

    columns: list[np.ndarray] = [np.ones(n)]
    names = ["intercept"]
    for d in drivers:
        if d != reference_driver:
            columns.append((laps["Driver"].to_numpy() == d).astype(float))
            names.append(f"driver:{d}")
    for c in compounds[1:]:                       # compounds[0] is the reference
        columns.append((comp == c).astype(float))
        names.append(f"offset:{c.name}")
    for c in compounds:
        columns.append(age * (comp == c))
        names.append(f"deg:{c.name}")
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
    fixed_slope: float | None = None,
    max_iterations: int = 5,
) -> tuple[dict[str, float], np.ndarray, np.ndarray, float]:
    """Iteratively fit the model, dropping outliers and refitting.

    Returns (coefficients by name, keep mask, residuals, robust residual std).
    """
    drivers = sorted(laps["Driver"].unique())
    X, y, names = _design_matrix(laps, drivers, reference_driver, compounds, fixed_slope)
    keep = np.ones(len(y), dtype=bool)
    for _ in range(max_iterations):
        beta, *_ = np.linalg.lstsq(X[keep], y[keep], rcond=None)
        residuals = y - X @ beta
        sigma = _robust_std(residuals[keep])
        new_keep = np.abs(residuals) <= outlier_sigma * sigma
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep
    coefficients = dict(zip(names, beta))
    if fixed_slope is not None:
        coefficients["progress"] = fixed_slope
    return coefficients, keep, residuals, _robust_std(residuals[keep])


# ---------------------------------------------------------------------------
# Step 3: pit loss and start penalty
# ---------------------------------------------------------------------------
def estimate_pit_loss(data: RaceData, fit_laps: pd.DataFrame, window: int = 6) -> list[float]:
    """Time lost per green-flag pit stop, one sample per stop (seconds)."""
    samples: list[float] = []
    for driver, laps in data.laps.groupby("Driver"):
        by_lap = laps.set_index("LapNumber")
        clean = fit_laps.loc[fit_laps["Driver"] == driver].set_index("LapNumber")["LapTimeS"]
        for lap in by_lap.index[by_lap["PitIn"]]:
            if lap <= 1 or lap + 1 not in by_lap.index:
                continue
            in_lap, out_lap = by_lap.loc[lap], by_lap.loc[lap + 1]
            if not (is_green(in_lap["TrackStatus"]) and is_green(out_lap["TrackStatus"])):
                continue                    # cheap stops under SC/VSC are not typical
            if pd.isna(in_lap["LapTimeS"]) or pd.isna(out_lap["LapTimeS"]):
                continue
            nearby = clean[np.abs(clean.index.to_numpy() - lap) <= window]
            if len(nearby) < 3:
                continue
            loss = in_lap["LapTimeS"] + out_lap["LapTimeS"] - 2 * float(nearby.median())
            if 10.0 <= loss <= 45.0:       # outside this = slow stop, penalty, damage
                samples.append(float(loss))
    return samples


def estimate_start_penalty(data: RaceData, cal: Calibration, drivers: set[str]) -> list[float]:
    """Real lap-1 time minus the model's clean-lap prediction, per driver.

    Only ``drivers`` are used: the simulated car is a front-runner, and cars
    further back lose much more time in the first-lap pack.
    """
    samples: list[float] = []
    lap1 = data.laps[(data.laps["LapNumber"] == 1) & data.laps["Driver"].isin(drivers)]
    for _, row in lap1.iterrows():
        status = str(row["TrackStatus"])
        if set(status) & NEUTRALISED_CODES or pd.isna(row["LapTimeS"]):
            continue
        compound = DRY_COMPOUNDS.get(row["Compound"])
        if compound not in cal.compounds or row["Driver"] not in cal.driver_effects:
            continue
        age = row["TyreAge"] if pd.notna(row["TyreAge"]) else 0.0
        predicted = cal.predict(row["Driver"], compound, age, 1)
        samples.append(float(row["LapTimeS"] - predicted))
    return samples


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def calibrate(data: RaceData, settings: RealRaceSettings, reference_driver: str) -> Calibration:
    """Run steps 1-3 and return the calibrated parameters."""
    notes: list[str] = []
    clean, excluded = select_clean_laps(data)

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

    # Fit; if the race-progress slope is implausible, fix it to the prior.
    low, high = settings.progress_slope_bounds
    coef, keep, resid, sigma = fit_lap_model(clean, reference_driver, fitted, settings.outlier_sigma)
    progress_source = "fitted"
    if not low <= coef["progress"] <= high:
        notes.append(f"Fitted race-progress slope {coef['progress']:+.3f} s/lap is outside "
                     f"[{low}, {high}]; using the prior {settings.prior_progress_slope:+.3f} instead.")
        coef, keep, resid, sigma = fit_lap_model(clean, reference_driver, fitted,
                                                 settings.outlier_sigma,
                                                 fixed_slope=settings.prior_progress_slope)
        progress_source = "prior"
    if (~keep).any():
        excluded[f"outlier (> {settings.outlier_sigma:g} sigma)"] = int((~keep).sum())

    fit_laps = clean[keep].copy()
    fit_laps["Residual"] = resid[keep]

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
        intercept=float(coef["intercept"]),
        progress_slope=float(coef["progress"]),
        progress_source=progress_source,
        compounds=compounds,
        driver_effects=driver_effects,
        residual_std=sigma,
        pit_loss=settings.fallback_pit_loss,
        pit_loss_samples=[],
        pit_loss_source="prior",
        start_penalty=settings.fallback_start_penalty,
        start_penalty_source="prior",
        fit_laps=fit_laps.reset_index(drop=True),
        excluded=excluded,
        notes=notes,
    )

    # Step 3.
    if settings.pit_loss_override is not None:
        cal.pit_loss, cal.pit_loss_source = settings.pit_loss_override, "override"
    else:
        samples = estimate_pit_loss(data, cal.fit_laps)
        cal.pit_loss_samples = samples
        if samples:
            cal.pit_loss, cal.pit_loss_source = float(np.median(samples)), "measured"
        else:
            notes.append("No clean green-flag pit stop found; using the prior pit loss.")

    front = {d.abbreviation for d in data.top(max(settings.top_n, 3))} | {reference_driver}
    start = estimate_start_penalty(data, cal, front)
    if len(start) >= 3:
        cal.start_penalty = float(np.clip(np.median(start), 0.0, 15.0))
        cal.start_penalty_source = "measured"
    else:
        notes.append("Lap 1 could not be measured; using the prior start penalty.")
    return cal
