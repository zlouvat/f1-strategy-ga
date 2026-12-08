"""
real_race_report.py -- printing, written summary and plot for run_real_race.py
==============================================================================

Everything the real-race runner shows the user lives here, so the runner
itself is just the pipeline: load -> calibrate -> build the field -> evolve
-> compare.

* ``race_in_field`` / ``compare_with_real``   run strategies in the simulated race
* ``print_*``                the console report, section by section
* ``summarise_differences``  plain-English comparison of GA vs real strategies
* ``save_plot``              3-panel figure: GA progress | tyre model | strategies
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from f1strategy.config import Compound, RaceConfig
from f1strategy.core.genetic_algorithm import GAResult
from f1strategy.core.simulator import CarResult, FieldSimulator, simulate_race
from f1strategy.core.strategy import NO_POLICY, Policy, Strategy, describe, pit_laps
from f1strategy.paths import display_path
from f1strategy.realdata.calibration import COMPOUND_ORDER, Calibration
from f1strategy.realdata.f1_data import DRY_COMPOUNDS, DriverRace, RaceData
from f1strategy.realdata.field import FieldSetup
from f1strategy.reporting.formatting import ascii_chart, fmt_time


# ---------------------------------------------------------------------------
# Running strategies in the simulated race
# ---------------------------------------------------------------------------
@dataclass
class OurRace:
    """How one strategy (plan + rules) did in the simulated race."""

    time: float
    position: int | None          # None in clean-air mode
    traffic_loss: float
    driven: Strategy              # stints actually driven (pit rules may move stops)
    reactions: list[tuple[int, str]]
    car: CarResult | None         # full record (field mode)


def race_in_field(strategy: Strategy, cfg: RaceConfig, policy: Policy = NO_POLICY) -> OurRace:
    if cfg.traffic.enabled:
        car = FieldSimulator(cfg).run(strategy, record=True, policy=policy).us
        return OurRace(car.result.total_time, car.finish_position, car.time_in_traffic,
                       car.strategy, car.reactions, car)
    race = simulate_race(strategy, cfg)
    return OurRace(race.total_time, None, 0.0, strategy, [], None)


@dataclass
class RealComparison:
    """One real driver's strategy, run by OUR car in the simulated race."""

    driver: DriverRace
    strategy: Strategy | None        # None if it cannot be simulated (lapped, wet tyres)
    race: OurRace | None


def compare_with_real(data: RaceData, cfg: RaceConfig, top_n: int) -> list[RealComparison]:
    rows = []
    for d in data.top(top_n):
        s = d.as_strategy(data.total_laps)    # with their real tyre-set ages
        rows.append(RealComparison(d, s, race_in_field(s, cfg) if s is not None else None))
    return rows


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------
def rule(title: str = "") -> None:
    print("\n" + "=" * 86)
    if title:
        print(title)
        print("=" * 86)


def print_race_summary(data: RaceData) -> None:
    rule(f"{data.year} {data.event_name} ({data.location}) -- data from {data.source}")
    for note in data.notes:
        print(f"note: {note}")
    print(f"Race distance: {data.total_laps} laps | drivers: {len(data.drivers)} | "
          f"winner: {data.winner.full_name} ({data.winner.team})")
    neutral = data.neutralised_laps()
    if neutral:
        parts = [f"{name} on lap(s) {_lap_ranges(laps)}" for name, laps in neutral.items()]
        print("Neutralised: " + "; ".join(parts) + "  (excluded from calibration)")
    else:
        print("Neutralised: none -- no safety car, VSC or red flag")
    if data.wet_laps:
        print(f"WARNING: not a dry race ({data.wet_laps} laps on intermediate/wet tyres). "
              f"The model only handles dry compounds; those laps are ignored.")
    elif data.rainfall:
        print("Weather: the weather feed recorded some rain, but every lap was run on dry tyres.")
    usage = data.compound_usage()
    print("Compounds used:  " + ",  ".join(
        f"{c.title()} {int(r.laps)} laps / {int(r.stints)} stints (longest {int(r.longest)})"
        for c, r in usage.iterrows()))


def _lap_ranges(laps: list[int]) -> str:
    """[3,4,5,9] -> '3-5, 9'."""
    out, start = [], laps[0]
    for prev, cur in zip(laps, laps[1:] + [None]):
        if cur != prev + 1:
            out.append(f"{start}-{prev}" if prev != start else f"{start}")
            start = cur
    return ", ".join(out)


def print_calibration(cal: Calibration, cfg: RaceConfig, data: RaceData,
                      field: FieldSetup | None) -> None:
    rule("Calibration: model parameters estimated from the real laps (see calibration.py)")
    print(f"Clean laps used: {len(cal.fit_laps)} of {len(data.laps)}. Dropped:")
    for reason, n in cal.excluded.items():
        print(f"  {n:>5}  {reason}")
    print("\nFitted model:  lap = base + driver + compound offset + deg x W(fuel) + curvature x age^2"
          "\n                    + dirty air + k x lap")
    print(f"  residual std {cal.residual_std:.3f} s  (how far a clean lap typically is from the model)\n")
    print(f"  {'compound':<9}{'source':<8}{'offset':>8}{'deg':>8}{'curv':>9}{'warm-up':>9}"
          f"{'clean laps':>12}{'longest stint':>15}")
    print(f"  {'':<17}{'s':>8}{'s/lap':>8}{'s/lap^2':>9}{'s':>9}")
    for c in COMPOUND_ORDER:
        f = cal.compounds[c]
        flag = "" if c in cfg.compounds else "  (not offered to the GA)"
        print(f"  {str(c):<9}{f.source:<8}{f.pace_offset:>+8.3f}{f.deg_rate:>8.3f}{f.curvature:>9.5f}"
              f"{f.warmup:>9.2f}{f.clean_laps:>12}{f.max_age_seen + 1:>10} laps{flag}")
    print(f"  (offsets vs a new {cal.reference_compound}; warm-up = extra out-lap time on a cold set)\n")

    k = cal.progress_slope
    print(f"  fuel effect on wear    phi = {cal.fuel_wear_factor:g}: a full tank wears tyres "
          f"{100 * cal.fuel_wear_factor:.0f}% faster (profiled over {len(cal.phi_profile)} values)")
    print(f"  race progress k        {k:+.3f} s/lap ({cal.progress_source}; fuel burn + track grip; "
          f"{abs(k) * (data.total_laps - 1):.1f} s from lap 1 to the end)")
    print(f"  dirty air              +{cal.dirty_air:.3f} s/lap when within 1.5 s of another car "
          f"({cal.dirty_air_laps} laps)")
    if cal.blue_flag_laps:
        print(f"  blue flag              {cal.blue_flag:+.3f} s/lap when being lapped "
              f"({cal.blue_flag_laps} laps, race-control BLUE flags)")
    if cal.track_temp_se:
        verdict = ("kept" if cal.track_temp_kept else "left out: not clearly non-zero (|est| < 2 SE)")
        print(f"  track temperature      {cal.track_temp:+.4f} +- {cal.track_temp_se:.4f} s/lap per degC "
              f"({verdict}; correlation with lap number {cal.temp_lap_corr:+.2f})")
    if cal.team_cv:
        if cal.team_lambda >= 1e8:
            print("  team tyre wear         none: 5-fold cross-validation preferred every team wearing "
                  "like the field")
        else:
            spread = [v for w in cal.team_wear.values() for v in w.values()]
            print(f"  team tyre wear         shrinkage lambda {cal.team_lambda:g} (5-fold CV); "
                  f"team deviations {min(spread):+.3f} to {max(spread):+.3f} s/lap per lap")
    samples = cal.pit_loss_samples
    extra = f"; {len(samples)} green-flag stops, range {min(samples):.1f}-{max(samples):.1f} s" if samples else ""
    print(f"  pit-stop loss          {cal.pit_loss:.2f} s ({cal.pit_loss_source}{extra})")
    if cal.team_pit:
        team = cal.team_of.get(cal.reference_driver)
        ours = cfg.pit_loss
        print(f"                         rivals: each real stop's measured loss; {cal.reference_driver}'s car "
              f"({team}): {ours:.2f} s (team median vs field median {cal.field_pit:.2f} s)")
    print(f"  lap 1                  start penalty {cal.start_penalty:.2f} s ({cal.start_penalty_source}) "
          f"+ {cal.grid_gap:.2f} s per grid slot further back ({cal.grid_gap_source})")
    print(f"  reference car          {cal.reference_driver}: base lap {cfg.base_lap_time:.3f} s "
          f"(empty tank, new {cal.reference_compound})")
    fastest = sorted(cal.driver_effects.items(), key=lambda kv: kv[1])[:6]
    print("  free-air pace          " + ", ".join(f"{d} {v:+.2f}" for d, v in fastest) + "  (s/lap)")

    if field is not None:
        best_t, best_e = min(field.threshold_profile, key=lambda p: p[1])
        print(f"\nThe field: {len(field.grid_order)} cars from the {field.grid_source}.")
        print(f"  overtaking             a car must build up {best_t:.2f} s of pace advantage to pass "
              f"(calibrated: replaying the race with everyone's real strategy, "
              f"mean error {best_e:.1f} s)")
        if field.excluded:
            print("  left out              " + ", ".join(f"{d} ({why})" for d, why in field.excluded.items()))
    if cfg.tyre_sets is not None:
        sets = ", ".join(f"{c.value}{'(' + str(a) + ' laps)' if a else ' new'}" for c, a in cfg.tyre_sets)
        print(f"\nTyre sets available to {cal.reference_driver}'s car: {sets}")
        print("  (= every set used in the real race at its real age, plus new sets up to the "
              "prior counts in RealRaceSettings.new_sets)")
    print(f"\nPriors (assumed, not measured): start fuel {cfg.start_fuel_kg:.0f} kg, cliff rate "
          f"{cfg.tire_models[Compound.SOFT].cliff_rate:.2f} s/lap^2 beyond the longest real stint.")
    for note in cal.notes:
        print(f"note: {note}")


def print_ga_result(result: GAResult, ours: OurRace, cfg: RaceConfig, elapsed: float) -> None:
    print(f"\nFinished after {result.generations_run} generations "
          f"({'plateau' if result.stopped_early else 'generation limit'}), "
          f"{result.evaluations} race simulations, {elapsed:.2f} s.\n")
    print(ascii_chart([h.best_time for h in result.history], title="Best race time (s) per generation"))

    rule("Best evolved strategy")
    print(f"Plan:       {describe(result.best_strategy)}")
    if cfg.reactive:
        print(f"Pit rules:  {result.best_policy}")
    if ours.reactions:
        fired = ", ".join(f"{why} on lap {lap}" for lap, why in ours.reactions)
        print(f"As raced:   {describe(ours.driven)}   (rules fired: {fired})")
    place = f", finishes P{ours.position}" if ours.position else ""
    traffic = f", {ours.traffic_loss:.1f} s lost in traffic" if cfg.traffic.enabled else ""
    print(f"Race time:  {fmt_time(ours.time)} ({ours.time:.3f} s){place}{traffic}\n")

    if ours.car is None:
        return
    laps = ours.car.result.laps
    print(f"  {'stint':>5}  {'tyre':<7}{'set':>6}{'laps':>6}  {'laps':>8}  {'avg lap':>8}  "
          f"{'first':>8}  {'last':>8}  {'traffic':>8}")
    for i, stint in enumerate(ours.driven):
        stint_laps = [r for r in laps if r.stint == i]
        pace = [r.lap_time - (cfg.pit_loss if r.pitted else 0.0) for r in stint_laps]
        age = f"{stint.age}L" if stint.age else "new"
        print(f"  {i + 1:>5}  {str(stint.compound):<7}{age:>6}{stint.laps:>6}  "
              f"{stint_laps[0].lap:>3}-{stint_laps[-1].lap:<4}  {sum(pace) / len(pace):>8.3f}  "
              f"{pace[0]:>8.3f}  {pace[-1]:>8.3f}  {sum(r.held_up for r in stint_laps):>7.2f}s")
    print(f"  (lap times include traffic, exclude the {cfg.pit_loss:.1f} s pit loss; lap 1 is the real lap-1 order)")


def print_comparison(rows: list[RealComparison], ours: OurRace, cal: Calibration, data: RaceData,
                     field: FieldSetup | None) -> None:
    rule(f"The real race: top {len(rows)} ({data.year} {data.event_name})")
    winner_time = next((r.driver.race_time for r in rows if r.driver.race_time), None)
    print(f"  {'pos':<4}{'driver':<20}{'grid':>5}{'stops':>6}  {'strategy (* = used set)':<28}"
          f"{'race time':>12}{'gap':>9}")
    for r in rows:
        d = r.driver
        t = fmt_time(d.race_time) if d.race_time else d.status
        gap = f"+{d.race_time - winner_time:.3f}" if d.race_time and winner_time and d.race_time != winner_time else ""
        grid = f"P{d.grid}" if d.grid else "-"
        print(f"  P{d.position:<3}{d.full_name[:19]:<20}{grid:>5}{d.pit_stops:>6}  "
              f"{d.strategy_text():<28}{t:>12}{gap:>9}")

    where = "in the simulated race against the real field" if ours.position else "in clean air"
    rule(f"Strategy face-off: every strategy driven by {cal.reference_driver}'s car, {where}")
    print(f"  {'strategy':<38}{'simulated time':>16}{'finish':>8}{'vs GA':>10}")
    pos = f"P{ours.position}" if ours.position else ""
    print(f"  {'GA best':<38}{fmt_time(ours.time):>16}{pos:>8}{'--':>10}")
    for r in sorted(rows, key=lambda r: r.race.time if r.race else float("inf")):
        label = f"{r.driver.abbreviation}'s  {r.driver.strategy_text()}"
        if r.race is None:
            print(f"  {label:<38}{'(cannot simulate)':>16}")
            continue
        p = f"P{r.race.position}" if r.race.position else ""
        print(f"  {label:<38}{fmt_time(r.race.time):>16}{p:>8}{r.race.time - ours.time:>+10.2f}")

    if field is not None and field.check:
        rule("Model check: the whole race replayed with everyone's REAL strategy")
        print(f"  {'driver':<8}{'real':>6}{'sim':>6}{'real time':>14}{'simulated':>14}{'error':>10}")
        for row in field.check[:max(len(rows), 8)]:
            d = row.driver
            if d.race_time is None:
                continue
            print(f"  {d.abbreviation:<8}{'P' + str(d.position):>6}{'P' + str(row.sim_position):>6}"
                  f"{fmt_time(d.race_time):>14}{fmt_time(row.sim_time):>14}{row.sim_time - d.race_time:>+9.2f}s")
        print(f"  mean absolute error over all lead-lap finishers: {field.mae:.1f} s")
        print_error_breakdown(field, data, max(len(rows), 8))


def error_breakdown(row, data: RaceData) -> dict[str, float] | None:
    """Split one driver's replay error (simulated - real, s) by kind of lap.

    lap 1 | pit in/out laps | neutralised laps (SC/VSC) | green-flag running | other
    ("other" = laps without a real time, plus the start offset). Lets us see
    where the remaining error comes from rather than guess.
    """
    d = row.driver
    if d.race_time is None or not row.sim_laps:
        return None
    laps = data.laps[data.laps["Driver"] == d.abbreviation].set_index("LapNumber")
    neutral = {lap for laps_ in data.neutralised_laps().values() for lap in laps_}
    out = {"lap 1": 0.0, "pit laps": 0.0, "SC/VSC": 0.0, "green": 0.0}
    for n, sim in enumerate(row.sim_laps, start=1):
        if n not in laps.index or laps.at[n, "LapTimeS"] != laps.at[n, "LapTimeS"]:   # missing / NaN
            continue
        lap = laps.loc[n]
        key = ("lap 1" if n == 1 else "pit laps" if bool(lap["PitIn"]) or bool(lap["PitOut"])
               else "SC/VSC" if n in neutral else "green")
        out[key] += sim - float(lap["LapTimeS"])
    out["other"] = (row.sim_time - d.race_time) - sum(out.values())
    return out


def print_error_breakdown(field: FieldSetup, data: RaceData, n: int) -> None:
    rows = [(r.driver.abbreviation, error_breakdown(r, data)) for r in field.check[:n]]
    rows = [(code, b) for code, b in rows if b]
    if not rows:
        return
    keys = list(rows[0][1])
    print("\n  Where the error comes from (simulated - real, s, summed over each kind of lap):")
    print(f"  {'driver':<8}" + "".join(f"{k:>10}" for k in keys) + f"{'total':>10}")
    for code, b in rows:
        print(f"  {code:<8}" + "".join(f"{b[k]:>+10.2f}" for k in keys) + f"{sum(b.values()):>+10.2f}")
    mean_abs = {k: sum(abs(b[k]) for _, b in rows) / len(rows) for k in keys}
    print(f"  {'mean |e|':<8}" + "".join(f"{mean_abs[k]:>10.2f}" for k in keys))


# ---------------------------------------------------------------------------
# Written summary
# ---------------------------------------------------------------------------
def _stint_pace(cal: Calibration, c: Compound, age: float) -> float:
    f = cal.compounds[c]
    return f.pace_offset + f.deg_rate * age + f.curvature * age * age


def crossover_age(cal: Calibration, fast: Compound, slow: Compound, max_age: int = 60) -> int | None:
    """First tyre age at which a ``fast`` set is slower than a ``slow`` set of the same age."""
    for age in range(max_age + 1):
        if _stint_pace(cal, fast, age) > _stint_pace(cal, slow, age):
            return age
    return None


def summarise_differences(best: Strategy, ours: OurRace, rows: list[RealComparison],
                          cal: Calibration, cfg: RaceConfig, policy: Policy,
                          field: FieldSetup | None = None) -> list[str]:
    lines: list[str] = []
    # How well does the model replay the reference driver's own race? Gaps of
    # that size between strategies are within the model's error.
    ref_row = next((r for r in (field.check if field else []) if r.driver.abbreviation == cal.reference_driver), None)
    ref_error = (ref_row.sim_time - ref_row.driver.race_time
                 if ref_row and ref_row.driver.race_time is not None else None)
    if ref_error is not None and abs(ref_error) > 5.0:
        lines.append(f"CAUTION: replaying the real race, the model puts {cal.reference_driver}'s own "
                     f"strategy {ref_error:+.1f} s off the real result (mostly time "
                     f"{'lost' if ref_error > 0 else 'gained'} in simulated traffic). Differences of "
                     f"that size between strategies below are within the model's error.")
    sim_rows = [r for r in rows if r.race is not None]
    n = len(rows)
    ga_stops = len(best) - 1
    stop_counts = Counter(r.driver.pit_stops for r in rows)
    same = stop_counts.get(ga_stops, 0)
    others = ", ".join(f"{k}-stop x{v}" for k, v in sorted(stop_counts.items()))
    lines.append(f"Stops: the GA chose a {ga_stops}-stop race; the real top {n} ran {others}"
                 f" ({same} of {n} matched the GA).")

    real_starts = Counter(r.driver.stints[0].code for r in rows if r.driver.stints)
    real_seqs = Counter("-".join(s.code for s in r.driver.stints) for r in rows)
    ga_seq = "-".join(s.compound.value for s in best)
    lines.append(f"Compounds: the GA ran {ga_seq}; real sequences were "
                 + ", ".join(f"{k} x{v}" for k, v in real_seqs.most_common())
                 + f" (starts: {', '.join(f'{k} x{v}' for k, v in real_starts.most_common())}).")

    ga_pits = pit_laps(ours.driven)
    real_first = [r.driver.stints[0].end_lap for r in rows if len(r.driver.stints) > 1]
    if ga_pits and real_first:
        lines.append(f"Timing: the GA first pits on lap {ga_pits[0]} (stops on laps "
                     f"{', '.join(map(str, ga_pits))}); the real top {n} first pitted on laps "
                     f"{', '.join(map(str, real_first))}.")

    if sim_rows:
        best_real = min(sim_rows, key=lambda r: r.race.time)
        gain = best_real.race.time - ours.time
        car = f"{cal.reference_driver}'s car"
        place = (f" It finishes P{ours.position}; the best real plan finishes P{best_real.race.position}."
                 if ours.position else "")
        if gain > 0.05:
            lines.append(f"Time: in {car}, the GA plan beats the best real plan "
                         f"({best_real.driver.abbreviation}: {best_real.driver.strategy_text()}) by "
                         f"{gain:.2f} s.{place}")
        else:
            lines.append(f"Time: the GA plan is as fast as the best real plan "
                         f"({best_real.driver.abbreviation}: {best_real.driver.strategy_text()}), "
                         f"difference {gain:+.2f} s.{place}")
    if cfg.traffic.enabled:
        lines.append(f"Traffic: the GA car loses {ours.traffic_loss:.1f} s behind other cars. Pit "
                     f"timing that drops the car into clear air is part of what the GA optimises.")
    if cfg.reactive:
        if ours.reactions:
            fired = ", ".join(f"{why} on lap {lap}" for lap, why in ours.reactions)
            lines.append(f"Pit rules: '{policy}'. In this race they fired: {fired}.")
        elif policy.active:
            lines.append(f"Pit rules: '{policy}'. They never fired in this race: the plan was "
                         f"already timed well against the real field.")
        else:
            lines.append("Pit rules: the GA switched both reactive rules off; reacting to rivals "
                         "did not pay off here.")

    fitted = [c for c in COMPOUND_ORDER if c in cfg.compounds]
    for i, a in enumerate(fitted):
        for b in fitted[i + 1:]:
            fast, slow = (a, b) if cal.compounds[a].pace_offset <= cal.compounds[b].pace_offset else (b, a)
            gap = cal.compounds[slow].pace_offset - cal.compounds[fast].pace_offset
            age = crossover_age(cal, fast, slow)
            if age is not None and age > 0:
                lines.append(f"Why ({fast} vs {slow}): a new {fast} is {gap:.2f} s/lap quicker, but from "
                             f"about {age} laps old the {slow} is faster at the same age.")
            elif age is None:
                lines.append(f"Why ({fast} vs {slow}): in this race's data the {fast} is {gap:.2f} s/lap "
                             f"quicker when new and stays quicker as both age, so the {slow} is mainly "
                             f"useful to satisfy the two-compound rule or for very long stints.")
    lines.append(f"Each extra stop costs {cfg.pit_loss:.1f} s (+ warm-up on a cold Hard).")
    lines.append("Caveat: no safety cars, no tyre management and no driver errors are simulated, "
                 "and overtaking follows one simple rule. Read the GA's advantage as what this model "
                 "predicts, not as proof that the teams got it wrong.")
    return lines


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
COMPOUND_COLORS = {"SOFT": "#d7261e", "MEDIUM": "#e0b000", "HARD": "#8c8c8c", "UNKNOWN": "#cfcfcf",
                   "INTERMEDIATE": "#2e9e44", "WET": "#1f5fbf"}
LABEL_COLORS = {"MEDIUM": "black", "UNKNOWN": "black"}


def save_plot(result: GAResult, ours: OurRace, cal: Calibration, cfg: RaceConfig,
              rows: list[RealComparison], data: RaceData, path: Path, show: bool = False) -> None:
    """Three panels: GA convergence | calibrated tyre model | strategy chart."""
    try:
        import matplotlib
        if not show:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n(matplotlib not installed -- skipping plot; pip install matplotlib)")
        return

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
                         "axes.axisbelow": True, "font.size": 9, "hatch.linewidth": 0.5})
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17, 5.2),
                                        gridspec_kw={"width_ratios": [1, 1, 1.25]})
    mode = "vs the real field" if cfg.traffic.enabled else "clean air"
    fig.suptitle(f"{data.year} {data.event_name}: GA strategy vs real strategies "
                 f"({cal.reference_driver}'s car, {mode}, data: {data.source})", fontsize=11)

    # 1. Fitness progress.
    gens = [h.generation for h in result.history]
    best_so_far, running = [], float("inf")
    for h in result.history:
        running = min(running, h.best_time)
        best_so_far.append(running)
    ax1.plot(gens, [h.mean_time for h in result.history], color="#9aa5b1", lw=2, label="population mean")
    ax1.plot(gens, best_so_far, color="#1f4e9c", lw=2, label="best strategy")
    sims = [r.race.time for r in rows if r.race]
    if sims:
        ax1.axhline(min(sims), color="#444444", lw=1.2, ls="--", label="best real strategy (same car)")
    ax1.set_ylim(best_so_far[-1] - 2, best_so_far[-1] + 30)   # generation 0's mean is far off-scale
    ax1.set(xlabel="generation", ylabel="simulated race time (s)", title="GA fitness progress (lower is better)")
    ax1.legend(frameon=False, loc="upper right")

    # 2. Calibrated tyre model over the data it came from. Each lap is
    # corrected for car pace, race progress, dirty air and the fuel part of
    # wear, so what is left is the compound's pace vs tyre age.
    fl = cal.fit_laps
    eff = fl["Driver"].map(cal.driver_effects).fillna(0.0)
    comp = fl["Compound"].map(DRY_COMPOUNDS)
    deg = comp.map({c: f.deg_rate for c, f in cal.compounds.items()}).astype(float)
    fuel_part = deg * (cal.wear_units(fl["TyreAge"], fl["LapNumber"], fl["StintStart"]) - fl["TyreAge"])
    dirty = cal.dirty_air * fl["DirtyAir"].astype(float) if "DirtyAir" in fl else 0.0
    corrected = (fl["LapTimeS"] - cal.intercept - eff - cal.progress_slope * fl["LapNumber"]
                 - dirty - fuel_part)
    for c in COMPOUND_ORDER:
        f = cal.compounds[c]
        mask = comp == c
        color = COMPOUND_COLORS[c.name]
        if mask.any():
            ax2.scatter(fl.loc[mask, "TyreAge"], corrected[mask], s=8, color=color, alpha=0.25, lw=0)
        if f.source == "fitted":
            ages = list(range(0, f.max_age_seen + 1))
            ax2.plot(ages, [_stint_pace(cal, c, a) for a in ages], color=color, lw=2.2,
                     label=f"{c}: {f.pace_offset:+.2f} s, {f.deg_rate:.3f} s/lap"
                           + (f", curved" if f.curvature > 0 else ""))
    ax2.set_ylim(corrected.quantile(0.005) - 0.3, corrected.quantile(0.995) + 0.3)
    ax2.set(xlabel="tyre age (laps)",
            ylabel=f"lap time vs new {cal.reference_compound} (s)\n"
                   "corrected for car pace, fuel and dirty air",
            title=f"Calibrated degradation ({len(fl)} clean laps)")
    ax2.legend(frameon=False, loc="upper left")

    # 3. Strategy chart (the broadcast-style tyre graphic).
    label_ga = "GA (as raced)" if ours.reactions else "GA best"
    bars = [(label_ga, [(s.compound.name, s.laps, s.age) for s in ours.driven], ours.time, ours.position)]
    for r in rows:
        bars.append((f"P{r.driver.position} {r.driver.abbreviation}",
                     [(s.compound, s.laps, s.tyre_age_at_start) for s in r.driver.stints],
                     r.race.time if r.race else None, r.race.position if r.race else None))
    for y, (label, stints, sim_time, pos) in enumerate(bars):
        start = 0
        for compound, laps, age in stints:
            ax3.barh(y, laps, left=start, height=0.62, color=COMPOUND_COLORS.get(compound, "#cfcfcf"),
                     edgecolor="white", linewidth=2, hatch="//" if age else None)
            if laps >= 4:
                ax3.text(start + laps / 2, y, f"{compound[0]}{laps}", ha="center", va="center",
                         fontsize=8, color=LABEL_COLORS.get(compound, "white"), fontweight="bold")
            start += laps
        right = "" if sim_time is None else ("" if y == 0 else f"{sim_time - ours.time:+.1f} s")
        if pos:
            right = f"P{pos}  {right}".strip()
        ax3.text(data.total_laps + 1, y, right, va="center", fontsize=8, color="#333333")
    ax3.set_yticks(range(len(bars)), [b[0] for b in bars])
    ax3.invert_yaxis()
    ax3.set_xlim(0, data.total_laps + 13)
    ax3.grid(axis="y", visible=False)
    ax3.set(xlabel="lap", title="Strategies in the same car (right: simulated finish, time vs GA)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=COMPOUND_COLORS[c.name]) for c in COMPOUND_ORDER]
    handles.append(plt.Rectangle((0, 0), 1, 1, facecolor="#bbbbbb", hatch="///", edgecolor="white"))
    ax3.legend(handles, [str(c) for c in COMPOUND_ORDER] + ["used set"], frameon=False, ncol=4,
               loc="upper center", bbox_to_anchor=(0.5, -0.12))

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f"\nSaved plot to {display_path(path)}")
    if show:
        plt.show()
    plt.close(fig)
