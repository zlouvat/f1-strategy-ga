"""
real_race_report.py -- printing, written summary and plot for run_real_race.py
==============================================================================

Everything the real-race runner shows the user lives here, so the runner
itself is just the pipeline: load -> calibrate -> evolve -> compare.

* ``compare_with_real``      re-simulate the real top-N strategies in our model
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
from f1strategy.core.simulator import simulate_race
from f1strategy.core.strategy import Strategy, describe, pit_laps
from f1strategy.paths import display_path
from f1strategy.realdata.calibration import COMPOUND_ORDER, Calibration
from f1strategy.realdata.f1_data import DRY_COMPOUNDS, DriverRace, RaceData
from f1strategy.reporting.formatting import ascii_chart, fmt_time


# ---------------------------------------------------------------------------
# Comparison data
# ---------------------------------------------------------------------------
@dataclass
class RealComparison:
    """One real driver, with their strategy re-simulated by our model."""

    driver: DriverRace
    strategy: Strategy | None        # None if it cannot be simulated (lapped, wet tyres)
    sim_same_car: float | None       # their strategy in the reference car
    sim_own_car: float | None        # their strategy with their own car pace


def compare_with_real(data: RaceData, cal: Calibration, cfg: RaceConfig, top_n: int) -> list[RealComparison]:
    rows = []
    for d in data.top(top_n):
        s = d.as_strategy(data.total_laps)
        same = own = None
        if s is not None:
            same = simulate_race(s, cfg).total_time
            own = simulate_race(s, cfg, pace_offset=cal.driver_effects.get(d.abbreviation, 0.0)).total_time
        rows.append(RealComparison(d, s, same, own))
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


def print_calibration(cal: Calibration, cfg: RaceConfig, data: RaceData) -> None:
    rule("Calibration: model parameters estimated from the real laps (see calibration.py)")
    total = len(data.laps)
    print(f"Clean laps used: {len(cal.fit_laps)} of {total}. Dropped:")
    for reason, n in cal.excluded.items():
        print(f"  {n:>5}  {reason}")
    print(f"\nFitted model:  lap = base + driver + compound offset + deg x tyre_age + k x lap")
    print(f"  residual std {cal.residual_std:.3f} s  (how far a clean lap typically is from the model)\n")
    print(f"  {'compound':<9}{'source':<8}{'offset vs new ' + cal.reference_compound.name.title():>20}"
          f"{'deg s/lap':>11}{'clean laps':>12}{'drivers':>9}{'longest stint':>15}")
    for c in COMPOUND_ORDER:
        f = cal.compounds[c]
        flag = "" if c in cfg.compounds else "   (not offered to the GA)"
        print(f"  {str(c):<9}{f.source:<8}{f.pace_offset:>+20.3f}{f.deg_rate:>11.3f}"
              f"{f.clean_laps:>12}{f.drivers:>9}{f.max_age_seen + 1:>12} laps{flag}")
    k = cal.progress_slope
    print(f"\n  race progress k        {k:+.3f} s/lap ({cal.progress_source}; fuel burn + track grip; "
          f"{abs(k) * (data.total_laps - 1):.1f} s from lap 1 to the end)")
    samples = cal.pit_loss_samples
    extra = (f"median of {len(samples)} green-flag stops, range {min(samples):.1f}-{max(samples):.1f} s"
             if samples else "")
    print(f"  pit-stop loss          {cal.pit_loss:.2f} s ({cal.pit_loss_source}{'; ' + extra if extra else ''})")
    print(f"  start penalty (lap 1)  {cal.start_penalty:.2f} s ({cal.start_penalty_source})")
    print(f"  reference car          {cal.reference_driver}: base lap {cfg.base_lap_time:.3f} s "
          f"(empty tank, new {cal.reference_compound.name.title()})")
    fastest = sorted(cal.driver_effects.items(), key=lambda kv: kv[1])[:6]
    print("  car+driver pace        " + ", ".join(f"{d} {v:+.2f}" for d, v in fastest) + "  (s/lap)")
    print(f"\nPriors (assumed, not measured): start fuel {cfg.start_fuel_kg:.0f} kg, cliff rate "
          f"{cfg.tire_models[Compound.SOFT].cliff_rate:.2f} s/lap^2 beyond the longest real stint.")
    for note in cal.notes:
        print(f"note: {note}")


def print_ga_result(result: GAResult, cfg: RaceConfig, elapsed: float) -> None:
    print(f"\nFinished after {result.generations_run} generations "
          f"({'plateau' if result.stopped_early else 'generation limit'}), "
          f"{result.evaluations} race simulations, {elapsed:.2f} s.\n")
    print(ascii_chart([h.best_time for h in result.history], title="Best race time (s) per generation"))

    race = simulate_race(result.best_strategy, cfg, record_laps=True)
    rule("Best evolved strategy")
    print(f"{describe(result.best_strategy)}")
    print(f"Simulated race time: {fmt_time(race.total_time)} ({race.total_time:.3f} s)\n")
    print(f"  {'stint':>5}  {'tyre':<7}{'laps':>5}  {'laps':>8}  {'avg lap':>8}  {'first':>8}  {'last':>8}")
    for i, stint in enumerate(result.best_strategy):
        laps = [r for r in race.laps if r.stint == i]
        pace = [r.lap_time - (cfg.pit_loss if r.pitted else 0.0) for r in laps]
        print(f"  {i + 1:>5}  {str(stint.compound):<7}{stint.laps:>5}  "
              f"{laps[0].lap:>3}-{laps[-1].lap:<4}  {sum(pace) / len(pace):>8.3f}  "
              f"{pace[0]:>8.3f}  {pace[-1]:>8.3f}")
    print(f"  (lap times exclude the {cfg.pit_loss:.1f} s pit loss; lap 1 includes the start)")


def print_comparison(rows: list[RealComparison], ga_time: float, cal: Calibration, data: RaceData) -> None:
    rule(f"The real race: top {len(rows)} ({data.year} {data.event_name})")
    winner_time = next((r.driver.race_time for r in rows if r.driver.race_time), None)
    print(f"  {'pos':<4}{'driver':<22}{'team':<18}{'stops':>5}  {'strategy (* = used set)':<28}"
          f"{'race time':>12}{'gap':>9}")
    for r in rows:
        d = r.driver
        t = fmt_time(d.race_time) if d.race_time else d.status
        gap = f"+{d.race_time - winner_time:.3f}" if d.race_time and winner_time and d.race_time != winner_time else ""
        print(f"  P{d.position:<3}{d.full_name[:21]:<22}{d.team[:17]:<18}{d.pit_stops:>5}  "
              f"{d.strategy_text():<28}{t:>12}{gap:>9}")

    rule(f"Strategy face-off: every strategy driven by the SAME car ({cal.reference_driver}), clean air")
    print(f"  {'strategy':<38}{'simulated time':>16}{'vs GA':>10}")
    print(f"  {'GA best':<38}{fmt_time(ga_time):>16}{'--':>10}")
    for r in sorted(rows, key=lambda r: r.sim_same_car or float("inf")):
        label = f"{r.driver.abbreviation}'s  {r.driver.strategy_text()}"
        if r.sim_same_car is None:
            print(f"  {label:<38}{'(cannot simulate)':>16}")
        else:
            print(f"  {label:<38}{fmt_time(r.sim_same_car):>16}{r.sim_same_car - ga_time:>+10.2f}")

    rule("Model check: each driver's real strategy simulated with THEIR car pace vs reality")
    print(f"  {'driver':<8}{'real time':>12}{'simulated':>12}{'difference':>12}   "
          f"(real is slower: traffic, tyre saving, lap 1 position fights)")
    for r in rows:
        if r.sim_own_car is None or r.driver.race_time is None:
            continue
        diff = r.driver.race_time - r.sim_own_car
        print(f"  {r.driver.abbreviation:<8}{fmt_time(r.driver.race_time):>12}"
              f"{fmt_time(r.sim_own_car):>12}{diff:>+11.2f}s  ({100 * diff / r.driver.race_time:+.2f}%)")


# ---------------------------------------------------------------------------
# Written summary
# ---------------------------------------------------------------------------
def crossover_age(cal: Calibration, fast: Compound, slow: Compound) -> float | None:
    """Tyre age at which a ``fast`` set becomes slower than a ``slow`` set of the same age.

    Solves offset_fast + deg_fast * age = offset_slow + deg_slow * age.
    """
    f, s = cal.compounds[fast], cal.compounds[slow]
    if f.deg_rate <= s.deg_rate:
        return None
    return (s.pace_offset - f.pace_offset) / (f.deg_rate - s.deg_rate)


def summarise_differences(best: Strategy, ga_time: float, rows: list[RealComparison],
                          cal: Calibration, cfg: RaceConfig) -> list[str]:
    lines: list[str] = []
    sim_rows = [r for r in rows if r.strategy is not None]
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

    ga_pits = pit_laps(best)
    real_first = [r.driver.stints[0].end_lap for r in rows if len(r.driver.stints) > 1]
    if ga_pits and real_first:
        lines.append(f"Timing: the GA first pits on lap {ga_pits[0]} (stops on laps "
                     f"{', '.join(map(str, ga_pits))}); the real top {n} first pitted on laps "
                     f"{', '.join(map(str, real_first))}.")

    if sim_rows:
        best_real = min(sim_rows, key=lambda r: r.sim_same_car)
        gain = best_real.sim_same_car - ga_time
        if gain > 0.05:
            lines.append(f"Time: in the same car and clean air, the GA plan beats the best real plan "
                         f"({best_real.driver.abbreviation}: {best_real.driver.strategy_text()}) by "
                         f"{gain:.2f} s over {cfg.total_laps} laps.")
        else:
            lines.append(f"Time: the GA plan is as fast as the best real plan "
                         f"({best_real.driver.abbreviation}: {best_real.driver.strategy_text()}), "
                         f"difference {gain:+.2f} s -- the teams found the model's optimum too.")

    # Explain the trade-offs the GA is exploiting, straight from the calibration.
    fitted = [c for c in COMPOUND_ORDER if c in cfg.compounds]
    for i, a in enumerate(fitted):
        for b in fitted[i + 1:]:
            # "fast" = the compound that is quicker on a new set in THIS race's data.
            fast, slow = (a, b) if cal.compounds[a].pace_offset <= cal.compounds[b].pace_offset else (b, a)
            f, s = cal.compounds[fast], cal.compounds[slow]
            gap = s.pace_offset - f.pace_offset
            age = crossover_age(cal, fast, slow)
            if age is not None:
                lines.append(f"Why ({fast} vs {slow}): a new {fast} is {gap:.2f} s/lap quicker, but "
                             f"loses {f.deg_rate:.3f} vs {s.deg_rate:.3f} s per lap of age, so after "
                             f"about {age:.0f} laps the {slow} is faster at the same age.")
            else:
                why = (f"stints longer than anyone ran on the {fast} ({f.max_age_seen + 1} laps), "
                       f"where the model's cliff penalty starts"
                       if s.max_age_seen > f.max_age_seen else "satisfying the two-compound rule")
                lines.append(f"Why ({fast} vs {slow}): in this race's data the {fast} is {gap:.2f} s/lap "
                             f"quicker when new AND wears no faster ({f.deg_rate:.3f} vs "
                             f"{s.deg_rate:.3f} s/lap), so the {slow} is only useful for {why}.")
    lines.append(f"Each extra stop costs {cfg.pit_loss:.1f} s, which is what limits the GA to "
                 f"{len(best) - 1} stop(s).")

    real_start = real_starts.most_common(1)[0][0] if real_starts else None
    if real_start and best[0].compound.value != real_start:
        name = {c.value: str(c) for c in Compound}.get(real_start, real_start)
        lines.append(f"Stint order: the GA starts on {best[0].compound} while most real cars started on "
                     f"{name}. In this model, wear does not depend on fuel load, so the order of "
                     f"stints barely changes the time. Real teams pick the start tyre for launch grip "
                     f"and track position, which a clean-air model cannot reward.")
    lines.append("Caveat: the model has no traffic, safety cars or tyre management, and teams "
                 "also value track position. So read the GA's advantage as an upper bound for "
                 "this tyre model, not as proof that the teams got it wrong.")
    return lines


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
COMPOUND_COLORS = {"SOFT": "#d7261e", "MEDIUM": "#e0b000", "HARD": "#8c8c8c", "UNKNOWN": "#cfcfcf",
                   "INTERMEDIATE": "#2e9e44", "WET": "#1f5fbf"}
LABEL_COLORS = {"MEDIUM": "black", "UNKNOWN": "black"}


def save_plot(result: GAResult, cal: Calibration, cfg: RaceConfig, rows: list[RealComparison],
              data: RaceData, path: Path, show: bool = False) -> None:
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
                         "axes.axisbelow": True, "font.size": 9})
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17, 5.2),
                                        gridspec_kw={"width_ratios": [1, 1, 1.25]})
    fig.suptitle(f"{data.year} {data.event_name}: GA strategy vs real strategies "
                 f"(car: {cal.reference_driver}, data: {data.source})", fontsize=11)

    # 1. Fitness progress.
    gens = [h.generation for h in result.history]
    best_so_far, running = [], float("inf")
    for h in result.history:
        running = min(running, h.best_time)
        best_so_far.append(running)
    ax1.plot(gens, [h.mean_time for h in result.history], color="#9aa5b1", lw=2, label="population mean")
    ax1.plot(gens, best_so_far, color="#1f4e9c", lw=2, label="best strategy")
    sims = [r.sim_same_car for r in rows if r.sim_same_car]
    if sims:
        ax1.axhline(min(sims), color="#444444", lw=1.2, ls="--", label="best real strategy (same car)")
    ax1.set_ylim(best_so_far[-1] - 2, best_so_far[-1] + 25)   # generation 0's mean is far off-scale
    ax1.set(xlabel="generation", ylabel="simulated race time (s)", title="GA fitness progress (lower is better)")
    ax1.legend(frameon=False, loc="upper right")

    # 2. Calibrated tyre model over the data it came from.
    fl = cal.fit_laps
    eff = fl["Driver"].map(cal.driver_effects).fillna(0.0)
    corrected = fl["LapTimeS"] - cal.intercept - eff - cal.progress_slope * fl["LapNumber"]
    for c in COMPOUND_ORDER:
        f = cal.compounds[c]
        mask = fl["Compound"].map(DRY_COMPOUNDS) == c
        color = COMPOUND_COLORS[c.name]
        if mask.any():
            ax2.scatter(fl.loc[mask, "TyreAge"], corrected[mask], s=8, color=color, alpha=0.25, lw=0)
        if f.source == "fitted":
            ages = [0, f.max_age_seen]
            ax2.plot(ages, [f.pace_offset + f.deg_rate * a for a in ages], color=color, lw=2.2,
                     label=f"{c}: {f.pace_offset:+.2f} s + {f.deg_rate:.3f} s/lap")
    ax2.set_ylim(corrected.quantile(0.005) - 0.3, corrected.quantile(0.995) + 0.3)
    ax2.set(xlabel="tyre age (laps)",
            ylabel=f"lap time vs new {cal.reference_compound.name.title()} (s)\n"
                   "corrected for car pace and fuel",
            title=f"Calibrated degradation ({len(fl)} clean laps)")
    ax2.legend(frameon=False, loc="upper left")

    # 3. Strategy chart (the broadcast-style tyre graphic).
    bars = [("GA best", [(s.compound.name, s.laps) for s in result.best_strategy], result.best_time)]
    for r in rows:
        bars.append((f"P{r.driver.position} {r.driver.abbreviation}",
                     [(s.compound, s.laps) for s in r.driver.stints], r.sim_same_car))
    for y, (label, stints, sim_time) in enumerate(bars):
        start = 0
        for compound, laps in stints:
            ax3.barh(y, laps, left=start, height=0.62, color=COMPOUND_COLORS.get(compound, "#cfcfcf"),
                     edgecolor="white", linewidth=2)
            if laps >= 4:
                ax3.text(start + laps / 2, y, f"{compound[0]}{laps}", ha="center", va="center",
                         fontsize=8, color=LABEL_COLORS.get(compound, "white"), fontweight="bold")
            start += laps
        delta = "" if y == 0 or sim_time is None else f"{sim_time - result.best_time:+.1f} s"
        ax3.text(data.total_laps + 1, y, delta, va="center", fontsize=8, color="#333333")
    ax3.set_yticks(range(len(bars)), [b[0] for b in bars])
    ax3.invert_yaxis()
    ax3.set_xlim(0, data.total_laps + 8)
    ax3.grid(axis="y", visible=False)
    ax3.set(xlabel="lap", title="Strategies (right: simulated time vs GA, same car)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=COMPOUND_COLORS[c.name]) for c in COMPOUND_ORDER]
    ax3.legend(handles, [str(c) for c in COMPOUND_ORDER], frameon=False, ncol=3,
               loc="upper center", bbox_to_anchor=(0.5, -0.12))

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f"\nSaved plot to {display_path(path)}")
    if show:
        plt.show()
    plt.close(fig)
