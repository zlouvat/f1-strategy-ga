"""
run_real_race.py -- evolve a strategy for a REAL race and compare it with reality
================================================================================

Pipeline (each step lives in its own module of the f1strategy package):

    realdata/f1_data.py          load the race with FastF1 (or OpenF1) -> normalised lap table
    realdata/calibration.py      clean laps -> least-squares tyre model, pit loss, start penalty
    config.py                    RaceConfig built from the calibration; GA settings
    core/strategy.py             genotype = list of (compound, laps) stints + repair()
    core/simulator.py            lap-by-lap race simulation = fitness (total race time)
    core/genetic_algorithm.py    tournament selection, lap-cut crossover, mutation, elitism
    reporting/real_race_report.py  console report, written summary, plot
    run_real_race.py             this file: runs the pipeline

Output goes to output/real_race/<year>_<event>/ : the plot (strategy_comparison.png)
and a copy of everything printed (report.txt).

Installation
------------
    pip install fastf1 matplotlib        # also installs numpy and pandas

Since FastF1 3.10, Formula 1's timing server needs a signed-in F1 account with
an F1 TV subscription. To use FastF1 directly, set your credentials first:

    PowerShell:  $env:F1_USERNAME = "you@example.com"; $env:F1_PASSWORD = "..."
    bash:        export F1_USERNAME=you@example.com F1_PASSWORD=...

Without credentials the loader automatically uses OpenF1 (https://openf1.org),
which serves the same official timing data for free. Everything after loading
is identical. Downloads are cached in cache/, so later runs are offline.

Running
-------
    python run_real_race.py                                  # 2024 Spanish GP, winner's car
    python run_real_race.py --year 2024 --event Monza        # 2024 Italian GP
    python run_real_race.py --year 2025 --event "Spanish Grand Prix"
    python run_real_race.py --driver NOR                     # simulate Norris's car
    python run_real_race.py --source fastf1                  # force FastF1
    python run_real_race.py --pop 100 --gens 300 --seed 7
    python run_real_race.py --exhaustive                     # check the GA by brute force
    python run_real_race.py --help

Main design choices
-------------------
* The GA never sees the data. It only calls ``fitness(strategy) -> seconds``.
  The data only reaches the simulator through calibrated parameters.
* The simulated car is the reference driver's car (default: the winner). It
  races the real field: every other finisher with their fitted pace, real
  strategy, real tyre sets and real lap-1 position (realdata/field.py).
* It may only use the tyre sets that driver had (used sets at their real age).
* The GA evolves a plan plus reactive pit rules (cover an undercut, undercut
  when stuck); --no-reactive evolves the plan alone, --no-traffic races alone.
* Every real top-5 strategy is re-run in the *same* car and field, so "GA vs
  real" compares strategies, not drivers. A model check replays the whole race
  with everybody's real strategy and compares it with the real result.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from f1strategy.config import GAConfig, RealRaceSettings
from f1strategy.core.genetic_algorithm import GeneticAlgorithm
from f1strategy.core.search import exhaustive_search
from f1strategy.core.strategy import describe
from f1strategy.paths import REPLAY_DATA_DIR, WEB_DATA_DIR, display_path, real_race_output_dir, slugify
from f1strategy.realdata.calibration import CalibrationError, calibrate, tyre_inventory
from f1strategy.realdata.f1_data import DataLoadError, load_race
from f1strategy.realdata.field import calibrate_field
from f1strategy.reporting.formatting import Tee, fmt_time
from f1strategy.reporting.replay_export import export_replay
from f1strategy.reporting.web_export import export_race
from f1strategy.reporting.real_race_report import (
    compare_with_real,
    print_calibration,
    print_comparison,
    print_ga_result,
    print_race_summary,
    race_in_field,
    rule,
    save_plot,
    summarise_differences,
)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    s, g = RealRaceSettings(), GAConfig()
    p = argparse.ArgumentParser(description="Evolve an F1 strategy calibrated on a real race.")
    p.add_argument("--year", type=int, default=s.year)
    p.add_argument("--event", default=str(s.event), help="event name or round number (e.g. Monza, 'Spanish Grand Prix', 10)")
    p.add_argument("--session", default=s.session, help="R = race (default)")
    p.add_argument("--source", choices=["auto", "fastf1", "openf1"], default="auto",
                   help="data source (auto: FastF1 if signed in/cached, else OpenF1)")
    p.add_argument("--driver", default=s.reference_driver, help="reference car, e.g. NOR (default: winner)")
    p.add_argument("--top", type=int, default=s.top_n, help="real drivers to compare against")
    p.add_argument("--cache-dir", default=s.cache_dir)
    p.add_argument("--pit-loss", type=float, default=s.pit_loss_override, help="override the measured pit loss (s)")
    p.add_argument("--start-fuel", type=float, default=s.start_fuel_kg, help="start fuel in kg (prior)")
    p.add_argument("--cliff-rate", type=float, default=s.cliff_rate, help="s/lap^2 beyond the longest real stint")
    p.add_argument("--all-compounds", action="store_true", help="let the GA use compounds nobody raced on (priors)")
    p.add_argument("--no-traffic", action="store_true", help="race alone in clean air (no real field)")
    p.add_argument("--no-reactive", action="store_true", help="evolve the pit plan only, no reactive pit rules")
    p.add_argument("--sets", default=None,
                   help='tyre sets available, e.g. "S3 S0 M0 M0 H0" (compound + age); default: from the data')
    p.add_argument("--unlimited-sets", action="store_true", help="ignore tyre allocation (any number of new sets)")
    p.add_argument("--max-stops", type=int, default=3)
    p.add_argument("--min-stint", type=int, default=5)
    p.add_argument("--max-stint", type=int, default=None, help="default: race distance - min stint")
    p.add_argument("--pop", type=int, default=g.population_size)
    p.add_argument("--gens", type=int, default=g.generations)
    p.add_argument("--patience", type=int, default=g.patience)
    p.add_argument("--seed", type=int, default=g.seed, help="-1 = random")
    p.add_argument("--exhaustive", action="store_true", help="brute-force all <= 2-stop strategies to check the GA")
    p.add_argument("--output-dir", default=None,
                   help="where to save the plot and report.txt (default: output/real_race/<year>_<event>/)")
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--export-web", action="store_true",
                   help="also write docs/data/<year>_<event>.json for the project page's Strategy Lab")
    p.add_argument("--export-replay", action="store_true",
                   help="also write docs/replay/data/<year>_<event>.json for the 3D race replay")
    p.add_argument("--show", action="store_true", help="also open the plot window")
    p.add_argument("--quiet", action="store_true", help="no per-generation output")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    settings = settings_from_args(args)

    # 1. Data.
    print(f"Loading {settings.year} '{settings.event}' ({settings.session}) ...")
    try:
        data = load_race(settings, source=args.source)
    except DataLoadError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    # Everything printed from here on is also saved to report.txt.
    out_dir = Path(args.output_dir) if args.output_dir else real_race_output_dir(data.year, data.event_name)
    with Tee(out_dir / "report.txt"):
        status = run_pipeline(args, settings, data, out_dir)
    if status == 0:
        print(f"Saved the full report to {display_path(out_dir / 'report.txt')}")
    return status


def settings_from_args(args: argparse.Namespace) -> RealRaceSettings:
    return RealRaceSettings(
        year=args.year,
        event=int(args.event) if str(args.event).isdigit() else args.event,
        session=args.session,
        cache_dir=args.cache_dir,
        reference_driver=args.driver.upper() if args.driver else None,
        top_n=args.top,
        start_fuel_kg=args.start_fuel,
        cliff_rate=args.cliff_rate,
        pit_loss_override=args.pit_loss,
        use_unfitted_compounds=args.all_compounds,
        use_traffic=not args.no_traffic,
        reactive=not args.no_reactive and not args.no_traffic,
        tyre_sets_override=args.sets,
    )


def run_pipeline(args: argparse.Namespace, settings: RealRaceSettings, data, out_dir: Path) -> int:
    """Calibrate -> build the field -> evolve -> compare -> plot, for an already loaded race."""
    print_race_summary(data)

    # 2. Calibration: tyre model, pit loss, lap 1 (realdata/calibration.py).
    reference = settings.reference_driver or data.winner.abbreviation
    try:
        ref_driver = data.driver(reference)
        cal = calibrate(data, settings, reference)
    except (KeyError, CalibrationError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    limits = dict(min_stint=args.min_stint, max_stint=args.max_stint or data.total_laps - args.min_stint,
                  max_pit_stops=args.max_stops)
    label = f"{data.year} {data.event_name}"
    base_cfg = cal.to_race_config(data.total_laps, settings, event_label=label, **limits)

    # 3. The real field and how hard it is to overtake (realdata/field.py).
    field = None
    if settings.use_traffic:
        try:
            field = calibrate_field(data, cal, base_cfg, settings, reference)
        except ValueError as exc:
            print(f"note: racing in clean air, the field could not be built ({exc})")

    # 4. Tyre sets the reference driver had, then the final race configuration.
    sets = None if args.unlimited_sets else tyre_inventory(ref_driver, settings)
    race_cfg = cal.to_race_config(data.total_laps, settings, event_label=label, **limits,
                                  traffic=field.traffic if field else None, tyre_sets=sets,
                                  reactive=settings.reactive)
    try:
        race_cfg.validate()
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print_calibration(cal, race_cfg, data, field)

    # 5. Genetic algorithm (knows nothing about the data, only the fitness function).
    ga_cfg = GAConfig(population_size=args.pop, generations=args.gens, patience=args.patience,
                      seed=None if args.seed == -1 else args.seed)
    rule(f"Genetic algorithm: pop {ga_cfg.population_size}, <= {ga_cfg.generations} generations, "
         f"tournament {ga_cfg.tournament_size}, elitism {ga_cfg.elitism}, seed {ga_cfg.seed}")
    mode = ("real field + reactive pit rules" if race_cfg.reactive else
            "real field" if race_cfg.traffic.enabled else "clean air")
    print(f"Race: {mode}. Rules: stints {race_cfg.min_stint}-{race_cfg.max_stint} laps, "
          f"<= {race_cfg.max_pit_stops} stops, >= 2 compounds from "
          f"{', '.join(str(c) for c in race_cfg.compounds)}"
          f"{', limited tyre sets' if race_cfg.tyre_sets else ''}\n")
    t0 = time.perf_counter()
    result = GeneticAlgorithm(race_cfg, ga_cfg).run(verbose=not args.quiet, format_time=fmt_time)
    elapsed = time.perf_counter() - t0
    ours = race_in_field(result.best_strategy, race_cfg, result.best_policy)
    print_ga_result(result, ours, race_cfg, elapsed)

    if args.exhaustive:
        t1 = time.perf_counter()
        print("\nBrute force over every legal plan with <= 2 stops (no pit rules) ...")
        bf, bf_time, n = exhaustive_search(race_cfg, max_stops=2)
        print(f"  {n} plans in {time.perf_counter() - t1:.1f} s. Best: {describe(bf)}  {fmt_time(bf_time)}"
              f"  -> GA {result.best_time - bf_time:+.3f} s")

    # 6. Comparison with the real race.
    rows = compare_with_real(data, race_cfg, settings.top_n)
    print_comparison(rows, ours, cal, data, field)
    rule("Summary: how the evolved strategy differs from the real ones")
    for line in summarise_differences(result.best_strategy, ours, rows, cal, race_cfg, result.best_policy, field):
        print(f"* {line}")

    if not args.no_plot:
        save_plot(result, ours, cal, race_cfg, rows, data, out_dir / "strategy_comparison.png", show=args.show)
    if args.export_web:
        path = export_race(WEB_DATA_DIR / f"{data.year}_{slugify(data.event_name)}.json", data, cal,
                           race_cfg, result, ours, rows, field,
                           ga_settings={"population_size": ga_cfg.population_size,
                                        "tournament_size": ga_cfg.tournament_size,
                                        "elitism": ga_cfg.elitism, "seed": ga_cfg.seed})
        print(f"Saved the Strategy Lab data to {display_path(path)}")
    if args.export_replay:
        try:
            path = export_replay(REPLAY_DATA_DIR / f"{data.year}_{slugify(data.event_name)}.json",
                                 settings, data, cal, race_cfg, result, ours)
            print(f"Saved the 3D replay data to {display_path(path)}")
        except (ValueError, DataLoadError) as exc:
            print(f"note: no 3D replay data ({exc})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
