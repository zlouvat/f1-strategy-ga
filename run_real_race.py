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
* The simulated car is the reference driver's car (default: the winner),
  racing alone in clean air. Every real strategy is re-simulated in the *same*
  car, so "GA vs real" compares strategies, not drivers, traffic or luck.
* The real race times are shown too, plus a model check: each driver's
  real strategy simulated with *their* car pace, compared with their real time.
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
from f1strategy.paths import display_path, real_race_output_dir
from f1strategy.realdata.calibration import CalibrationError, calibrate
from f1strategy.realdata.f1_data import DataLoadError, load_race
from f1strategy.reporting.formatting import Tee, fmt_time
from f1strategy.reporting.real_race_report import (
    compare_with_real,
    print_calibration,
    print_comparison,
    print_ga_result,
    print_race_summary,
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
    )


def run_pipeline(args: argparse.Namespace, settings: RealRaceSettings, data, out_dir: Path) -> int:
    """Calibrate -> evolve -> compare -> plot, for an already loaded race."""
    print_race_summary(data)

    # 2. Calibration.
    reference = settings.reference_driver or data.winner.abbreviation
    try:
        data.driver(reference)
        cal = calibrate(data, settings, reference)
    except (KeyError, CalibrationError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    max_stint = args.max_stint or data.total_laps - args.min_stint
    race_cfg = cal.to_race_config(
        data.total_laps, settings,
        event_label=f"{data.year} {data.event_name}",
        min_stint=args.min_stint, max_stint=max_stint, max_pit_stops=args.max_stops,
    )
    print_calibration(cal, race_cfg, data)

    # 3. Genetic algorithm (knows nothing about the data, only the fitness function).
    ga_cfg = GAConfig(population_size=args.pop, generations=args.gens, patience=args.patience,
                      seed=None if args.seed == -1 else args.seed)
    rule(f"Genetic algorithm: pop {ga_cfg.population_size}, <= {ga_cfg.generations} generations, "
         f"tournament {ga_cfg.tournament_size}, elitism {ga_cfg.elitism}, seed {ga_cfg.seed}")
    print(f"Rules: stints {race_cfg.min_stint}-{race_cfg.max_stint} laps, <= {race_cfg.max_pit_stops} stops, "
          f">= 2 compounds from {', '.join(str(c) for c in race_cfg.compounds)}\n")
    t0 = time.perf_counter()
    result = GeneticAlgorithm(race_cfg, ga_cfg).run(verbose=not args.quiet, format_time=fmt_time)
    print_ga_result(result, race_cfg, time.perf_counter() - t0)

    if args.exhaustive:
        t1 = time.perf_counter()
        bf, bf_time, n = exhaustive_search(race_cfg, max_stops=2)
        print(f"\nBrute force over {n} legal strategies with <= 2 stops ({time.perf_counter() - t1:.1f} s): "
              f"{describe(bf)}  {fmt_time(bf_time)}  -> GA {result.best_time - bf_time:+.3f} s")

    # 4. Comparison with the real race.
    rows = compare_with_real(data, cal, race_cfg, settings.top_n)
    print_comparison(rows, result.best_time, cal, data)
    rule("Summary: how the evolved strategy differs from the real ones")
    for line in summarise_differences(result.best_strategy, result.best_time, rows, cal, race_cfg):
        print(f"* {line}")

    if not args.no_plot:
        save_plot(result, cal, race_cfg, rows, data, out_dir / "strategy_comparison.png", show=args.show)
    return 0


if __name__ == "__main__":
    sys.exit(main())
