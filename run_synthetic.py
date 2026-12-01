"""
run_synthetic.py -- the synthetic (fictional 10-car Bahrain) experiment
=======================================================================

What it does
------------
Evolves a Formula 1 race strategy (which tire compounds to use and on which
laps to pit) for one dry race on one track. Each individual in the population
is a complete strategy, e.g. ``M22 -> H35`` (start on Mediums, pit at the end
of lap 22, finish on Hards). Its fitness is the total race time produced by a
lap-by-lap simulator; the GA minimises it.

Project layout (modules in the f1strategy package)
--------------------------------------------------
    config.py                  all parameters (track, tires, fuel, rules, GA settings)
    core/simulator.py          lap-by-lap race simulator = fitness function
    core/strategy.py           representation (list of stints), random init, repair
    core/genetic_algorithm.py  tournament selection, lap-cut crossover, mutation, loop
    reporting/visualize.py     interactive HTML race report (replay, tire chart, lap times)
    run_synthetic.py           this file: runs an experiment and reports the result

How to run (Python 3.10+, standard library only)
------------------------------------------------
    python run_synthetic.py                    # default 57-lap race, seed 42
    python run_synthetic.py --laps 70 --pit-loss 19
    python run_synthetic.py --pop 100 --gens 300 --seed 7
    python run_synthetic.py --max-stops 2 --no-fuel
    python run_synthetic.py --lap-table        # print every lap of the best strategy
    python run_synthetic.py --exhaustive       # check GA against brute force (<= 2 stops)
    python run_synthetic.py --open             # also open the HTML report in your browser
    python run_synthetic.py --plot             # also save a matplotlib figure
    python run_synthetic.py --help             # every option

Output goes to output/synthetic/ (race_report.html, fitness_progress.png).
To change tire degradation, edit ``DEFAULT_TIRE_MODELS`` in f1strategy/config.py.
"""

from __future__ import annotations

import argparse
import time

from f1strategy.config import Compound, GAConfig, RaceConfig
from f1strategy.core.genetic_algorithm import GAResult, GeneticAlgorithm
from f1strategy.core.search import exhaustive_search
from f1strategy.core.simulator import FieldResult, FieldSimulator, RaceResult, simulate_race
from f1strategy.core.strategy import Strategy, describe, reference_strategies
from f1strategy.paths import SYNTHETIC_OUTPUT_DIR, display_path
from f1strategy.reporting.formatting import ascii_chart, fmt_time
from f1strategy.reporting.visualize import write_report


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------
def run_our_race(strategy: Strategy, cfg: RaceConfig) -> tuple[RaceResult, FieldResult | None]:
    """Our car's race (laps include traffic when it is on) + the whole field."""
    if cfg.traffic.enabled:
        field_result = FieldSimulator(cfg).run(strategy)
        return field_result.us.result, field_result
    return simulate_race(strategy, cfg, record_laps=True), None


def print_strategy_report(strategy: Strategy, cfg: RaceConfig, lap_table: bool = False) -> None:
    result, field_result = run_our_race(strategy, cfg)
    print(f"\nBest strategy: {describe(strategy)}")
    print(f"Race time:     {fmt_time(result.total_time)}  ({result.total_time:.3f} s)")
    if field_result:
        us = field_result.us
        print(f"Result:        P{us.finish_position} of {len(field_result.cars)} "
              f"(started P{us.grid_position}), {us.time_in_traffic:.1f} s lost in traffic, "
              f"{sum(l.overtakes for l in result.laps)} on-track passes")
    print()

    print(f"{'stint':>5}  {'tire':<7}{'laps':>5}  {'lap range':>10}  {'stint time':>11}  "
          f"{'avg lap':>8}  {'first':>8}  {'last':>8}  {'traffic':>8}")
    for i, stint in enumerate(strategy):
        laps = [r for r in result.laps if r.stint == i]
        # Report pure-pace lap times (pit loss excluded) so stints are comparable.
        pace = [r.lap_time - (cfg.pit_loss if r.pitted else 0.0) for r in laps]
        total = sum(r.lap_time for r in laps)
        rng_str = f"{laps[0].lap}-{laps[-1].lap}"
        print(f"{i + 1:>5}  {str(stint.compound):<7}{stint.laps:>5}  {rng_str:>10}  "
              f"{total:>11.3f}  {sum(pace) / len(pace):>8.3f}  {pace[0]:>8.3f}  {pace[-1]:>8.3f}"
              f"  {sum(r.held_up for r in laps):>7.2f}s")
    print(f"(pit stops: {result.pit_stops} x {cfg.pit_loss:.1f} s included in stint times; "
          f"lap 1 includes the standing start)")

    if field_result:
        print(f"\nClassification ({cfg.track_name}, {cfg.total_laps} laps):")
        print(f"  {'pos':<4}{'car':<11}{'grid':>4}  {'pace':>6}  {'strategy':<24}{'time / gap':>14}")
        winner = field_result.classification()[0].result.total_time
        for c in field_result.classification():
            t = c.result.total_time
            gap = fmt_time(t) if t == winner else f"+{t - winner:.3f}"
            mark = "  <--" if c.is_us else ""
            print(f"  P{c.finish_position:<3}{c.name:<11}{'P' + str(c.grid_position):>4}  "
                  f"{c.pace_offset:>+6.2f}  {' '.join(map(str, c.strategy)):<24}{gap:>14}{mark}")

    if lap_table:
        print(f"\n{'lap':>4} {'tire':<7}{'age':>4} {'fuel kg':>8} {'lap time':>9} {'traffic':>8} {'pos':>4}")
        for r in result.laps:
            pit = "  <- PIT" if r.pitted else ""
            pos = f"P{r.position}" if r.position else ""
            print(f"{r.lap:>4} {str(r.compound):<7}{r.tire_age:>4} {r.fuel_kg:>8.1f} "
                  f"{r.lap_time:>9.3f} {r.held_up:>8.2f} {pos:>4}{pit}")


def save_plot(result: GAResult, cfg: RaceConfig, path: str) -> None:
    """Optional matplotlib figure: convergence + lap times of the best strategy."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n(matplotlib not installed -- skipping plot; `pip install matplotlib`)")
        return

    gens = [h.generation for h in result.history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(gens, [h.best_time for h in result.history], label="best in generation")
    ax1.plot(gens, [h.mean_time for h in result.history], label="population mean", alpha=0.7)
    ax1.set(xlabel="generation", ylabel="race time (s)", title="GA convergence")
    best_ever = min(h.best_time for h in result.history)
    ax1.set_ylim(best_ever - 5, best_ever + 120)  # early means are huge; zoom in
    ax1.legend()

    race, _ = run_our_race(result.best_strategy, cfg)
    colors = {Compound.SOFT: "tab:red", Compound.MEDIUM: "gold", Compound.HARD: "0.5"}
    for comp in Compound:
        pts = [(r.lap, r.lap_time - (cfg.pit_loss if r.pitted else 0)) for r in race.laps
               if r.compound == comp]
        if pts:
            ax2.scatter(*zip(*pts), s=14, color=colors[comp], label=str(comp))
    for r in race.laps:
        if r.pitted:
            ax2.axvline(r.lap + 0.5, color="k", ls="--", lw=0.8)
    ax2.set(xlabel="lap", ylabel="lap time excl. pit loss (s)",
            title=f"Best strategy: {' -> '.join(map(str, result.best_strategy))}")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"\nSaved plot to {display_path(path)}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    r, g = RaceConfig(), GAConfig()
    p = argparse.ArgumentParser(description="Evolve an F1 tire/pit strategy with a GA.")
    p.add_argument("--laps", type=int, default=r.total_laps, help="race distance in laps")
    p.add_argument("--pit-loss", type=float, default=r.pit_loss, help="seconds lost per pit stop")
    p.add_argument("--max-stops", type=int, default=r.max_pit_stops, help="maximum pit stops")
    p.add_argument("--min-stint", type=int, default=r.min_stint)
    p.add_argument("--max-stint", type=int, default=r.max_stint)
    p.add_argument("--no-fuel", action="store_true", help="disable the fuel-weight model")
    p.add_argument("--no-traffic", action="store_true",
                   help="race alone (no rival cars, no traffic)")
    p.add_argument("--grid", type=int, default=r.traffic.our_grid_position,
                   help="our starting grid position (1 = pole)")
    p.add_argument("--pop", type=int, default=g.population_size, help="population size")
    p.add_argument("--gens", type=int, default=g.generations, help="max generations")
    p.add_argument("--patience", type=int, default=g.patience,
                   help="stop after N generations without improvement (0 = never)")
    p.add_argument("--seed", type=int, default=g.seed, help="random seed (-1 = random)")
    p.add_argument("--lap-table", action="store_true", help="print every lap of the best strategy")
    p.add_argument("--exhaustive", action="store_true",
                   help="also brute-force all strategies with <= 2 stops for comparison")
    p.add_argument("--plot", action="store_true",
                   help="also save output/synthetic/fitness_progress.png (matplotlib)")
    p.add_argument("--report", default=str(SYNTHETIC_OUTPUT_DIR / "race_report.html"),
                   help="path of the interactive HTML race report (default: output/synthetic/race_report.html)")
    p.add_argument("--no-report", action="store_true", help="don't write the HTML report")
    p.add_argument("--open", action="store_true", help="open the HTML report in your browser")
    p.add_argument("--quiet", action="store_true", help="don't print per-generation progress")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    race_cfg = RaceConfig(
        total_laps=args.laps,
        pit_loss=args.pit_loss,
        max_pit_stops=args.max_stops,
        min_stint=args.min_stint,
        max_stint=args.max_stint,
        use_fuel=not args.no_fuel,
    )
    race_cfg.traffic.enabled = not args.no_traffic
    race_cfg.traffic.our_grid_position = args.grid
    ga_cfg = GAConfig(
        population_size=args.pop,
        generations=args.gens,
        patience=args.patience,
        seed=None if args.seed == -1 else args.seed,
    )

    print("=" * 78)
    print(f"Race: {race_cfg.total_laps} laps | base lap {race_cfg.base_lap_time:.1f} s | "
          f"pit loss {race_cfg.pit_loss:.1f} s | fuel model {'on' if race_cfg.use_fuel else 'off'}")
    tc = race_cfg.traffic
    print(f"Field: " + (f"{len(tc.rivals) + 1} cars, we start P{tc.our_grid_position}; pass needs "
                        f"{tc.overtake_threshold:.1f} s/lap pace advantage" if tc.enabled
                        else "racing alone (traffic off)"))
    print(f"Rules: stints {race_cfg.min_stint}-{race_cfg.max_stint} laps, <= "
          f"{race_cfg.max_pit_stops} stops, two compounds required: {race_cfg.require_two_compounds}")
    print(f"GA: pop {ga_cfg.population_size}, <= {ga_cfg.generations} gens, tournament "
          f"{ga_cfg.tournament_size}, elitism {ga_cfg.elitism}, seed {ga_cfg.seed}")
    print("=" * 78)

    t0 = time.perf_counter()
    ga = GeneticAlgorithm(race_cfg, ga_cfg)
    result = ga.run(verbose=not args.quiet, format_time=fmt_time)
    elapsed = time.perf_counter() - t0

    print(f"\nFinished after {result.generations_run} generations "
          f"({'plateau' if result.stopped_early else 'generation limit'}), "
          f"{result.evaluations} race simulations, {elapsed:.2f} s.")

    print()
    print(ascii_chart([h.best_time for h in result.history],
                      title="Best race time (s) per generation"))

    print_strategy_report(result.best_strategy, race_cfg, lap_table=args.lap_table)

    print("\nComparison with hand-written strategies (same car, same rivals):")
    for name, s in reference_strategies(race_cfg).items():
        res, fr = run_our_race(s, race_cfg)
        t = res.total_time
        pos = f"  P{fr.us.finish_position}" if fr else ""
        print(f"  {name:<28} {fmt_time(t):>12}{pos}   (+{t - result.best_time:6.3f} s vs GA)")

    if args.exhaustive:
        t1 = time.perf_counter()
        bf, bf_t, n = exhaustive_search(race_cfg, max_stops=2)
        print(f"\nExhaustive search over {n} strategies with <= 2 stops "
              f"({time.perf_counter() - t1:.1f} s):")
        print(f"  best: {describe(bf)}  {fmt_time(bf_t)}")
        diff = result.best_time - bf_t
        verdict = "GA matched it" if abs(diff) < 1e-6 else (
            "GA found something faster (uses 3 stops)" if diff < 0 else f"GA was {diff:.3f} s slower")
        print(f"  -> {verdict}")

    if args.plot:
        SYNTHETIC_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        save_plot(result, race_cfg, str(SYNTHETIC_OUTPUT_DIR / "fitness_progress.png"))

    if not args.no_report:
        path = write_report(result, race_cfg, args.report)
        print(f"\nInteractive race report written to {display_path(path)}")
        if args.open:
            import webbrowser
            webbrowser.open(path.resolve().as_uri())


if __name__ == "__main__":
    main()
