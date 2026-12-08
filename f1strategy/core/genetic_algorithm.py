"""
genetic_algorithm.py -- selection, crossover, mutation and the main loop
=======================================================================

The GA treats the race simulator as a black box: it hands over a strategy and
gets back a number (race time, lower is better). Nothing in here knows how
tires degrade.

An individual is a plan (list of stints) plus, in reactive mode, a set of pit
rules (a ``Policy``, see strategy.py). Without reactive mode the policy is
simply never used or mutated.

Overview of one generation
--------------------------
1. Elitism    -- copy the best ``elitism`` individuals straight into the next
                 generation, so the best solution found is never lost.
2. Selection  -- pick parents by tournament selection.
3. Crossover  -- "lap-cut" crossover on the plan (stint-aware, always respects
                 race length) and uniform crossover on the pit rules.
4. Mutation   -- one of four plan edits (compound, pit timing, add a stop,
                 remove a stop) or, in reactive mode, a small change to one
                 pit-rule gene.
5. Repair     -- every child plan is made legal again (see strategy.repair).
6. Evaluate   -- simulate the race; results are cached because the same
                 individual often appears many times.

The run stops after ``generations`` generations, or earlier if the best race
time has not improved by at least ``min_improvement`` seconds for ``patience``
generations (a plateau).

Background (where the ideas come from; full list in README "References")
-----------------------------------------------------------------------
* DCS340 class exercises: the generational loop with elitism follows the
  8-Queens EA (which keeps its single best board each generation), and
  tournament selection follows the continuous-landscape EA (a tournament of
  2; here the size is ``tournament_size``, default 3). The 8-Queens EA's
  single-point crossover is the starting point for the lap-cut crossover.
* De Jong's unified EA framework, which I used for my object-oriented maze
  solver in this class: keep the representation, the fitness evaluation and
  the population dynamics separate. Here that is strategy.py, simulator.py
  and this module, and the GA only sees the fitness function.
* Bonomi, Turri & Iacca, "Evolutionary F1 Race Strategy" (GECCO '23
  Companion): their mutations change a compound, remove a pit stop or add
  one; the same three moves appear below, plus moving a pit stop.
"""

from __future__ import annotations

import random
import statistics
from dataclasses import dataclass, field
from typing import Callable

from f1strategy.config import GAConfig, RaceConfig
from f1strategy.core.simulator import make_fitness
from f1strategy.core.strategy import (
    NO_POLICY,
    Policy,
    Stint,
    Strategy,
    crossover_policy,
    describe,
    mutate_policy,
    other_compound,
    random_policy,
    random_strategy,
    repair,
    strategy_key,
)


# ---------------------------------------------------------------------------
# Individuals and result containers
# ---------------------------------------------------------------------------
@dataclass
class Individual:
    """One member of the population: a plan plus (optional) pit rules."""

    plan: Strategy
    policy: Policy = NO_POLICY

    def key(self) -> tuple:
        return (strategy_key(self.plan), self.policy)


@dataclass
class GenerationStats:
    generation: int
    best_time: float          # best in this generation's population
    mean_time: float
    worst_time: float
    best_strategy: Strategy
    unique_strategies: int    # a simple measure of population diversity
    best_policy: Policy = NO_POLICY


@dataclass
class GAResult:
    best_strategy: Strategy
    best_time: float
    history: list[GenerationStats] = field(default_factory=list)
    generations_run: int = 0
    stopped_early: bool = False
    evaluations: int = 0      # number of (uncached) race simulations
    best_policy: Policy = NO_POLICY


# ---------------------------------------------------------------------------
# Crossover: lap-cut ("stint-aware") crossover
# ---------------------------------------------------------------------------
def _slice_laps(strategy: Strategy, start: int, end: int) -> Strategy:
    """Return the part of ``strategy`` covering race laps [start, end).

    Stints that straddle ``start`` or ``end`` are cut, so the returned stints
    always add up to exactly ``end - start`` laps.
    """
    out: Strategy = []
    pos = 0
    for s in strategy:
        s_start, s_end = pos, pos + s.laps
        overlap = min(s_end, end) - max(s_start, start)
        if overlap > 0:
            out.append(Stint(s.compound, overlap))
        pos = s_end
    return out


def lap_cut_crossover(
    a: Strategy, b: Strategy, cfg: RaceConfig, rng: random.Random
) -> tuple[Strategy, Strategy]:
    """Cut both parents at the same *race lap* and swap the tails.

    Think of each parent as a timeline of the race. We choose a lap ``c`` and
    build child 1 = parent A's plan for laps 1..c + parent B's plan for the
    rest, and child 2 the other way round. Because both halves are measured in
    laps, the children automatically cover the full race distance -- the
    race-length constraint can never be broken by this operator.

    If ``c`` falls inside a stint, the junction becomes a pit stop. A very
    short leftover piece is cleaned up by ``repair`` (merged into a neighbour),
    which also re-assigns the tyre sets.

    Background: this is the single-point crossover from the class 8-Queens EA
    (``parent1[:cut] + parent2[cut:]``), except that the cut is a race lap
    instead of a list index. Bonomi et al. (2023) report that crossover on
    tyres and pit stops gave infeasible plans, so they cross over only the
    fuel load. Cutting in laps (then repairing) avoids that problem.
    """

    # Reflection: this is where, as I said in the README, we have to cut both
    # parents at the exact same point in the race, so that the laps actually
    # match up and every child still covers the full race distance.
    c = rng.randint(1, cfg.total_laps - 1)
    child1 = _slice_laps(a, 0, c) + _slice_laps(b, c, cfg.total_laps)
    child2 = _slice_laps(b, 0, c) + _slice_laps(a, c, cfg.total_laps)
    return repair(child1, cfg, rng), repair(child2, cfg, rng)


# ---------------------------------------------------------------------------
# Mutation operators (on the plan)
# ---------------------------------------------------------------------------
# Each operator returns a *new* list (parents are never modified in place) and
# may produce an illegal strategy -- ``mutate`` repairs afterwards.

def mutate_compound(s: Strategy, cfg: RaceConfig, rng: random.Random) -> Strategy:
    """Swap the compound of one random stint for a different compound."""
    s = list(s)
    i = rng.randrange(len(s))
    s[i] = Stint(other_compound(s[i].compound, cfg, rng), s[i].laps)
    return s


def mutate_shift_pit(
    s: Strategy, cfg: RaceConfig, rng: random.Random, max_shift: int = 5
) -> Strategy:
    """Move one pit stop earlier or later by 1..max_shift laps.

    Lengthening one stint by k laps shortens the next by k, so the total race
    distance is unchanged. Falls back to a compound change for 0-stop plans.
    """
    if len(s) < 2:
        return mutate_compound(s, cfg, rng)
    s = list(s)
    i = rng.randrange(len(s) - 1)   # pit stop between stint i and i+1
    shift = rng.choice([k for k in range(-max_shift, max_shift + 1) if k != 0])
    s[i] = Stint(s[i].compound, s[i].laps + shift)
    s[i + 1] = Stint(s[i + 1].compound, s[i + 1].laps - shift)
    return s


def mutate_add_pit(s: Strategy, cfg: RaceConfig, rng: random.Random) -> Strategy:
    """Split a random stint into two at a random lap (adds one pit stop)."""
    candidates = [i for i, st in enumerate(s) if st.laps >= 2]
    if len(s) >= cfg.max_stints or not candidates:
        return mutate_compound(s, cfg, rng)   # already at the stop limit
    s = list(s)
    i = rng.choice(candidates)
    first = rng.randint(1, s[i].laps - 1)
    new_compound = rng.choice(cfg.compounds)
    s[i:i + 1] = [Stint(s[i].compound, first), Stint(new_compound, s[i].laps - first)]
    return s


def mutate_remove_pit(s: Strategy, cfg: RaceConfig, rng: random.Random) -> Strategy:
    """Merge two adjacent stints (removes one pit stop)."""
    if len(s) < 2:
        return mutate_add_pit(s, cfg, rng)
    s = list(s)
    i = rng.randrange(len(s) - 1)
    compound = rng.choice([s[i].compound, s[i + 1].compound])
    s[i:i + 2] = [Stint(compound, s[i].laps + s[i + 1].laps)]
    return s


MutationOp = Callable[[Strategy, RaceConfig, random.Random], Strategy]

# Relative weights of the four operators. Fine-tuning pit timing is the most
# useful move late in the search, so it gets the highest weight.
MUTATION_WEIGHTS: dict[str, float] = {
    "shift_pit": 0.40,
    "compound": 0.30,
    "add_pit": 0.15,
    "remove_pit": 0.15,
}


# ---------------------------------------------------------------------------
# The genetic algorithm
# ---------------------------------------------------------------------------
class GeneticAlgorithm:
    """Evolves race strategies for one ``RaceConfig``."""

    def __init__(self, race_cfg: RaceConfig, ga_cfg: GAConfig) -> None:
        race_cfg.validate()
        ga_cfg.validate()
        self.race_cfg = race_cfg
        self.ga_cfg = ga_cfg
        self.rng = random.Random(ga_cfg.seed)
        self.reactive = race_cfg.reactive and race_cfg.traffic.enabled
        self._cache: dict[tuple, float] = {}
        self.evaluations = 0
        # Black-box fitness: our race time (multi-car race if traffic is on).
        self._race_time = make_fitness(race_cfg)

        # Bind the GA-level pit-shift setting into the shift operator so that
        # every operator has the same (strategy, race_cfg, rng) signature.
        shift = max(1, ga_cfg.max_pit_shift)
        operators: dict[str, MutationOp] = {
            "shift_pit": lambda s, c, r: mutate_shift_pit(s, c, r, max_shift=shift),
            "compound": mutate_compound,
            "add_pit": mutate_add_pit,
            "remove_pit": mutate_remove_pit,
        }
        self._mutation_ops = [operators[name] for name in MUTATION_WEIGHTS]
        self._mutation_weights = list(MUTATION_WEIGHTS.values())

    # ----- fitness -------------------------------------------------------
    def fitness(self, ind: Individual) -> float:
        """Race time in seconds (cached: the simulator is deterministic)."""
        key = ind.key()
        if key not in self._cache:
            policy = ind.policy if self.reactive else None
            self._cache[key] = self._race_time(ind.plan, policy)
            self.evaluations += 1
        return self._cache[key]

    # ----- operators -----------------------------------------------------
    def random_individual(self) -> Individual:
        plan = random_strategy(self.race_cfg, self.rng)
        return Individual(plan, random_policy(self.rng) if self.reactive else NO_POLICY)

    def tournament_select(self, population: list[Individual], fitnesses: list[float]) -> Individual:
        """Pick ``tournament_size`` individuals at random; return the fastest.

        Same idea as ``select_parents`` in the class continuous-landscape EA
        (best of 2 random individuals), generalised to k contenders and to
        minimisation (lower race time wins).
        """
        contenders = self.rng.sample(range(len(population)), self.ga_cfg.tournament_size)
        winner = min(contenders, key=lambda i: fitnesses[i])
        return population[winner]

    def crossover(self, a: Individual, b: Individual) -> tuple[Individual, Individual]:
        if self.rng.random() >= self.ga_cfg.crossover_rate:
            return Individual(list(a.plan), a.policy), Individual(list(b.plan), b.policy)
        p1, p2 = lap_cut_crossover(a.plan, b.plan, self.race_cfg, self.rng)
        if self.reactive:
            return (Individual(p1, crossover_policy(a.policy, b.policy, self.rng)),
                    Individual(p2, crossover_policy(b.policy, a.policy, self.rng)))
        return Individual(p1, a.policy), Individual(p2, b.policy)

    def mutate(self, ind: Individual) -> Individual:
        if self.rng.random() >= self.ga_cfg.mutation_rate:
            return ind
        if self.reactive and self.rng.random() < self.ga_cfg.policy_mutation_share:
            return Individual(ind.plan, mutate_policy(ind.policy, self.rng))
        op = self.rng.choices(self._mutation_ops, weights=self._mutation_weights, k=1)[0]
        return Individual(repair(op(ind.plan, self.race_cfg, self.rng), self.race_cfg, self.rng), ind.policy)

    # ----- one generation ------------------------------------------------
    def next_generation(self, population: list[Individual], fitnesses: list[float]) -> list[Individual]:
        order = sorted(range(len(population)), key=lambda i: fitnesses[i])
        new_pop = [Individual(list(population[i].plan), population[i].policy)
                   for i in order[: self.ga_cfg.elitism]]

        while len(new_pop) < self.ga_cfg.population_size:
            p1 = self.tournament_select(population, fitnesses)
            p2 = self.tournament_select(population, fitnesses)
            c1, c2 = self.crossover(p1, p2)
            new_pop.append(self.mutate(c1))
            if len(new_pop) < self.ga_cfg.population_size:
                new_pop.append(self.mutate(c2))
        return new_pop

    def _stats(self, gen: int, population: list[Individual], fitnesses: list[float]) -> GenerationStats:
        best_i = min(range(len(population)), key=lambda i: fitnesses[i])
        return GenerationStats(
            generation=gen,
            best_time=fitnesses[best_i],
            mean_time=statistics.fmean(fitnesses),
            worst_time=max(fitnesses),
            best_strategy=list(population[best_i].plan),
            unique_strategies=len({p.key() for p in population}),
            best_policy=population[best_i].policy,
        )

    # ----- main loop -----------------------------------------------------
    def run(
        self,
        verbose: bool = True,
        report_every: int = 10,
        format_time: Callable[[float], str] = lambda t: f"{t:.3f}s",
    ) -> GAResult:
        cfg = self.ga_cfg
        population = [self.random_individual() for _ in range(cfg.population_size)]
        fitnesses = [self.fitness(p) for p in population]

        stats = self._stats(0, population, fitnesses)
        history = [stats]
        best_time, best_strategy, best_policy = stats.best_time, stats.best_strategy, stats.best_policy
        stall = 0
        stopped_early = False

        if verbose:
            print(f"{'gen':>5} {'best':>12} {'mean':>12} {'unique':>7}  best strategy")
            self._print_stats(stats, format_time)

        gen = 0
        for gen in range(1, cfg.generations + 1):
            population = self.next_generation(population, fitnesses)
            fitnesses = [self.fitness(p) for p in population]
            stats = self._stats(gen, population, fitnesses)
            history.append(stats)

            # Always keep the true best; but only a *meaningful* improvement
            # (> min_improvement) resets the plateau counter.
            if stats.best_time < best_time - cfg.min_improvement:
                stall = 0
            else:
                stall += 1
            if stats.best_time < best_time:
                best_time, best_strategy, best_policy = stats.best_time, stats.best_strategy, stats.best_policy

            if verbose and (gen % report_every == 0 or stall == 0):
                self._print_stats(stats, format_time)

            if cfg.patience and stall >= cfg.patience:
                stopped_early = True
                if verbose:
                    print(f"-- stopping: no improvement for {cfg.patience} generations --")
                break

        return GAResult(
            best_strategy=best_strategy,
            best_time=best_time,
            history=history,
            generations_run=gen,
            stopped_early=stopped_early,
            evaluations=self.evaluations,
            best_policy=best_policy if self.reactive else NO_POLICY,
        )

    def _print_stats(self, s: GenerationStats, format_time: Callable[[float], str]) -> None:
        rules = ""
        if self.reactive and s.best_policy.active:
            p = s.best_policy
            rules = (f"  [cover {p.cover_window}L/{p.cover_gap:g}s, "
                     f"undercut {p.undercut_window}L after {p.undercut_patience}]")
        print(
            f"{s.generation:>5} {format_time(s.best_time):>12} {format_time(s.mean_time):>12} "
            f"{s.unique_strategies:>7}  {describe(s.best_strategy)}{rules}"
        )
