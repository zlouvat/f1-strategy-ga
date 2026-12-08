"""
strategy.py -- representation (genotype), random creation, and repair
=====================================================================

Representation
--------------
An individual has two parts:

1. **The plan**: an ordered list of stints::

       [Stint(MEDIUM, 22), Stint(HARD, 35)]      # 1-stop: pit at end of lap 22

   Each ``Stint`` is (tire compound, number of laps). The number of pit stops
   is ``len(strategy) - 1``. This is a *variable-length* genotype: 1-stop and
   3-stop strategies are both just lists. A stint also carries the ``age`` of
   the tyre set it runs on, but the GA never chooses that directly: it is
   filled in from the tyre inventory by ``assign_tyre_sets`` (see below).

2. **The pit rules** (``Policy``, only used in reactive mode): a few small
   integer/float genes that let the car bring a planned stop forward in
   reaction to what rivals do. See the Policy class.

Why this encoding?
* The plan reads exactly like an engineer's strategy sheet ("M22 -> H35").
* Compound and pit timing live in the same gene, so operators can change one
  without destroying the other.
* Pit laps are implicit (cumulative sums), so there is no separate list that
  could disagree with the stint lengths.

Constraints and the repair function
-----------------------------------
A plan is *legal* when:
  1. stint lengths sum to exactly ``total_laps``;
  2. every stint is within [min_stint, max_stint] laps;
  3. the number of stints is at most ``max_pit_stops + 1``;
  4. (optional, on by default) at least two different compounds are used;
  5. only allowed compounds are used;
  6. with a tyre inventory: no compound is used more often than there are
     sets of it, and each stint's age is the age of the set assigned to it.

Crossover and mutation are allowed to produce illegal children. Instead of
throwing them away, ``repair`` nudges every child back into the legal space
with as small a change as possible. This keeps the operators simple and means
the GA never wastes an evaluation on an invalid strategy.

Tyre sets
---------
With an inventory (``RaceConfig.tyre_sets``), the sets of each compound are
handed out so that the *freshest sets go to the longest stints*. Under a
linear wear model this is the best possible assignment: a set that is ``a``
laps old costs about ``wear_rate * a`` seconds on every lap of the stint, so
the age penalty is paid least often when the oldest set runs the shortest
stint (the rearrangement inequality).
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from f1strategy.config import Compound

if TYPE_CHECKING:
    from f1strategy.config import RaceConfig, RivalCar


@dataclass(frozen=True)
class Stint:
    """One stint: a compound, how many laps it runs, and its set's starting age."""

    compound: Compound
    laps: int
    age: int = 0          # laps already on the set at the start (0 = new set)

    def __str__(self) -> str:
        # "M22" for a new set, "S17*" for a used one (same notation as the real data).
        return f"{self.compound.value}{self.laps}{'*' if self.age > 0 else ''}"


# A plan is simply an ordered list of stints.
Strategy = list[Stint]


# ---------------------------------------------------------------------------
# Pit rules (reactive strategy)
# ---------------------------------------------------------------------------
COVER_GAPS = (0.5, 1.0, 1.5, 2.0, 3.0)   # allowed values of Policy.cover_gap (s)
MAX_WINDOW = 6                            # laps a stop can be brought forward


@dataclass(frozen=True)
class Policy:
    """Evolvable pit rules. They can only bring the NEXT planned stop forward.

    Rule 1, cover the undercut: if a rival that was at most ``cover_gap`` s
    behind us pits, we pit on the following lap -- but only if our planned
    stop is at most ``cover_window`` laps away.

    Rule 2, undercut when stuck: if we have been held up behind another car
    for ``undercut_patience`` laps in a row, we pit now -- but only if our
    planned stop is at most ``undercut_window`` laps away.

    A window of 0 switches a rule off. Stops are never delayed or skipped, so
    the plan's compounds (and the two-compound rule) are always respected.
    """

    cover_window: int = 0
    cover_gap: float = 1.5
    undercut_window: int = 0
    undercut_patience: int = 3

    @property
    def active(self) -> bool:
        return self.cover_window > 0 or self.undercut_window > 0

    def __str__(self) -> str:
        rules = []
        if self.cover_window:
            rules.append(f"cover a rival <= {self.cover_gap:g} s behind if our stop is <= "
                         f"{self.cover_window} laps away")
        if self.undercut_window:
            rules.append(f"undercut after {self.undercut_patience} laps stuck if our stop is <= "
                         f"{self.undercut_window} laps away")
        return "; ".join(rules) if rules else "no reactive rules (follow the plan)"


NO_POLICY = Policy()


def random_policy(rng: random.Random) -> Policy:
    return Policy(
        cover_window=rng.randint(0, MAX_WINDOW),
        cover_gap=rng.choice(COVER_GAPS),
        undercut_window=rng.randint(0, MAX_WINDOW),
        undercut_patience=rng.randint(1, 5),
    )


def mutate_policy(p: Policy, rng: random.Random) -> Policy:
    """Change one gene by a small step (integer genes +-1, gap to a neighbour value)."""
    gene = rng.choice(["cover_window", "cover_gap", "undercut_window", "undercut_patience"])
    if gene == "cover_gap":
        i = COVER_GAPS.index(p.cover_gap) if p.cover_gap in COVER_GAPS else 2
        i = min(max(i + rng.choice((-1, 1)), 0), len(COVER_GAPS) - 1)
        return replace(p, cover_gap=COVER_GAPS[i])
    low, high = (1, 5) if gene == "undercut_patience" else (0, MAX_WINDOW)
    value = min(max(getattr(p, gene) + rng.choice((-1, 1)), low), high)
    return replace(p, **{gene: value})


def crossover_policy(a: Policy, b: Policy, rng: random.Random) -> Policy:
    """Uniform crossover: each gene comes from either parent with equal chance."""
    pick = lambda name: getattr(a if rng.random() < 0.5 else b, name)  # noqa: E731
    return Policy(pick("cover_window"), pick("cover_gap"), pick("undercut_window"), pick("undercut_patience"))


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def strategy_key(strategy: Strategy) -> tuple[tuple[str, int, int], ...]:
    """Hashable key used to cache fitness values."""
    return tuple((s.compound.value, s.laps, s.age) for s in strategy)


def pit_laps(strategy: Strategy) -> list[int]:
    """Laps at the end of which the car pits, e.g. [22] for M22 -> H35."""
    laps, total = [], 0
    for stint in strategy[:-1]:
        total += stint.laps
        laps.append(total)
    return laps


def describe(strategy: Strategy) -> str:
    """Compact human-readable form, e.g. 'M22 -> H35  (1 stop, pit lap 22)'."""
    stops = len(strategy) - 1
    pits = ", ".join(str(p) for p in pit_laps(strategy)) or "-"
    plural = "stop" if stops == 1 else "stops"
    return f"{' -> '.join(str(s) for s in strategy)}  ({stops} {plural}, pit lap {pits})"


def set_counts(cfg: RaceConfig) -> Counter:
    """How many sets of each allowed compound the inventory holds."""
    return Counter(c for c, _ in (cfg.tyre_sets or ()) if c in cfg.compounds)


def assign_tyre_sets(strategy: Strategy, cfg: RaceConfig) -> Strategy | None:
    """Fill in each stint's set age from the inventory (freshest set -> longest stint).

    Returns None if the plan needs more sets of a compound than exist.
    Without an inventory, every stint gets a new set (age 0).
    """
    if cfg.tyre_sets is None:
        return [replace(s, age=0) if s.age else s for s in strategy]
    ages: dict[Compound, list[int]] = {}
    for c, age in cfg.tyre_sets:
        ages.setdefault(c, []).append(age)
    out = list(strategy)
    for c in {s.compound for s in strategy}:
        idx = [i for i, s in enumerate(strategy) if s.compound == c]
        available = sorted(ages.get(c, []))
        if len(idx) > len(available):
            return None
        idx.sort(key=lambda i: (-strategy[i].laps, i))           # longest stint first
        for i, age in zip(idx, available):                       # gets the freshest set
            out[i] = replace(strategy[i], age=age)
    return out


def violations(strategy: Strategy, cfg: RaceConfig) -> list[str]:
    """Return a list of broken rules (empty list = legal strategy)."""
    problems = []
    if sum(s.laps for s in strategy) != cfg.total_laps:
        problems.append("stint lengths do not sum to race distance")
    if len(strategy) > cfg.max_stints:
        problems.append("too many pit stops")
    for s in strategy:
        if not cfg.min_stint <= s.laps <= cfg.max_stint:
            problems.append(f"stint {s} outside [{cfg.min_stint}, {cfg.max_stint}]")
    if cfg.require_two_compounds and len({s.compound for s in strategy}) < 2:
        problems.append("fewer than two compounds used")
    if any(s.compound not in cfg.compounds for s in strategy):
        problems.append("uses a compound that is not allowed in this race")
    if cfg.tyre_sets is not None:
        assigned = assign_tyre_sets(strategy, cfg)
        if assigned is None:
            problems.append("needs more sets of a compound than the inventory holds")
        elif [s.age for s in assigned] != [s.age for s in strategy]:
            problems.append("stint ages do not match the tyre-set assignment")
    elif any(s.age for s in strategy):
        problems.append("used set without a tyre inventory")
    return problems


def is_valid(strategy: Strategy, cfg: RaceConfig) -> bool:
    return not violations(strategy, cfg)


def rival_strategy(rival: RivalCar, cfg: RaceConfig) -> Strategy:
    """Turn a rival's plan into stints.

    Real drivers give exact ``stint_laps`` (and ``start_ages``); the fictional
    synthetic rivals give pit stops as fractions of the race distance.
    """
    codes = {c.value: c for c in Compound}
    if rival.stint_laps:
        if len(rival.stint_laps) != len(rival.plan):
            raise ValueError(f"{rival.name}: plan '{rival.plan}' and stint_laps disagree")
        ages = rival.start_ages or (0,) * len(rival.plan)
        return [Stint(codes[ch], laps, age) for ch, laps, age in zip(rival.plan, rival.stint_laps, ages)]
    bounds = [0, *(round(f * cfg.total_laps) for f in rival.pit_fractions), cfg.total_laps]
    if len(bounds) - 1 != len(rival.plan):
        raise ValueError(f"{rival.name}: plan '{rival.plan}' needs {len(rival.plan) - 1} pit fractions")
    stints = [Stint(codes[ch], bounds[i + 1] - bounds[i]) for i, ch in enumerate(rival.plan)]
    if any(s.laps < 1 for s in stints):
        raise ValueError(f"{rival.name}: pit_fractions must be increasing")
    return stints


def reference_strategies(cfg: RaceConfig) -> dict[str, Strategy]:
    """A few hand-written 'race engineer' strategies to compare the GA against.

    Pit laps are placed at fixed fractions of the race so they scale with
    ``total_laps``. Any that break the current rules are left out.
    """
    n = cfg.total_laps
    third = n // 3
    s, m, h = Compound.SOFT, Compound.MEDIUM, Compound.HARD
    candidates = {
        "1-stop Medium-Hard": [Stint(m, round(n * 0.4)), Stint(h, n - round(n * 0.4))],
        "1-stop Soft-Hard": [Stint(s, round(n * 0.3)), Stint(h, n - round(n * 0.3))],
        "2-stop Soft-Medium-Medium": [Stint(s, third), Stint(m, third), Stint(m, n - 2 * third)],
        "2-stop Soft-Hard-Soft": [Stint(s, third), Stint(h, third), Stint(s, n - 2 * third)],
    }
    out = {}
    for name, plan in candidates.items():
        plan = assign_tyre_sets(plan, cfg)
        if plan is not None and is_valid(plan, cfg):
            out[name] = plan
    return out


# ---------------------------------------------------------------------------
# Random initialisation
# ---------------------------------------------------------------------------
def random_strategy(cfg: RaceConfig, rng: random.Random) -> Strategy:
    """Create a random *legal* strategy.

    Pick a random number of stints, place the pit stops at random laps, give
    every stint a random compound, then repair (which fixes any stint that
    ended up too short/long and enforces the compound and tyre-set rules).
    """
    low, high = cfg.stint_count_range
    n_stints = rng.randint(low, high)
    cuts = sorted(rng.sample(range(1, cfg.total_laps), n_stints - 1))
    bounds = [0, *cuts, cfg.total_laps]
    stints = [
        Stint(rng.choice(cfg.compounds), bounds[i + 1] - bounds[i])
        for i in range(n_stints)
    ]
    return repair(stints, cfg, rng)


def other_compound(current: Compound, cfg: RaceConfig, rng: random.Random) -> Compound:
    """A random allowed compound different from ``current`` (or ``current`` if none)."""
    options = [c for c in cfg.compounds if c != current]
    return rng.choice(options) if options else current


# ---------------------------------------------------------------------------
# Repair
# ---------------------------------------------------------------------------
def _merge_with_neighbour(stints: Strategy, i: int) -> Strategy:
    """Remove the pit stop next to stint ``i`` by merging it into a neighbour.

    We merge with the *shorter* neighbour (smallest disruption) and the merged
    stint keeps the compound of whichever piece was longer.
    """
    if i == 0:
        j = 1
    elif i == len(stints) - 1:
        j = i - 1
    else:
        j = i - 1 if stints[i - 1].laps <= stints[i + 1].laps else i + 1
    a, b = stints[i], stints[j]
    compound = a.compound if a.laps >= b.laps else b.compound
    lo = min(i, j)
    return stints[:lo] + [Stint(compound, a.laps + b.laps)] + stints[lo + 2:]


def _split_stint(stints: Strategy, i: int, cfg: RaceConfig, rng: random.Random) -> Strategy:
    """Add a pit stop in the middle of stint ``i``; second half gets a new compound."""
    s = stints[i]
    first = s.laps // 2
    other = other_compound(s.compound, cfg, rng)
    return stints[:i] + [Stint(s.compound, first), Stint(other, s.laps - first)] + stints[i + 1:]


def _balance_lengths(stints: Strategy, cfg: RaceConfig, rng: random.Random) -> Strategy:
    """Clamp every stint to [min, max] and make the total equal the race distance.

    Laps are added to / removed from randomly chosen stints one at a time, so
    the correction is spread out rather than dumped on a single stint.
    Requires n*min_stint <= total_laps <= n*max_stint (guaranteed by caller).
    """
    laps = [min(max(s.laps, cfg.min_stint), cfg.max_stint) for s in stints]
    diff = cfg.total_laps - sum(laps)
    while diff > 0:
        i = rng.choice([k for k, n in enumerate(laps) if n < cfg.max_stint])
        laps[i] += 1
        diff -= 1
    while diff < 0:
        i = rng.choice([k for k, n in enumerate(laps) if n > cfg.min_stint])
        laps[i] -= 1
        diff += 1
    return [Stint(s.compound, n) for s, n in zip(stints, laps)]


def _fix_compounds(stints: Strategy, cfg: RaceConfig, rng: random.Random) -> Strategy:
    """Allowed compounds, the two-compound rule, and (with an inventory) set counts."""
    stints = [s if s.compound in cfg.compounds else Stint(rng.choice(cfg.compounds), s.laps)
              for s in stints]
    available = set_counts(cfg) if cfg.tyre_sets is not None else None
    for _ in range(4 * len(stints) + 4):
        if cfg.require_two_compounds and len({s.compound for s in stints}) < 2:
            i = rng.randrange(len(stints))
            choices = [c for c in cfg.compounds if c != stints[i].compound
                       and (available is None or available[c] > 0)]
            stints[i] = Stint(rng.choice(choices) if choices else other_compound(stints[i].compound, cfg, rng),
                              stints[i].laps)
            continue
        if available is None:
            break
        used = Counter(s.compound for s in stints)
        over = [c for c in used if used[c] > available[c]]
        if not over:
            break
        # Move the shortest stint of an over-used compound to the compound
        # with the most spare sets.
        c = over[0]
        i = min((k for k, s in enumerate(stints) if s.compound == c), key=lambda k: stints[k].laps)
        spare = {d: available[d] - used[d] for d in cfg.compounds if available[d] - used[d] > 0}
        if spare:
            best = max(spare.values())
            stints[i] = Stint(rng.choice([d for d, n in spare.items() if n == best]), stints[i].laps)
        else:   # not enough sets in total: drop a pit stop
            stints = _balance_lengths(_merge_with_neighbour(stints, i), cfg, rng)
    return stints


def repair(strategy: Strategy, cfg: RaceConfig, rng: random.Random) -> Strategy:
    """Return a legal strategy that is as close as possible to ``strategy``.

    Steps (each one only touches what is broken):
      1. Drop empty stints.
      2. Merge "slivers" shorter than ``min_stint`` into a neighbour.
      3. Too many stints?  Merge the shortest ones away.
      4. Too few stints?   Split the longest one (needed for the two-compound
                           rule or when a stint would exceed ``max_stint``).
      5. Clamp stint lengths and make them sum to the race distance.
      6. Compound rules: only allowed compounds, at least two different ones
         (the F1 rule for a dry race), and no more stints on a compound than
         there are sets of it in the inventory.
      7. Hand out the tyre sets (fills in each stint's ``age``).

    Background: Bonomi et al. (2023) keep illegal strategies in the population
    and add a dynamic penalty to their fitness. This project repairs every
    child instead, so the simulator only ever scores legal plans.
    """

    # Reflection: this is my approach to the problem the paper solved with a
    # penalty. Instead of keeping illegal strategies and penalizing them (or
    # just throwing them away), we repair them to make them legal.
    stints = [Stint(s.compound, s.laps) for s in strategy if s.laps > 0]
    if not stints:
        stints = [Stint(rng.choice(cfg.compounds), cfg.total_laps)]

    low, high = cfg.stint_count_range
    if cfg.tyre_sets is not None:
        high = min(high, sum(set_counts(cfg).values()))

    # 2. Merge slivers (e.g. a 2-lap stint created by crossover).
    while len(stints) > 1:
        shortest = min(range(len(stints)), key=lambda k: stints[k].laps)
        if stints[shortest].laps >= cfg.min_stint:
            break
        stints = _merge_with_neighbour(stints, shortest)

    # 3. Too many pit stops.
    while len(stints) > high:
        shortest = min(range(len(stints)), key=lambda k: stints[k].laps)
        stints = _merge_with_neighbour(stints, shortest)

    # 4. Too few stints.
    while len(stints) < low:
        longest = max(range(len(stints)), key=lambda k: stints[k].laps)
        stints = _split_stint(stints, longest, cfg, rng)

    # 5. Lengths.
    stints = _balance_lengths(stints, cfg, rng)

    # 6. Compound rules.  7. Tyre sets.
    stints = _fix_compounds(stints, cfg, rng)
    assigned = assign_tyre_sets(stints, cfg)
    return assigned if assigned is not None else stints
