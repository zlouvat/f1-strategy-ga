"""
strategy.py -- representation (genotype), random creation, and repair
=====================================================================

Representation
--------------
An individual is one complete race strategy, stored as an ordered list of
stints::

    [Stint(MEDIUM, 22), Stint(HARD, 35)]      # 1-stop: pit at end of lap 22

Each ``Stint`` is (tire compound, number of laps). The number of pit stops is
``len(strategy) - 1``. This is a *variable-length* genotype, which is natural
for the problem: 1-stop and 3-stop strategies are both just lists.

Why this encoding?
* It reads exactly like an engineer's strategy sheet ("M22 -> H35").
* Compound and pit timing live in the same gene, so operators can change one
  without destroying the other.
* Pit laps are implicit (cumulative sums), so there is no separate list that
  could disagree with the stint lengths.

Constraints and the repair function
-----------------------------------
A strategy is *legal* when:
  1. stint lengths sum to exactly ``total_laps``;
  2. every stint is within [min_stint, max_stint] laps;
  3. the number of stints is at most ``max_pit_stops + 1``;
  4. (optional, on by default) at least two different compounds are used.

Crossover and mutation are allowed to produce illegal children. Instead of
throwing them away, ``repair`` nudges every child back into the legal space
with as small a change as possible. This keeps the operators simple and means
the GA never wastes an evaluation on an invalid strategy.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import TYPE_CHECKING

from f1strategy.config import Compound

if TYPE_CHECKING:
    from f1strategy.config import RaceConfig, RivalCar


@dataclass(frozen=True)
class Stint:
    """One stint: a compound and how many laps it is used for."""

    compound: Compound
    laps: int

    def __str__(self) -> str:
        return f"{self.compound.value}{self.laps}"


# A strategy is simply an ordered list of stints.
Strategy = list[Stint]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def strategy_key(strategy: Strategy) -> tuple[tuple[str, int], ...]:
    """Hashable key used to cache fitness values."""
    return tuple((s.compound.value, s.laps) for s in strategy)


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
    return problems


def is_valid(strategy: Strategy, cfg: RaceConfig) -> bool:
    return not violations(strategy, cfg)


def rival_strategy(rival: RivalCar, cfg: RaceConfig) -> Strategy:
    """Turn a rival's plan (e.g. "SHS" with stops at 30% and 68%) into stints."""
    codes = {c.value: c for c in Compound}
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
    return {k: v for k, v in candidates.items() if is_valid(v, cfg)}


# ---------------------------------------------------------------------------
# Random initialisation
# ---------------------------------------------------------------------------
def random_strategy(cfg: RaceConfig, rng: random.Random) -> Strategy:
    """Create a random *legal* strategy.

    Pick a random number of stints, place the pit stops at random laps, give
    every stint a random compound, then repair (which fixes any stint that
    ended up too short/long and enforces the two-compound rule).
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


def repair(strategy: Strategy, cfg: RaceConfig, rng: random.Random) -> Strategy:
    """Return a legal strategy that is as close as possible to ``strategy``.

    Steps (each one only touches what is broken):
      1. Drop empty stints.
      2. Merge "slivers" shorter than ``min_stint`` into a neighbour.
      3. Too many stints?  Merge the shortest ones away.
      4. Too few stints?   Split the longest one (needed for the two-compound
                           rule or when a stint would exceed ``max_stint``).
      5. Clamp stint lengths and make them sum to the race distance.
      6. Compound rules: replace any compound that is not allowed in this
         race, and if every stint uses the same compound, change one (the F1
         rule that a dry race must use at least two different compounds).
    """
    stints = [s for s in strategy if s.laps > 0]
    if not stints:
        stints = [Stint(rng.choice(cfg.compounds), cfg.total_laps)]

    low, high = cfg.stint_count_range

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

    # 6. Compound rules.
    stints = [s if s.compound in cfg.compounds else Stint(rng.choice(cfg.compounds), s.laps)
              for s in stints]
    if cfg.require_two_compounds and len({s.compound for s in stints}) < 2:
        i = rng.randrange(len(stints))
        stints[i] = Stint(other_compound(stints[i].compound, cfg, rng), stints[i].laps)

    return stints
