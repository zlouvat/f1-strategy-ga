"""
search.py -- brute-force search, used as ground truth to check the GA
=====================================================================

Only feasible for a small number of pit stops, but it proves whether the GA
found the true optimum of the simulator. It searches plans only (no pit
rules), so in reactive mode it checks the plan part of the GA's answer.

Background: Bonomi et al. (2023) use the same kind of baseline, a brute force
limited to at most two pit stops, to check their GA. It is also the "guess
and check" method from the class's classic-optimization unit, run over every
legal plan instead of a grid of x values.
"""

from __future__ import annotations

import itertools

from f1strategy.config import RaceConfig
from f1strategy.core.simulator import make_fitness
from f1strategy.core.strategy import Stint, Strategy, assign_tyre_sets, is_valid


def exhaustive_search(cfg: RaceConfig, max_stops: int = 2) -> tuple[Strategy, float, int]:
    """Brute-force every legal strategy with up to ``max_stops`` stops.

    Only feasible for few stops, but gives a ground truth to check the GA.
    """
    best: Strategy | None = None
    best_t = float("inf")
    checked = 0
    race_time = make_fitness(cfg)
    for stops in range(0, min(max_stops, cfg.max_pit_stops) + 1):
        for cuts in itertools.combinations(range(1, cfg.total_laps), stops):
            bounds = [0, *cuts, cfg.total_laps]
            lengths = [bounds[i + 1] - bounds[i] for i in range(stops + 1)]
            if not all(cfg.min_stint <= L <= cfg.max_stint for L in lengths):
                continue
            for comps in itertools.product(cfg.compounds, repeat=stops + 1):
                s = assign_tyre_sets([Stint(c, L) for c, L in zip(comps, lengths)], cfg)
                if s is None or not is_valid(s, cfg):
                    continue
                checked += 1
                t = race_time(s)
                if t < best_t:
                    best, best_t = s, t
    assert best is not None
    return best, best_t, checked
