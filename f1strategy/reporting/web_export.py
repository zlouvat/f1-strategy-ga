"""
web_export.py -- the calibrated model as JSON, for the interactive Strategy Lab
===============================================================================

``run_real_race.py --export-web`` writes ``docs/data/<year>_<event>.json``.
The project page (docs/lab/) loads it and runs a JavaScript port of the
simulator on exactly these numbers, so visitors play with the real model.

The file holds:
  race     -- event, laps, data source, reference car
  config   -- every simulator parameter (tyre models, fuel, pit loss, lap 1,
              tyre inventory, strategy rules) and the field: each rival's pace,
              real stints with tyre ages, and lap-1 start offset
  ga       -- the evolved plan and the GA's history (best/mean per generation)
  real     -- the real top-N: their strategy, real time, and that strategy
              driven by the reference car in the simulated race
  check    -- random legal plans with their Python race times; the page's
              test (docs/lab/test_parity.mjs) requires the JS port to match
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from f1strategy.config import RaceConfig
from f1strategy.core.genetic_algorithm import GAResult
from f1strategy.core.simulator import make_fitness
from f1strategy.core.strategy import Strategy, random_strategy, rival_strategy


def _plan(strategy: Strategy) -> list[list]:
    return [[s.compound.value, s.laps, s.age] for s in strategy]


def _config(cfg: RaceConfig) -> dict:
    tc = cfg.traffic
    return {
        "total_laps": cfg.total_laps,
        "base_lap_time": cfg.base_lap_time,
        "pit_loss": cfg.pit_loss,
        "use_fuel": cfg.use_fuel,
        "fuel_per_lap_kg": cfg.fuel_per_lap_kg,
        "fuel_time_per_kg": cfg.fuel_time_per_kg,
        "fuel_wear_factor": cfg.fuel_wear_factor,
        "start_penalty": cfg.start_penalty,
        "track_evolution": cfg.track_evolution,
        "use_warmup": cfg.use_warmup,
        "min_stint": cfg.min_stint,
        "max_stint": cfg.max_stint,
        "max_pit_stops": cfg.max_pit_stops,
        "require_two_compounds": cfg.require_two_compounds,
        "compounds": [c.value for c in cfg.compounds],
        "tyre_sets": None if cfg.tyre_sets is None else [[c.value, a] for c, a in cfg.tyre_sets],
        "tires": {c.value: {
            "pace_offset": m.pace_offset, "wear_rate": m.wear_rate, "cliff_lap": m.cliff_lap,
            "cliff_rate": m.cliff_rate, "warmup_penalty": m.warmup_penalty, "curvature": m.curvature,
        } for c, m in cfg.tire_models.items()},
        "traffic": {
            "enabled": tc.enabled,
            "our_name": tc.our_name,
            "our_grid_position": tc.our_grid_position,
            "grid_gap": tc.grid_gap,
            "min_gap": tc.min_gap,
            "overtake_threshold": tc.overtake_threshold,
            "overtake_cost": tc.overtake_cost,
            "pressure_passing": tc.pressure_passing,
            "pressure_range": tc.pressure_range,
            "lap1_traffic": tc.lap1_traffic,
            "our_start_offset": tc.our_start_offset,
            "start_offsets": list(tc.start_offsets),
            "rivals": [{"name": r.name, "pace_offset": r.pace_offset, "plan": _plan(rival_strategy(r, cfg)),
                        "pit_losses": list(r.pit_losses), "wear_delta": list(r.wear_delta)}
                       for r in tc.rivals],
        },
        "lap_offsets": list(cfg.lap_offsets),
        "our_pit_losses": list(cfg.our_pit_losses),
    }


def export_race(path: Path, data, cal, cfg: RaceConfig, result: GAResult, ours, rows, field,
                ga_settings: dict, n_check: int = 40) -> Path:
    """Write the JSON for one race and return its path."""
    fitness = make_fitness(cfg)
    rng = random.Random(12345)
    check = []
    for _ in range(n_check):
        s = random_strategy(cfg, rng)
        check.append({"plan": _plan(s), "time": fitness(s)})
    for r in rows:                                   # real plans too (they break GA rules sometimes)
        if r.strategy is not None:
            check.append({"plan": _plan(r.strategy), "time": fitness(r.strategy)})

    payload = {
        "race": {
            "year": data.year, "event": data.event_name, "location": data.location,
            "laps": data.total_laps, "source": data.source, "reference": cal.reference_driver,
            "reference_name": data.driver(cal.reference_driver).full_name,
        },
        "config": _config(cfg),
        "ga": {
            "plan": _plan(result.best_strategy),
            "plan_time": fitness(result.best_strategy),          # plan only, no pit rules
            "time": ours.time,
            "position": ours.position,
            "policy": str(result.best_policy),
            "settings": ga_settings,
            "evaluations": result.evaluations,
            "history": [{"gen": h.generation, "best": h.best_time, "mean": h.mean_time,
                         "plan": _plan(h.best_strategy)} for h in result.history],
        },
        "real": [{
            "pos": r.driver.position, "code": r.driver.abbreviation, "name": r.driver.full_name,
            "team": r.driver.team, "grid": r.driver.grid, "plan": _plan(r.strategy) if r.strategy else None,
            "real_time": r.driver.race_time,
            "sim_time": r.race.time if r.race else None,
            "sim_pos": r.race.position if r.race else None,
        } for r in rows],
        "model_check": None if field is None else {
            "mae": field.mae,
            "rows": [{"code": c.driver.abbreviation, "real_pos": c.driver.position, "sim_pos": c.sim_position,
                      "real_time": c.driver.race_time, "sim_time": c.sim_time} for c in field.check],
        },
        "check": check,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return path
