"""
replay_export.py -- data for the 3D race replay (docs/replay/)
=============================================================

``run_real_race.py --export-replay`` writes ``docs/replay/data/<year>_<event>.json``
for the 3D replay page and the video recorder. It holds:

  track   -- the circuit's centre line in 3D (metres), from the reference
             driver's fastest clean lap of real position data (OpenF1
             ``location``, about 4 samples per second), plus the lap's
             *progress profile*: how far round the lap the car is at each
             fraction of the lap time. Every car uses this profile, so cars
             slow down for corners and speed up on straights.
  cars    -- every real driver: team colour, real lap-end times since the
             start, compound per lap, pit laps, finishing status.
  ghost   -- the GA's plan as a "ghost car": its lap-end times from the
             calibrated simulation (racing the real field), compounds, stops.

The real cars replay exactly what happened. The ghost's times come from the
model, so they carry its error (the model check in report.txt says how big).
"""

from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from f1strategy.config import RaceConfig, RealRaceSettings
from f1strategy.core.simulator import FieldSimulator
from f1strategy.realdata.f1_data import (
    OPENF1_SESSION_NAMES,
    RaceData,
    _find_openf1_meeting,
    _openf1_get,
    is_green,
)


def _openf1_session(settings: RealRaceSettings) -> tuple[int, dict]:
    """(OpenF1 session key, {driver code: driver record}) for this race."""
    cache = Path(settings.cache_dir)
    meeting = _find_openf1_meeting(settings, cache)
    name = OPENF1_SESSION_NAMES.get(str(settings.session).upper(), str(settings.session))
    session = _openf1_get("sessions", {"meeting_key": meeting["meeting_key"], "session_name": name}, cache)[0]
    key = session["session_key"]
    drivers = {d["name_acronym"]: d for d in _openf1_get("drivers", {"session_key": key}, cache)}
    return key, drivers


def _track(settings: RealRaceSettings, data: RaceData, code: str, key: int, drivers: dict) -> dict:
    """Centre line + progress profile from the driver's fastest clean lap."""
    cache = Path(settings.cache_dir)
    laps = data.laps
    clean = laps[(laps.Driver == code) & (laps.LapNumber > 1) & ~laps.PitIn & ~laps.PitOut
                 & laps.TrackStatus.map(is_green) & laps.LapTimeS.notna()]
    number = drivers[code]["driver_number"]
    o_laps = {l["lap_number"]: l for l in _openf1_get("laps", {"session_key": key, "driver_number": number}, cache)}
    for lap_no in clean.sort_values("LapTimeS").LapNumber:
        lap = o_laps.get(int(lap_no))
        if lap and lap.get("date_start") and lap.get("lap_duration"):
            break
    else:
        raise ValueError(f"no clean lap with timing for {code}")
    start = dt.datetime.fromisoformat(lap["date_start"])
    end = start + dt.timedelta(seconds=lap["lap_duration"])
    # OpenF1 filters by date with '>' and '<' in the parameter name.
    pts = _openf1_get("location", {"session_key": key, "driver_number": number,
                                   "date>": start.isoformat(), "date<": end.isoformat()}, cache)
    if len(pts) < 100:
        raise ValueError(f"only {len(pts)} position samples for {code}'s lap {lap['lap_number']}")

    xyz = np.array([[p["x"], p["y"], p["z"]] for p in pts], float) / 10.0      # decimetres -> metres
    t = np.array([(dt.datetime.fromisoformat(p["date"]) - start).total_seconds() for p in pts])
    xyz -= xyz.mean(axis=0)
    seg = np.linalg.norm(np.diff(xyz[:, :2], axis=0), axis=1)
    dist = np.concatenate([[0.0], np.cumsum(seg)])
    closing = float(np.linalg.norm(xyz[0, :2] - xyz[-1, :2]))
    length = float(dist[-1] + closing)

    # Progress profile: distance fraction at each time fraction (monotone),
    # extended so that 0 -> 0 and 1 -> 1 exactly.
    duration = float(lap["lap_duration"])
    tf = np.concatenate([[0.0], t / duration, [1.0]])
    df = np.concatenate([[0.0], dist / length, [1.0]])
    df = np.maximum.accumulate(np.clip(df, 0, 1))
    grid = np.linspace(0, 1, 201)
    profile = np.interp(grid, tf, df)

    return {
        "points": np.round(xyz, 2).tolist(),
        "length_m": round(length, 1),
        "lap": int(lap["lap_number"]),
        "driver": code,
        "lap_time": duration,
        "profile": np.round(profile, 5).tolist(),
    }


def _lap_end_times(laps: pd.DataFrame, t0: float) -> list[float]:
    """Cumulative race time at the end of each lap (seconds since the start)."""
    out, prev = [], 0.0
    for _, r in laps.sort_values("LapNumber").iterrows():
        if pd.notna(r.LapEndS):
            cur = float(r.LapEndS) - t0
        elif pd.notna(r.LapTimeS):
            cur = prev + float(r.LapTimeS)
        else:
            break
        if cur <= prev:                                 # timing glitch: keep times increasing
            cur = prev + (float(r.LapTimeS) if pd.notna(r.LapTimeS) else 80.0)
        out.append(round(cur, 3))
        prev = cur
    return out


def export_replay(path: Path, settings: RealRaceSettings, data: RaceData, cal, cfg: RaceConfig,
                  result, ours) -> Path:
    key, drivers = _openf1_session(settings)
    ref = cal.reference_driver
    track = _track(settings, data, ref, key, drivers)

    laps = data.laps
    # Race start on the shared clock: the median over drivers of (end of lap 1 - lap-1 time).
    lap1 = laps[(laps.LapNumber == 1) & laps.LapEndS.notna() & laps.LapTimeS.notna()]
    t0 = float(np.median(lap1.LapEndS - lap1.LapTimeS))

    cars = []
    for d in data.drivers:
        dl = laps[laps.Driver == d.abbreviation]
        if dl.empty:
            continue
        ends = _lap_end_times(dl, t0)
        info = drivers.get(d.abbreviation, {})
        by_lap = dl.set_index("LapNumber")
        cars.append({
            "code": d.abbreviation,
            "name": d.full_name,
            "team": d.team,
            "color": "#" + str(info.get("team_colour") or "888888").lstrip("#"),
            "number": info.get("driver_number"),
            "grid": d.grid,
            "position": d.position,
            "status": d.status,
            "lap_ends": ends,
            "compounds": [str(by_lap.Compound.get(n, "UNKNOWN"))[:1] for n in range(1, len(ends) + 1)],
            "pit_laps": [int(n) for n in dl.LapNumber[dl.PitIn] if n < data.total_laps],
            "plan": d.strategy_text(),
        })

    # The ghost: the GA's plan racing the real field in the calibrated model.
    run = FieldSimulator(cfg).run(result.best_strategy, record=True, policy=result.best_policy).us
    ghost_ends, cum = [], run.start_offset
    for lap in run.result.laps:
        cum += lap.lap_time
        ghost_ends.append(round(cum, 3))
    ghost = {
        "code": "GA",
        "name": "GA ghost",
        "lap_ends": ghost_ends,
        "compounds": [lap.compound.value for lap in run.result.laps],
        "pit_laps": [lap.lap for lap in run.result.laps if lap.pitted],
        "plan": " -> ".join(str(s) for s in run.strategy),
        "drives_for": ref,
        "sim_time": ours.time,
    }

    payload = {
        "race": {"year": data.year, "event": data.event_name, "location": data.location,
                 "laps": data.total_laps, "source": data.source, "reference": ref,
                 "reference_name": data.driver(ref).full_name},
        "track": track,
        "cars": cars,
        "ghost": ghost,
        "model_note": "The GA ghost's lap times come from the calibrated simulation; real cars replay their real lap times.",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return path
