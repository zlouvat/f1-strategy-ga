"""
visualize.py -- interactive HTML race report
============================================

Turns a GA result into a single self-contained HTML file (no internet, no
plotting library needed; just open it in a browser). The page shows:

1. **Race replay** -- the whole 10-car race (or, with traffic off, our
   strategy vs. the hand-written ones as ghost cars) on the Bahrain map. Each car is ringed in its current tire color (F1 style:
   Soft = red, Medium = yellow, Hard = white), with a live leaderboard showing
   gaps, tire age and pit stops. Because the simulator is deterministic, the
   replay is just the simulator's lap times played back.
2. **Tire strategy chart** -- the classic F1 broadcast graphic: one bar per
   strategy, split into stints colored by compound.
3. **Lap times** -- lap-by-lap pace of the selected strategy. You can see each
   tire set degrading, the "cliff", and the car getting faster as fuel burns.
4. **Positions chart** -- every car's position after every lap (undercuts!).
5. **Gap chart** -- how far each car is ahead/behind ours at the end of
   every lap (the pit-stop "jumps" are clearly visible).
6. **How the GA found it** -- the best strategy each time the GA improved.

Usage
-----
    python run_synthetic.py                        # writes output/synthetic/race_report.html
    python run_synthetic.py --open                 # ...and opens it
    python -m f1strategy.reporting.visualize       # quick standalone run with defaults

Python only prepares the data (it calls the simulator for every lap); all
drawing happens in the browser with plain JavaScript + SVG.

About the track: the map is the real Bahrain International Circuit, built
from GPS centre-line coordinates (``BAHRAIN_LONLAT``, MIT-licensed data from
github.com/bacinger/f1-circuits) and projected to the screen by
``project_track``. Each car takes exactly its simulated lap time to go round,
but *within* a lap its position follows a simple speed profile computed from
the track's curvature, so cars slow for the hairpins and are fast on the
straights. Corner numbers (``TURN_INDEX``) are placed at approximate apexes.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from f1strategy.config import Compound, RaceConfig
from f1strategy.core.genetic_algorithm import GAResult
from f1strategy.core.simulator import FieldSimulator, RaceResult, simulate_race
from f1strategy.core.strategy import Strategy, reference_strategies
from f1strategy.paths import SYNTHETIC_OUTPUT_DIR

# F1-style tire colors (the "text" color is what reads well *on top of* the fill).
TIRE_STYLE: dict[Compound, dict[str, str]] = {
    Compound.SOFT: {"name": "Soft", "color": "#E8002D", "text": "#FFFFFF"},
    Compound.MEDIUM: {"name": "Medium", "color": "#FFD12E", "text": "#15151E"},
    Compound.HARD: {"name": "Hard", "color": "#F0F0EC", "text": "#15151E"},
}

# ---------------------------------------------------------------------------
# Track geometry: the real Bahrain International Circuit (Grand Prix layout)
# ---------------------------------------------------------------------------
# (longitude, latitude) centre-line points in driving order, starting on the
# main straight at the start/finish line and heading north into Turn 1.
#
# Source: bh-2002.geojson from https://github.com/bacinger/f1-circuits
#   Copyright (c) 2019-2025 Tomislav Bacinger -- MIT License
#   (Permission is granted to use, copy and modify with this notice included.)
#
# To use another circuit, paste the "coordinates" list from that repository's
# GeoJSON file for the track (make sure point 0 is on the start/finish line)
# and update TURN_INDEX.
BAHRAIN_LONLAT: list[tuple[float, float]] = [
    (50.510539, 26.031766), (50.510633, 26.034797), (50.510722, 26.036782), (50.510764, 26.036871),
    (50.510852, 26.036885), (50.510947, 26.036862), (50.511018, 26.036815), (50.511474, 26.0364),
    (50.511598, 26.036358), (50.511734, 26.036367), (50.512527, 26.036598), (50.512717, 26.036617),
    (50.512889, 26.036607), (50.518091, 26.035702), (50.518269, 26.035655), (50.518364, 26.035566),
    (50.518387, 26.035452), (50.518369, 26.035344), (50.51831, 26.035222), (50.518198, 26.035099),
    (50.518068, 26.035), (50.51789, 26.034877), (50.517263, 26.034458), (50.516759, 26.033987),
    (50.516635, 26.033878), (50.516535, 26.033723), (50.51631, 26.033265), (50.516233, 26.033166),
    (50.516114, 26.033096), (50.515996, 26.033039), (50.515807, 26.03302), (50.515238, 26.033105),
    (50.515084, 26.0331), (50.514925, 26.033072), (50.514794, 26.033011), (50.514635, 26.032879),
    (50.51348, 26.031564), (50.513368, 26.031474), (50.513208, 26.031451), (50.513108, 26.031521),
    (50.513072, 26.031663), (50.513078, 26.031879), (50.513356, 26.033369), (50.513516, 26.034302),
    (50.51354, 26.034486), (50.51351, 26.034656), (50.513469, 26.034783), (50.513386, 26.03491),
    (50.512912, 26.035278), (50.512847, 26.035306), (50.512776, 26.035288), (50.512735, 26.035222),
    (50.512563, 26.034071), (50.512516, 26.033303), (50.512433, 26.031922), (50.512374, 26.030479),
    (50.512314, 26.029164), (50.512338, 26.028948), (50.512433, 26.02882), (50.512581, 26.02875),
    (50.512788, 26.028712), (50.513001, 26.028726), (50.513267, 26.028773), (50.51354, 26.028891),
    (50.51377, 26.029037), (50.513995, 26.029244), (50.514132, 26.029447), (50.514386, 26.030041),
    (50.514528, 26.030291), (50.514664, 26.030437), (50.514842, 26.030569), (50.515055, 26.030687),
    (50.515351, 26.030753), (50.515676, 26.030758), (50.515907, 26.03071), (50.516215, 26.030578),
    (50.517026, 26.030216), (50.517192, 26.030107), (50.517334, 26.02998), (50.517405, 26.029862),
    (50.517493, 26.02973), (50.517493, 26.029612), (50.517422, 26.02949), (50.51728, 26.029367),
    (50.517085, 26.029235), (50.510941, 26.026143), (50.510829, 26.026091), (50.510651, 26.026086),
    (50.510574, 26.026152), (50.510302, 26.026671), (50.510278, 26.026878), (50.510284, 26.027269),
    (50.510361, 26.029414),
]
BAHRAIN_LENGTH_M = 5412

# Which outline point each corner number sits at (approximate apexes).
TURN_INDEX: dict[int, int] = {
    1: 4, 2: 7, 3: 11, 4: 16, 5: 24, 6: 27, 7: 30, 8: 38,
    9: 44, 10: 49, 11: 58, 12: 66, 13: 80, 14: 86, 15: 90,
}


def project_track(
    lonlat: list[tuple[float, float]],
    width: int = 1000,
    height: int = 600,
    box: tuple[int, int, int, int] = (40, 80, 960, 520),   # x0, y0, x1, y1 to fit into
) -> tuple[list[tuple[float, float]], float]:
    """Convert (lon, lat) to SVG (x, y) and return (points, svg units per metre).

    Uses a local flat-earth projection (fine for a 1 km circuit), then rotates
    the map 90 degrees so north points left: Bahrain's main straight (on the
    west side, running north) ends up horizontal along the bottom, with the
    cars driving right-to-left into Turn 1.
    """
    lat0 = sum(p[1] for p in lonlat) / len(lonlat)
    lon0 = sum(p[0] for p in lonlat) / len(lonlat)
    m_per_deg_lon = 111_320 * math.cos(math.radians(lat0))
    m_per_deg_lat = 110_574
    east_north = [((lon - lon0) * m_per_deg_lon, (lat - lat0) * m_per_deg_lat) for lon, lat in lonlat]
    rotated = [(-n, -e) for e, n in east_north]          # north -> left, west -> down

    xs, ys = [p[0] for p in rotated], [p[1] for p in rotated]
    x0, y0, x1, y1 = box
    scale = min((x1 - x0) / (max(xs) - min(xs)), (y1 - y0) / (max(ys) - min(ys)))
    off_x = x0 + ((x1 - x0) - (max(xs) - min(xs)) * scale) / 2 - min(xs) * scale
    off_y = y0 + ((y1 - y0) - (max(ys) - min(ys)) * scale) / 2 - min(ys) * scale
    pts = [(round(x * scale + off_x, 1), round(y * scale + off_y, 1)) for x, y in rotated]
    return pts, scale


def track_payload(cfg: RaceConfig) -> dict:
    """Projected outline, corner labels and scale for the browser."""
    width, height = 1000, 600
    pts, units_per_m = project_track(BAHRAIN_LONLAT, width, height)
    n = len(pts)
    cx, cy = sum(p[0] for p in pts) / n, sum(p[1] for p in pts) / n

    labels = []
    for turn, i in TURN_INDEX.items():
        # Push each label to the *outside* of its corner: away from the
        # midpoint of the neighbouring points (or away from the track centre
        # if the corner is too gentle to tell).
        (px, py), (ax, ay), (bx, by) = pts[i], pts[(i - 2) % n], pts[(i + 2) % n]
        ox, oy = px - (ax + bx) / 2, py - (ay + by) / 2
        if math.hypot(ox, oy) < 1.5:
            ox, oy = px - cx, py - cy
        length = math.hypot(ox, oy) or 1.0
        ux, uy = ox / length, oy / length
        dist = 26.0
        # Corners close together (e.g. T5-T7): push this label further out
        # until it no longer overlaps an earlier one.
        while any(math.hypot(px + ux * dist - l["x"], py + uy * dist - l["y"]) < 26 for l in labels):
            dist += 8
        labels.append({"t": f"T{turn}", "x": round(px + ux * dist, 1), "y": round(py + uy * dist, 1)})

    return {
        "name": cfg.track_name,
        "width": width,
        "height": height,
        "points": pts,
        "labels": labels,
        "meters_per_unit": 1 / units_per_m,
        "length_km": cfg.track_length_km,
        "source": "Circuit outline: bacinger/f1-circuits (MIT)",
    }


# ---------------------------------------------------------------------------
# Data preparation (Python side)
# ---------------------------------------------------------------------------
def _car_payload(name: str, strategy: Strategy, race: RaceResult, cfg: RaceConfig,
                 start_offset: float = 0.0, extra: dict | None = None) -> dict:
    """Package one car's race, lap by lap, for the browser."""
    return {
        "name": name,
        "stints": [[s.compound.value, s.laps] for s in strategy],
        "total": race.total_time,
        "stops": race.pit_stops,
        "start": start_offset,           # s behind the leader at the start line
        **(extra or {}),
        "laps": [
            {
                "lap": r.lap,
                "c": r.compound.value,
                "age": r.tire_age,
                "fuel": round(r.fuel_kg, 1),
                "t": r.lap_time,                                        # incl. pit loss + traffic
                "drive": r.lap_time - (cfg.pit_loss if r.pitted else 0.0),  # on-track time
                "held": r.held_up,                                      # lost to traffic
                "pit": r.pitted,
                "pos": r.position,
            }
            for r in race.laps
        ],
    }


def _with_positions(cars: list[dict]) -> None:
    """Fill in lap-by-lap positions for 'ghost' races (no traffic model)."""
    cum = [c["start"] for c in cars]
    for k in range(len(cars[0]["laps"])):
        for i, c in enumerate(cars):
            cum[i] += c["laps"][k]["t"]
        for p, i in enumerate(sorted(range(len(cars)), key=cum.__getitem__)):
            cars[i]["laps"][k]["pos"] = p + 1


def build_report_data(
    result: GAResult, cfg: RaceConfig, references: dict[str, Strategy] | None = None
) -> dict:
    """Everything the HTML page needs, as plain JSON-serialisable data.

    With traffic on, the "cars" are the real field (our car + rivals) in one
    race. With traffic off, they are ghost cars: our GA strategy and each
    hand-written strategy driven by the same car, each in clean air.
    """
    if references is None:
        references = reference_strategies(cfg)
    traffic = cfg.traffic.enabled

    if traffic:
        sim = FieldSimulator(cfg)
        field_result = sim.run(result.best_strategy)
        # our car first, then rivals in grid order
        ordered = [field_result.us] + sorted(field_result.cars[1:], key=lambda c: c.grid_position)
        cars = [
            _car_payload(c.name, c.strategy, c.result, cfg, c.start_offset, {
                "grid": c.grid_position, "finish": c.finish_position,
                "pace": c.pace_offset, "us": c.is_us,
            })
            for c in ordered
        ]
        alternatives = []
        for name, s in references.items():
            alt = sim.run(s)
            alternatives.append({"name": name, "total": alt.us.result.total_time,
                                 "finish": alt.us.finish_position})
        us = field_result.us
        race_meta = {"traffic": True, "n_cars": len(cars), "grid": us.grid_position,
                     "finish": us.finish_position, "traffic_time": us.time_in_traffic,
                     "passes": sum(l.overtakes for l in us.result.laps)}
    else:
        cars = [_car_payload("GA best", result.best_strategy,
                             simulate_race(result.best_strategy, cfg, record_laps=True), cfg,
                             extra={"us": True})]
        cars += [_car_payload(name, s, simulate_race(s, cfg, record_laps=True), cfg)
                 for name, s in references.items()]
        _with_positions(cars)
        alternatives = [{"name": c["name"], "total": c["total"], "finish": None} for c in cars[1:]]
        race_meta = {"traffic": False, "n_cars": len(cars)}
    strategies = cars

    # The best strategy each time the GA set a new record.
    improvements, record = [], float("inf")
    for h in result.history:
        if h.best_time < record - 1e-9:
            record = h.best_time
            improvements.append({
                "gen": h.generation,
                "time": h.best_time,
                "stints": [[s.compound.value, s.laps] for s in h.best_strategy],
            })

    return {
        "meta": {
            "track": cfg.track_name,
            "total_laps": cfg.total_laps,
            "pit_loss": cfg.pit_loss,
            "base_lap": cfg.base_lap_time,
            "generations_run": result.generations_run,
            "evaluations": result.evaluations,
            **race_meta,
        },
        "alternatives": alternatives,
        "tires": {c.value: style for c, style in TIRE_STYLE.items()},
        "track": track_payload(cfg),
        "strategies": strategies,
        "improvements": improvements,
        "best_by_gen": [[h.generation, h.best_time] for h in result.history],
    }


def write_report(
    result: GAResult,
    cfg: RaceConfig,
    path: str | Path = SYNTHETIC_OUTPUT_DIR / "race_report.html",
    references: dict[str, Strategy] | None = None,
) -> Path:
    """Write the interactive report and return its path."""
    data = build_report_data(result, cfg, references)
    # "</" inside a <script> block would end it early, so escape it.
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    html = HTML_TEMPLATE.replace("__RACE_DATA__", payload)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# HTML / CSS / JavaScript (browser side)
# ---------------------------------------------------------------------------
HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Race Strategy Report</title>
<style>
  :root {
    --bg: #101016; --panel: #191922; --panel-2: #23232e; --grid: #2a2a35;
    --axis: #3b3b4a; --text: #f2f2f5; --text-2: #a9a9b8; --muted: #737386;
    --dim: #4c4c5e; --focus: #7aa7ff; --asphalt: #2c2c38;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--text);
         font: 14px/1.45 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
  main { max-width: 1180px; margin: 0 auto; padding: 24px 16px 56px; }
  h1 { font-size: 22px; font-weight: 650; margin: 0 0 4px; }
  h2 { font-size: 15px; font-weight: 600; margin: 0; }
  p { margin: 0; }
  .sub { color: var(--text-2); }
  .note { color: var(--muted); font-size: 12px; }
  .panel { background: var(--panel); border-radius: 10px; padding: 16px; margin-top: 16px; }
  .panel-head { display: flex; justify-content: space-between; align-items: baseline;
                gap: 4px 16px; flex-wrap: wrap; margin-bottom: 10px; }
  .tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
           gap: 12px; margin-top: 16px; }
  .tile { background: var(--panel); border-radius: 10px; padding: 12px 14px; }
  .tile .label { color: var(--text-2); font-size: 12px; }
  .tile .value { font-size: 22px; font-weight: 600; margin-top: 4px;
                 display: flex; gap: 4px; align-items: center; flex-wrap: wrap; }
  .tile .value.small { font-size: 16px; }
  .tile .foot { color: var(--muted); font-size: 12px; margin-top: 2px; }
  .replay { display: grid; grid-template-columns: minmax(0, 1.65fr) minmax(300px, 1fr); gap: 16px; }
  .two { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  @media (max-width: 880px) { .replay, .two { grid-template-columns: 1fr; } }
  .two .panel { margin-top: 0; }
  .controls { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin-top: 8px; }
  button, select { background: var(--panel-2); color: var(--text); border: 1px solid var(--axis);
                   border-radius: 6px; padding: 6px 12px; font: inherit; cursor: pointer; }
  button:hover, select:hover { border-color: var(--muted); }
  :focus-visible { outline: 2px solid var(--focus); outline-offset: 2px; }
  input[type=range] { flex: 1; min-width: 140px; accent-color: var(--text); }
  .clock { font-variant-numeric: tabular-nums; color: var(--text-2); }
  .lap-count { font-weight: 600; color: var(--text); }
  svg { display: block; width: 100%; height: auto; }
  svg text { fill: var(--text-2); font-size: 11px; font-family: inherit; }
  .lb { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
  .lb th { color: var(--muted); font-weight: 500; font-size: 12px; text-align: left;
           padding: 0 6px 6px; border-bottom: 1px solid var(--grid); }
  .lb td { padding: 7px 6px; border-bottom: 1px solid var(--grid); white-space: nowrap; }
  .lb tbody tr { cursor: pointer; }
  .lb tbody tr:hover td { background: #1f1f29; }
  .lb tr.sel td { background: var(--panel-2); }
  .lb .pos { color: var(--text-2); width: 26px; }
  .lb td.car { white-space: normal; }
  .lb .gap { text-align: right; }
  .lb .tyre { display: flex; align-items: center; gap: 6px; color: var(--text-2); }
  .car-no { display: inline-grid; place-items: center; width: 22px; height: 22px; border-radius: 50%;
            background: #000; color: var(--text); font-size: 11px; font-weight: 700; }
  .badge { font-size: 10px; font-weight: 700; letter-spacing: .04em; padding: 1px 5px;
           border-radius: 4px; background: var(--text); color: var(--bg); margin-left: 6px; }
  .legend { display: flex; gap: 14px; flex-wrap: wrap; font-size: 12px; color: var(--text-2);
            align-items: center; }
  .legend span { display: inline-flex; align-items: center; gap: 6px; }
  .key-line { width: 18px; height: 2px; border-radius: 1px; display: inline-block; }
  .tooltip { position: fixed; pointer-events: none; background: #0a0a0f; border: 1px solid var(--axis);
             border-radius: 6px; padding: 7px 9px; font-size: 12px; color: var(--text);
             opacity: 0; transition: opacity .08s; z-index: 10; max-width: 300px;
             font-variant-numeric: tabular-nums; }
  .tooltip .t-head { font-weight: 600; margin-bottom: 2px; }
  .tooltip .t-row { display: flex; gap: 8px; align-items: center; justify-content: space-between; }
  .tooltip .t-muted { color: var(--text-2); }
  details { margin-top: 16px; }
  summary { cursor: pointer; color: var(--text-2); }
  .table-wrap { max-height: 420px; overflow: auto; margin-top: 8px; }
  table.data { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; font-size: 13px; }
  table.data th, table.data td { padding: 4px 10px; text-align: right; border-bottom: 1px solid var(--grid); }
  table.data th { color: var(--muted); font-weight: 500; position: sticky; top: 0; background: var(--panel); }
  table.data td:nth-child(2), table.data th:nth-child(2) { text-align: left; }
  .hit { fill: transparent; cursor: crosshair; }
</style>
</head>
<body>
<main>
  <header>
    <h1>Race strategy report</h1>
    <p class="sub" id="subtitle"></p>
  </header>

  <div class="tiles" id="tiles"></div>

  <section class="panel" aria-labelledby="replay-h">
    <div class="panel-head">
      <h2 id="replay-h">Race replay</h2>
      <div class="legend" id="tire-legend"></div>
    </div>
    <div class="replay">
      <div>
        <svg id="track" viewBox="0 0 1000 600" role="img"
             aria-label="Map of the Bahrain International Circuit with each strategy's car"></svg>
        <div class="controls">
          <button id="play" type="button">&#9654; Play</button>
          <button id="restart" type="button">Restart</button>
          <label class="note">Speed
            <select id="speed">
              <option value="30">30&times;</option>
              <option value="90" selected>90&times;</option>
              <option value="300">300&times;</option>
              <option value="900">900&times;</option>
            </select>
          </label>
          <input id="scrub" type="range" min="0" max="1000" value="0" aria-label="Race time">
        </div>
        <p class="clock" style="margin-top:6px"><span class="lap-count" id="lapcount"></span>
          <span id="clock"></span></p>
      </div>
      <div>
        <table class="lb" aria-label="Live leaderboard">
          <thead><tr><th>P</th><th>Car</th><th>Tire</th><th class="gap">Gap</th></tr></thead>
          <tbody id="lb-body"></tbody>
        </table>
        <p class="note" style="margin-top:8px">Click a row to select that strategy in the charts
          below. Each car's ring shows the tire it is currently on. Finished cars park in the
          pit lane in finishing order.</p>
      </div>
    </div>
  </section>

  <section class="panel" aria-labelledby="strat-h">
    <div class="panel-head">
      <h2 id="strat-h">Tire strategies</h2>
      <p class="note">Each block is one stint. The gaps between blocks are pit stops.
        During the replay, laps a car hasn't completed yet are dimmed.</p>
    </div>
    <svg id="strategy-chart" role="img" aria-label="Tire strategy chart"></svg>
  </section>

  <section class="panel" aria-labelledby="pos-h">
    <div class="panel-head">
      <h2 id="pos-h">Positions, lap by lap</h2>
      <p class="note">Watch positions change around the pit stops. That is the undercut
        (and overcut) at work. Dots mark pit stops.</p>
    </div>
    <svg id="pos-chart" viewBox="0 0 1000 340" role="img" aria-label="Race position of every car on every lap"></svg>
  </section>

  <div class="two" style="margin-top:16px">
    <section class="panel" aria-labelledby="lap-h">
      <div class="panel-head">
        <h2 id="lap-h">Lap times</h2>
        <p class="note" id="lap-sub"></p>
      </div>
      <svg id="lap-chart" viewBox="0 0 560 300" role="img" aria-label="Lap time chart"></svg>
    </section>
    <section class="panel" aria-labelledby="gap-h">
      <div class="panel-head">
        <h2 id="gap-h">Gap to the GA strategy</h2>
        <div class="legend">
          <span><i class="key-line" style="background:var(--text)"></i>selected</span>
          <span><i class="key-line" style="background:var(--dim)"></i>other strategies</span>
        </div>
      </div>
      <svg id="gap-chart" viewBox="0 0 560 300" role="img" aria-label="Gap chart"></svg>
    </section>
  </div>

  <section class="panel" aria-labelledby="evo-h">
    <div class="panel-head">
      <h2 id="evo-h">How the GA found it</h2>
      <p class="note" id="evo-sub"></p>
    </div>
    <svg id="conv-chart" viewBox="0 0 1000 150" role="img" aria-label="Best race time per generation"></svg>
    <svg id="evo-chart" role="img" aria-label="Best strategy at each improvement" style="margin-top:12px"></svg>
  </section>

  <details class="panel">
    <summary id="table-summary">Lap-by-lap table</summary>
    <div class="table-wrap"><table class="data" id="lap-table"></table></div>
  </details>
</main>
<div class="tooltip" id="tip" role="status"></div>

<script id="race-data" type="application/json">__RACE_DATA__</script>
<script>
"use strict";
// ======================================================================
// Data & helpers
// ======================================================================
const D = JSON.parse(document.getElementById("race-data").textContent);
const N = D.meta.total_laps;
const TIRE = D.tires;                       // {S: {name, color, text}, ...}
const NS = "http://www.w3.org/2000/svg";

function S(tag, attrs, parent) {            // create an SVG element
  const e = document.createElementNS(NS, tag);
  for (const k in (attrs || {})) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}
function fmtTime(s, dp = 3) {
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60);
  const sec = (s % 60).toFixed(dp).padStart(dp ? dp + 3 : 2, "0");
  return h ? `${h}:${String(m).padStart(2, "0")}:${sec}` : `${m}:${sec}`;
}
const fmtGap = g => (g >= 0 ? "+" : "−") + Math.abs(g).toFixed(3) + " s";
function niceStep(raw) {
  const p = Math.pow(10, Math.floor(Math.log10(raw)));
  const f = raw / p;
  return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 5 ? 5 : 10) * p;
}
function lapTicks() {
  const step = N > 40 ? 10 : 5, t = [1];
  for (let k = step; k < N; k += step) t.push(k);
  if (N - t[t.length - 1] >= step / 2) t.push(N); else t[t.length - 1] = N;
  return t;
}
// The F1 tire icon: black disc, colored band, letter.
function tireIcon(c, size = 18) {
  const col = TIRE[c].color;
  return `<svg width="${size}" height="${size}" viewBox="0 0 20 20" role="img" aria-label="${TIRE[c].name}" style="display:inline;width:${size}px">` +
    `<circle cx="10" cy="10" r="9.5" fill="#000"/>` +
    `<circle cx="10" cy="10" r="6.7" fill="none" stroke="${col}" stroke-width="2.4"/>` +
    `<text x="10" y="10.5" text-anchor="middle" dominant-baseline="middle" style="fill:${col};font-size:8px;font-weight:800">${c}</text></svg>`;
}
const stintsLabel = st => st.map(([c, n]) => c + n).join(" · ");

// Tooltip
const tip = document.getElementById("tip");
function showTip(html, ev) {
  tip.innerHTML = html; tip.style.opacity = 1;
  const r = tip.getBoundingClientRect(), pad = 14;
  let x = ev.clientX + pad, y = ev.clientY + pad;
  if (x + r.width > innerWidth - 8) x = ev.clientX - r.width - pad;
  if (y + r.height > innerHeight - 8) y = ev.clientY - r.height - pad;
  tip.style.left = x + "px"; tip.style.top = y + "px";
}
const hideTip = () => { tip.style.opacity = 0; };

// ======================================================================
// Cars: cumulative times, position at any race time
// ======================================================================
const cars = D.strategies.map((s, i) => {
  const cum = [s.start || 0];       // grid slot: time to reach the start line
  s.laps.forEach(l => cum.push(cum[cum.length - 1] + l.t));
  return Object.assign({}, s, { idx: i, num: i + 1, cum, total: cum[N] });
});
const GA = cars[0];
const T_END = Math.max(...cars.map(c => c.total));

function upperBound(arr, t) {
  let lo = 0, hi = arr.length;
  while (lo < hi) { const m = (lo + hi) >> 1; if (arr[m] <= t) lo = m + 1; else hi = m; }
  return lo;
}
// Where is car c at race time t?  d = laps completed (fractional).
// On an in-lap the car drives the lap at racing pace, then sits in the pit
// for pit_loss seconds before rejoining.
function stateAt(c, t) {
  if (t >= c.total) {
    const L = c.laps[N - 1];
    return { d: N, lap: N, finished: true, inPit: false, c: L.c, age: L.age + 1 };
  }
  if (t <= c.cum[0]) {             // still behind the line on the grid
    const L = c.laps[0];
    return { d: 0, lap: 1, finished: false, inPit: false, c: L.c, age: 0 };
  }
  const i = Math.max(0, upperBound(c.cum, t) - 1), L = c.laps[i], e = t - c.cum[i];
  if (e < L.drive) return { d: i + e / L.drive, lap: i + 1, finished: false, inPit: false, c: L.c, age: L.age };
  return { d: i + 1, lap: i + 1, finished: false, inPit: true, c: L.c, age: L.age + 1 };
}
// Inverse: race time at which car c had completed d laps.
function timeAt(c, d) {
  if (d >= N) return c.total;
  const i = Math.floor(d);
  return c.cum[i] + (d - i) * c.laps[i].drive;
}

let selected = 0;      // which strategy is highlighted in the charts
let t = 0;             // replay clock (race seconds)

// ======================================================================
// Header & tiles
// ======================================================================
function buildHeader() {
  const m = D.meta;
  document.getElementById("subtitle").textContent =
    `${m.track} · ${N} laps · dry · pit loss ${m.pit_loss.toFixed(1)} s · ` +
    (m.traffic ? `${m.n_cars}-car race with traffic · ` : "racing alone (no traffic) · ") +
    `best strategy evolved over ${m.generations_run} generations`;
  const alts = D.alternatives;
  const bestRef = alts.length ? alts.reduce((a, b) => (a.total < b.total ? a : b)) : null;
  const firstFound = D.improvements[D.improvements.length - 1].gen;
  const strategyTile = ["GA strategy", GA.stints.map(([c, n]) => `${tireIcon(c, 22)}<span style="margin-right:8px">${n}</span>`).join(""),
     `${GA.stops} pit stop${GA.stops === 1 ? "" : "s"}, after lap ${pitLaps(GA).join(" and ")}`, true];
  const vsTile = ["Faster than the best hand-written plan",
     bestRef ? (bestRef.total - GA.total).toFixed(3) + " s" : "—",
     bestRef ? `vs ${bestRef.name} (${fmtTime(bestRef.total)}${bestRef.finish ? ", P" + bestRef.finish : ""})` : ""];
  const tiles = m.traffic ? [
    strategyTile,
    ["Result", `P${m.finish}`, `started P${m.grid} of ${m.n_cars} · ${fmtTime(GA.total)}`],
    ["Lost in traffic", `${m.traffic_time.toFixed(1)} s`, `${m.passes} on-track pass${m.passes === 1 ? "" : "es"}`],
    vsTile,
  ] : [
    strategyTile,
    ["Race time", fmtTime(GA.total), `${(GA.total / N).toFixed(3)} s average per lap`],
    vsTile,
    ["Search effort", `${D.meta.evaluations.toLocaleString()}`,
     `race simulations; final answer first found in generation ${firstFound}`],
  ];
  document.getElementById("gap-h").textContent = `Gap to ${GA.name}`;
  document.getElementById("tiles").innerHTML = tiles.map(([l, v, f, small]) =>
    `<div class="tile"><div class="label">${l}</div><div class="value${small ? " small" : ""}">${v}</div><div class="foot">${f}</div></div>`
  ).join("");
  document.getElementById("tire-legend").innerHTML = Object.keys(TIRE).map(c =>
    `<span>${tireIcon(c, 16)}${TIRE[c].name}</span>`).join("");
}
function pitLaps(c) {
  const out = []; let s = 0;
  c.stints.slice(0, -1).forEach(([, n]) => { s += n; out.push(s); });
  return out;
}

// ======================================================================
// Track map & replay
// ======================================================================
const track = document.getElementById("track");
let trackPath, trackLen;
let PIT = null;          // pit-lane geometry, computed from the main straight
let SPEED = null;        // lap-time -> distance lookup (cars brake for corners)
const carNodes = [];

// ----------------------------------------------------------------------
// Speed profile. Lap *times* come from the Python simulator; this only
// decides *where on the lap* the car is at each moment, so the replay
// looks right: fast on the straights, slow through the hairpins.
// Classic "point-mass" lap model: corner speed = sqrt(lateral grip x radius),
// then limit how fast the car can accelerate out of / brake into each corner.
// ----------------------------------------------------------------------
const V_MAX = 89;        // m/s (~320 km/h) top speed
const A_LAT = 40;        // m/s^2 cornering grip (~4 g)
const A_ACC = 11;        // m/s^2 acceleration (~1.1 g)
const A_BRK = 45;        // m/s^2 braking (~4.6 g)

function circumradius(a, b, c) {
  const ab = Math.hypot(b.x - a.x, b.y - a.y), bc = Math.hypot(c.x - b.x, c.y - b.y),
        ca = Math.hypot(a.x - c.x, a.y - c.y);
  const area2 = Math.abs((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x));
  return area2 < 1e-9 ? Infinity : (ab * bc * ca) / (2 * area2);
}
function buildSpeedProfile() {
  const n = 1000, ds = trackLen / n, mpu = D.track.meters_per_unit, dsm = ds * mpu;
  const pts = Array.from({ length: n }, (_, k) => trackPath.getPointAtLength(k * ds));
  const w = 4;   // measure curvature over ~ +/- 20 m
  const v = pts.map((_, k) => Math.min(V_MAX,
    Math.sqrt(A_LAT * circumradius(pts[(k - w + n) % n], pts[k], pts[(k + w) % n]) * mpu)));
  for (let pass = 0; pass < 2; pass++) {   // the lap is a loop, so go round twice
    for (let k = 0; k < n; k++) v[k] = Math.min(v[k], Math.sqrt(v[(k - 1 + n) % n] ** 2 + 2 * A_ACC * dsm));
    for (let k = n - 1; k >= 0; k--) v[k] = Math.min(v[k], Math.sqrt(v[(k + 1) % n] ** 2 + 2 * A_BRK * dsm));
  }
  const tcum = [0];
  for (let k = 0; k < n; k++) tcum.push(tcum[k] + (2 * dsm) / (v[k] + v[(k + 1) % n]));
  const total = tcum[n];
  return { ds, n, frac: tcum.map(x => x / total), v };
}
// Fraction of the lap's *time* -> distance along the track path.
function distAtTimeFrac(f) {
  const fr = SPEED.frac;
  let lo = 0, hi = SPEED.n;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (fr[m] <= f) lo = m; else hi = m; }
  const seg = fr[hi] - fr[lo];
  return (lo + (seg > 0 ? (f - fr[lo]) / seg : 0)) * SPEED.ds;
}
function trackPointAt(d) {          // d = laps completed (fractional)
  return trackPath.getPointAtLength(distAtTimeFrac(d % 1));
}

function smoothClosedPath(pts) {        // Catmull-Rom spline -> cubic Beziers
  const n = pts.length, f = v => v.toFixed(1);
  let d = `M${pts[0][0]},${pts[0][1]}`;
  for (let i = 0; i < n; i++) {
    const p0 = pts[(i - 1 + n) % n], p1 = pts[i], p2 = pts[(i + 1) % n], p3 = pts[(i + 2) % n];
    const c1 = [p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6];
    const c2 = [p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6];
    d += ` C${f(c1[0])},${f(c1[1])} ${f(c2[0])},${f(c2[1])} ${p2[0]},${p2[1]}`;
  }
  return d + " Z";
}

function buildTrack() {
  const T = D.track;
  track.setAttribute("viewBox", `0 0 ${T.width} ${T.height}`);
  const d = smoothClosedPath(T.points);
  // asphalt + a thin edge so the shape reads clearly
  const edge = S("path", { d, fill: "none", stroke: "#3a3a48", "stroke-width": 22, "stroke-linejoin": "round" }, track);
  trackPath = S("path", { d, fill: "none", stroke: "var(--asphalt)", "stroke-width": 18, "stroke-linejoin": "round" }, track);
  trackLen = trackPath.getTotalLength();
  SPEED = buildSpeedProfile();

  // Pit lane: parallel to the main straight, on the outside of the circuit.
  const p0 = trackPath.getPointAtLength(0);
  const pA = trackPath.getPointAtLength(trackLen - 200), pB = trackPath.getPointAtLength(170);
  let dx = pB.x - pA.x, dy = pB.y - pA.y; const L = Math.hypot(dx, dy); dx /= L; dy /= L;
  let nx = -dy, ny = dx;
  const cx = T.points.reduce((s, p) => s + p[0], 0) / T.points.length;
  const cy = T.points.reduce((s, p) => s + p[1], 0) / T.points.length;
  if ((p0.x - cx) * nx + (p0.y - cy) * ny < 0) { nx = -nx; ny = -ny; }
  const off = 36, at = (p, along) => ({ x: p.x + nx * off + dx * along, y: p.y + ny * off + dy * along });
  PIT = { entry: at(pA, 0), exit: at(pB, 0), box: at(p0, -40), dx, dy };
  const pitLane = S("line", { x1: PIT.entry.x, y1: PIT.entry.y, x2: PIT.exit.x, y2: PIT.exit.y,
    stroke: "#22222d", "stroke-width": 14, "stroke-linecap": "round" });
  track.insertBefore(pitLane, edge);
  const mid = at(p0, 0);
  S("text", { x: mid.x + nx * 34, y: mid.y + ny * 34 + 5, "text-anchor": "middle",
    style: "font-size:14px;letter-spacing:.12em;fill:var(--muted)" }, track).textContent = "PIT LANE";

  // start/finish line (chequered strip across the track)
  const sf = S("g", { transform: `translate(${p0.x},${p0.y}) rotate(${Math.atan2(dy, dx) * 180 / Math.PI})` }, track);
  for (let r = 0; r < 4; r++) for (let k = 0; k < 2; k++)
    S("rect", { x: -3 + k * 3, y: -9 + r * 4.5, width: 3, height: 4.5, fill: (r + k) % 2 ? "#000" : "#fff" }, sf);
  S("text", { x: p0.x - nx * 28, y: p0.y - ny * 28 + 5, "text-anchor": "middle", style: "font-size:13px" }, track)
    .textContent = "START / FINISH";

  // corner numbers
  T.labels.forEach(l => S("text", { x: l.x, y: l.y + 5, "text-anchor": "middle",
    style: "font-size:14px;font-weight:600;fill:var(--text-2)" }, track).textContent = l.t);

  S("text", { x: T.width - 12, y: 30, "text-anchor": "end", style: "font-size:20px;fill:var(--text);font-weight:600" }, track).textContent = T.name;
  S("text", { x: T.width - 12, y: 54, "text-anchor": "end", style: "font-size:14px;fill:var(--muted)" }, track).textContent =
    `${T.length_km.toFixed(3)} km · Grand Prix layout · clockwise`;
  S("text", { x: T.width - 12, y: T.height - 8, "text-anchor": "end", style: "font-size:11px;fill:var(--muted)" }, track)
    .textContent = T.source;

  // cars (drawn GA last so it is on top)
  cars.forEach(c => {
    const g = S("g", { "aria-label": `Car ${c.num}: ${c.name}` }, track);
    S("circle", { r: 18, fill: "var(--panel)" }, g);                         // surface ring
    S("circle", { r: 14, fill: "#000", class: "ring", "stroke-width": 4.5 }, g);
    S("text", { "text-anchor": "middle", "dominant-baseline": "central", y: 0.5, style: "fill:#fff;font-size:15px;font-weight:700" }, g).textContent = c.num;
    carNodes[c.idx] = g;
  });
  carNodes.slice().reverse().forEach(g => track.appendChild(g));
}

// Leaderboard rows are created once, then re-ordered every frame.
const lbBody = document.getElementById("lb-body");
const lbRows = [];
function buildLeaderboard() {
  cars.forEach(c => {
    const tr = document.createElement("tr");
    tr.tabIndex = 0;
    tr.innerHTML = `<td class="pos"></td><td class="car"><span class="car-no">${c.num}</span> <span class="nm" style="font-weight:${c.us ? 700 : 400}">${c.name}</span><span class="flag"></span></td><td><span class="tyre"></span></td><td class="gap"></td>`;
    tr.addEventListener("click", () => select(c.idx));
    tr.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); select(c.idx); } });
    lbRows[c.idx] = tr;
    lbBody.appendChild(tr);
  });
}

function render() {
  const states = cars.map(c => stateAt(c, t));
  const order = cars.map(c => c.idx).sort((a, b) =>
    (states[b].d - states[a].d) || (timeAt(cars[a], states[a].d) - timeAt(cars[b], states[b].d)));
  const leader = cars[order[0]];

  let parked = 0;
  order.forEach((ci, pos) => {
    const st = states[ci], c = cars[ci];
    // --- car marker
    let x, y;
    if (st.finished) {             // park in the pit lane, winner nearest the exit
      x = PIT.exit.x - PIT.dx * (20 + parked * 38); y = PIT.exit.y - PIT.dy * (20 + parked * 38); parked++;
    } else if (st.inPit) { x = PIT.box.x; y = PIT.box.y; }
    else { const p = trackPointAt(st.d); x = p.x; y = p.y; }
    carNodes[ci].setAttribute("transform", `translate(${x.toFixed(1)},${y.toFixed(1)})`);
    carNodes[ci].querySelector(".ring").setAttribute("stroke", TIRE[st.c].color);

    // --- leaderboard row
    const row = lbRows[ci];
    row.querySelector(".pos").textContent = pos + 1;
    row.querySelector(".tyre").innerHTML = `${tireIcon(st.c)}<span>${st.age} lap${st.age === 1 ? "" : "s"}</span>`;
    let gap;
    if (pos === 0) gap = st.finished ? fmtTime(c.total) : "Leader";
    else gap = fmtGap(Math.max(0, Math.min(t, c.total) - timeAt(leader, st.d)));
    row.querySelector(".gap").textContent = gap;
    row.querySelector(".flag").innerHTML = st.inPit ? '<span class="badge">PIT</span>'
      : st.finished ? '<span class="badge">FIN</span>' : "";
    row.classList.toggle("sel", ci === selected);
    lbBody.appendChild(row);

    // --- strategy-chart progress overlay
    const ov = overlays[ci];
    if (ov) {
      const xd = stratX(st.d);
      ov.setAttribute("x", xd);
      ov.setAttribute("width", t > 0 ? Math.max(0, STRAT.x1 - xd) : 0);
    }
  });

  const ls = states[leader.idx];
  document.getElementById("lapcount").textContent =
    ls.finished ? "Chequered flag" : `Lap ${Math.min(N, Math.floor(ls.d) + 1)} / ${N}`;
  document.getElementById("clock").textContent = `· race time ${fmtTime(t, 1)}`;
  document.getElementById("scrub").value = Math.round((t / T_END) * 1000);

  // playheads on the two line charts
  const dSel = states[selected].d;
  setPlayhead(lapPlayhead, t > 0 ? lapX(Math.min(N, Math.max(1, dSel + 0.5))) : null, LAP);
  setPlayhead(gapPlayhead, t > 0 ? gapX(ls.d) : null, GAP);
  setPlayhead(posPlayhead, t > 0 ? posX(ls.d) : null, POS);
}
function setPlayhead(line, x, box) {
  if (!line) return;
  if (x == null) { line.setAttribute("visibility", "hidden"); return; }
  line.setAttribute("visibility", "visible");
  line.setAttribute("x1", x); line.setAttribute("x2", x);
}

// Animation loop
let playing = false, lastTs = null;
const playBtn = document.getElementById("play");
function setPlaying(p) {
  playing = p; lastTs = null;
  playBtn.innerHTML = p ? "&#10073;&#10073; Pause" : "&#9654; Play";
  if (p) requestAnimationFrame(frame);
}
function frame(ts) {
  if (!playing) return;
  const speed = +document.getElementById("speed").value;
  if (lastTs != null) t = Math.min(T_END, t + ((ts - lastTs) / 1000) * speed);
  lastTs = ts;
  render();
  if (t >= T_END) setPlaying(false); else requestAnimationFrame(frame);
}
playBtn.addEventListener("click", () => {
  if (!playing && t >= T_END) t = 0;
  setPlaying(!playing);
});
document.getElementById("restart").addEventListener("click", () => { t = 0; render(); });
document.getElementById("scrub").addEventListener("input", e => {
  t = (e.target.value / 1000) * T_END; render();
});

// ======================================================================
// Tire strategy chart (F1 broadcast style)
// ======================================================================
const STRAT = { x0: 230, x1: 985, row: 46, bar: 26, top: 8 };
const stratX = d => STRAT.x0 + (d / N) * (STRAT.x1 - STRAT.x0);
const overlays = [];

// Draw one strategy as compound-colored blocks; returns nothing.
function drawStintBar(parent, stints, y, h, tooltipFor, x0 = STRAT.x0, x1 = STRAT.x1) {
  const X = l => x0 + (l / N) * (x1 - x0);
  let lap = 0;
  stints.forEach(([c, n], i) => {
    const xa = X(lap) + (i > 0 ? 1 : 0), xb = X(lap + n) - (i < stints.length - 1 ? 1 : 0);
    const w = xb - xa, tire = TIRE[c];
    const r = S("rect", { x: xa, y, width: w, height: h, rx: 4, fill: tire.color }, parent);
    const label = w >= 46 ? `${c} ${n}` : w >= 16 ? c : "";
    if (label) S("text", { x: xa + 8, y: y + h / 2 + 0.5, "dominant-baseline": "middle",
      style: `fill:${tire.text};font-size:11px;font-weight:700;pointer-events:none` }, parent).textContent = label;
    const start = lap + 1, end = lap + n;
    r.addEventListener("mousemove", ev => showTip(tooltipFor(i, c, n, start, end), ev));
    r.addEventListener("mouseleave", hideTip);
    lap += n;
  });
}
function axisLaps(svg, x0, x1, y, h) {
  lapTicks().forEach(k => {
    const x = x0 + (k / N) * (x1 - x0);
    S("line", { x1: x, x2: x, y1: y, y2: y + h, stroke: "var(--grid)", "stroke-width": 1 }, svg);
    S("text", { x, y: y + h + 14, "text-anchor": "middle" }, svg).textContent = k;
  });
  S("text", { x: x1, y: y + h + 30, "text-anchor": "end", style: "fill:var(--muted)" }, svg).textContent = "lap";
}

function buildStrategyChart() {
  const svg = document.getElementById("strategy-chart");
  const H = STRAT.top + cars.length * STRAT.row + 34;
  svg.setAttribute("viewBox", `0 0 1000 ${H}`);
  svg.innerHTML = "";
  axisLaps(svg, STRAT.x0, STRAT.x1, STRAT.top, cars.length * STRAT.row);
  cars.forEach((c, i) => {
    const y = STRAT.top + i * STRAT.row + (STRAT.row - STRAT.bar) / 2;
    const g = S("g", { class: "srow", style: "cursor:pointer" }, svg);
    S("rect", { x: 0, y: y - 8, width: 1000, height: STRAT.bar + 16, rx: 6,
      fill: i === selected ? "var(--panel-2)" : "transparent", class: "srow-bg" }, g);
    S("circle", { cx: 14, cy: y + STRAT.bar / 2, r: 11, fill: "#000" }, g);
    S("text", { x: 14, y: y + STRAT.bar / 2 + 0.5, "text-anchor": "middle", "dominant-baseline": "middle",
      style: "fill:#fff;font-weight:700" }, g).textContent = c.num;
    S("text", { x: 34, y: y + 9, style: `fill:var(--text);font-size:12px;font-weight:${i === 0 ? 700 : 500}` }, g).textContent = c.name;
    const timeTxt = i === 0 ? fmtTime(c.total) : `${fmtTime(c.total)} (${fmtGap(c.total - GA.total)})`;
    S("text", { x: 34, y: y + 24, style: "fill:var(--muted)" }, g).textContent =
      c.finish ? `P${c.grid} → P${c.finish} · ${timeTxt}` : timeTxt;
    drawStintBar(g, c.stints, y, STRAT.bar, (si, comp, n, a, b) => {
      const laps = c.laps.slice(a - 1, b), avg = laps.reduce((s, l) => s + l.drive, 0) / n;
      return `<div class="t-head">${c.name} · stint ${si + 1}</div>` +
        `<div class="t-row">${tireIcon(comp)} ${TIRE[comp].name}, ${n} laps <span class="t-muted">(laps ${a}–${b})</span></div>` +
        `<div class="t-muted">avg ${avg.toFixed(3)} s · first ${laps[0].drive.toFixed(3)} s · last ${laps[n - 1].drive.toFixed(3)} s</div>`;
    });
    overlays[i] = S("rect", { x: STRAT.x1, y: y - 2, width: 0, height: STRAT.bar + 4,
      fill: "var(--panel)", opacity: 0.7, style: "pointer-events:none" }, g);
    g.addEventListener("click", () => select(i));
  });
}

// ======================================================================
// Lap-time chart (selected strategy)
// ======================================================================
const LAP = { W: 560, H: 300, l: 50, r: 14, t: 24, b: 36 };
let lapX = () => 0, lapPlayhead = null;

function buildLapChart() {
  const svg = document.getElementById("lap-chart");
  svg.innerHTML = "";
  const c = cars[selected], m = LAP;
  document.getElementById("lap-sub").textContent = D.meta.traffic
    ? `${c.name} · line = clean-air pace, dots = actual laps (gap = time lost in traffic)`
    : `${c.name} · pit-lane time excluded`;
  const vals = c.laps.map(l => l.drive);
  const step = niceStep((Math.max(...vals) - Math.min(...vals)) / 5 || 0.5);
  const lo = Math.floor(Math.min(...vals) / step) * step, hi = Math.ceil(Math.max(...vals) / step) * step;
  lapX = l => m.l + ((l - 1) / (N - 1)) * (m.W - m.l - m.r);
  const y = v => m.t + ((hi - v) / (hi - lo)) * (m.H - m.t - m.b);

  for (let v = lo; v <= hi + 1e-9; v += step) {
    S("line", { x1: m.l, x2: m.W - m.r, y1: y(v), y2: y(v), stroke: "var(--grid)" }, svg);
    S("text", { x: m.l - 6, y: y(v) + 4, "text-anchor": "end" }, svg).textContent = v.toFixed(step < 1 ? 1 : 0);
  }
  S("text", { x: m.l - 6, y: 12, "text-anchor": "end", style: "fill:var(--muted)" }, svg).textContent = "seconds";
  lapTicks().forEach(k => S("text", { x: lapX(k), y: m.H - m.b + 16, "text-anchor": "middle" }, svg).textContent = k);
  S("text", { x: m.W - m.r, y: m.H - 4, "text-anchor": "end", style: "fill:var(--muted)" }, svg).textContent = "lap";

  // pit stops
  c.laps.filter(l => l.pit).forEach(l => {
    const x = lapX(l.lap + 0.5);
    S("line", { x1: x, x2: x, y1: m.t, y2: m.H - m.b, stroke: "var(--axis)" }, svg);
    S("text", { x, y: m.t - 8, "text-anchor": "middle", style: "fill:var(--text-2);font-size:10px;font-weight:600" }, svg).textContent = "PIT";
  });
  // one line per stint = clean-air pace; dots = what actually happened
  // (they sit above the line on laps where the car was held up in traffic)
  let lap = 0;
  c.stints.forEach(([, n]) => {
    const pts = c.laps.slice(lap, lap + n).map(l => `${lapX(l.lap).toFixed(1)},${y(l.drive - l.held).toFixed(1)}`).join(" ");
    S("polyline", { points: pts, fill: "none", stroke: "var(--dim)", "stroke-width": 2, "stroke-linejoin": "round" }, svg);
    lap += n;
  });
  const dots = c.laps.map(l => S("circle", { cx: lapX(l.lap), cy: y(l.drive), r: 4,
    fill: TIRE[l.c].color, stroke: "var(--panel)", "stroke-width": 2 }, svg));

  lapPlayhead = S("line", { y1: m.t, y2: m.H - m.b, stroke: "var(--text-2)", "stroke-width": 1, visibility: "hidden" }, svg);

  // hover: nearest lap
  const hit = S("rect", { x: m.l, y: m.t, width: m.W - m.l - m.r, height: m.H - m.t - m.b, class: "hit" }, svg);
  let active = null;
  hit.addEventListener("mousemove", ev => {
    const p = svgPoint(svg, ev);
    const k = Math.max(1, Math.min(N, Math.round(1 + ((p.x - m.l) / (m.W - m.l - m.r)) * (N - 1))));
    if (active) active.setAttribute("r", 4);
    active = dots[k - 1]; active.setAttribute("r", 6);
    const L = c.laps[k - 1];
    showTip(`<div class="t-head">Lap ${k}${L.pit ? " · pits at end" : ""}</div>` +
      `<div class="t-row">${tireIcon(L.c)} ${TIRE[L.c].name}, tire age ${L.age} <span>${L.drive.toFixed(3)} s</span></div>` +
      `<div class="t-muted">fuel ${L.fuel.toFixed(1)} kg${L.pit ? ` · +${D.meta.pit_loss.toFixed(1)} s in the pit lane` : ""}</div>` +
      (L.held > 0.005 ? `<div class="t-muted">${L.held.toFixed(2)} s lost in traffic</div>` : "") +
      (L.pos ? `<div class="t-muted">P${L.pos} at the end of the lap</div>` : ""), ev);
  });
  hit.addEventListener("mouseleave", () => { if (active) active.setAttribute("r", 4); hideTip(); });
}
function svgPoint(svg, ev) {
  const pt = svg.createSVGPoint(); pt.x = ev.clientX; pt.y = ev.clientY;
  return pt.matrixTransform(svg.getScreenCTM().inverse());
}

// ======================================================================
// Gap chart: seconds behind the GA strategy at the end of each lap
// ======================================================================
const GAP = { W: 560, H: 300, l: 50, r: 14, t: 24, b: 36 };
let gapX = () => 0, gapPlayhead = null;

function buildGapChart() {
  const svg = document.getElementById("gap-chart");
  svg.innerHTML = "";
  const m = GAP;
  const gaps = cars.map(c => c.cum.map((v, k) => v - GA.cum[k]));
  const all = gaps.flat();
  const step = niceStep((Math.max(...all) - Math.min(...all)) / 5 || 1);
  const lo = Math.floor(Math.min(0, ...all) / step) * step, hi = Math.ceil(Math.max(0, ...all) / step) * step;
  gapX = k => m.l + (k / N) * (m.W - m.l - m.r);
  // behind = further DOWN (like an F1 race-history chart)
  const y = v => m.t + ((v - lo) / (hi - lo)) * (m.H - m.t - m.b);

  for (let v = lo; v <= hi + 1e-9; v += step) {
    S("line", { x1: m.l, x2: m.W - m.r, y1: y(v), y2: y(v), stroke: Math.abs(v) < 1e-9 ? "var(--axis)" : "var(--grid)" }, svg);
    S("text", { x: m.l - 6, y: y(v) + 4, "text-anchor": "end" }, svg).textContent =
      Math.abs(v) < 1e-9 ? "0" : (v > 0 ? "+" : "−") + Math.abs(v);
  }
  S("text", { x: m.l - 6, y: 12, "text-anchor": "end", style: "fill:var(--muted)" }, svg).textContent = "s behind ↓";
  [0, ...lapTicks().slice(1)].forEach(k => S("text", { x: gapX(k), y: m.H - m.b + 16, "text-anchor": "middle" }, svg).textContent = k);
  S("text", { x: m.W - m.r, y: m.H - 4, "text-anchor": "end", style: "fill:var(--muted)" }, svg).textContent = "lap";

  const order = cars.map(c => c.idx).filter(i => i !== selected).concat([selected]);
  order.forEach(i => {
    const sel = i === selected;
    const pts = gaps[i].map((g, k) => `${gapX(k).toFixed(1)},${y(g).toFixed(1)}`).join(" ");
    S("polyline", { points: pts, fill: "none", stroke: sel ? "var(--text)" : "var(--dim)",
      "stroke-width": 2, "stroke-linejoin": "round" }, svg);
  });
  // direct label for the selected line only
  const gEnd = gaps[selected][N];
  S("text", { x: gapX(N) - 4, y: y(gEnd) + (gEnd > (lo + hi) / 2 ? -8 : 14), "text-anchor": "end",
    style: "fill:var(--text);font-weight:600" }, svg).textContent =
    selected === 0 ? `${GA.name} (reference)` : `${cars[selected].name}  ${fmtGap(gEnd)}`;

  gapPlayhead = S("line", { y1: m.t, y2: m.H - m.b, stroke: "var(--text-2)", "stroke-width": 1, visibility: "hidden" }, svg);
  const cross = S("line", { y1: m.t, y2: m.H - m.b, stroke: "var(--muted)", "stroke-width": 1, visibility: "hidden" }, svg);

  const hit = S("rect", { x: m.l, y: m.t, width: m.W - m.l - m.r, height: m.H - m.t - m.b, class: "hit" }, svg);
  hit.addEventListener("mousemove", ev => {
    const p = svgPoint(svg, ev);
    const k = Math.max(0, Math.min(N, Math.round(((p.x - m.l) / (m.W - m.l - m.r)) * N)));
    cross.setAttribute("x1", gapX(k)); cross.setAttribute("x2", gapX(k)); cross.setAttribute("visibility", "visible");
    const rows = cars.map(c => ({ c, g: gaps[c.idx][k] })).sort((a, b) => a.g - b.g);
    showTip(`<div class="t-head">After lap ${k}</div>` + rows.map(({ c, g }) => {
      const L = c.laps[Math.max(0, k - 1)];
      return `<div class="t-row" style="${c.idx === selected ? "font-weight:600" : ""}"><span>${tireIcon(L.c, 14)} ${c.num}. ${c.name}</span><span>${c.idx === 0 ? "—" : fmtGap(g)}</span></div>`;
    }).join(""), ev);
  });
  hit.addEventListener("mouseleave", () => { cross.setAttribute("visibility", "hidden"); hideTip(); });
}

// ======================================================================
// Positions chart: race position of every car after every lap
// ======================================================================
const POS = { W: 1000, H: 340, l: 120, r: 130, t: 14, b: 34 };
let posX = () => 0, posPlayhead = null;

function buildPosChart() {
  const svg = document.getElementById("pos-chart");
  svg.innerHTML = "";
  const m = POS, n = cars.length;
  // leave room for "P10 <longest name>" at both ends (~6.6 units per character)
  const longest = Math.max(...cars.map(c => c.name.length)) + 4;
  m.l = m.r = Math.max(120, Math.ceil(longest * 6.6) + 16);
  // position after lap k (k = 0 is the grid)
  const grid = c => c.grid || c.idx + 1;
  const posAt = (c, k) => (k === 0 ? grid(c) : c.laps[k - 1].pos);
  posX = k => m.l + (k / N) * (m.W - m.l - m.r);
  const y = p => m.t + ((p - 1) / Math.max(1, n - 1)) * (m.H - m.t - m.b);

  for (let p = 1; p <= n; p++) {
    S("line", { x1: m.l, x2: m.W - m.r, y1: y(p), y2: y(p), stroke: "var(--grid)" }, svg);
  }
  [0, ...lapTicks().slice(1)].forEach(k => S("text", { x: posX(k), y: m.H - m.b + 18, "text-anchor": "middle" }, svg)
    .textContent = k === 0 ? "grid" : k);
  S("text", { x: m.W - m.r, y: m.H - 2, "text-anchor": "end", style: "fill:var(--muted)" }, svg).textContent = "lap";

  const order = cars.map(c => c.idx).filter(i => i !== selected).concat([selected]);
  order.forEach(i => {
    const c = cars[i], sel = i === selected;
    const pts = [];
    for (let k = 0; k <= N; k++) pts.push(`${posX(k).toFixed(1)},${y(posAt(c, k)).toFixed(1)}`);
    S("polyline", { points: pts.join(" "), fill: "none", stroke: sel ? "var(--text)" : "var(--dim)",
      "stroke-width": sel ? 2.5 : 2, "stroke-linejoin": "round" }, svg);
    // pit stops: a dot in the color of the tire fitted
    c.laps.forEach((l, k) => {
      if (!l.pit) return;
      const next = c.laps[k + 1];
      S("circle", { cx: posX(k + 1), cy: y(l.pos), r: sel ? 5 : 4, fill: TIRE[next.c].color,
        stroke: "var(--panel)", "stroke-width": 2, opacity: sel ? 1 : 0.75 }, svg);
    });
    // names at both ends (positions are distinct, so labels never collide)
    const style = `fill:${sel ? "var(--text)" : "var(--text-2)"};font-weight:${sel ? 700 : 400}`;
    S("text", { x: m.l - 10, y: y(grid(c)) + 4, "text-anchor": "end", style }, svg).textContent = `P${grid(c)} ${c.name}`;
    S("text", { x: m.W - m.r + 10, y: y(posAt(c, N)) + 4, style }, svg).textContent = `P${posAt(c, N)} ${c.name}`;
  });

  posPlayhead = S("line", { y1: m.t - 6, y2: m.H - m.b + 4, stroke: "var(--text-2)", "stroke-width": 1, visibility: "hidden" }, svg);
  const cross = S("line", { y1: m.t - 6, y2: m.H - m.b + 4, stroke: "var(--muted)", "stroke-width": 1, visibility: "hidden" }, svg);
  const hit = S("rect", { x: m.l, y: 0, width: m.W - m.l - m.r, height: m.H - m.b, class: "hit" }, svg);
  hit.addEventListener("mousemove", ev => {
    const p = svgPoint(svg, ev);
    const k = Math.max(0, Math.min(N, Math.round(((p.x - m.l) / (m.W - m.l - m.r)) * N)));
    cross.setAttribute("x1", posX(k)); cross.setAttribute("x2", posX(k)); cross.setAttribute("visibility", "visible");
    const rows = cars.slice().sort((a, b) => posAt(a, k) - posAt(b, k));
    showTip(`<div class="t-head">${k === 0 ? "Starting grid" : `After lap ${k}`}</div>` + rows.map(c => {
      const L = c.laps[Math.max(0, k - 1)];
      const note = k > 0 && L.pit ? " · pits" : (k > 0 && L.held > 0.05 ? ` · held ${L.held.toFixed(1)} s` : "");
      return `<div class="t-row" style="${c.idx === selected ? "font-weight:600" : ""}"><span>P${posAt(c, k)} ${tireIcon(L.c, 14)} ${c.name}</span><span class="t-muted">${note}</span></div>`;
    }).join(""), ev);
  });
  hit.addEventListener("mouseleave", () => { cross.setAttribute("visibility", "hidden"); hideTip(); });
}

// ======================================================================
// Evolution: convergence + best strategy at each improvement
// ======================================================================
function buildEvolution() {
  const imps = D.improvements, best = GA.total;
  document.getElementById("evo-sub").textContent =
    `${imps.length} improvements over ${D.meta.generations_run} generations`;

  // convergence (single series -> no legend; the heading names it)
  const svg = document.getElementById("conv-chart");
  const m = { W: 1000, H: 150, l: 50, r: 14, t: 18, b: 30 };
  const G = D.best_by_gen.length - 1 || 1;
  const vals = D.best_by_gen.map(([, v]) => v - best);
  const step = niceStep(Math.max(...vals) / 3 || 1), hi = Math.ceil(Math.max(...vals) / step) * step || step;
  const x = g => m.l + (g / G) * (m.W - m.l - m.r), y = v => m.t + (1 - v / hi) * (m.H - m.t - m.b);
  for (let v = 0; v <= hi + 1e-9; v += step) {
    S("line", { x1: m.l, x2: m.W - m.r, y1: y(v), y2: y(v), stroke: v === 0 ? "var(--axis)" : "var(--grid)" }, svg);
    S("text", { x: m.l - 6, y: y(v) + 4, "text-anchor": "end" }, svg).textContent = v === 0 ? "best" : "+" + v + " s";
  }
  const gStep = niceStep(G / 8);
  for (let g = 0; g <= G; g += gStep) S("text", { x: x(g), y: m.H - m.b + 16, "text-anchor": "middle" }, svg).textContent = g;
  S("text", { x: m.W - m.r, y: m.H - 2, "text-anchor": "end", style: "fill:var(--muted)" }, svg).textContent = "generation";
  S("text", { x: m.l, y: 10, style: "fill:var(--muted)" }, svg).textContent = "best race time so far, seconds slower than the final answer";
  let dPath = "";
  D.best_by_gen.forEach(([g, v], i) => {
    const vv = Math.min(v - best, ...vals.slice(0, i + 1));            // best so far
    dPath += (i ? ` H${x(g).toFixed(1)} V${y(vv).toFixed(1)}` : `M${x(g).toFixed(1)},${y(vv).toFixed(1)}`);
  });
  S("path", { d: dPath, fill: "none", stroke: "var(--text)", "stroke-width": 2, "stroke-linejoin": "round" }, svg);
  imps.forEach(im => {
    const dot = S("circle", { cx: x(im.gen), cy: y(im.time - best), r: 4.5, fill: "var(--text)", stroke: "var(--panel)", "stroke-width": 2 }, svg);
    const hit = S("circle", { cx: x(im.gen), cy: y(im.time - best), r: 12, fill: "transparent" }, svg);
    hit.addEventListener("mousemove", ev => showTip(`<div class="t-head">Generation ${im.gen}</div>${stintsLabel(im.stints)}<div class="t-muted">${fmtTime(im.time)} (${fmtGap(im.time - best)})</div>`, ev));
    hit.addEventListener("mouseleave", hideTip);
  });

  // strategy rows
  const evo = document.getElementById("evo-chart");
  const row = 34, bar = 20, x0 = 120, x1 = 830;
  evo.setAttribute("viewBox", `0 0 1000 ${imps.length * row + 30}`);
  axisLaps(evo, x0, x1, 0, imps.length * row);
  imps.forEach((im, i) => {
    const yy = i * row + (row - bar) / 2;
    S("text", { x: 0, y: yy + bar / 2 + 4, style: "fill:var(--text)" }, evo).textContent = `Generation ${im.gen}`;
    drawStintBar(evo, im.stints, yy, bar, (si, c, n, a, b) =>
      `<div class="t-head">Generation ${im.gen} · stint ${si + 1}</div><div class="t-row">${tireIcon(c)} ${TIRE[c].name}, laps ${a}–${b}</div>`, x0, x1);
    S("text", { x: x1 + 14, y: yy + bar / 2 + 4, style: "fill:var(--text-2)" }, evo).textContent = fmtTime(im.time);
    S("text", { x: 1000, y: yy + bar / 2 + 4, "text-anchor": "end", style: "fill:var(--muted)" }, evo).textContent =
      i === imps.length - 1 ? "final" : fmtGap(im.time - best);
  });
}

// ======================================================================
// Table view (accessible twin of the charts)
// ======================================================================
function buildTable() {
  const c = cars[selected];
  document.getElementById("table-summary").textContent = `Lap-by-lap table · ${c.name}`;
  document.getElementById("lap-table").innerHTML =
    `<thead><tr><th>Lap</th><th>Tire</th><th>Tire age</th><th>Fuel (kg)</th><th>Lap time (s)</th><th>Traffic (s)</th><th>Pos</th><th>Race time</th><th>Gap to ${GA.name}</th></tr></thead><tbody>` +
    c.laps.map((l, k) => {
      const cum = c.cum[k + 1];
      return `<tr><td>${l.lap}</td><td>${TIRE[l.c].name}${l.pit ? " → pit" : ""}</td><td>${l.age}</td><td>${l.fuel.toFixed(1)}</td>` +
        `<td>${l.t.toFixed(3)}</td><td>${l.held.toFixed(2)}</td><td>P${l.pos}</td><td>${fmtTime(cum)}</td><td>${fmtGap(cum - GA.cum[k + 1])}</td></tr>`;
    }).join("") + "</tbody>";
}

// ======================================================================
// Selection & startup
// ======================================================================
function select(i) {
  selected = i;
  buildStrategyChart(); buildPosChart(); buildLapChart(); buildGapChart(); buildTable(); render();
}

buildHeader();
buildTrack();
buildLeaderboard();
buildEvolution();
select(0);
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Standalone use: python -m f1strategy.reporting.visualize
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import webbrowser

    from f1strategy.config import GAConfig
    from f1strategy.core.genetic_algorithm import GeneticAlgorithm

    race_cfg = RaceConfig()
    result = GeneticAlgorithm(race_cfg, GAConfig()).run(verbose=False)
    out = write_report(result, race_cfg)
    print(f"Wrote {out.resolve()}")
    webbrowser.open(out.resolve().as_uri())
