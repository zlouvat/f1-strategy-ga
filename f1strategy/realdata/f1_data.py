"""
f1_data.py -- load one real race and normalise it into a simple lap table
========================================================================

This module only *loads and tidies* data. It does not fit anything (that is
calibration.py) and it knows nothing about the genetic algorithm.

Data sources
------------
1. **FastF1** (primary). ``fastf1.get_session(year, event, "R").load()``
   gives a lap table with lap times, compound, tyre life, stint number,
   pit in/out times and a per-lap track-status code.

   *FastF1 quirk (3.10+):* Formula 1's live-timing server now requires a
   signed-in F1 account with an active **F1 TV subscription**. FastF1 reads the
   credentials from the environment variables ``F1_USERNAME`` and
   ``F1_PASSWORD`` (or prompts for them). Without them every timing download
   fails, but ``Session.load()`` does *not* raise: it logs warnings and leaves
   the lap table empty. We detect this and raise ``DataLoadError``.
   Data that is already in the FastF1 cache loads without signing in.

2. **OpenF1** (automatic fallback, https://openf1.org). It serves the same
   official timing data (lap durations, stints with compounds and tyre age,
   race-control messages, results) without an account. It is used when
   FastF1 cannot provide lap timing, so the project still runs for anyone.

Both sources are converted to the same normalised ``RaceData`` object, so the
rest of the project does not care where the numbers came from.

The normalised lap table (``RaceData.laps``), one row per driver per lap:

    Driver       three-letter code, e.g. "VER"
    LapNumber    1 .. total laps
    LapTimeS     lap time in seconds (NaN if not timed)
    Compound     "SOFT" / "MEDIUM" / "HARD" / "INTERMEDIATE" / "WET" / "UNKNOWN"
    Stint        1, 2, 3, ... (a new stint starts after every tyre change)
    TyreAge      laps the set had *completed* before this lap (0 = brand-new set)
    TrackStatus  FastF1 status codes seen during the lap, e.g. "1" = green,
                 "2" yellow, "4" safety car, "5" red flag, "6"/"7" VSC
    PitIn        True if the car entered the pit lane at the end of this lap
    PitOut       True if the lap started in the pit lane (out-lap)
    LapEndS      when the car crossed the line at the end of the lap, in seconds
                 on a clock shared by all cars (used to find laps in dirty air)

Other FastF1 quirks handled here:
* Lap 1 often has no ``LapTime``; we use ``Time - LapStartTime`` instead.
* ``Stint`` / ``Compound`` can be missing on single laps; filled per driver.
* ``TyreLife`` counts the current lap (1 on a new set); we subtract one so
  ``TyreAge`` matches the simulator's convention (0 on a new set).
* ``results["Time"]`` is the total race time for the winner but the gap to
  the winner for everybody else; ``_race_times_from_results`` converts it.
  Lapped drivers also get a time, but for fewer laps, so it is discarded.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from f1strategy.config import Compound, RealRaceSettings
from f1strategy.core.strategy import Stint, Strategy

# FastF1 compound names -> our dry compounds.
DRY_COMPOUNDS: dict[str, Compound] = {
    "SOFT": Compound.SOFT,
    "MEDIUM": Compound.MEDIUM,
    "HARD": Compound.HARD,
}
WET_COMPOUNDS = {"INTERMEDIATE", "WET"}
COMPOUND_CODES = {"SOFT": "S", "MEDIUM": "M", "HARD": "H", "INTERMEDIATE": "I", "WET": "W"}

# FastF1 track-status codes. "Neutralised" codes slow the whole field down.
TRACK_STATUS_NAMES = {"1": "green", "2": "yellow", "4": "safety car",
                      "5": "red flag", "6": "VSC", "7": "VSC ending"}
NEUTRALISED_CODES = {"4", "5", "6", "7"}

LAP_COLUMNS = ["Driver", "LapNumber", "LapTimeS", "Compound", "Stint",
               "TyreAge", "TrackStatus", "PitIn", "PitOut", "LapEndS"]


class DataLoadError(RuntimeError):
    """The race could not be loaded (unknown event, no network, no timing data...)."""


def is_green(status: str) -> bool:
    """True if a lap's track-status string contains only green ("1")."""
    return bool(status) and set(str(status)) <= {"1"}


# ---------------------------------------------------------------------------
# Normalised containers
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RealStint:
    """One stint as actually driven in the race."""

    compound: str               # FastF1 compound name, e.g. "MEDIUM"
    start_lap: int
    end_lap: int
    tyre_age_at_start: int = 0  # > 0 means the set was already used (e.g. in qualifying)

    @property
    def laps(self) -> int:
        return self.end_lap - self.start_lap + 1

    @property
    def code(self) -> str:
        return COMPOUND_CODES.get(self.compound, "?")

    def __str__(self) -> str:
        # Same style as strategy.Stint ("M22"); "*" marks a used set.
        return f"{self.code}{self.laps}{'*' if self.tyre_age_at_start > 0 else ''}"


@dataclass
class DriverRace:
    """One driver's real race: result plus the stints they actually ran."""

    abbreviation: str
    full_name: str
    team: str
    position: int | None        # classified finishing position (None = not classified)
    status: str                 # "Finished", "+1 Lap", "DNF", ...
    laps_completed: int
    race_time: float | None     # total race time in seconds (None if not on the lead lap)
    stints: list[RealStint] = field(default_factory=list)
    grid: int | None = None     # starting grid slot (None = unknown / pit-lane start)

    @property
    def pit_stops(self) -> int:
        return max(len(self.stints) - 1, 0)

    def strategy_text(self) -> str:
        return " -> ".join(str(s) for s in self.stints) or "?"

    def as_strategy(self, total_laps: int, extend: bool = False) -> Strategy | None:
        """Convert to our genotype (list of ``Stint``, with real set ages).

        Returns None if the driver used a compound the simulator does not
        model (wet tyres / unknown) or, unless ``extend`` is set, did not
        complete the full distance. With ``extend`` a lapped driver's last
        stint is stretched to the full distance, so they can still be part of
        the simulated field as traffic.
        """
        if not self.stints or any(s.compound not in DRY_COMPOUNDS for s in self.stints):
            return None
        strategy = [Stint(DRY_COMPOUNDS[s.compound], s.laps, s.tyre_age_at_start) for s in self.stints]
        missing = total_laps - sum(s.laps for s in strategy)
        if missing == 0:
            return strategy
        if extend and 0 < missing <= 5:
            last = strategy[-1]
            return strategy[:-1] + [Stint(last.compound, last.laps + missing, last.age)]
        return None


@dataclass
class RaceData:
    """Everything the rest of the project needs about one real race."""

    year: int
    event_name: str
    location: str
    source: str                         # "FastF1" or "OpenF1"
    total_laps: int
    laps: pd.DataFrame                  # normalised lap table (see module docstring)
    drivers: list[DriverRace]           # sorted by finishing position
    rainfall: bool | None = None        # None = unknown
    notes: list[str] = field(default_factory=list)
    # Weather on the same clock as laps.LapEndS: columns TimeS, TrackTemp, AirTemp (deg C).
    weather: pd.DataFrame | None = None
    # (driver, own lap number) pairs on which the driver was shown blue flags (being lapped).
    blue_flags: set = field(default_factory=set)

    def track_temp_at(self, times) -> np.ndarray | None:
        """Track temperature interpolated at times on the LapEndS clock (None if no weather)."""
        if self.weather is None or self.weather.empty:
            return None
        w = self.weather.dropna(subset=["TimeS", "TrackTemp"]).sort_values("TimeS")
        return np.interp(np.asarray(times, float), w.TimeS.to_numpy(float), w.TrackTemp.to_numpy(float))

    # ----- convenience ---------------------------------------------------
    def driver(self, abbreviation: str) -> DriverRace:
        for d in self.drivers:
            if d.abbreviation == abbreviation.upper():
                return d
        raise KeyError(f"No driver {abbreviation!r} in this race; have "
                       f"{', '.join(d.abbreviation for d in self.drivers)}")

    @property
    def winner(self) -> DriverRace:
        return self.drivers[0]

    def top(self, n: int) -> list[DriverRace]:
        """The first ``n`` classified drivers."""
        return [d for d in self.drivers if d.position is not None][:n]

    def track_status_by_lap(self) -> dict[int, str]:
        """Union of the status codes seen on each lap number (across all drivers)."""
        out: dict[int, set[str]] = {}
        for lap, status in zip(self.laps["LapNumber"], self.laps["TrackStatus"]):
            out.setdefault(int(lap), set()).update(str(status))
        return {lap: "".join(sorted(codes)) for lap, codes in sorted(out.items())}

    def neutralised_laps(self) -> dict[str, list[int]]:
        """Laps run under safety car / VSC / red flag, grouped by type."""
        groups: dict[str, list[int]] = {}
        for lap, codes in self.track_status_by_lap().items():
            for code in sorted(set(codes) & NEUTRALISED_CODES):
                groups.setdefault(TRACK_STATUS_NAMES[code], []).append(lap)
        return groups

    @property
    def wet_laps(self) -> int:
        return int(self.laps["Compound"].isin(WET_COMPOUNDS).sum())

    @property
    def is_dry(self) -> bool:
        return self.wet_laps == 0 and not self.rainfall

    def compound_usage(self) -> pd.DataFrame:
        """Laps and stints per compound (all drivers, all laps)."""
        stints = pd.DataFrame([{"Compound": s.compound, "laps": s.laps}
                               for d in self.drivers for s in d.stints])
        if stints.empty:
            return pd.DataFrame(columns=["stints", "laps", "longest"])
        return (stints.groupby("Compound")["laps"]
                .agg(stints="count", laps="sum", longest="max")
                .sort_values("laps", ascending=False))


# ---------------------------------------------------------------------------
# Shared normalisation helpers (used by both sources)
# ---------------------------------------------------------------------------
def _tidy_lap_table(df: pd.DataFrame) -> pd.DataFrame:
    """Enforce column types, fill small gaps, sort. Input has ``LAP_COLUMNS``."""
    df = df[LAP_COLUMNS].copy()
    df = df.dropna(subset=["Driver", "LapNumber"])
    df["Driver"] = df["Driver"].astype(str)
    df["LapNumber"] = df["LapNumber"].astype(int)
    df = df.sort_values(["Driver", "LapNumber"]).drop_duplicates(["Driver", "LapNumber"])
    df["LapTimeS"] = pd.to_numeric(df["LapTimeS"], errors="coerce").astype(float)
    df["Compound"] = df["Compound"].fillna("UNKNOWN").astype(str).str.upper()
    df.loc[df["Compound"].isin(["NAN", "NONE", "", "TEST_UNKNOWN"]), "Compound"] = "UNKNOWN"
    # A missing stint number or compound on a single lap: copy it from the
    # neighbouring laps of the same driver.
    df["Stint"] = df.groupby("Driver")["Stint"].transform(lambda s: s.ffill().bfill())
    df["Stint"] = df["Stint"].fillna(1).astype(int)
    known = df["Compound"].where(df["Compound"] != "UNKNOWN")
    df["Compound"] = (known.groupby([df["Driver"], df["Stint"]])
                      .transform(lambda s: s.ffill().bfill()).fillna("UNKNOWN"))
    df["TyreAge"] = pd.to_numeric(df["TyreAge"], errors="coerce").astype(float)
    df["TrackStatus"] = df["TrackStatus"].fillna("").astype(str)
    df["PitIn"] = df["PitIn"].fillna(False).astype(bool)
    df["PitOut"] = df["PitOut"].fillna(False).astype(bool)
    df["LapEndS"] = pd.to_numeric(df["LapEndS"], errors="coerce").astype(float)
    return df.reset_index(drop=True)


def stints_from_laps(laps: pd.DataFrame) -> dict[str, list[RealStint]]:
    """Group a driver's laps by stint number -> list of ``RealStint``."""
    result: dict[str, list[RealStint]] = {}
    for (driver, _), g in laps.groupby(["Driver", "Stint"], sort=True):
        compounds = g["Compound"][g["Compound"] != "UNKNOWN"]
        compound = compounds.mode().iloc[0] if not compounds.empty else "UNKNOWN"
        first_age = g["TyreAge"].iloc[0]
        result.setdefault(str(driver), []).append(RealStint(
            compound=compound,
            start_lap=int(g["LapNumber"].min()),
            end_lap=int(g["LapNumber"].max()),
            tyre_age_at_start=int(first_age) if pd.notna(first_age) else 0,
        ))
    for stints in result.values():
        stints.sort(key=lambda s: s.start_lap)
    return result


# ---------------------------------------------------------------------------
# Source 1: FastF1
# ---------------------------------------------------------------------------
def _configure_fastf1_cache(fastf1: Any, cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    if hasattr(fastf1.Cache, "configure"):        # FastF1 >= 3.9
        fastf1.Cache.configure(cache_dir=str(cache_dir))
    else:                                         # older FastF1
        fastf1.Cache.enable_cache(str(cache_dir))


def _fastf1_cache_has_timing(session: Any, cache_dir: Path) -> bool:
    """True if FastF1 already cached parsed timing data for this session."""
    api_path = str(getattr(session, "api_path", "") or "")
    rel = api_path.replace("/static/", "", 1).strip("/")
    folder = cache_dir / rel if rel else None
    return bool(folder and folder.is_dir() and any(folder.glob("*timing*.ff1pkl")))


def fastf1_can_download(settings: RealRaceSettings) -> bool:
    """Whether trying FastF1 makes sense without prompting for a password.

    True if F1 credentials are set in the environment, or this race is
    already in the FastF1 cache.
    """
    if os.environ.get("F1_USERNAME") and os.environ.get("F1_PASSWORD"):
        return True
    try:
        import fastf1
        cache_dir = Path(settings.cache_dir)
        _configure_fastf1_cache(fastf1, cache_dir)
        session = fastf1.get_session(settings.year, settings.event, settings.session)
        return _fastf1_cache_has_timing(session, cache_dir)
    except Exception:  # unknown event, no network for the schedule, ...
        return False


def _race_times_from_results(results: pd.DataFrame) -> dict[str, float]:
    """Total race time (s) per driver from FastF1's ``results["Time"]``.

    Quirk: the winner's ``Time`` is the full race time, but for everybody
    else it is the gap to the winner. Lapped drivers have no ``Time``.
    """
    times: dict[str, float] = {}
    res = results.dropna(subset=["Time"]).sort_values("Position")
    if res.empty:
        return times
    winner_time = res["Time"].iloc[0].total_seconds()
    for _, row in res.iterrows():
        t = row["Time"].total_seconds()
        times[row["Abbreviation"]] = t if t > 0.5 * winner_time else winner_time + t
    return times


def _load_fastf1(settings: RealRaceSettings) -> RaceData:
    try:
        import fastf1
    except ImportError as exc:
        raise DataLoadError("FastF1 is not installed: pip install fastf1") from exc

    cache_dir = Path(settings.cache_dir)
    _configure_fastf1_cache(fastf1, cache_dir)
    try:
        fastf1.set_log_level("ERROR")
    except AttributeError:
        pass

    try:
        session = fastf1.get_session(settings.year, settings.event, settings.session)
    except Exception as exc:
        raise DataLoadError(f"FastF1 could not find '{settings.event}' {settings.year}: {exc}") from exc
    try:
        session.load(laps=True, telemetry=False, weather=True, messages=False)
    except Exception as exc:
        raise DataLoadError(f"FastF1 failed to load the session: {exc}") from exc
    # Without timing data, ``session.laps`` either raises DataNotLoadedError
    # or is empty -- FastF1 only logs warnings during ``load()``.
    try:
        raw = session.laps
    except Exception:
        raw = None
    if raw is None or len(raw) == 0:
        raise DataLoadError(
            "FastF1 returned no lap timing. Since FastF1 3.10 this usually means "
            "it could not sign in: set F1_USERNAME and F1_PASSWORD (an F1 TV "
            "subscription is required), or use --source openf1.")

    # Lap 1 often has no LapTime: use (end of lap) - (start of lap) instead.
    lap_time = raw["LapTime"].dt.total_seconds()
    fallback = (raw["Time"] - raw["LapStartTime"]).dt.total_seconds()
    laps = pd.DataFrame({
        "Driver": raw["Driver"],
        "LapNumber": raw["LapNumber"],
        "LapTimeS": lap_time.fillna(fallback),
        "Compound": raw["Compound"],
        "Stint": raw["Stint"],
        "TyreAge": raw["TyreLife"] - 1,          # TyreLife counts the current lap
        "TrackStatus": raw["TrackStatus"],
        "PitIn": raw["PitInTime"].notna(),
        "PitOut": raw["PitOutTime"].notna(),
        "LapEndS": raw["Time"].dt.total_seconds(),   # session time at the line
    })
    laps = _tidy_lap_table(laps)

    results = session.results
    race_times = _race_times_from_results(results)
    stints = stints_from_laps(laps)
    laps_done = laps.groupby("Driver")["LapNumber"].max().to_dict()

    drivers: list[DriverRace] = []
    for _, row in results.iterrows():
        abbr = str(row["Abbreviation"])
        pos = row.get("Position")
        grid = row.get("GridPosition")
        drivers.append(DriverRace(
            grid=int(grid) if pd.notna(grid) and int(grid) > 0 else None,   # 0 = pit-lane start
            abbreviation=abbr,
            full_name=str(row.get("FullName", abbr)),
            team=str(row.get("TeamName", "")),
            position=int(pos) if pd.notna(pos) and str(row.get("ClassifiedPosition", "1")).isdigit() else None,
            status=str(row.get("Status", "")),
            laps_completed=int(laps_done.get(abbr, row.get("Laps", 0) or 0)),
            race_time=race_times.get(abbr),
            stints=stints.get(abbr, []),
        ))
    drivers.sort(key=lambda d: (d.position is None, d.position or 99))

    rainfall, weather = None, None
    try:
        w = session.weather_data
        rainfall = bool(w["Rainfall"].any())
        weather = pd.DataFrame({"TimeS": w["Time"].dt.total_seconds(),        # session time, like LapEndS
                                "TrackTemp": w["TrackTemp"], "AirTemp": w["AirTemp"]})
    except Exception:
        pass

    winner = drivers[0].abbreviation if drivers else None
    total_laps = int(laps.loc[laps["Driver"] == winner, "LapNumber"].max()) if winner else int(laps["LapNumber"].max())
    # Quirk: lapped drivers still get a "Time" in the results, but it covers
    # fewer laps, so it is not comparable with a full-distance race time.
    for d in drivers:
        if d.laps_completed < total_laps:
            d.race_time = None
    return RaceData(
        year=settings.year,
        event_name=str(session.event["EventName"]),
        location=str(session.event.get("Location", "")),
        source=f"FastF1 {fastf1.__version__}",
        total_laps=total_laps,
        laps=laps,
        drivers=drivers,
        rainfall=rainfall,
        weather=weather,
    )


# ---------------------------------------------------------------------------
# Source 2: OpenF1 (fallback, no account needed)
# ---------------------------------------------------------------------------
OPENF1_URL = "https://api.openf1.org/v1/"
OPENF1_SESSION_NAMES = {"R": "Race", "RACE": "Race", "S": "Sprint", "SPRINT": "Sprint"}


def _openf1_get(endpoint: str, params: dict[str, Any], cache_dir: Path) -> list[dict]:
    """GET one OpenF1 endpoint, with a JSON file cache and polite retries."""
    key = "_".join(f"{k}={v}" for k, v in sorted(params.items()))
    # Windows forbids < > : and friends in file names (date filters contain them).
    safe = "".join(ch if ch.isalnum() or ch in "_=.-" else "_" for ch in f"{endpoint}_{key}")
    cache_file = cache_dir / "openf1" / f"{safe}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    # ``requests`` is installed with FastF1 and ships up-to-date CA certificates
    # (certifi), which avoids SSL errors from outdated system certificate stores.
    import requests

    url = OPENF1_URL + endpoint
    data: Any = []
    for attempt in range(5):
        try:
            response = requests.get(url, params=params, timeout=60,
                                    headers={"User-Agent": "f1-strategy-ga/1.0"})
        except requests.RequestException as exc:
            raise DataLoadError(f"Could not reach OpenF1 (no internet?): {exc}") from exc
        if response.status_code == 404:  # OpenF1 answers 404 for "no results"
            data = []
            break
        if response.status_code == 429 and attempt < 4:   # rate limited: back off
            time.sleep(2 ** attempt)
            continue
        if not response.ok:
            raise DataLoadError(f"OpenF1 request failed ({response.status_code}): {response.url}")
        data = response.json()
        break
    if isinstance(data, dict):           # error payloads are JSON objects
        raise DataLoadError(f"OpenF1 error for {url}: {data}")

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(data), encoding="utf-8")
    time.sleep(0.4)                      # stay well under the public rate limit
    return data


def _find_openf1_meeting(settings: RealRaceSettings, cache_dir: Path) -> dict:
    """Match ``settings.event`` (name or round number) to an OpenF1 meeting."""
    meetings = [m for m in _openf1_get("meetings", {"year": settings.year}, cache_dir)
                if "test" not in str(m.get("meeting_name", "")).lower()]
    meetings.sort(key=lambda m: m["date_start"])
    if not meetings:
        raise DataLoadError(f"OpenF1 has no meetings for {settings.year}")
    event = settings.event
    if isinstance(event, int) or str(event).isdigit():
        index = int(event) - 1
        if not 0 <= index < len(meetings):
            raise DataLoadError(f"Round {event} not found ({len(meetings)} rounds in {settings.year})")
        return meetings[index]
    wanted = str(event).lower()
    fields = ("meeting_name", "meeting_official_name", "country_name", "location", "circuit_short_name")
    for m in meetings:
        if any(wanted == str(m.get(f, "")).lower() for f in fields):
            return m
    for m in meetings:
        if any(wanted in str(m.get(f, "")).lower() for f in fields):
            return m
    names = ", ".join(m["meeting_name"] for m in meetings)
    raise DataLoadError(f"No {settings.year} event matches '{event}'. Events: {names}")


def _openf1_track_status(messages: list[dict], total_laps: int) -> dict[int, str]:
    """Per-lap FastF1-style status codes from race-control messages.

    OpenF1 has no per-lap status column, so we replay the messages:
    "SAFETY CAR DEPLOYED" ... "SAFETY CAR IN THIS LAP" -> "4",
    "VIRTUAL SAFETY CAR DEPLOYED" ... "ENDING" -> "6", red flag ... next green -> "5".
    Laps are the leader's lap numbers, so this is approximate for lapped cars.
    """
    codes: dict[int, set[str]] = {lap: set() for lap in range(1, total_laps + 1)}
    active: dict[str, int] = {}

    def close(code: str, end_lap: int) -> None:
        start = active.pop(code, None)
        if start is not None:
            for lap in range(start, min(end_lap, total_laps) + 1):
                codes.setdefault(lap, set()).add(code)

    for m in sorted(messages, key=lambda m: m.get("date") or ""):
        lap = m.get("lap_number")
        if lap is None:
            continue
        text = str(m.get("message") or "").upper()
        flag = str(m.get("flag") or "").upper()
        if "VIRTUAL SAFETY CAR DEPLOYED" in text:
            active.setdefault("6", lap)
        elif "VIRTUAL SAFETY CAR ENDING" in text:
            close("6", lap)
        elif "SAFETY CAR DEPLOYED" in text:
            active.setdefault("4", lap)
        elif "SAFETY CAR IN THIS LAP" in text:
            close("4", lap)
        elif flag == "RED":
            active.setdefault("5", lap)
        elif flag == "GREEN" and "5" in active:
            close("5", lap)
    for code in list(active):
        close(code, total_laps)
    return {lap: "".join(sorted(c)) if c else "1" for lap, c in codes.items()}


def _load_openf1(settings: RealRaceSettings) -> RaceData:
    cache_dir = Path(settings.cache_dir)
    meeting = _find_openf1_meeting(settings, cache_dir)
    session_name = OPENF1_SESSION_NAMES.get(str(settings.session).upper(), str(settings.session))
    sessions = _openf1_get("sessions", {"meeting_key": meeting["meeting_key"],
                                        "session_name": session_name}, cache_dir)
    if not sessions:
        raise DataLoadError(f"OpenF1 has no '{session_name}' session for {meeting['meeting_name']}")
    key = {"session_key": sessions[0]["session_key"]}

    raw_laps = pd.DataFrame(_openf1_get("laps", key, cache_dir))
    raw_stints = _openf1_get("stints", key, cache_dir)
    drivers_info = {d["driver_number"]: d for d in _openf1_get("drivers", key, cache_dir)}
    results = _openf1_get("session_result", key, cache_dir)
    messages = _openf1_get("race_control", key, cache_dir)
    if raw_laps.empty or not raw_stints:
        raise DataLoadError("OpenF1 returned no laps/stints for this session")

    def abbr(number: int) -> str:
        return str(drivers_info.get(number, {}).get("name_acronym", number))

    # The starting grid is stored under the *qualifying* session of the meeting.
    grid: dict[int, int] = {}
    quali = _openf1_get("sessions", {"meeting_key": meeting["meeting_key"],
                                     "session_name": "Sprint Qualifying" if session_name == "Sprint"
                                     else "Qualifying"}, cache_dir)
    if quali:
        for g in _openf1_get("starting_grid", {"session_key": quali[0]["session_key"]}, cache_dir):
            if g.get("position"):
                grid[g["driver_number"]] = int(g["position"])

    results.sort(key=lambda r: (r.get("position") is None, r.get("position") or 99))
    winner = results[0] if results else None
    total_laps = int(winner["number_of_laps"]) if winner else int(raw_laps["lap_number"].max())
    status_by_lap = _openf1_track_status(messages, total_laps)

    # Expand every stint (lap_start..lap_end) into per-lap compound/age/stint.
    stint_rows = []
    last_stint = {}
    for s in raw_stints:
        last_stint[s["driver_number"]] = max(last_stint.get(s["driver_number"], 0), s["stint_number"])
    for s in raw_stints:
        if s.get("lap_start") is None or s.get("lap_end") is None:
            continue
        for lap in range(int(s["lap_start"]), int(s["lap_end"]) + 1):
            stint_rows.append({
                "driver_number": s["driver_number"], "lap_number": lap,
                "Compound": s.get("compound"), "Stint": s["stint_number"],
                "TyreAge": (s.get("tyre_age_at_start") or 0) + lap - int(s["lap_start"]),
                # In-lap = last lap of every stint except the driver's final one.
                "PitIn": lap == int(s["lap_end"]) and s["stint_number"] < last_stint[s["driver_number"]],
            })
    stint_laps = pd.DataFrame(stint_rows).drop_duplicates(["driver_number", "lap_number"], keep="last")

    merged = raw_laps.merge(stint_laps, on=["driver_number", "lap_number"], how="left")
    laps = pd.DataFrame({
        "Driver": merged["driver_number"].map(abbr),
        "LapNumber": merged["lap_number"],
        "LapTimeS": merged["lap_duration"],
        "Compound": merged["Compound"],
        "Stint": merged["Stint"],
        "TyreAge": merged["TyreAge"],
        "TrackStatus": merged["lap_number"].map(status_by_lap).fillna("1"),
        "PitIn": merged["PitIn"],
        "PitOut": merged["is_pit_out_lap"].astype("boolean").fillna(False),
        # lap start (UTC) + lap duration = when the car crossed the line
        "LapEndS": ((pd.to_datetime(merged["date_start"], utc=True, errors="coerce")
                     - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
                    + merged["lap_duration"]),
    })
    laps = _tidy_lap_table(laps)
    stints = stints_from_laps(laps)

    drivers: list[DriverRace] = []
    for r in results:
        num = r["driver_number"]
        info = drivers_info.get(num, {})
        out = r.get("dnf") or r.get("dns") or r.get("dsq")
        n_laps = int(r.get("number_of_laps") or 0)
        duration = r.get("duration")
        if out:
            status = "DSQ" if r.get("dsq") else "DNS" if r.get("dns") else "DNF"
        elif n_laps < total_laps:
            status = f"+{total_laps - n_laps} Lap{'s' if total_laps - n_laps > 1 else ''}"
        else:
            status = "Finished"
        drivers.append(DriverRace(
            abbreviation=abbr(num),
            full_name=str(info.get("full_name", abbr(num))).title(),
            team=str(info.get("team_name", "")),
            position=r.get("position") if not out else None,
            status=status,
            laps_completed=n_laps,
            race_time=float(duration) if isinstance(duration, (int, float)) and n_laps == total_laps else None,
            stints=stints.get(abbr(num), []),
            grid=grid.get(num),
        ))

    return RaceData(
        year=settings.year,
        event_name=str(meeting["meeting_name"]),
        location=str(meeting.get("location", "")),
        source="OpenF1",
        total_laps=total_laps,
        laps=laps,
        drivers=drivers,
        rainfall=None,
        weather=_openf1_weather(key, cache_dir),
    )


def _epoch(date_series: pd.Series) -> pd.Series:
    return (pd.to_datetime(date_series, utc=True, errors="coerce") - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()


def _openf1_weather(key: dict, cache_dir: Path) -> pd.DataFrame | None:
    rows = _openf1_get("weather", key, cache_dir)
    if not rows:
        return None
    w = pd.DataFrame(rows)
    return pd.DataFrame({"TimeS": _epoch(w["date"]), "TrackTemp": w["track_temperature"], "AirTemp": w["air_temperature"]})


def add_blue_flags(settings: RealRaceSettings, data: RaceData) -> None:
    """Mark the laps on which each driver was shown blue flags (OpenF1 race control).

    Race control numbers messages by the *leader's* lap; a car being lapped is
    on its own previous lap at that moment, so both laps are marked.
    """
    cache_dir = Path(settings.cache_dir)
    meeting = _find_openf1_meeting(settings, cache_dir)
    name = OPENF1_SESSION_NAMES.get(str(settings.session).upper(), str(settings.session))
    sessions = _openf1_get("sessions", {"meeting_key": meeting["meeting_key"], "session_name": name}, cache_dir)
    if not sessions:
        return
    key = {"session_key": sessions[0]["session_key"]}
    codes = {d["driver_number"]: d["name_acronym"] for d in _openf1_get("drivers", key, cache_dir)}
    for m in _openf1_get("race_control", key, cache_dir):
        if str(m.get("flag") or "").upper() == "BLUE" and m.get("driver_number") in codes and m.get("lap_number"):
            code, lap = codes[m["driver_number"]], int(m["lap_number"])
            data.blue_flags.update({(code, lap - 1), (code, lap)})


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def load_race(settings: RealRaceSettings, source: str = "auto") -> RaceData:
    """Load and normalise the race described by ``settings``.

    ``source``:
        "fastf1" -- FastF1 only (may prompt for F1 credentials).
        "openf1" -- OpenF1 only.
        "auto"   -- FastF1 if it can work without prompting (credentials in
                    the environment, or race already cached), else OpenF1.
                    If FastF1 is tried and fails, OpenF1 is used instead.
    """
    source = source.lower()
    if source not in ("auto", "fastf1", "openf1"):
        raise ValueError("source must be 'auto', 'fastf1' or 'openf1'")

    notes: list[str] = []
    data = None
    if source == "fastf1" or (source == "auto" and fastf1_can_download(settings)):
        try:
            data = _load_fastf1(settings)
        except DataLoadError as exc:
            if source == "fastf1":
                raise
            notes.append(f"FastF1 failed ({exc}); used OpenF1 instead.")
    elif source == "auto":
        notes.append("FastF1 needs an F1 TV sign-in to download timing data "
                     "(set F1_USERNAME / F1_PASSWORD); using OpenF1, which serves "
                     "the same official timing data without an account.")
    if data is None:
        data = _load_openf1(settings)
    data.notes.extend(notes)
    try:                                   # blue flags come from OpenF1 for either source
        add_blue_flags(settings, data)
    except DataLoadError as exc:
        data.notes.append(f"No blue-flag data ({exc}).")
    return data
