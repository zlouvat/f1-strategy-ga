"""
paths.py -- where generated files and downloaded data go
========================================================

All locations are relative to the project folder (not to wherever you run
Python from), so the scripts behave the same from any working directory.

    output/synthetic/                  run_synthetic.py: HTML report, plot
    output/real_race/<year>_<event>/   run_real_race.py: plot + full text log
    cache/                             FastF1 / OpenF1 downloads (safe to delete)
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "output"
SYNTHETIC_OUTPUT_DIR = OUTPUT_DIR / "synthetic"
REAL_RACE_OUTPUT_DIR = OUTPUT_DIR / "real_race"
CACHE_DIR = PROJECT_ROOT / "cache"
WEB_DATA_DIR = PROJECT_ROOT / "docs" / "data"   # Strategy Lab data for the project page
REPLAY_DATA_DIR = PROJECT_ROOT / "docs" / "replay" / "data"   # 3D replay data


def slugify(text: str) -> str:
    """'Spanish Grand Prix' -> 'spanish_grand_prix'."""
    return "_".join("".join(ch if ch.isalnum() else " " for ch in text.lower()).split())


def display_path(path: Path | str) -> str:
    """Path relative to the project folder for printing (keeps your user folder out of logs)."""
    p = Path(path).resolve()
    try:
        return str(p.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(p)


def real_race_output_dir(year: int, event_name: str) -> Path:
    """Folder for one real-race run, e.g. output/real_race/2024_spanish_grand_prix/."""
    folder = REAL_RACE_OUTPUT_DIR / f"{year}_{slugify(event_name)}"
    folder.mkdir(parents=True, exist_ok=True)
    return folder
