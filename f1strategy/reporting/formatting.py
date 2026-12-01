"""
formatting.py -- small text helpers shared by both runners
==========================================================
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TextIO


def fmt_time(seconds: float) -> str:
    """1:27:41.234 style race time."""
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{s:06.3f}" if h else f"{int(m)}:{s:06.3f}"


def ascii_chart(values: list[float], height: int = 12, width: int = 60, title: str = "") -> str:
    """Tiny text plot of a series (no plotting library required)."""
    if len(values) > width:  # down-sample to fit the width
        idx = [round(i * (len(values) - 1) / (width - 1)) for i in range(width)]
        cols, xs = [values[i] for i in idx], idx
    else:
        cols, xs = values, list(range(len(values)))
    lo, hi = min(cols), max(cols)
    span = (hi - lo) or 1.0
    grid = [[" "] * len(cols) for _ in range(height)]
    for x, v in enumerate(cols):
        row = round((hi - v) / span * (height - 1))
        grid[row][x] = "*"
    lines = [title] if title else []
    for r, row in enumerate(grid):
        label = hi - r * span / (height - 1)
        lines.append(f"{label:10.2f} |{''.join(row)}")
    lines.append(" " * 11 + "+" + "-" * len(cols))
    lines.append(" " * 12 + f"gen {xs[0]}".ljust(len(cols) - 8) + f"gen {xs[-1]}")
    return "\n".join(lines)


class Tee:
    """Context manager that copies everything printed to stdout into a file.

    Used so that every run leaves a complete text log next to its plot::

        with Tee(path):
            print("goes to the screen AND to path")
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._file: TextIO | None = None
        self._stdout: TextIO | None = None

    def __enter__(self) -> "Tee":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("w", encoding="utf-8")
        self._stdout = sys.stdout
        sys.stdout = self
        return self

    def write(self, text: str) -> int:
        self._stdout.write(text)
        self._file.write(text)
        return len(text)

    def flush(self) -> None:
        self._stdout.flush()
        self._file.flush()

    def __exit__(self, *exc) -> None:
        sys.stdout = self._stdout
        self._file.close()
