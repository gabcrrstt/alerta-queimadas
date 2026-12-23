"""Keep data/porto_velho_cells.csv: hotspots per day in each 0.1° grid cell of Porto Velho.

    python -m alerta.cells bootstrap   # once, same sources as alerta.history
    python -m alerta.cells update      # daily, from the INPE daily files
"""

from __future__ import annotations

import csv
import sys
from datetime import date, timedelta
from pathlib import Path

from . import history, inpe

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "porto_velho_cells.csv"
FIELDS = ["date", "row", "col", "n"]

Key = tuple[str, int, int]


def load() -> dict[Key, int]:
    if not DATA.exists():
        return {}
    with DATA.open(encoding="utf-8") as f:
        return {(r["date"], int(r["row"]), int(r["col"])): int(r["n"]) for r in csv.DictReader(f)}


def save(counts: dict[Key, int]) -> None:
    DATA.parent.mkdir(parents=True, exist_ok=True)
    with DATA.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for (d, r, c) in sorted(counts):
            w.writerow([d, r, c, counts[(d, r, c)]])


def put(counts: dict[Key, int], pts, *, replace_days: set[date] | None = None, only_new_days: bool = False) -> None:
    fresh = inpe.cell_counts(pts)
    have = {k[0] for k in counts}
    if replace_days:
        for key in [k for k in counts if date.fromisoformat(k[0]) in replace_days]:
            del counts[key]
    for (d, r, c), n in fresh.items():
        if only_new_days and d.isoformat() in have:
            continue
        counts[(d.isoformat(), r, c)] = n


def bootstrap(today: date) -> None:
    counts: dict[Key, int] = {}
    for name in history.THESIS_FILES:
        put(counts, inpe.points(inpe.fetch(history.THESIS + name)), only_new_days=True)
        print(f"{name}: {len({k[0] for k in counts})} days", flush=True)
    for year, month in history.GAP_MONTHS:
        text = inpe.fetch(inpe.MONTHLY_URL.format(y=year, m=month))
        if text:
            put(counts, inpe.points(text), only_new_days=True)
        print(f"monthly {year}-{month:02d}", flush=True)
    year, month = 2026, 1
    while (year, month) < (today.year, today.month):
        text = inpe.fetch(inpe.MONTHLY_URL.format(y=year, m=month))
        if text:
            pts = inpe.points(text)
            put(counts, pts, replace_days={d for d, _, _ in pts})
        print(f"monthly {year}-{month:02d}", flush=True)
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    save(counts)
    update(today)


def update(today: date, lookback: int = 30) -> list[tuple[date, float, float]]:
    """Re-read the last daily files. Returns the points of the last 7 days (for the map)."""
    counts = load()
    recent = []
    for back in range(lookback, -1, -1):
        day = today - timedelta(days=back)
        text = inpe.fetch(inpe.DAILY_URL.format(d=day))
        if text is None:
            continue
        pts = [p for p in inpe.points(text) if p[0] == day]
        put(counts, pts, replace_days={day})
        if back < 7:
            recent += pts
    save(counts)
    print(f"cells update: {len(counts)} cell-days, last {max(k[0] for k in counts)}")
    return recent


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "update"
    {"bootstrap": bootstrap, "update": update}[command](date.today())
