"""Keep data/porto_velho_daily.csv: one row per day with hotspots, from 2015 to today.

    python -m alerta.history bootstrap   # once: thesis files (2015-2025) + INPE monthly/daily files
    python -m alerta.history update      # daily: adds the INPE daily files that are missing
"""

from __future__ import annotations

import csv
import sys
from datetime import date, timedelta
from pathlib import Path

from . import inpe

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "porto_velho_daily.csv"
FIELDS = ["date", "hotspots", "dry_days", "rain", "fire_risk", "frp"]

# yearly BDQueimadas exports used by the thesis (gabcrrstt/TCC-QUEIMADAS, stored with Git LFS)
THESIS = "https://media.githubusercontent.com/media/gabcrrstt/TCC-QUEIMADAS/main/tcc/data/"
THESIS_FILES = [
    "focos_qmd_inpe_2015-01-01_2015-12-31_12.224833.csv",
    "focos_qmd_inpe_2016-01-01_2016-12-31_12.271792.csv",
    "focos_qmd_inpe_2017-01-01_2017-12-31_50.804185.csv",
    "focos_qmd_inpe_2018-01-01_2018-12-31_36.659090.csv",
    "focos_qmd_inpe_2019-01-01_2019-12-31_25.023292.csv",
    "focos_qmd_inpe_2020-01-01_2020-12-31_23.818901.csv",
    "focos_qmd_inpe_2021-01-01_2021-12-31_36.225022.csv",
    "focos_qmd_inpe_2022-01-01_2022-12-31_51.298637.csv",
    "focos_qmd_inpe_2023-01-01_2023-12-31_43.086614.csv",
    "focos_qmd_inpe_2024-05-01_2024-12-31_17.522441.csv",
    "focos_qmd_inpe_2025-01-01_2025-12-31.csv",
]


def load() -> dict[str, dict]:
    if not DATA.exists():
        return {}
    with DATA.open(encoding="utf-8") as f:
        return {row["date"]: row for row in csv.DictReader(f)}


def save(rows: dict[str, dict]) -> None:
    DATA.parent.mkdir(parents=True, exist_ok=True)
    with DATA.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for key in sorted(rows):
            writer.writerow({k: rows[key][k] for k in FIELDS})


def merge(rows: dict[str, dict], days: list[inpe.Day], *, replace: bool) -> int:
    added = 0
    for day in days:
        key = day.day.isoformat()
        if replace or key not in rows:
            added += key not in rows
            rows[key] = day.as_row()
    return added


# the thesis export for 2024 starts in May; these months come from the INPE monthly files
GAP_MONTHS = [(2024, 1), (2024, 2), (2024, 3), (2024, 4)]


def fill_gap(rows: dict[str, dict]) -> None:
    for year, month in GAP_MONTHS:
        days = inpe.monthly(year, month) or []
        merge(rows, days, replace=False)
        print(f"monthly {year}-{month:02d}: {len(days)} days with hotspots", flush=True)


def bootstrap(today: date) -> None:
    rows: dict[str, dict] = {}
    for name in THESIS_FILES:
        text = inpe.fetch(THESIS + name)
        merge(rows, inpe.read_csv_text(text), replace=False)
        print(f"{name}: {len(rows)} days so far", flush=True)
    fill_gap(rows)
    year, month = 2026, 1
    while (year, month) < (today.year, today.month):
        days = inpe.monthly(year, month)
        if days is None:
            print(f"monthly {year}-{month:02d}: not published", flush=True)
        else:
            merge(rows, days, replace=True)
            print(f"monthly {year}-{month:02d}: {len(days)} days with hotspots", flush=True)
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    save(rows)
    update(today)


def update(today: date, lookback: int = 30) -> int:
    """Re-read the last `lookback` daily files (the server keeps about a month).
    A late file replaces what we had for that day."""
    rows = load()
    added = 0
    for back in range(lookback, -1, -1):
        day = today - timedelta(days=back)
        days = inpe.daily(day)
        if days is None:
            continue
        # the daily file can hold a few hotspots of the day before; keep only that day
        days = [d for d in days if d.day == day]
        added += merge(rows, days, replace=True)
    save(rows)
    print(f"update: {added} new days, {len(rows)} days in total, last {max(rows)}")
    return added


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "update"
    {"bootstrap": bootstrap, "update": update}[command](date.today())
