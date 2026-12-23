"""Read INPE fire hotspot files and aggregate them into one row per day for a city.

Two layouts exist:
- the INPE data server (dataserver-coids.inpe.br), daily and monthly CSVs, all satellites;
- the BDQueimadas web export used by the thesis (columns such as DataHora, Municipio).
Both are aggregated the same way as the thesis: one row per UTC day, with the number of
hotspots and the mean of the weather fields at those hotspots.
"""

from __future__ import annotations

import csv
import io
import math
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from typing import Iterable, Iterator

BASE = "https://dataserver-coids.inpe.br/queimadas/queimadas/focos/csv"
DAILY_URL = BASE + "/diario/Brasil/focos_diario_br_{d:%Y%m%d}.csv"
MONTHLY_URL = BASE + "/mensal/Brasil/focos_mensal_br_{y:04d}{m:02d}.csv"

CITY = "PORTO VELHO"
STATE = "RONDÔNIA"

# column names in each layout -> common names
LAYOUTS = {
    "server": {"when": "data_hora_gmt", "city": "municipio", "state": "estado",
               "dry": "numero_dias_sem_chuva", "rain": "precipitacao", "risk": "risco_fogo", "frp": "frp", "lat": "lat", "lon": "lon"},
    "export": {"when": "DataHora", "city": "Municipio", "state": "Estado",
               "dry": "DiaSemChuva", "rain": "Precipitacao", "risk": "RiscoFogo", "frp": "FRP", "lat": "Latitude", "lon": "Longitude"},
}


@dataclass
class Day:
    day: date
    hotspots: int
    dry_days: float
    rain: float
    fire_risk: float
    frp: float

    def as_row(self) -> dict:
        return {
            "date": self.day.isoformat(),
            "hotspots": self.hotspots,
            "dry_days": round(self.dry_days, 4),
            "rain": round(self.rain, 4),
            "fire_risk": round(self.fire_risk, 4),
            "frp": round(self.frp, 4),
        }


def _number(text: str | None) -> float | None:
    """Parse a numeric field; INPE uses -999 (and empty) for 'no value'."""
    if text is None:
        return None
    text = text.strip()
    if not text:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    if value <= -999 or math.isnan(value):
        return None
    return value


def _layout(header: list[str]) -> dict:
    for cols in LAYOUTS.values():
        if cols["when"] in header:
            return cols
    raise ValueError(f"unknown INPE layout: {header[:6]}")


def hotspots(rows: Iterable[dict], header: list[str], city: str = CITY, state: str = STATE) -> Iterator[tuple]:
    """Yield (day, dry_days, rain, fire_risk, frp) for each hotspot in the city."""
    cols = _layout(header)
    for row in rows:
        if (row.get(cols["city"]) or "").strip().upper() != city:
            continue
        if (row.get(cols["state"]) or "").strip().upper() != state:
            continue
        when = (row.get(cols["when"]) or "").strip()
        if len(when) < 10:
            continue
        try:
            day = date(int(when[0:4]), int(when[5:7]), int(when[8:10]))
        except ValueError:
            continue
        yield day, _number(row.get(cols["dry"])), _number(row.get(cols["rain"])), \
            _number(row.get(cols["risk"])), _number(row.get(cols["frp"]))


def aggregate(points: Iterable[tuple]) -> list[Day]:
    """One Day per date. Like the thesis: missing rain and dry days count as 0,
    a missing fire risk is left out of the mean (and the mean is 0 when none is known)."""
    acc = defaultdict(lambda: {"n": 0, "dry": 0.0, "rain": 0.0, "risk": [], "frp": []})
    for day, dry, rain, risk, frp in points:
        a = acc[day]
        a["n"] += 1
        a["dry"] += dry if dry is not None and dry >= 0 else 0.0
        a["rain"] += rain if rain is not None and rain >= 0 else 0.0
        if risk is not None:
            a["risk"].append(risk)
        if frp is not None:
            a["frp"].append(frp)
    days = []
    for day in sorted(acc):
        a = acc[day]
        days.append(Day(
            day=day,
            hotspots=a["n"],
            dry_days=a["dry"] / a["n"],
            rain=a["rain"] / a["n"],
            fire_risk=sum(a["risk"]) / len(a["risk"]) if a["risk"] else 0.0,
            frp=sum(a["frp"]) / len(a["frp"]) if a["frp"] else 0.0,
        ))
    return days


def read_csv_text(text: str, city: str = CITY, state: str = STATE) -> list[Day]:
    reader = csv.DictReader(io.StringIO(text))
    return aggregate(hotspots(reader, reader.fieldnames or [], city, state))


def fetch(url: str, timeout: int = 300) -> str | None:
    """Download a CSV; None when the file does not exist (yet)."""
    request = urllib.request.Request(url, headers={"User-Agent": "alerta-queimadas (github.com/gabcrrstt)"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read().decode("utf-8-sig", errors="replace")
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise


def daily(day: date) -> list[Day] | None:
    text = fetch(DAILY_URL.format(d=day))
    return None if text is None else read_csv_text(text)


def monthly(year: int, month: int) -> list[Day] | None:
    text = fetch(MONTHLY_URL.format(y=year, m=month))
    return None if text is None else read_csv_text(text)


# ---------------------------------------------------------------- where the hotspots are

CELL = 0.1  # grid size in degrees (about 11 km)


def cell_of(lat: float, lon: float) -> tuple[int, int]:
    """Grid cell (row, col) of a point: floor of the coordinate in CELL steps."""
    return math.floor(lat / CELL), math.floor(lon / CELL)


def points(text: str, city: str = CITY, state: str = STATE) -> list[tuple[date, float, float]]:
    """(day, lat, lon) of every hotspot of the city in a CSV."""
    reader = csv.DictReader(io.StringIO(text))
    cols = _layout(reader.fieldnames or [])
    out = []
    for row in reader:
        if (row.get(cols["city"]) or "").strip().upper() != city:
            continue
        if (row.get(cols["state"]) or "").strip().upper() != state:
            continue
        when = (row.get(cols["when"]) or "").strip()
        lat, lon = _number(row.get(cols["lat"])), _number(row.get(cols["lon"]))
        if len(when) < 10 or lat is None or lon is None:
            continue
        try:
            day = date(int(when[0:4]), int(when[5:7]), int(when[8:10]))
        except ValueError:
            continue
        out.append((day, lat, lon))
    return out


def cell_counts(pts: Iterable[tuple[date, float, float]]) -> dict[tuple[date, int, int], int]:
    counts: dict[tuple[date, int, int], int] = defaultdict(int)
    for day, lat, lon in pts:
        r, c = cell_of(lat, lon)
        counts[(day, r, c)] += 1
    return dict(counts)
