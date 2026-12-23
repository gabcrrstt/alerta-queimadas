"""Where in Porto Velho will there be hotspots tomorrow?

The city is split into 0.1° cells (about 11 km). For each cell and day D, a classifier
gives the chance that the cell has at least one hotspot on D+1, using only what is known
at the end of D: recent hotspots in the cell and around it, the city total, and how often
the cell burned in that month in the training years.

    python -m alerta.spatial train    # fits, evaluates, writes models/ and docs/map_model.json
"""

from __future__ import annotations

import json
import math
import sys
from datetime import date, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from . import cells, inpe

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models" / "cells.joblib"
REPORT = ROOT / "docs" / "map_model.json"
TEST_SHARE = 0.2
TOP_SHARE = 0.10  # "the 10% of cells the map marks as most likely"

FEATURES = ["n_1", "n_3", "n_7", "n_30", "nb_1", "nb_7", "nb_30", "city_1", "city_7",
            "clim", "clim_nb", "month_sin", "month_cos"]


class Grid:
    """Dense day x cell matrix of hotspot counts."""

    def __init__(self, counts: dict, until: date | None = None):
        days = sorted({d for d, _, _ in counts})
        self.start = date.fromisoformat(days[0])
        self.end = until or date.fromisoformat(days[-1])
        self.cells = sorted({(r, c) for _, r, c in counts})
        self.index = {rc: i for i, rc in enumerate(self.cells)}
        n_days = (self.end - self.start).days + 1
        self.n = np.zeros((n_days, len(self.cells)), dtype=np.float32)
        for (d, r, c), v in counts.items():
            t = (date.fromisoformat(d) - self.start).days
            if 0 <= t < n_days:
                self.n[t, self.index[(r, c)]] = v
        self.dates = pd.date_range(self.start, self.end, freq="D")
        # neighbours: the 8 cells around (only those that ever burned exist in the grid)
        self.nb = [[self.index[(r + dr, c + dc)] for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                    if (dr or dc) and (r + dr, c + dc) in self.index] for r, c in self.cells]


def rolling(x: np.ndarray, k: int) -> np.ndarray:
    """Sum over the last k days, including the current one (days on axis 0)."""
    c = np.cumsum(x, axis=0, dtype=np.float64)
    out = c.copy()
    out[k:] = c[k:] - c[:-k]
    return out.astype(np.float32)


def neighbours(g: Grid, x: np.ndarray) -> np.ndarray:
    out = np.zeros_like(x)
    for i, idx in enumerate(g.nb):
        if idx:
            out[:, i] = x[:, idx].sum(axis=1)
    return out


def climatology(g: Grid, until_t: int) -> np.ndarray:
    """12 x cells: share of days in each month, before day index until_t, with a hotspot in the cell."""
    burned = (g.n[:until_t] > 0).astype(np.float32)
    months = g.dates[:until_t].month.to_numpy()
    clim = np.zeros((12, len(g.cells)), dtype=np.float32)
    for m in range(1, 13):
        sel = months == m
        if sel.any():
            clim[m - 1] = burned[sel].mean(axis=0)
    return clim


def frame(g: Grid, clim: np.ndarray) -> dict[str, np.ndarray]:
    """Feature arrays, each days x cells."""
    n = g.n
    f = {"n_1": n, "n_3": rolling(n, 3), "n_7": rolling(n, 7), "n_30": rolling(n, 30)}
    f["nb_1"] = neighbours(g, n)
    f["nb_7"] = neighbours(g, f["n_7"])
    f["nb_30"] = neighbours(g, f["n_30"])
    city = n.sum(axis=1, keepdims=True)
    f["city_1"] = np.repeat(city, n.shape[1], axis=1)
    f["city_7"] = np.repeat(rolling(city, 7), n.shape[1], axis=1)
    tomorrow = (g.dates + pd.to_timedelta(1, unit="D")).month.to_numpy() - 1
    f["clim"] = clim[tomorrow]
    clim_nb = np.zeros_like(clim)
    for i, idx in enumerate(g.nb):
        if idx:
            clim_nb[:, i] = clim[:, idx].mean(axis=1)
    f["clim_nb"] = clim_nb[tomorrow]
    ang = 2 * math.pi * (tomorrow + 1) / 12
    f["month_sin"] = np.repeat(np.sin(ang)[:, None], n.shape[1], axis=1).astype(np.float32)
    f["month_cos"] = np.repeat(np.cos(ang)[:, None], n.shape[1], axis=1).astype(np.float32)
    return f


def stack(f: dict, rows: slice) -> np.ndarray:
    return np.stack([f[k][rows].ravel() for k in FEATURES], axis=1)


def capture(prob: np.ndarray, real: np.ndarray, top: float = TOP_SHARE) -> float:
    """Share of next-day hotspots that fall in the top `top` cells of each day's ranking,
    over the days that had any hotspot."""
    k = max(1, int(round(prob.shape[1] * top)))
    caught = total = 0.0
    for p, y in zip(prob, real):
        s = y.sum()
        if s == 0:
            continue
        idx = np.argpartition(-p, k - 1)[:k]
        caught += y[idx].sum()
        total += s
    return caught / total if total else float("nan")


def train() -> dict:
    g = Grid(cells.load())
    T = len(g.dates) - 1  # last day has no "tomorrow"
    split = int(T * (1 - TEST_SHARE))
    clim = climatology(g, split + 1)  # only the training period
    f = frame(g, clim)
    y_all = (g.n[1:] > 0).astype(np.int8)  # target for day t is day t+1

    x_tr, y_tr = stack(f, slice(30, split)), y_all[30:split].ravel()
    x_te, y_te = stack(f, slice(split, T)), y_all[split:T].ravel()
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
                                           l2_regularization=1.0, random_state=42)
    model.fit(x_tr, y_tr)
    p = model.predict_proba(x_te)[:, 1].reshape(T - split, -1)
    real = g.n[split + 1:T + 1]
    # baseline: rank cells by hotspots in the last 7 days, ties broken by the month's history
    base = f["n_7"][split:T] + 1e-3 * f["clim"][split:T]
    report = {
        "cell_degrees": inpe.CELL,
        "cells": len(g.cells),
        "trained_on": f"{g.dates[30]:%Y-%m-%d} to {g.dates[split - 1]:%Y-%m-%d}",
        "tested_on": f"{g.dates[split + 1]:%Y-%m-%d} to {g.dates[T]:%Y-%m-%d}",
        "top_share": TOP_SHARE,
        "model": {"auc": round(float(roc_auc_score(y_te, p.ravel())), 3),
                  "capture_top": round(float(capture(p, real)), 3)},
        "baseline": {"auc": round(float(roc_auc_score(y_te, base.ravel())), 3),
                     "capture_top": round(float(capture(base, real)), 3)},
    }
    dry = np.isin((g.dates[split:T] + pd.to_timedelta(1, unit="D")).month, [7, 8, 9, 10])
    report["dry_season"] = {"model_capture_top": round(float(capture(p[dry], real[dry])), 3),
                            "baseline_capture_top": round(float(capture(base[dry], real[dry])), 3)}
    # final model on all days, climatology from all days
    clim_all = climatology(g, T + 1)
    f_all = frame(g, clim_all)
    final = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
                                           l2_regularization=1.0, random_state=42)
    final.fit(stack(f_all, slice(30, T)), y_all[30:T].ravel())
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final, "clim": clim_all, "cells": g.cells}, MODEL, compress=3)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    return report


def forecast(today: date, recent_points: list | None = None) -> dict:
    """Chance of a hotspot in each cell on the day after `today`."""
    bundle = joblib.load(MODEL)
    counts = cells.load()
    # keep the training cell list so the model and the map agree
    counts = {k: v for k, v in counts.items() if (k[1], k[2]) in set(bundle["cells"])}
    g = Grid(counts, until=today)
    if g.cells != bundle["cells"]:  # a cell missing from the recent data still needs a column
        missing = [rc for rc in bundle["cells"] if rc not in g.index]
        for rc in missing:
            counts[(g.start.isoformat(), rc[0], rc[1])] = 0
        g = Grid(counts, until=today)
    f = frame(g, bundle["clim"])
    p = bundle["model"].predict_proba(stack(f, slice(len(g.dates) - 1, len(g.dates))))[:, 1]
    n7 = f["n_7"][-1]
    order = np.argsort(-p)
    k = max(1, int(round(len(p) * TOP_SHARE)))
    top = set(order[:k].tolist())
    return {
        "based_on": f"{today:%Y-%m-%d}",
        "for": f"{today + timedelta(days=1):%Y-%m-%d}",
        "cell": inpe.CELL,
        "cells": [{"r": r, "c": c, "p": round(float(p[i]), 4), "n7": int(n7[i]), "top": i in top}
                  for i, (r, c) in enumerate(g.cells) if p[i] >= 0.01 or n7[i] > 0],
        "recent": [{"d": f"{d:%Y-%m-%d}", "lat": round(lat, 4), "lon": round(lon, 4)}
                   for d, lat, lon in (recent_points or [])],
    }


if __name__ == "__main__":
    if (sys.argv[1] if len(sys.argv) > 1 else "train") == "train":
        train()
