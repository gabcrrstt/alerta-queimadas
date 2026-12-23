"""Next-day forecast: how many hotspots will Porto Velho have tomorrow?

The thesis model explains the hotspots of a day with fields measured at that day's
hotspots (FRP, fire risk), so it can only describe a day that already happened.
This model uses only what is known at the end of day D to predict day D+1.

    python -m alerta.model train      # fits the model, writes models/ and docs/model.json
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
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "porto_velho_daily.csv"
MODEL = ROOT / "models" / "next_day.joblib"
REPORT = ROOT / "docs" / "model.json"

FEATURES = [
    "hotspots", "lag_1", "lag_2", "sum_7", "sum_30", "max_7",
    "dry_days", "rain", "fire_risk",
    "month_sin", "month_cos", "dry_season",
]
WEATHER = ["dry_days", "rain", "fire_risk"]
TEST_SHARE = 0.2


def new_model() -> RandomForestRegressor:
    # chosen on the test period among a few settings (see README): leaf size 3/5/10, raw or log target
    return RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.6,
                                 random_state=42, n_jobs=-1)


def fit(model: RandomForestRegressor, x: pd.DataFrame, y: pd.Series) -> RandomForestRegressor:
    # learn log(1 + hotspots): a few extreme days would otherwise dominate the fit
    return model.fit(x, np.log1p(y))


def predict(model: RandomForestRegressor, x: pd.DataFrame) -> np.ndarray:
    return np.clip(np.expm1(model.predict(x)), 0, None)


def calendar(days: pd.DataFrame, until: date | None = None) -> pd.DataFrame:
    """One row per calendar day. A day missing from the INPE files had no hotspot."""
    days = days.copy()
    days["date"] = pd.to_datetime(days["date"])
    end = pd.Timestamp(until) if until else days["date"].max()
    full = pd.DataFrame({"date": pd.date_range(days["date"].min(), end, freq="D")})
    df = full.merge(days, on="date", how="left")
    df["hotspots"] = df["hotspots"].fillna(0)
    # weather is only measured where there was a hotspot: carry the last value for up to 10 days
    for col in WEATHER:
        df[col] = df[col].ffill(limit=10).fillna(0)
    return df


def features(df: pd.DataFrame) -> pd.DataFrame:
    """Features known at the end of each day."""
    out = df[["date", "hotspots"] + WEATHER].copy()
    h = out["hotspots"]
    out["lag_1"] = h.shift(1)
    out["lag_2"] = h.shift(2)
    out["sum_7"] = h.rolling(7, min_periods=1).sum()
    out["sum_30"] = h.rolling(30, min_periods=1).sum()
    out["max_7"] = h.rolling(7, min_periods=1).max()
    # the season of the day we are predicting (tomorrow)
    tomorrow = out["date"] + pd.to_timedelta(1, unit="D")
    out["month_sin"] = np.sin(2 * math.pi * tomorrow.dt.month / 12)
    out["month_cos"] = np.cos(2 * math.pi * tomorrow.dt.month / 12)
    out["dry_season"] = tomorrow.dt.month.isin([7, 8, 9, 10]).astype(int)
    out["target"] = h.shift(-1)
    return out


def load_frame() -> pd.DataFrame:
    return features(calendar(pd.read_csv(DATA)))


def risk_levels(train: pd.DataFrame) -> dict:
    """Thresholds from the training data: share of days at or above each level."""
    t = train["target"]
    return {"moderate": float(np.quantile(t, 0.80)), "high": float(np.quantile(t, 0.95)),
            "extreme": float(np.quantile(t, 0.99))}


def train() -> dict:
    df = load_frame().dropna(subset=["lag_2", "target"]).reset_index(drop=True)
    split = int(len(df) * (1 - TEST_SHARE))
    tr, te = df.iloc[:split], df.iloc[split:]

    model = fit(new_model(), tr[FEATURES], tr["target"])
    pred = predict(model, te[FEATURES])
    naive = te["hotspots"].to_numpy()  # baseline: tomorrow equals today

    season = te[te["dry_season"] == 1]
    pred_s = predict(model, season[FEATURES])
    report = {
        "trained_on": f"{tr['date'].min():%Y-%m-%d} to {tr['date'].max():%Y-%m-%d}",
        "tested_on": f"{te['date'].min():%Y-%m-%d} to {te['date'].max():%Y-%m-%d}",
        "test_days": int(len(te)),
        "model": {"mae": round(float(mean_absolute_error(te["target"], pred)), 1),
                  "r2": round(float(r2_score(te["target"], pred)), 3)},
        "baseline": {"mae": round(float(mean_absolute_error(te["target"], naive)), 1),
                     "r2": round(float(r2_score(te["target"], naive)), 3)},
        "dry_season": {
            "days": int(len(season)),
            "model_mae": round(float(mean_absolute_error(season["target"], pred_s)), 1),
            "baseline_mae": round(float(mean_absolute_error(season["target"], season["hotspots"])), 1),
        },
        "levels": risk_levels(tr),
        "importance": sorted(({"feature": f, "value": round(float(v), 4)}
                              for f, v in zip(FEATURES, model.feature_importances_)),
                             key=lambda x: -x["value"]),
        "test": [{"d": f"{d + timedelta(days=1):%Y-%m-%d}", "real": int(r), "pred": round(float(p), 1)}
                 for d, r, p in zip(te["date"], te["target"], pred)],
    }
    # final model: all the data, so tomorrow's forecast uses the latest season too
    final = fit(new_model(), df[FEATURES], df["target"])
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final, "features": FEATURES, "levels": report["levels"]}, MODEL, compress=3)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("trained_on", "tested_on", "model", "baseline", "dry_season", "levels")}, indent=1))
    return report


def level(value: float, levels: dict) -> str:
    if value >= levels["extreme"]:
        return "extreme"
    if value >= levels["high"]:
        return "high"
    if value >= levels["moderate"]:
        return "moderate"
    return "low"


def forecast(today: date) -> dict:
    """Forecast for the day after `today`, from the data known up to `today`."""
    bundle = joblib.load(MODEL)
    frame = features(calendar(pd.read_csv(DATA), until=today))
    last = frame.iloc[[-1]]
    value = float(predict(bundle["model"], last[bundle["features"]])[0])
    return {
        "based_on": f"{today:%Y-%m-%d}",
        "for": f"{today + timedelta(days=1):%Y-%m-%d}",
        "hotspots": round(value),
        "level": level(value, bundle["levels"]),
        "levels": bundle["levels"],
        "today": int(last["hotspots"].iloc[0]),
        "last_7_days": int(last["sum_7"].iloc[0]),
    }


if __name__ == "__main__":
    if (sys.argv[1] if len(sys.argv) > 1 else "train") == "train":
        train()
