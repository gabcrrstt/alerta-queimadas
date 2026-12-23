"""Daily job: refresh the data, forecast tomorrow, publish docs/*.json, alert on high risk.

    python -m alerta.daily

Alerts go to Telegram only when TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID are set.
"""

from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from . import cells, history, model, spatial

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
SITE = "https://gabcrrstt.github.io/alerta-queimadas/"

LABELS = {"low": "baixo", "moderate": "moderado", "high": "alto", "extreme": "extremo"}


def latest_complete_day(now: datetime) -> date:
    """The INPE daily file of a UTC day keeps growing during that day; use yesterday."""
    return (now.astimezone(timezone.utc) - timedelta(days=1)).date()


def publish(fc: dict, now: datetime) -> None:
    days = pd.read_csv(history.DATA)
    days["date"] = pd.to_datetime(days["date"])
    cal = model.calendar(days, until=date.fromisoformat(fc["based_on"]))
    recent = cal.tail(120)
    by_year = days.groupby(days["date"].dt.year)["hotspots"].sum()
    payload = {
        "updated_at": now.astimezone(timezone.utc).isoformat(timespec="minutes"),
        "forecast": fc,
        "recent": [{"d": f"{r.date:%Y-%m-%d}", "f": int(r.hotspots)} for r in recent.itertuples()],
        "by_year": {str(k): int(v) for k, v in by_year.items()},
        "last_data_day": f"{days['date'].max():%Y-%m-%d}",
    }
    DOCS.mkdir(exist_ok=True)
    (DOCS / "forecast.json").write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    # append to the log of past forecasts, so the page can show how they did
    log_path = DOCS / "forecasts_log.json"
    log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else []
    log = [e for e in log if e["for"] != fc["for"]] + [{"for": fc["for"], "pred": fc["hotspots"], "level": fc["level"]}]
    real = dict(zip(cal["date"].dt.strftime("%Y-%m-%d"), cal["hotspots"].astype(int)))
    for entry in log:
        if entry["for"] in real:
            entry["real"] = real[entry["for"]]
    log_path.write_text(json.dumps(log[-400:], ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def telegram(fc: dict) -> bool:
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat or fc["level"] not in ("high", "extreme"):
        return False
    text = (f"🔥 Risco {LABELS[fc['level']]} de queimadas em Porto Velho em {fc['for']}.\n"
            f"Previsão: {fc['hotspots']} focos. Hoje: {fc['today']}. Últimos 7 dias: {fc['last_7_days']}.\n{SITE}")
    body = urllib.parse.urlencode({"chat_id": chat, "text": text}).encode()
    urllib.request.urlopen(f"https://api.telegram.org/bot{token}/sendMessage", data=body, timeout=30)
    return True


def main() -> None:
    now = datetime.now(timezone.utc)
    day = latest_complete_day(now)
    history.update(day)
    recent = cells.update(day)
    fc = model.forecast(day)
    publish(fc, now)
    cell_map = spatial.forecast(day, recent)
    (DOCS / "map.json").write_text(json.dumps(cell_map, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    sent = telegram(fc)
    print(json.dumps({**fc, "telegram": sent}, ensure_ascii=False))


if __name__ == "__main__":
    main()
