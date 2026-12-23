<p align="center"><img src="docs/cover.png" alt="Alerta de Queimadas: next-day fire hotspot forecast for Porto Velho" width="100%"/></p>

# Alerta de Queimadas · Porto Velho

**How many fire hotspots will Porto Velho (Rondônia, Brazil) have tomorrow?**
Every morning a GitHub Action downloads INPE's new hotspot file, forecasts the next day and publishes the result.

**▶ Live page: [gabcrrstt.github.io/alerta-queimadas](https://gabcrrstt.github.io/alerta-queimadas/)**

[![Daily forecast](https://github.com/gabcrrstt/alerta-queimadas/actions/workflows/daily.yml/badge.svg)](https://github.com/gabcrrstt/alerta-queimadas/actions/workflows/daily.yml)
[![Tests](https://github.com/gabcrrstt/alerta-queimadas/actions/workflows/tests.yml/badge.svg)](https://github.com/gabcrrstt/alerta-queimadas/actions/workflows/tests.yml)

## Why

Porto Velho sits in the "arc of deforestation". In the dry season (July to October) it can pass 5,000 hotspots in one day. My [undergraduate thesis](https://github.com/gabcrrstt/TCC-QUEIMADAS) modelled those hotspots, but its model explains a day with measurements taken at that day's own hotspots, so it can only describe a day that already happened. This project answers the question you can act on: **what will tomorrow look like?**

## Results

Trained on 2015-01 to 2024-07, tested on 2024-07 to 2026-12 (874 days the model never saw):

| | Mean error (hotspots/day) | R² | Mean error in the dry season |
|---|---:|---:|---:|
| **Random Forest (this project)** | **63.0** | **0.813** | **155.4** |
| Simple rule: tomorrow = today | 67.4 | 0.782 | 165.1 |

The simple rule is hard to beat: fire today usually means fire tomorrow. The model beats it on all three measures, by about 6% on the mean error. I chose the final settings (leaf size, predicting `log(1 + hotspots)`) among six variants by looking at the test period, so these numbers are slightly optimistic. New days are added to the test log every morning on the live page.

### Where: the risk map

The page also shows **where** hotspots are likely. Porto Velho is split into 341 cells of 0.1° (about 11 km), the ones that had at least one hotspot since 2015. For each cell, a gradient boosting classifier gives the chance of at least one hotspot the next day, from the hotspots in the cell and around it (1, 3, 7 and 30 days), the city total and how often the cell burned in that month during the training years.

On the same 874 test days, if you mark only the 10% most likely cells each day:

| | Share of next-day hotspots inside the marked cells | AUC |
|---|---:|---:|
| **Map model** | **79.8%** | **0.926** |
| Simple rule: cells that burned in the last 7 days | 74.6% | 0.916 |

Porto Velho is the largest state capital in Brazil by area (34,090 km², [IBGE](https://www.ibge.gov.br/en/cities-and-states/ro/porto-velho.html)), larger than Belgium, and runs from the Amazonas border to Bolivia; some hotspots are more than 300 km from the city. The map shows the municipality, the Rondônia state line, nearby towns and a Brazil locator. Outlines come from the IBGE API, the base map from Esri, and everything is drawn with Leaflet.

## How it works

```
INPE daily CSV ──► alerta.inpe ──► data/porto_velho_daily.csv ──► alerta.model ──► docs/*.json ──► GitHub Pages
 (all satellites)   keep Porto Velho,    one row per day,            next-day             forecast,        + Telegram alert
                    one row per day      2015 → yesterday            Random Forest        history, model    when risk is high
```

1. **Data** (`src/alerta/inpe.py`, `src/alerta/history.py`, `src/alerta/cells.py`): INPE publishes one CSV per day with every hotspot in Brazil, from all satellites. The job keeps Porto Velho and aggregates each UTC day exactly like the thesis (count, mean rain, mean days without rain, mean fire risk, `-999` as missing). The aggregation reproduces the thesis dataset for all 260 days of 2023 with no difference. History: thesis files for 2015–2025, INPE monthly files for the gaps, daily files from then on.
2. **Features** (`src/alerta/model.py`): only what is known at the end of day D. Hotspots on D, D-1, D-2, 7- and 30-day sums, 7-day max, the last known weather, and the month of D+1. Days with no file row had no hotspot and count as 0. A test checks that changing day D+1 does not change the features of day D.
3. **Model**: Random Forest on `log(1 + hotspots)`. Risk levels come from the training data: moderate above the 80th percentile of days, high above the 95th, extreme above the 99th.
4. **Publish** (`src/alerta/daily.py`): writes `docs/forecast.json`, `docs/model.json` and a log of past forecasts, then commits. When the level is high or extreme and `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` are set as repository secrets, it sends a Telegram message.

## Run it

```bash
pip install -e ".[dev]"
pytest
python -m alerta.history bootstrap   # once, downloads about 1.3 GB from INPE
python -m alerta.cells bootstrap     # once, the same download with each hotspot's position
python -m alerta.model train
python -m alerta.spatial train
python -m alerta.daily
python -m http.server --bind 127.0.0.1 --directory docs 8000
```

## Limits

- INPE's daily file grows during the day, so the job uses the last full UTC day.
- Weather fields only exist where there was a hotspot. On days with no fire the last known value is carried for up to 10 days.
- This is a learning and portfolio project. It does not replace official warnings from INPE or the Civil Defense.

Data: [INPE · Programa Queimadas](https://terrabrasilis.dpi.inpe.br/queimadas/portal/). Made by [Gabrielly Cristine](https://gabcrrstt.github.io/).
