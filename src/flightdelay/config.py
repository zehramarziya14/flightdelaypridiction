"""Paths, date ranges and modelling constants shared by every step."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
SAMPLE = ROOT / "data" / "sample"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
DOCS = ROOT / "docs"
MODELS = ROOT / "models"

START_MONTH, END_MONTH = "2024-10", "2026-09"
MONTHS = [(p.year, p.month) for p in pd.period_range(START_MONTH, END_MONTH, freq="M")]

# Chronological split. The test period is only scored once, by evaluate.py.
TRAIN_END = pd.Timestamp("2026-03-31")
VALID_END = pd.Timestamp("2026-06-30")

# The first months only seed the historical delay rates; they are not trained on.
WARMUP_END = pd.Timestamp("2024-11-30")

SEED = 42
N_WEATHER_AIRPORTS = 50

BTS_URL = (
    "https://transtats.bts.gov/PREZIP/"
    "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{year}_{month}.zip"
)
WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
AIRPORTS_URL = "https://davidmegginson.github.io/ourairports-data/airports.csv"

AIRLINES = {
    "AA": "American",
    "AS": "Alaska",
    "B6": "JetBlue",
    "DL": "Delta",
    "F9": "Frontier",
    "G4": "Allegiant",
    "HA": "Hawaiian",
    "MQ": "Envoy Air",
    "NK": "Spirit",
    "OH": "PSA Airlines",
    "OO": "SkyWest",
    "UA": "United",
    "WN": "Southwest",
    "YX": "Republic",
    "9E": "Endeavor Air",
    "YV": "Mesa",
    "QX": "Horizon Air",
}
