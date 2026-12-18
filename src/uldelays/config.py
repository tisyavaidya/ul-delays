"""Project-wide settings. Override anything here with environment variables."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
FIGURES = ROOT / "reports" / "figures"

TIMEZONE = "Europe/Stockholm"

# Trafiklab KoDa (historical GTFS / GTFS-RT archive)
KODA_BASE = "https://api.koda.trafiklab.se/KoDa/api/v2"
KODA_OPERATOR = os.getenv("KODA_OPERATOR", "ul")  # UL = Upplands Lokaltrafik
KODA_FEED = "TripUpdates"

# SMHI open meteorological observations
SMHI_BASE = "https://opendata-download-metobs.smhi.se/api/version/1.0"
UPPSALA_LAT, UPPSALA_LON = 59.8586, 17.6389
SMHI_STATION = os.getenv("SMHI_STATION")  # None -> nearest active station is chosen
SMHI_PARAMS = {
    "temp_c": 1,          # air temperature, momentary, hourly
    "wind_ms": 4,         # wind speed, 10-min mean, hourly
    "precip_mm": 7,       # precipitation, hourly sum
}

# Punctuality definition: a departure counts as "on time" if it leaves
# no more than EARLY_S seconds early and no more than LATE_S seconds late.
EARLY_S = int(os.getenv("EARLY_S", 60))
LATE_S = int(os.getenv("LATE_S", 180))


def koda_key() -> str:
    key = os.getenv("TRAFIKLAB_KODA_KEY")
    if not key:
        env = ROOT / ".env"
        if env.exists():
            for line in env.read_text().splitlines():
                if line.startswith("TRAFIKLAB_KODA_KEY="):
                    key = line.split("=", 1)[1].strip()
    if not key:
        raise SystemExit(
            "Missing TRAFIKLAB_KODA_KEY. Put it in .env (see .env.example) "
            "or export it as an environment variable."
        )
    return key
