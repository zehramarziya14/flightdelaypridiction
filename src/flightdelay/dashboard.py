"""Build docs/index.html: one self-contained page with every number embedded."""

import json
from pathlib import Path

import pandas as pd

from .config import AIRLINES, DOCS, PROCESSED, RAW, REPORTS

TEMPLATE = Path(__file__).with_name("dashboard_template.html")
N_AIRPORTS = 30
FEATURE_LABELS = {
    "carrier": "Airline",
    "origin": "Origin airport",
    "dest": "Destination airport",
    "month": "Month",
    "day_of_week": "Day of week",
    "dep_minute": "Scheduled departure time",
    "arr_minute": "Scheduled arrival time",
    "crs_elapsed": "Scheduled duration",
    "distance": "Distance",
    "days_to_holiday": "Days to nearest holiday",
    "is_holiday_window": "Within 3 days of a holiday",
    "origin_hour_flights": "Departures scheduled that hour",
    "dest_hour_flights": "Arrivals scheduled that hour",
    "origin_day_flights": "Departures scheduled that day",
    "dest_day_flights": "Arrivals scheduled that day",
    "network_rate_7d": "All flights: late rate, 7 days",
    "network_rate_28d": "All flights: late rate, 28 days",
    "carrier_rate_7d": "Airline late rate, 7 days",
    "carrier_rate_28d": "Airline late rate, 28 days",
    "origin_rate_7d": "Origin late rate, 7 days",
    "origin_rate_28d": "Origin late rate, 28 days",
    "dest_rate_7d": "Destination late rate, 7 days",
    "dest_rate_28d": "Destination late rate, 28 days",
    "route_rate_56d": "Route late rate, 56 days",
    "origin_hour_rate_56d": "Origin and hour late rate, 56 days",
    "dest_hour_rate_56d": "Destination and hour late rate, 56 days",
    "carrier_origin_rate_28d": "Airline at origin late rate, 28 days",
    "flight_rate_56d": "This flight number's late rate, 56 days",
}


def counts(df: pd.DataFrame, keys: list[str]) -> list[list]:
    """Rows of [*keys, scheduled, cancelled, arrived, late] for the page to add up and filter."""
    grouped = df.groupby(keys, observed=True).agg(
        scheduled=("cancelled", "size"),
        cancelled=("cancelled", "sum"),
        arrived=("delayed", "count"),
        late=("delayed", "sum"),
    )
    return grouped.astype(int).reset_index().values.tolist()


def airport_names(codes: list[str]) -> dict[str, str]:
    places = pd.read_csv(RAW / "airports.csv").dropna(subset=["iata_code"])
    places = places[places["type"] != "closed"].drop_duplicates("iata_code").set_index("iata_code")
    return {code: str(places["municipality"].get(code, code)) for code in codes}


def main() -> None:
    df = pd.read_parquet(PROCESSED / "flights.parquet")
    df["month"] = df["date"].dt.strftime("%Y-%m")
    df["hour"] = df["dep_minute"] // 60
    df["weekday"] = df["date"].dt.day_of_week
    df["origin"] = df["origin"].astype(str)
    df["carrier"] = df["carrier"].astype(str)
    busiest = df["origin"].value_counts().head(N_AIRPORTS).index.tolist()
    importance = pd.read_csv(REPORTS / "feature_importance.csv")
    importance["feature"] = importance["feature"].map(FEATURE_LABELS)

    data = {
        "airlines": {code: AIRLINES.get(code, code) for code in sorted(df["carrier"].unique())},
        "airports": airport_names(busiest),
        "byMonth": counts(df, ["carrier", "month"]),
        "byHour": counts(df, ["carrier", "weekday", "hour"]),
        "byAirport": counts(df[df["origin"].isin(busiest)], ["carrier", "origin"]),
        "summary": json.loads((REPORTS / "data_summary.json").read_text()),
        "metrics": json.loads((REPORTS / "metrics.json").read_text()),
        "curves": json.loads((REPORTS / "curves.json").read_text()),
        "deciles": pd.read_csv(REPORTS / "risk_deciles.csv").to_dict("records"),
        "importance": importance.head(12).values.tolist(),
    }
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    page = TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", payload)
    DOCS.mkdir(exist_ok=True)
    (DOCS / "index.html").write_text(page, encoding="utf-8")
    (DOCS / ".nojekyll").touch()
    print(f"  docs/index.html written ({len(page) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
