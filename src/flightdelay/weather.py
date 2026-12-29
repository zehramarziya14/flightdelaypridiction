"""Hourly observed weather for the busiest airports (Open-Meteo archive, no key needed)."""

import time

import pandas as pd
import requests

from .config import MONTHS, N_WEATHER_AIRPORTS, PROCESSED, RAW, WEATHER_URL

HOURLY = ["temperature_2m", "wind_gusts_10m", "precipitation", "snowfall", "cloud_cover_low"]


def get_json(params: dict, attempts: int = 8) -> dict | list:
    for attempt in range(1, attempts + 1):
        try:
            response = requests.get(WEATHER_URL, params=params, timeout=120)
            if response.status_code != 429:
                response.raise_for_status()
                return response.json()
            wait = 65  # free tier limit is per minute
        except (requests.ConnectionError, requests.Timeout):
            wait = 10 * attempt
        print(f"  waiting {wait}s for the weather service ({attempt}/{attempts})", flush=True)
        time.sleep(wait)
    raise RuntimeError("weather service kept refusing requests; run this step again later")


def busiest_airports() -> pd.DataFrame:
    flights = pd.read_parquet(PROCESSED / "flights.parquet", columns=["origin"])
    codes = flights["origin"].value_counts().head(N_WEATHER_AIRPORTS).index.astype(str)
    places = pd.read_csv(RAW / "airports.csv").dropna(subset=["iata_code"])
    places = places[places["type"] != "closed"].drop_duplicates("iata_code")
    return places.set_index("iata_code").loc[codes, ["latitude_deg", "longitude_deg"]]


def main() -> None:
    start = "{}-{:02d}-01".format(*MONTHS[0])
    # One extra day: late departures arrive after midnight, and UTC runs ahead of US time.
    end = (pd.Timestamp("{}-{:02d}-01".format(*MONTHS[-1])) + pd.offsets.MonthEnd()).date()
    end = str(end + pd.Timedelta(days=2))
    folder = RAW / "weather"
    folder.mkdir(parents=True, exist_ok=True)
    frames = []
    for code, (lat, lon) in busiest_airports().iterrows():
        path = folder / f"{code}.parquet"
        if not path.exists():
            place = {"latitude": lat, "longitude": lon}
            zone = get_json(
                {
                    **place,
                    "start_date": start,
                    "end_date": start,
                    "hourly": "temperature_2m",
                    "timezone": "auto",
                }
            )["timezone"]
            data = get_json(
                {
                    **place,
                    "start_date": start,
                    "end_date": end,
                    "hourly": ",".join(HOURLY),
                    "timezone": "GMT",
                }
            )["hourly"]
            frame = pd.DataFrame(data)
            utc = pd.to_datetime(frame.pop("time")).dt.tz_localize("UTC")
            frame["local_hour"] = utc.dt.tz_convert(zone).dt.tz_localize(None)
            frame["airport"] = code
            # The autumn clock change repeats one local hour; keep the first.
            frame.drop_duplicates("local_hour").to_parquet(path, index=False)
            print(f"  weather {code} ready", flush=True)
            time.sleep(5)
        frames.append(pd.read_parquet(path))
    pd.concat(frames, ignore_index=True).to_parquet(PROCESSED / "weather.parquet", index=False)


def add_weather(df: pd.DataFrame, weather: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Attach origin weather at scheduled departure and destination weather at scheduled
    arrival. Flights where either airport has no weather are dropped."""
    out = df.copy()
    midnight = out["date"].astype("datetime64[ns]")
    overnight = pd.to_timedelta((out["arr_minute"] < out["dep_minute"]).astype(int), unit="D")
    # Westbound flights can land "before" they left on the clock without crossing midnight.
    overnight = overnight.where(out["dep_minute"] - out["arr_minute"] > 240, pd.Timedelta(0))
    out["dep_local"] = midnight + pd.to_timedelta(out["dep_minute"] // 60, unit="h")
    out["arr_local"] = midnight + overnight + pd.to_timedelta(out["arr_minute"] // 60, unit="h")
    weather = weather.assign(local_hour=weather["local_hour"].astype("datetime64[ns]"))
    names = []
    for side, when in (("origin", "dep_local"), ("dest", "arr_local")):
        renamed = weather.rename(columns={c: f"{side}_{c}" for c in HOURLY})
        renamed = renamed.rename(columns={"airport": side, "local_hour": when})
        out[side] = out[side].astype(str)
        renamed[side] = renamed[side].astype(str)
        out = out.merge(renamed, on=[side, when], how="inner", validate="many_to_one")
        names += [f"{side}_{c}" for c in HOURLY]
    out[names] = out[names].astype("float32")
    return out.drop(columns=["dep_local", "arr_local"]), names


if __name__ == "__main__":
    main()
