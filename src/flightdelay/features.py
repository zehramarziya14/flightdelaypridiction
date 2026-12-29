"""Build features that would be known on the evening before departure.

Historical delay rates for a flight on day D only use flights up to day D-2, because
day D-1 is still in progress when the prediction is made.
"""

import holidays
import numpy as np
import pandas as pd

from .config import PROCESSED

HISTORY_LAG_DAYS = 2
PRIOR_STRENGTH = 20  # pseudo-flights pulling small groups towards the network rate

# name -> (grouping columns, window in days)
HISTORY = {
    "carrier_rate_7d": (["carrier"], 7),
    "carrier_rate_28d": (["carrier"], 28),
    "origin_rate_7d": (["origin"], 7),
    "origin_rate_28d": (["origin"], 28),
    "dest_rate_7d": (["dest"], 7),
    "dest_rate_28d": (["dest"], 28),
    "route_rate_56d": (["origin", "dest"], 56),
    "origin_hour_rate_56d": (["origin", "dep_hour"], 56),
    "dest_hour_rate_56d": (["dest", "arr_hour"], 56),
    "carrier_origin_rate_28d": (["carrier", "origin"], 28),
    "flight_rate_56d": (["carrier", "flight_number", "origin", "dest"], 56),
}
CATEGORICAL = ["carrier", "origin", "dest"]
NUMERIC = [
    "month",
    "day_of_week",
    "dep_minute",
    "arr_minute",
    "crs_elapsed",
    "distance",
    "days_to_holiday",
    "is_holiday_window",
    "origin_hour_flights",
    "dest_hour_flights",
    "origin_day_flights",
    "dest_day_flights",
    "network_rate_7d",
    "network_rate_28d",
    *HISTORY,
]
FEATURES = CATEGORICAL + NUMERIC


def windowed_rate(
    day: np.ndarray, group: np.ndarray, label: np.ndarray, window: int, prior: np.ndarray
) -> np.ndarray:
    """Smoothed delay rate per row over days [D-lag-window+1, D-lag] for the row's group.

    day: integer day index from 0; label: 0/1 or NaN; prior: network rate per day.
    """
    n_days, n_groups = int(day.max()) + 1, int(group.max()) + 1
    known = ~np.isnan(label)
    cell = day[known].astype(np.int64) * n_groups + group[known]

    def running_total(weights: np.ndarray | None) -> np.ndarray:
        """Row i holds each group's total over the days before day i."""
        out = np.zeros((n_days + 1, n_groups), dtype="float32")
        out[1:] = np.bincount(cell, weights, minlength=n_days * n_groups).reshape(n_days, n_groups)
        return np.cumsum(out, axis=0, out=out)

    # Look up single cells rather than differencing whole tables, to keep memory low.
    end = np.clip(np.arange(n_days) - HISTORY_LAG_DAYS + 1, 0, None)
    start = np.clip(end - window, 0, None)
    last, first = end[day], start[day]
    table = running_total(None)
    total = table[last, group] - table[first, group]
    table = running_total(label[known])
    late_total = table[last, group] - table[first, group]
    strength = PRIOR_STRENGTH
    return ((late_total + strength * prior[day]) / (total + strength)).astype("float32")


def network_rate(day: np.ndarray, label: np.ndarray, window: int) -> np.ndarray:
    """Network-wide delay rate per day index, using the same lag. Early days fall back to 0.2."""
    n_days = int(day.max()) + 1
    known = ~np.isnan(label)
    count = np.r_[0, np.bincount(day[known], minlength=n_days).cumsum()]
    late = np.r_[0, np.bincount(day[known], weights=label[known], minlength=n_days).cumsum()]
    end = np.clip(np.arange(n_days) - HISTORY_LAG_DAYS + 1, 0, None)
    start = np.clip(end - window, 0, None)
    total = count[end] - count[start]
    return np.where(total > 0, (late[end] - late[start]) / np.maximum(total, 1), 0.2)


def holiday_distance(dates: pd.DatetimeIndex) -> pd.Series:
    """Signed days to the nearest US federal holiday (negative = holiday is ahead), capped at 15."""
    years = range(dates.min().year - 1, dates.max().year + 2)
    days = np.array(sorted(pd.to_datetime(list(holidays.US(years=years)))), dtype="datetime64[D]")
    gaps = dates.values.astype("datetime64[D]")[:, None] - days[None, :]
    gaps = gaps.astype(int)
    nearest = gaps[np.arange(len(dates)), np.abs(gaps).argmin(axis=1)]
    return pd.Series(np.clip(nearest, -15, 15), index=dates, dtype="int8")


def build_features(flights: pd.DataFrame) -> pd.DataFrame:
    df = flights.copy()
    df["dep_hour"] = (df["dep_minute"] // 60).astype("int8")
    df["arr_hour"] = (df["arr_minute"] // 60).astype("int8")
    df["month"] = df["date"].dt.month.astype("int8")
    df["day_of_week"] = df["date"].dt.day_of_week.astype("int8")

    distance = holiday_distance(pd.DatetimeIndex(df["date"].unique()))
    df["days_to_holiday"] = df["date"].map(distance).astype("int8")
    df["is_holiday_window"] = (df["days_to_holiday"].abs() <= 3).astype("int8")

    # Published schedule, so cancelled flights still count.
    for name, keys in {
        "origin_hour_flights": ["date", "origin", "dep_hour"],
        "dest_hour_flights": ["date", "dest", "arr_hour"],
        "origin_day_flights": ["date", "origin"],
        "dest_day_flights": ["date", "dest"],
    }.items():
        size = df.groupby(keys, observed=True)["dep_minute"].transform("size")
        df[name] = size.astype("int16")

    day = (df["date"] - df["date"].min()).dt.days.to_numpy()
    label = df["delayed"].to_numpy(dtype="float64")
    prior = network_rate(day, label, 28)
    df["network_rate_7d"] = network_rate(day, label, 7)[day].astype("float32")
    df["network_rate_28d"] = prior[day].astype("float32")
    for name, (keys, window) in HISTORY.items():
        group = df.groupby(keys, observed=True).ngroup().to_numpy()
        df[name] = windowed_rate(day, group, label, window, prior)
    return df


def main() -> None:
    df = build_features(pd.read_parquet(PROCESSED / "flights.parquet"))
    df = df[df["delayed"].notna()].reset_index(drop=True)
    df["delayed"] = df["delayed"].astype("int8")
    df.to_parquet(PROCESSED / "features.parquet", index=False)
    print(f"  {len(df):,} labelled flights, {len(FEATURES)} features")


if __name__ == "__main__":
    main()
