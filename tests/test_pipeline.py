"""Tests run on small made-up flights, so they need no download."""

import numpy as np
import pandas as pd
import pytest

from flightdelay.clean import COLUMNS, clean_month, hhmm_to_minutes
from flightdelay.config import TRAIN_END, VALID_END
from flightdelay.evaluate import decile_table, threshold_metrics
from flightdelay.features import FEATURES, HISTORY, build_features
from flightdelay.train import HistoricalRate, split
from flightdelay.weather import HOURLY, add_weather


@pytest.fixture
def flights() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 6000
    df = pd.DataFrame(
        {
            "date": pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 90, n), unit="D"),
            "carrier": rng.choice(["AA", "DL"], n),
            "flight_number": rng.integers(1, 20, n),
            "origin": rng.choice(["ATL", "JFK", "ORD"], n),
            "dest": rng.choice(["LAX", "SEA"], n),
            "crs_elapsed": 200.0,
            "distance": 1500.0,
            "dep_minute": rng.integers(300, 1400, n),
            "arr_minute": rng.integers(300, 1400, n),
            "cancelled": False,
            "diverted": False,
            "delayed": rng.integers(0, 2, n).astype("float32"),
        }
    )
    df.loc[:50, ["cancelled", "delayed"]] = [True, np.nan]
    return df.sort_values("date").reset_index(drop=True)


def test_hhmm_handles_midnight():
    assert hhmm_to_minutes(pd.Series([0, 2400, 5, 1745])).tolist() == [0, 0, 5, 1065]


def test_clean_month_removes_duplicates_and_unlabels_cancellations():
    row = dict.fromkeys(COLUMNS, 0) | {
        "FlightDate": "2025-01-01",
        "Reporting_Airline": "AA",
        "Origin": "ATL",
        "Dest": "LAX",
        "CRSDepTime": 900,
        "CRSArrTime": 1100,
        "CRSElapsedTime": 300.0,
        "Distance": 1900.0,
        "ArrDel15": 0.0,
    }
    cancelled = row | {"Flight_Number_Reporting_Airline": 7, "Cancelled": 1.0}
    out = clean_month(pd.DataFrame([row, row, cancelled]))
    assert len(out) == 2
    assert out["delayed"].isna().tolist() == [False, True]


def test_history_ignores_the_flight_day_and_the_day_before(flights):
    """Leakage guard: flipping outcomes from day D-1 onwards must not change day D."""
    day = pd.Timestamp("2025-03-01")
    changed = flights.copy()
    recent = changed["date"] >= day - pd.Timedelta(days=1)
    changed.loc[recent, "delayed"] = 1 - changed.loc[recent, "delayed"]
    before, after = build_features(flights), build_features(changed)
    on_day = before["date"] == day
    pd.testing.assert_frame_equal(before.loc[on_day, FEATURES], after.loc[on_day, FEATURES])


def test_history_does_use_two_days_before(flights):
    day = pd.Timestamp("2025-03-01")
    changed = flights.copy()
    changed.loc[changed["date"] == day - pd.Timedelta(days=2), "delayed"] = 1.0
    on_day = flights["date"] == day
    column = "carrier_rate_7d"
    before, after = build_features(flights), build_features(changed)
    assert (after.loc[on_day, column] > before.loc[on_day, column]).all()


def test_history_matches_a_direct_calculation(flights):
    out = build_features(flights)
    row = out[out["date"] == "2025-03-10"].iloc[0]
    end = row["date"] - pd.Timedelta(days=2)
    window = flights[(flights["date"] <= end) & flights["delayed"].notna()]
    prior = window.loc[window["date"] > end - pd.Timedelta(days=28), "delayed"].mean()
    week = window[
        (window["date"] > end - pd.Timedelta(days=7)) & (window["origin"] == row["origin"])
    ]
    expected = (week["delayed"].sum() + 20 * prior) / (len(week) + 20)
    assert row["origin_rate_7d"] == pytest.approx(expected, rel=1e-5)


def test_no_same_day_outcome_columns_are_features():
    banned = {"delayed", "cancelled", "diverted", "date"}
    assert not banned & set(FEATURES)
    assert set(HISTORY) <= set(FEATURES)


def test_split_is_chronological(flights):
    dates = pd.date_range("2024-10-01", "2026-09-30")
    train, valid, test = split(pd.DataFrame({"date": dates}))
    assert train["date"].max() == TRAIN_END < valid["date"].min()
    assert valid["date"].max() == VALID_END < test["date"].min()


def test_baseline_handles_unseen_groups(flights):
    df = build_features(flights).dropna(subset=["delayed"])
    model = HistoricalRate().fit(df)
    unseen = df.head(3).assign(carrier="ZZ")
    assert model.predict(unseen) == pytest.approx([df["delayed"].mean()] * 3)


def test_weather_join_uses_next_day_for_overnight_arrivals():
    hours = pd.date_range("2025-01-01", "2025-01-03", freq="h")
    weather = pd.concat(
        pd.DataFrame({"local_hour": hours, "airport": a, **{c: range(len(hours)) for c in HOURLY}})
        for a in ("LAX", "JFK")
    )
    flight = pd.DataFrame(
        {
            "date": [pd.Timestamp("2025-01-01")],
            "origin": ["LAX"],
            "dest": ["JFK"],
            "dep_minute": [23 * 60],
            "arr_minute": [6 * 60 + 30],
        }
    )
    out, _ = add_weather(flight, weather)
    assert out["origin_precipitation"].item() == 23
    assert out["dest_precipitation"].item() == 30


def test_threshold_metrics_and_deciles():
    label, score = np.array([0, 0, 1, 1] * 25), np.array([0.1, 0.6, 0.4, 0.9] * 25)
    result = threshold_metrics(label, score, 0.5)
    assert (result["precision"], result["recall"]) == (0.5, 0.5)
    assert decile_table(label, score)["flights"].tolist() == [10] * 10
