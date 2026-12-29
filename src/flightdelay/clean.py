"""Turn the raw monthly zips into one typed parquet file, plus a small committed sample."""

import json
import zipfile

import pandas as pd

from .config import MONTHS, PROCESSED, RAW, REPORTS, SAMPLE, SEED

COLUMNS = {
    "FlightDate": "date",
    "Reporting_Airline": "carrier",
    "Flight_Number_Reporting_Airline": "flight_number",
    "Origin": "origin",
    "Dest": "dest",
    "CRSDepTime": "crs_dep",
    "CRSArrTime": "crs_arr",
    "CRSElapsedTime": "crs_elapsed",
    "Distance": "distance",
    "ArrDel15": "delayed",
    "Cancelled": "cancelled",
    "Diverted": "diverted",
}
KEY = ["date", "carrier", "flight_number", "origin", "dest", "crs_dep"]


def hhmm_to_minutes(hhmm: pd.Series) -> pd.Series:
    """Convert 1745 to 1065 minutes after midnight. BTS writes midnight as 2400 or 0."""
    value = hhmm.astype("int32") % 2400
    return (value // 100 * 60 + value % 100).astype("int16")


def clean_month(raw: pd.DataFrame) -> pd.DataFrame:
    """Rename, type and de-duplicate one month. Cancelled and diverted rows are kept:
    they count towards scheduled traffic, but have no arrival-delay label."""
    df = raw.rename(columns=COLUMNS)[list(COLUMNS.values())]
    df = df.dropna(subset=["crs_dep", "crs_arr", "crs_elapsed", "distance"])
    df = df.drop_duplicates(KEY)
    df["date"] = pd.to_datetime(df["date"])
    df["dep_minute"] = hhmm_to_minutes(df.pop("crs_dep"))
    df["arr_minute"] = hhmm_to_minutes(df.pop("crs_arr"))
    df["flight_number"] = df["flight_number"].astype("int32")
    df["crs_elapsed"] = df["crs_elapsed"].astype("float32")
    df["distance"] = df["distance"].astype("float32")
    df["cancelled"] = df["cancelled"].astype(bool)
    df["diverted"] = df["diverted"].astype(bool)
    df["delayed"] = df["delayed"].astype("float32")
    df.loc[df["cancelled"] | df["diverted"], "delayed"] = float("nan")
    return df


def read_zip(path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        name = next(n for n in archive.namelist() if n.lower().endswith(".csv"))
        with archive.open(name) as handle:
            return pd.read_csv(handle, usecols=list(COLUMNS), low_memory=False)


def main() -> None:
    frames, raw_rows = [], 0
    for year, month in MONTHS:
        raw = read_zip(RAW / f"ontime_{year}_{month:02d}.zip")
        raw_rows += len(raw)
        frames.append(clean_month(raw))
    df = pd.concat(frames, ignore_index=True).sort_values(["date", "dep_minute"])
    for column in ("carrier", "origin", "dest"):
        df[column] = df[column].astype("category")
    df = df.reset_index(drop=True)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    SAMPLE.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROCESSED / "flights.parquet", index=False)
    sample = df.sample(min(5000, len(df)), random_state=SEED).sort_values(KEY[:3])
    sample.to_csv(SAMPLE / "flights_sample.csv", index=False)

    labelled = df["delayed"].notna()
    summary = {
        "raw_rows": raw_rows,
        "scheduled_flights": len(df),
        "removed_incomplete_or_duplicate": raw_rows - len(df),
        "cancelled": int(df["cancelled"].sum()),
        "diverted": int(df["diverted"].sum()),
        "labelled_flights": int(labelled.sum()),
        "missing_label_other": int((~labelled & ~df["cancelled"] & ~df["diverted"]).sum()),
        "delay_rate": float(df["delayed"].mean()),
        "first_date": str(df["date"].min().date()),
        "last_date": str(df["date"].max().date()),
        "airlines": int(df["carrier"].nunique()),
        "airports": int(df["origin"].nunique()),
        "routes": int(df.groupby(["origin", "dest"], observed=True).ngroups),
    }
    (REPORTS / "data_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
