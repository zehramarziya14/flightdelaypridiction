"""Download the BTS on-time files and the airport list. Finished files are skipped."""

import zipfile
from pathlib import Path

import requests

from .config import AIRPORTS_URL, BTS_URL, MONTHS, RAW


def fetch(url: str, target: Path, attempts: int = 4) -> None:
    """Stream url to target, writing to a .part file so a broken download is never kept."""
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + ".part")
    for attempt in range(1, attempts + 1):
        try:
            with requests.get(url, stream=True, timeout=120) as response:
                response.raise_for_status()
                with part.open("wb") as handle:
                    for chunk in response.iter_content(1 << 20):
                        handle.write(chunk)
            if target.suffix == ".zip" and not zipfile.is_zipfile(part):
                raise OSError(f"{url} did not return a valid zip")
            part.replace(target)
            return
        except (requests.RequestException, OSError) as error:
            print(f"  attempt {attempt}/{attempts} failed: {error}", flush=True)
            if attempt == attempts:
                raise


def main() -> None:
    fetch(AIRPORTS_URL, RAW / "airports.csv")
    for year, month in MONTHS:
        fetch(BTS_URL.format(year=year, month=month), RAW / f"ontime_{year}_{month:02d}.zip")
        print(f"  {year}-{month:02d} ready", flush=True)


if __name__ == "__main__":
    main()
