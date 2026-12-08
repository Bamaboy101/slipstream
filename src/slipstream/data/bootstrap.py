"""Download public F1 results, timing, and rainfall when they are absent."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd

from slipstream.data.fastf1_pipeline import download_rounds
from slipstream.data.jolpica_dump import DumpFastF1Pipeline
from slipstream.data.openf1_timing import OPENF1_BASE_URL, OpenF1TimingDownloader
from slipstream.data.openf1_timing import OPENF1_BASE_URL, OpenF1TimingDownloader

DUMP_URL = "https://api.jolpi.ca/data/dumps/download/delayed/?dump_type=csv"


def ensure_f1_data(data_root: Path = Path("data/f1")) -> None:
    if (data_root / "2026" / "23" / "event.json").exists():
        return
    archive = Path("data/dumps/jolpica-f1-csv.zip")
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        with urllib.request.urlopen(DUMP_URL, timeout=60) as response:
            archive.write_bytes(response.read())
    pipeline = DumpFastF1Pipeline(Path("fastf1_cache"), data_root, archive)
    download_rounds(pipeline, 2018, 2026)


def ensure_timing_data(timing_root: Path = Path("data/timing")) -> None:
    if (timing_root / "2026" / "23" / "event.json").exists():
        return
    downloader = OpenF1TimingDownloader(timing_root)
    downloader.download(2023, 2026)


def ensure_all() -> None:
    ensure_f1_data()
    ensure_timing_data()


def load_weather(races: list[Any], timing_root: Path = Path("data/timing")) -> dict[int, pd.DataFrame]:
    tables: dict[int, pd.DataFrame] = {}
    for race in races:
        destination = timing_root / str(race.year) / f"{race.round:02d}" / "weather.parquet"
        if destination.exists():
            tables[race.session_key] = pd.read_parquet(destination)
        else:
            tables[race.session_key] = _download_weather(race.session_key, destination)
    return tables


def _download_weather(session_key: int, destination: Path) -> pd.DataFrame:
    url = f"{OPENF1_BASE_URL}/weather?" + urllib.parse.urlencode({"session_key": session_key})
    for attempt in range(5):
        request = urllib.request.Request(
            url,
            headers={"Accept": "application/json", "User-Agent": "slipstream-public/1.0"},
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                payload = json.loads(response.read().decode("utf-8"))
            frame = pd.DataFrame(payload)
            if not {"date", "rainfall"}.issubset(frame.columns):
                if frame.empty:
                    frame = pd.DataFrame({"date": [], "rainfall": []})
                else:
                    raise RuntimeError("Weather response is missing date or rainfall")
            frame["date"] = pd.to_datetime(frame["date"], utc=True, errors="coerce", format="mixed")
            frame["rainfall"] = pd.to_numeric(frame["rainfall"], errors="coerce")
            frame = frame.loc[frame["date"].notna() & frame["rainfall"].notna()]
            destination.parent.mkdir(parents=True, exist_ok=True)
            frame.to_parquet(destination, index=False)
            return frame
        except (urllib.error.URLError, TimeoutError, OSError):
            if attempt == 4:
                raise
            time.sleep(float(2**attempt))
    raise AssertionError("weather retry loop exhausted unexpectedly")
