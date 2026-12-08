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

from slipstream.data.fastf1_pipeline import FastF1Pipeline, download_rounds
from slipstream.data.jolpica_dump import DumpFastF1Pipeline
from slipstream.data.openf1_timing import OPENF1_BASE_URL, OpenF1TimingDownloader
from slipstream.data.openf1_timing import OPENF1_BASE_URL, OpenF1TimingDownloader

DUMP_URL = "https://api.jolpi.ca/data/dumps/download/delayed/?dump_type=csv"


def ensure_f1_data(
    data_root: Path = Path("data/f1"), year: int = 2026, round_number: int = 23
) -> None:
    target = data_root / str(year) / f"{round_number:02d}" / "event.json"
    if target.exists():
        return
    archive = Path("data/dumps/jolpica-f1-csv.zip")
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        with urllib.request.urlopen(DUMP_URL, timeout=60) as response:
            archive.write_bytes(response.read())
    pipeline = DumpFastF1Pipeline(Path("fastf1_cache"), data_root, archive)
    download_rounds(pipeline, 2018, 2026)
    if not target.exists():
        # The delayed archive can lag the latest completed round.
        direct = FastF1Pipeline(Path("fastf1_cache"), data_root)
        download_rounds(direct, year, year, round_number)
    if not target.exists():
        raise RuntimeError(f"Public data download did not provide {year} round {round_number}")


def ensure_timing_data(
    timing_root: Path = Path("data/timing"), year: int = 2026, round_number: int = 23
) -> None:
    target = timing_root / str(year) / f"{round_number:02d}" / "event.json"
    if target.exists():
        return
    downloader = OpenF1TimingDownloader(timing_root)
    downloader.download(2023, 2026)
    if 2023 <= year <= 2026 and not target.exists():
        raise RuntimeError(f"Public timing download did not provide {year} round {round_number}")


def ensure_all(
    data_root: Path = Path("data/f1"),
    timing_root: Path = Path("data/timing"),
    year: int = 2026,
    round_number: int = 23,
) -> None:
    ensure_f1_data(data_root, year, round_number)
    ensure_timing_data(timing_root, year, round_number)


def load_weather(races: list[Any], timing_root: Path = Path("data/timing")) -> dict[int, pd.DataFrame]:
    tables: dict[int, pd.DataFrame] = {}
    for race in races:
        destination = timing_root / str(race.year) / f"{race.round:02d}" / "weather.parquet"
        if destination.exists():
            tables[race.session_key] = pd.read_parquet(destination)
        else:
            tables[race.session_key] = _download_weather(race.session_key, destination)
    return tables


def _weather_retry_delay(error: urllib.error.HTTPError, attempt: int) -> float:
    value = error.headers.get("Retry-After")
    if value is not None:
        try:
            return min(60.0, max(0.0, float(value)))
        except ValueError:
            pass
    return min(60.0, float(2**attempt))


def _download_weather(session_key: int, destination: Path) -> pd.DataFrame:
    url = f"{OPENF1_BASE_URL}/weather?" + urllib.parse.urlencode({"session_key": session_key})
    for attempt in range(8):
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
        except urllib.error.HTTPError as error:
            retryable = error.code == 429 or 500 <= error.code < 600
            if not retryable or attempt == 7:
                error.close()
                raise
            delay = _weather_retry_delay(error, attempt)
            error.close()
            time.sleep(delay)
        except (urllib.error.URLError, TimeoutError, OSError):
            if attempt == 7:
                raise
            time.sleep(min(60.0, float(2**attempt)))
    raise AssertionError("weather retry loop exhausted unexpectedly")
