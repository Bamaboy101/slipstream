"""Download and normalize public Formula 1 data without mixing race outcomes into grid data."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import fastf1
import pandas as pd
from fastf1.ergast import Ergast

FIRST_SEASON = 2018
LAST_SEASON = 2026

# Jolpica's driverNumber is current metadata, not necessarily the number used at
# a historical race. Stable driverId is the key; historical race numbers are excluded.
_DRIVER_COLUMNS = {
    "driverId": "driver_id",
    "driverCode": "driver_code",
    "constructorId": "team_id",
    "constructorName": "team_name",
    "givenName": "first_name",
    "familyName": "last_name",
}
_QUALIFYING_COLUMNS = {
    **_DRIVER_COLUMNS,
    "position": "qualifying_position",
    "Q1": "q1_time",
    "Q2": "q2_time",
    "Q3": "q3_time",
}
_GRID_COLUMNS = {
    **_DRIVER_COLUMNS,
    "grid": "grid_position",
}
_RESULT_COLUMNS = {
    **_DRIVER_COLUMNS,
    "position": "finish_position",
    "positionText": "classified_position",
    "grid": "grid_position",
    "points": "points",
    "status": "finish_status",
    "totalRaceTime": "race_time",
    "laps": "completed_laps",
}
_REQUIRED_DRIVERS = ("driverId", "driverCode", "constructorName")


class DataContractError(RuntimeError):
    """FastF1 returned data that does not satisfy the expected schema."""


def _empty_race_control() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.Series(dtype="datetime64[ns, UTC]"),
            "lap_number": pd.Series(dtype="Int64"),
            "category": pd.Series(dtype="string"),
            "flag": pd.Series(dtype="string"),
            "scope": pd.Series(dtype="string"),
            "message": pd.Series(dtype="object"),
        }
    )


@dataclass(frozen=True, slots=True)
class RaceDataset:
    """One completed race, with known-before-start data isolated in ``grid``."""

    event: dict[str, Any]
    qualifying: pd.DataFrame
    grid: pd.DataFrame
    results: pd.DataFrame
    laps: pd.DataFrame
    pit_stops: pd.DataFrame
    race_control: pd.DataFrame = field(default_factory=_empty_race_control)

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        _atomic_json(self.event, directory / "event.json")
        _atomic_parquet(self.qualifying, directory / "qualifying.parquet")
        _atomic_parquet(self.grid, directory / "grid.parquet")
        _atomic_parquet(self.results, directory / "race_results.parquet")
        _atomic_parquet(self.laps, directory / "laps.parquet")
        _atomic_parquet(self.pit_stops, directory / "pit_stops.parquet")
        _atomic_parquet(self.race_control, directory / "race_control.parquet")
        return directory

    def summary(self, directory: Path) -> dict[str, Any]:
        return {
            "season": self.event["season"],
            "round": self.event["round"],
            "event": self.event["event_name"],
            "drivers": len(self.grid),
            "recorded_laps": len(self.laps),
            "recorded_pit_stops": len(self.pit_stops),
            "output": str(directory),
        }


class FastF1Pipeline:
    """FastF1 loader for the 2018–2026 Formula 1 seasons."""

    def __init__(self, cache_dir: Path, output_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.output_dir = output_dir
        cache_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        fastf1.Cache.configure(cache_dir=str(cache_dir))
        self.ergast = Ergast()

    @staticmethod
    def validate_season(year: int) -> None:
        if not FIRST_SEASON <= year <= LAST_SEASON:
            raise ValueError(
                f"Season {year} is outside the supported {FIRST_SEASON}–{LAST_SEASON} range"
            )

    def schedule(self, year: int) -> pd.DataFrame:
        self.validate_season(year)
        schedule = _call_public_api(
            lambda: fastf1.get_event_schedule(year, include_testing=False)
        )
        schedule = schedule.loc[schedule["RoundNumber"] > 0]
        if schedule.empty:
            raise DataContractError(f"FastF1 returned no championship rounds for {year}")
        return schedule

    def load_round(self, year: int, round_number: int) -> RaceDataset:
        self.validate_season(year)
        if round_number < 1:
            raise ValueError("Round number must be at least 1")

        schedule = self.schedule(year)
        event_rows = schedule.loc[schedule["RoundNumber"].astype(int) == round_number]
        if event_rows.empty:
            raise ValueError(f"Round {round_number} is not on the {year} calendar")
        event = event_rows.iloc[0]

        qualifying = _fetch_all(
            _call_public_api(lambda: self.ergast.get_qualifying_results(year, round_number, limit=100))
        )
        results = _fetch_all(
            _call_public_api(lambda: self.ergast.get_race_results(year, round_number, limit=100))
        )
        if qualifying.empty:
            raise DataContractError(f"No qualifying results for {year} round {round_number}")
        if results.empty:
            raise DataContractError(f"No race results for {year} round {round_number}")

        laps = _fetch_all(
            _call_public_api(lambda: self.ergast.get_lap_times(year, round_number, limit=100))
        )
        pit_stops = _fetch_all(
            _call_public_api(lambda: self.ergast.get_pit_stops(year, round_number, limit=100))
        )
        metadata = {
            "season": year,
            "round": round_number,
            "event_name": str(event["EventName"]),
            "official_event_name": str(event["OfficialEventName"]),
            "country": str(event["Country"]),
            "location": str(event["Location"]),
            "event_date": pd.Timestamp(event["EventDate"]).isoformat(),
            "event_format": str(event["EventFormat"]),
            "source": "FastF1 Jolpica-F1/Ergast public historical data",
        }
        normalized_results = _normalize_table(
            results,
            _RESULT_COLUMNS,
            required=(*_REQUIRED_DRIVERS, "position", "grid"),
        )
        return RaceDataset(
            event=metadata,
            qualifying=_with_round_keys(
                _normalize_table(
                    qualifying,
                    _QUALIFYING_COLUMNS,
                    required=(*_REQUIRED_DRIVERS, "position"),
                ),
                year,
                round_number,
            ),
            grid=_with_round_keys(
                _normalize_table(
                    results,
                    _GRID_COLUMNS,
                    required=(*_REQUIRED_DRIVERS, "grid"),
                ),
                year,
                round_number,
            ),
            results=_with_round_keys(normalized_results, year, round_number),
            laps=_with_round_keys(_normalize_laps(laps, normalized_results), year, round_number),
            pit_stops=_with_round_keys(
                _normalize_pit_stops(pit_stops, normalized_results), year, round_number
            ),
        )

    def fetch_round(self, year: int, round_number: int) -> dict[str, Any]:
        dataset = self.load_round(year, round_number)
        # Plain directory names avoid PyArrow inferring conflicting Hive partition columns.
        directory = self.output_dir / str(year) / f"{round_number:02d}"
        dataset.save(directory)
        return dataset.summary(directory)


def _call_public_api(call: Any) -> Any:
    """Retry only public API rate limits with bounded exponential backoff."""
    for attempt in range(5):
        try:
            return call()
        except Exception as error:
            message = str(error).lower()
            rate_limited = "too many requests" in message or "429" in message
            if not rate_limited or attempt == 4:
                raise
            time.sleep(float(5 * (2**attempt)))
    raise AssertionError("public API retry loop exhausted unexpectedly")


def _fetch_all(response: Any) -> pd.DataFrame:
    """Collect every Jolpica result page and reject truncated downloads."""
    total_results = int(response.total_results)
    frames = list(response.content)
    row_count = sum(len(frame) for frame in frames)
    while row_count < total_results:
        previous_count = row_count
        response = _call_public_api(response.get_next_result_page)
        frames.extend(response.content)
        row_count = sum(len(frame) for frame in frames)
        if row_count == previous_count:
            raise DataContractError("FastF1 pagination returned an empty intermediate page")

    if row_count != total_results:
        raise DataContractError(
            f"FastF1 returned {row_count} of {total_results} expected historical rows"
        )
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _normalize_table(
    frame: pd.DataFrame,
    columns: dict[str, str],
    *,
    required: tuple[str, ...],
) -> pd.DataFrame:
    missing = [name for name in required if name not in frame.columns]
    if missing:
        raise DataContractError(f"FastF1 results are missing columns: {', '.join(missing)}")

    available = [name for name in columns if name in frame.columns]
    normalized = frame.loc[:, available].rename(columns=columns).copy()
    normalized["driver_code"] = normalized["driver_code"].astype(str)

    for name in ("qualifying_position", "grid_position", "finish_position"):
        if name in normalized:
            normalized[name] = pd.to_numeric(normalized[name], errors="coerce").astype("Int64")
    return normalized


def _normalize_laps(laps: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    if laps.empty:
        raise DataContractError("FastF1 returned no race laps")
    required = ("number", "driverId", "position", "time")
    missing = [name for name in required if name not in laps.columns]
    if missing:
        raise DataContractError(f"FastF1 lap data is missing columns: {', '.join(missing)}")

    normalized = laps.loc[:, list(required)].rename(
        columns={
            "number": "lap_number",
            "driverId": "driver_id",
            "position": "track_position",
            "time": "lap_time",
        }
    )
    normalized = normalized.merge(
        results[["driver_id", "driver_code", "team_name"]],
        on="driver_id",
        how="left",
        validate="many_to_one",
    )
    if normalized["driver_code"].isna().any():
        raise DataContractError("Lap data contains a driver absent from race results")
    return normalized


def _normalize_pit_stops(pit_stops: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "driver_id",
        "driver_code",
        "team_name",
        "pit_stop_number",
        "lap_number",
        "pit_stop_duration",
    ]
    if pit_stops.empty:
        return pd.DataFrame(columns=columns)

    required = ("driverId", "stop", "lap", "duration")
    missing = [name for name in required if name not in pit_stops.columns]
    if missing:
        raise DataContractError(f"FastF1 pit data is missing columns: {', '.join(missing)}")
    normalized = pit_stops.loc[:, list(required)].rename(
        columns={
            "driverId": "driver_id",
            "stop": "pit_stop_number",
            "lap": "lap_number",
            "duration": "pit_stop_duration",
        }
    )
    return normalized.merge(
        results[["driver_id", "driver_code", "team_name"]],
        on="driver_id",
        how="left",
        validate="many_to_one",
    ).loc[:, columns]


def _with_round_keys(frame: pd.DataFrame, year: int, round_number: int) -> pd.DataFrame:
    keyed = frame.copy()
    keyed.insert(0, "round", round_number)
    keyed.insert(0, "season", year)
    return keyed


def _atomic_parquet(frame: pd.DataFrame, destination: Path) -> None:
    handle, temporary_name = tempfile.mkstemp(
        dir=destination.parent, prefix=".tmp-", suffix=".parquet"
    )
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        frame.to_parquet(temporary, index=False)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_json(value: dict[str, Any], destination: Path) -> None:
    handle, temporary_name = tempfile.mkstemp(
        dir=destination.parent, prefix=".tmp-", suffix=".json"
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download FastF1 qualifying, grid, race-result, and lap tables."
    )
    parser.add_argument("start_year", type=int, help="First championship season (2018–2026)")
    parser.add_argument(
        "end_year",
        type=int,
        nargs="?",
        help="Last championship season; defaults to start_year",
    )
    parser.add_argument("--round", type=int, dest="round_number", help="Fetch only this round")
    parser.add_argument(
        "--cache-dir", type=Path, default=Path("fastf1_cache"), help="FastF1 HTTP cache"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/f1"), help="Normalized dataset directory"
    )
    parser.add_argument(
        "--dump",
        type=Path,
        help="Public Jolpica CSV dump; the API is used only for rounds absent from it",
    )
    return parser


def download_rounds(
    pipeline: FastF1Pipeline,
    start_year: int,
    end_year: int,
    only_round: int | None = None,
) -> dict[str, Any]:
    """Download every selected round, recording failures without stopping the batch."""
    FastF1Pipeline.validate_season(start_year)
    FastF1Pipeline.validate_season(end_year)
    if end_year < start_year:
        raise ValueError("end_year must not be earlier than start_year")

    races: list[dict[str, Any]] = []
    for year in range(start_year, end_year + 1):
        schedule = pipeline.schedule(year)
        rounds = schedule["RoundNumber"].astype(int).tolist()
        if only_round is not None:
            if only_round not in rounds:
                raise ValueError(f"Round {only_round} is not on the {year} calendar")
            rounds = [only_round]
        event_names = schedule.set_index("RoundNumber")["EventName"].to_dict()
        for round_number in rounds:
            try:
                summary = pipeline.fetch_round(year, round_number)
                entry = {"status": "downloaded", **summary}
            except Exception as error:
                entry = {
                    "status": "failed",
                    "season": year,
                    "round": round_number,
                    "event": str(event_names[round_number]),
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            races.append(entry)
            print(json.dumps(entry, ensure_ascii=False), flush=True)

    return {
        "seasons": {"start": start_year, "end": end_year},
        "downloaded_races": sum(race["status"] == "downloaded" for race in races),
        "failed_races": sum(race["status"] == "failed" for race in races),
        "races": races,
    }


def main() -> None:
    args = _build_parser().parse_args()
    end_year = args.end_year if args.end_year is not None else args.start_year
    if args.dump:
        from slipstream.data.jolpica_dump import DumpFastF1Pipeline

        pipeline = DumpFastF1Pipeline(args.cache_dir, args.output_dir, args.dump)
    else:
        pipeline = FastF1Pipeline(args.cache_dir, args.output_dir)
    report = download_rounds(pipeline, args.start_year, end_year, args.round_number)
    report_path = args.output_dir / "download_report.json"
    _atomic_json(report, report_path)
    print(
        json.dumps(
            {
                "downloaded_races": report["downloaded_races"],
                "failed_races": report["failed_races"],
                "report": str(report_path),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
