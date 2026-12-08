"""Download normalized 2023+ Formula 1 race timing from OpenF1 and Jolpica."""

from __future__ import annotations

import argparse
import email.utils
import json
import os
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd

FIRST_SEASON = 2023
LAST_SEASON = 2026
OPENF1_BASE_URL = "https://api.openf1.org/v1"
JOLPICA_SESSIONS_URL = "https://api.jolpi.ca/f1/alpha/core/sessions/"

_LAP_COLUMNS = [
    "driver_number",
    "lap_number",
    "lap_start",
    "lap_duration",
    "is_pit_out_lap",
]
_POSITION_COLUMNS = ["driver_number", "position", "date"]
_RACE_CONTROL_COLUMNS = [
    "date",
    "lap_number",
    "category",
    "flag",
    "scope",
    "message",
]


class DataContractError(RuntimeError):
    """OpenF1 or Jolpica returned data that violates the timing contract."""


@dataclass(frozen=True, slots=True)
class TimingRace:
    """One race's published schedule and observed OpenF1 timing tables."""

    year: int
    round: int
    event_name: str
    location: str
    session_key: int
    scheduled_laps: int
    scheduled_start: pd.Timestamp
    actual_start: pd.Timestamp
    actual_finish: pd.Timestamp
    gmt_offset: str
    laps: pd.DataFrame
    positions: pd.DataFrame
    race_control: pd.DataFrame
    scheduled_laps_source: str = "Jolpica"
    finish_source: str | None = None

    def __post_init__(self) -> None:
        if self.year < 1 or self.round < 1:
            raise ValueError("year and round must be positive")
        if self.scheduled_laps <= 0:
            raise ValueError("scheduled_laps must be positive")
        for name in ("scheduled_start", "actual_start", "actual_finish"):
            _validate_utc_timestamp(getattr(self, name), name)
        if self.actual_finish <= self.actual_start:
            raise ValueError("actual_finish must be later than actual_start")
        _validate_table(self.laps, _LAP_COLUMNS, ("lap_start",), "laps")
        _validate_table(self.positions, _POSITION_COLUMNS, ("date",), "positions")
        _validate_table(
            self.race_control, _RACE_CONTROL_COLUMNS, ("date",), "race_control"
        )

    @property
    def actual_start_source(self) -> str:
        started = _session_started(self.race_control)
        if started is not None and started == self.actual_start:
            return "race_control_session_started"
        return "earliest_lap_1_fallback"

    @property
    def actual_finish_source(self) -> str:
        if self.finish_source is not None:
            return self.finish_source
        chequered = _chequered_flag(self.race_control)
        if chequered is not None and chequered == self.actual_finish:
            return "race_control_chequered"
        return "leader_final_lap_fallback"

    def save(self, directory: Path | str) -> Path:
        """Atomically save event metadata and all three normalized tables."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        event = {
            "year": self.year,
            "round": self.round,
            "event_name": self.event_name,
            "location": self.location,
            "session_key": self.session_key,
            "scheduled_laps": self.scheduled_laps,
            "scheduled_start": _isoformat_z(self.scheduled_start),
            "actual_start": _isoformat_z(self.actual_start),
            "actual_finish": _isoformat_z(self.actual_finish),
            "gmt_offset": self.gmt_offset,
            "timing_source": "OpenF1",
            "scheduled_laps_source": self.scheduled_laps_source,
            "actual_start_source": self.actual_start_source,
            "actual_finish_source": self.actual_finish_source,
        }
        _atomic_json(event, directory / "event.json")
        _atomic_parquet(self.laps, directory / "laps.parquet")
        _atomic_parquet(self.positions, directory / "positions.parquet")
        _atomic_parquet(self.race_control, directory / "race_control.parquet")
        return directory

    @classmethod
    def load(cls, directory: Path | str) -> "TimingRace":
        """Load a race saved by :meth:`save`."""
        directory = Path(directory)
        event = json.loads((directory / "event.json").read_text(encoding="utf-8"))
        return cls(
            year=int(event["year"]),
            round=int(event["round"]),
            event_name=str(event["event_name"]),
            location=str(event["location"]),
            session_key=int(event["session_key"]),
            scheduled_laps=int(event["scheduled_laps"]),
            scheduled_start=_required_utc(event["scheduled_start"], "scheduled_start"),
            actual_start=_required_utc(event["actual_start"], "actual_start"),
            actual_finish=_required_utc(event["actual_finish"], "actual_finish"),
            gmt_offset=str(event["gmt_offset"]),
            laps=pd.read_parquet(directory / "laps.parquet"),
            positions=pd.read_parquet(directory / "positions.parquet"),
            race_control=pd.read_parquet(directory / "race_control.parquet"),
            scheduled_laps_source=str(event.get("scheduled_laps_source", "Jolpica")),
            finish_source=(
                str(event["actual_finish_source"])
                if event.get("actual_finish_source") == "openf1_session_result_duration"
                else None
            ),
        )

    def field_coverage(self) -> dict[str, bool]:
        """Return presence indicators used by the batch download report."""
        return {
            "year": True,
            "round": True,
            "event_name": bool(self.event_name),
            "location": bool(self.location),
            "session_key": True,
            "scheduled_laps": self.scheduled_laps > 0,
            "scheduled_start": not pd.isna(self.scheduled_start),
            "actual_start": not pd.isna(self.actual_start),
            "actual_finish": not pd.isna(self.actual_finish),
            "gmt_offset": bool(self.gmt_offset),
            "laps": not self.laps.empty,
            "positions": not self.positions.empty,
            "race_control": not self.race_control.empty,
            "scheduled_laps_source": bool(self.scheduled_laps_source),
            "finish_source": bool(self.actual_finish_source),
        }

    def summary(self, directory: Path | str) -> dict[str, Any]:
        return {
            "year": self.year,
            "round": self.round,
            "event_name": self.event_name,
            "location": self.location,
            "session_key": self.session_key,
            "scheduled_laps": self.scheduled_laps,
            "scheduled_start": _isoformat_z(self.scheduled_start),
            "actual_start": _isoformat_z(self.actual_start),
            "actual_finish": _isoformat_z(self.actual_finish),
            "actual_start_source": self.actual_start_source,
            "actual_finish_source": self.actual_finish_source,
            "laps_rows": len(self.laps),
            "positions_rows": len(self.positions),
            "race_control_rows": len(self.race_control),
            "field_coverage": self.field_coverage(),
            "output": str(directory),
        }


class OpenF1TimingDownloader:
    """Sequential, retry-limited OpenF1 timing downloader for 2023–2026."""

    def __init__(
        self,
        output_dir: Path | str = Path("data/timing"),
        *,
        timeout: float = 30.0,
        max_retries: int = 3,
        opener: Callable[..., Any] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        if max_retries < 0:
            raise ValueError("max_retries cannot be negative")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.max_retries = max_retries
        self._opener = opener if opener is not None else urllib.request.urlopen
        self._sleep = sleep
        self._schedule_cache: dict[int, pd.DataFrame] = {}

    @staticmethod
    def validate_season(year: int) -> None:
        if not FIRST_SEASON <= year <= LAST_SEASON:
            raise ValueError(
                f"Season {year} is outside the supported {FIRST_SEASON}–{LAST_SEASON} range"
            )

    def schedule(self, year: int) -> pd.DataFrame:
        """Return non-cancelled OpenF1 races in championship-round order."""
        self.validate_season(year)
        if year in self._schedule_cache:
            return self._schedule_cache[year].copy()

        sessions = self._get_json(
            f"{OPENF1_BASE_URL}/sessions?"
            + urllib.parse.urlencode({"year": year, "session_name": "Race"})
        )
        if not isinstance(sessions, list):
            raise DataContractError("OpenF1 sessions response is not a list")
        jolpica = self._jolpica_schedule(year)

        unique_sessions: dict[int, dict[str, Any]] = {}
        for session in sessions:
            if not isinstance(session, dict) or _is_cancelled(session.get("is_cancelled")):
                continue
            key = _positive_int(session.get("session_key"), "OpenF1 session_key")
            unique_sessions[key] = session

        rows: list[dict[str, Any]] = []
        for session in unique_sessions.values():
            start = _required_utc(session.get("date_start"), "OpenF1 date_start")
            location = str(session.get("location") or "")
            rows.append(
                {
                    "session_key": _positive_int(
                        session.get("session_key"), "OpenF1 session_key"
                    ),
                    "event_name": str(
                        session.get("meeting_name")
                        or session.get("meeting_official_name")
                        or location
                    ),
                    "location": location,
                    "date_start": start,
                    "gmt_offset": str(session.get("gmt_offset") or ""),
                }
            )
        rows.sort(key=lambda row: (row["date_start"], row["session_key"]))

        schedule_rows: list[dict[str, Any]] = []
        for round_number, row in enumerate(rows, start=1):
            published = jolpica.get(round_number, {})
            schedule_rows.append(
                {
                    "round": round_number,
                    **row,
                    "scheduled_laps": published.get("scheduled_laps"),
                }
            )
        schedule = pd.DataFrame(schedule_rows)
        if schedule.empty:
            raise DataContractError(f"OpenF1 returned no non-cancelled races for {year}")
        self._schedule_cache[year] = schedule
        return schedule.copy()

    def load_round(self, year: int, round_number: int) -> TimingRace:
        self.validate_season(year)
        if round_number < 1:
            raise ValueError("Round number must be at least 1")
        schedule = self.schedule(year)
        selected = schedule.loc[schedule["round"].astype(int) == round_number]
        if selected.empty:
            raise ValueError(f"Round {round_number} is not on the {year} calendar")
        event = selected.iloc[0]
        scheduled_laps = _positive_int(
            event["scheduled_laps"], f"Jolpica scheduled_laps for {year} round {round_number}"
        )
        session_key = int(event["session_key"])
        query = urllib.parse.urlencode({"session_key": session_key})
        laps = _normalize_laps(self._get_json(f"{OPENF1_BASE_URL}/laps?{query}"))
        positions = _normalize_positions(
            self._get_json(f"{OPENF1_BASE_URL}/position?{query}")
        )
        race_control = _normalize_race_control(
            self._get_json(f"{OPENF1_BASE_URL}/race_control?{query}")
        )

        scheduled_start = _required_utc(event["date_start"], "OpenF1 date_start")
        actual_start = _session_started(race_control)
        if actual_start is None:
            lap_one = laps.loc[
                (laps["lap_number"] == 1) & laps["lap_start"].notna(), "lap_start"
            ]
            actual_start = lap_one.min() if not lap_one.empty else None
        if actual_start is None or pd.isna(actual_start):
            raise DataContractError(
                f"No SESSION STARTED event or valid lap-1 start for session {session_key}"
            )

        actual_finish = _chequered_flag(race_control)
        finish_source = None
        scheduled_laps_source = "Jolpica"
        if actual_finish is None:
            actual_finish = _leader_final_lap_end(laps, scheduled_laps)
        if actual_finish is None:
            session_result = _records(
                self._get_json(f"{OPENF1_BASE_URL}/session_result?{query}"),
                "session_result",
            )
            winners = [
                row
                for row in session_result
                if row.get("position") == 1
                and isinstance(row.get("duration"), (int, float))
                and row["duration"] > 0
            ]
            if winners:
                actual_finish = actual_start + pd.to_timedelta(
                    float(winners[0]["duration"]), unit="s"
                )
                finish_source = "openf1_session_result_duration"
                official_laps = winners[0].get("number_of_laps")
                if official_laps is not None:
                    official_laps = _positive_int(official_laps, "OpenF1 result laps")
                    if official_laps != scheduled_laps:
                        scheduled_laps = official_laps
                        scheduled_laps_source = "OpenF1 session_result (Jolpica mismatch)"
        if actual_finish is None or pd.isna(actual_finish):
            raise DataContractError(
                f"No chequered, final-lap, or official-duration finish for session {session_key}"
            )

        return TimingRace(
            year=year,
            round=round_number,
            event_name=str(event["event_name"]),
            location=str(event["location"]),
            session_key=session_key,
            scheduled_laps=scheduled_laps,
            scheduled_start=scheduled_start,
            actual_start=actual_start,
            actual_finish=actual_finish,
            gmt_offset=str(event["gmt_offset"]),
            laps=laps,
            positions=positions,
            race_control=race_control,
            scheduled_laps_source=scheduled_laps_source,
            finish_source=finish_source,
        )

    def fetch_round(self, year: int, round_number: int) -> dict[str, Any]:
        race = self.load_round(year, round_number)
        directory = self.output_dir / str(year) / f"{round_number:02d}"
        race.save(directory)
        return race.summary(directory)

    def download(
        self,
        start_year: int = FIRST_SEASON,
        end_year: int = LAST_SEASON,
        only_round: int | None = None,
    ) -> dict[str, Any]:
        return download_rounds(self, start_year, end_year, only_round)

    def _jolpica_schedule(self, year: int) -> dict[int, dict[str, Any]]:
        payload = self._get_json(
            JOLPICA_SESSIONS_URL
            + "?"
            + urllib.parse.urlencode({"year": year, "session_type": "R"})
        )
        if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
            raise DataContractError("Jolpica sessions response has no data list")
        scheduled: dict[int, dict[str, Any]] = {}
        for row in payload["data"]:
            if not isinstance(row, dict) or _is_cancelled(row.get("is_cancelled")):
                continue
            round_info = row.get("round")
            if not isinstance(round_info, dict):
                raise DataContractError("Jolpica session has no round object")
            round_number = _positive_int(round_info.get("number"), "Jolpica round.number")
            scheduled[round_number] = row
        return scheduled

    def _get_json(self, url: str) -> Any:
        """GET JSON sequentially, retrying only transient failures."""
        for attempt in range(self.max_retries + 1):
            request = urllib.request.Request(
                url,
                headers={"Accept": "application/json", "User-Agent": "slipstream-timing/1"},
            )
            try:
                with self._opener(request, timeout=self.timeout) as response:
                    raw = response.read()
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8")
                return json.loads(raw)
            except urllib.error.HTTPError as error:
                retryable = error.code == 429 or 500 <= error.code < 600
                if not retryable or attempt >= self.max_retries:
                    error.close()
                    raise DataContractError(f"HTTP {error.code} for {url}") from error
                delay = self._retry_delay(error, attempt)
                error.close()
                self._sleep(delay)
            except (urllib.error.URLError, TimeoutError, OSError) as error:
                if attempt >= self.max_retries:
                    raise DataContractError(f"Request failed for {url}: {error}") from error
                self._sleep(min(60.0, float(2**attempt)))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise DataContractError(f"Invalid JSON response for {url}") from error
        raise AssertionError("retry loop exhausted unexpectedly")

    @staticmethod
    def _retry_delay(error: urllib.error.HTTPError, attempt: int) -> float:
        backoff = min(60.0, float(2**attempt))
        value = error.headers.get("Retry-After")
        if value is None:
            return backoff
        try:
            return min(60.0, max(backoff, float(value)))
        except ValueError:
            try:
                retry_at = email.utils.parsedate_to_datetime(value)
                if retry_at.tzinfo is None:
                    retry_at = retry_at.replace(tzinfo=timezone.utc)
                seconds = (retry_at - datetime.now(timezone.utc)).total_seconds()
                return min(60.0, max(backoff, seconds))
            except (TypeError, ValueError, OverflowError):
                return backoff


def download_rounds(
    downloader: OpenF1TimingDownloader,
    start_year: int = FIRST_SEASON,
    end_year: int = LAST_SEASON,
    only_round: int | None = None,
) -> dict[str, Any]:
    """Download selected races, preserve failures, and write download_report.json."""
    OpenF1TimingDownloader.validate_season(start_year)
    OpenF1TimingDownloader.validate_season(end_year)
    if end_year < start_year:
        raise ValueError("end_year must not be earlier than start_year")
    if only_round is not None and only_round < 1:
        raise ValueError("only_round must be at least 1")

    races: list[dict[str, Any]] = []
    for year in range(start_year, end_year + 1):
        try:
            schedule = downloader.schedule(year)
        except Exception as error:
            entry = {
                "status": "failed",
                "year": year,
                "round": None,
                "event_name": None,
                "error_type": type(error).__name__,
                "error": str(error),
            }
            races.append(entry)
            print(json.dumps(entry, ensure_ascii=False), flush=True)
            continue

        selected = schedule.to_dict("records")
        if only_round is not None:
            selected = [row for row in selected if int(row["round"]) == only_round]
            if not selected:
                raise ValueError(f"Round {only_round} is not on the {year} calendar")
        for row in selected:
            round_number = int(row["round"])
            try:
                summary = downloader.fetch_round(year, round_number)
                entry = {"status": "downloaded", **summary}
            except Exception as error:
                entry = {
                    "status": "failed",
                    "year": year,
                    "round": round_number,
                    "event_name": str(row["event_name"]),
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            races.append(entry)
            print(json.dumps(entry, ensure_ascii=False), flush=True)

    downloaded = sum(race["status"] == "downloaded" for race in races)
    coverage: dict[str, dict[str, Any]] = {}
    for field in fields(TimingRace):
        present = sum(
            bool(race.get("field_coverage", {}).get(field.name, False))
            for race in races
            if race["status"] == "downloaded"
        )
        coverage[field.name] = {
            "present": present,
            "total": downloaded,
            "fraction": present / downloaded if downloaded else 0.0,
        }
    report = {
        "seasons": {"start": start_year, "end": end_year},
        "downloaded_races": downloaded,
        "failed_races": len(races) - downloaded,
        "races": races,
        "field_coverage": coverage,
    }
    report_path = downloader.output_dir / "download_report.json"
    _atomic_json(report, report_path)
    return report


def _normalize_laps(payload: Any) -> pd.DataFrame:
    records = _records(payload, "laps")
    if not records:
        return _empty_laps()
    frame = pd.DataFrame(records)
    _require_columns(frame, ("driver_number", "lap_number", "date_start"), "OpenF1 laps")
    for column in ("lap_duration", "is_pit_out_lap"):
        if column not in frame:
            frame[column] = None
    normalized = pd.DataFrame(
        {
            "driver_number": _integer(frame["driver_number"], "laps.driver_number"),
            "lap_number": _integer(frame["lap_number"], "laps.lap_number"),
            "lap_start": pd.to_datetime(frame["date_start"], utc=True, errors="coerce", format="mixed").astype("datetime64[ns, UTC]"),
            "lap_duration": pd.to_numeric(frame.get("lap_duration"), errors="coerce").astype(
                "float64"
            ),
            "is_pit_out_lap": _nullable_boolean(frame.get("is_pit_out_lap")),
        }
    )
    normalized = normalized.drop_duplicates(
        subset=["driver_number", "lap_number", "lap_start"], keep="last"
    )
    return normalized.sort_values(
        ["driver_number", "lap_number", "lap_start"], na_position="last"
    ).reset_index(drop=True)[_LAP_COLUMNS]


def _normalize_positions(payload: Any) -> pd.DataFrame:
    records = _records(payload, "position")
    if not records:
        return _empty_positions()
    frame = pd.DataFrame(records)
    _require_columns(frame, ("driver_number", "position", "date"), "OpenF1 position")
    normalized = pd.DataFrame(
        {
            "driver_number": _integer(frame["driver_number"], "position.driver_number"),
            "position": _integer(frame["position"], "position.position"),
            "date": pd.to_datetime(frame["date"], utc=True, errors="coerce", format="mixed").astype("datetime64[ns, UTC]"),
        }
    )
    normalized = normalized.drop_duplicates(keep="last")
    return normalized.sort_values(
        ["date", "driver_number", "position"], na_position="last"
    ).reset_index(drop=True)[_POSITION_COLUMNS]


def _normalize_race_control(payload: Any) -> pd.DataFrame:
    records = _records(payload, "race_control")
    if not records:
        return _empty_race_control()
    frame = pd.DataFrame(records)
    _require_columns(frame, ("date", "message"), "OpenF1 race_control")
    if frame["message"].isna().any():
        raise DataContractError("OpenF1 race_control contains a null message")
    for column in ("lap_number", "category", "flag", "scope"):
        if column not in frame:
            frame[column] = None
    normalized = pd.DataFrame(
        {
            "date": pd.to_datetime(frame["date"], utc=True, errors="coerce", format="mixed").astype("datetime64[ns, UTC]"),
            "lap_number": _integer(
                frame.get("lap_number"), "race_control.lap_number", nullable=True
            ),
            "category": _nullable_text(frame.get("category")),
            "flag": _nullable_text(frame.get("flag")),
            "scope": _nullable_text(frame.get("scope")),
            "message": frame["message"].astype(str),
        }
    )
    normalized = normalized.drop_duplicates(keep="last")
    return normalized.sort_values(
        ["date", "lap_number", "message"], na_position="last"
    ).reset_index(drop=True)[_RACE_CONTROL_COLUMNS]


def _session_started(race_control: pd.DataFrame) -> pd.Timestamp | None:
    if race_control.empty:
        return None
    mask = (
        race_control["category"].str.strip().str.casefold().eq("sessionstatus").fillna(False)
        & race_control["message"].str.strip().str.upper().eq("SESSION STARTED")
        & race_control["date"].notna()
    )
    dates = race_control.loc[mask, "date"]
    return dates.min() if not dates.empty else None


def _chequered_flag(race_control: pd.DataFrame) -> pd.Timestamp | None:
    if race_control.empty:
        return None
    mask = (
        race_control["flag"].str.strip().str.upper().eq("CHEQUERED").fillna(False)
        & race_control["date"].notna()
    )
    dates = race_control.loc[mask, "date"]
    return dates.min() if not dates.empty else None


def _leader_final_lap_end(laps: pd.DataFrame, scheduled_laps: int) -> pd.Timestamp | None:
    if laps.empty:
        return None
    # The chequered flag belongs to the first driver completing the published
    # distance. This also covers races whose position feed drops the winner.
    final_laps = laps.loc[
        (laps["lap_number"] == scheduled_laps)
        & laps["lap_start"].notna()
        & laps["lap_duration"].notna()
        & (laps["lap_duration"] >= 0)
    ]
    if final_laps.empty:
        return None
    ends = final_laps["lap_start"] + pd.to_timedelta(
        final_laps["lap_duration"], unit="s"
    )
    return ends.min()


def _records(payload: Any, endpoint: str) -> list[dict[str, Any]]:
    if not isinstance(payload, list) or any(not isinstance(row, dict) for row in payload):
        raise DataContractError(f"OpenF1 {endpoint} response is not a list of objects")
    return payload


def _require_columns(frame: pd.DataFrame, required: tuple[str, ...], source: str) -> None:
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise DataContractError(f"{source} is missing columns: {', '.join(missing)}")


def _integer(series: Any, name: str, *, nullable: bool = False) -> pd.Series:
    if series is None:
        if nullable:
            return pd.Series(pd.NA, index=range(0), dtype="Int64")
        raise DataContractError(f"{name} is missing")
    numeric = pd.to_numeric(series, errors="coerce")
    if not nullable and numeric.isna().any():
        raise DataContractError(f"{name} contains a null or non-numeric value")
    integral = numeric.dropna().mod(1).eq(0).all()
    if not integral:
        raise DataContractError(f"{name} contains a non-integer value")
    return numeric.astype("Int64" if nullable else "int64")


def _nullable_boolean(series: Any) -> pd.Series:
    if series is None:
        return pd.Series(dtype="boolean")

    def convert(value: Any) -> Any:
        if value is None or pd.isna(value):
            return pd.NA
        if isinstance(value, str):
            normalized = value.strip().casefold()
            if normalized in {"true", "1", "yes"}:
                return True
            if normalized in {"false", "0", "no"}:
                return False
            raise DataContractError(f"Invalid is_pit_out_lap value: {value!r}")
        return bool(value)

    return series.map(convert).astype("boolean")


def _nullable_text(series: Any) -> pd.Series:
    if series is None:
        return pd.Series(dtype="string")
    return series.map(lambda value: pd.NA if value is None or pd.isna(value) else str(value)).astype(
        "string"
    )


def _empty_laps() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "driver_number": pd.Series(dtype="int64"),
            "lap_number": pd.Series(dtype="int64"),
            "lap_start": pd.Series(dtype="datetime64[ns, UTC]"),
            "lap_duration": pd.Series(dtype="float64"),
            "is_pit_out_lap": pd.Series(dtype="boolean"),
        }
    )


def _empty_positions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "driver_number": pd.Series(dtype="int64"),
            "position": pd.Series(dtype="int64"),
            "date": pd.Series(dtype="datetime64[ns, UTC]"),
        }
    )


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


def _positive_int(value: Any, name: str) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise DataContractError(f"{name} is not a positive integer") from error
    if number <= 0 or number != float(value):
        raise DataContractError(f"{name} is not a positive integer")
    return number


def _is_cancelled(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip().casefold() in {"true", "1", "yes", "cancelled", "canceled"}
    return bool(value)


def _required_utc(value: Any, name: str) -> pd.Timestamp:
    timestamp = pd.to_datetime(value, utc=True, errors="coerce", format="mixed")
    if pd.isna(timestamp):
        raise DataContractError(f"{name} is not a valid timestamp")
    return pd.Timestamp(timestamp)


def _validate_utc_timestamp(value: Any, name: str) -> None:
    if not isinstance(value, pd.Timestamp) or pd.isna(value):
        raise ValueError(f"{name} must be a pandas Timestamp")
    if value.tzinfo is None or value.utcoffset() != pd.Timedelta(0):
        raise ValueError(f"{name} must be timezone-aware UTC")


def _validate_table(
    frame: pd.DataFrame, columns: list[str], timestamp_columns: tuple[str, ...], name: str
) -> None:
    if not isinstance(frame, pd.DataFrame) or list(frame.columns) != columns:
        raise ValueError(f"{name} does not have the required columns")
    for column in timestamp_columns:
        if str(frame[column].dtype) != "datetime64[ns, UTC]":
            raise ValueError(f"{name}.{column} must use datetime64[ns, UTC]")


def _isoformat_z(value: pd.Timestamp) -> str:
    return value.isoformat().replace("+00:00", "Z")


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
    destination.parent.mkdir(parents=True, exist_ok=True)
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("start_year", type=int, nargs="?", default=FIRST_SEASON)
    parser.add_argument("end_year", type=int, nargs="?", default=LAST_SEASON)
    parser.add_argument("--round", dest="only_round", type=int)
    parser.add_argument("--output-dir", type=Path, default=Path("data/timing"))
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--max-retries", type=int, default=3)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    downloader = OpenF1TimingDownloader(
        args.output_dir, timeout=args.timeout, max_retries=args.max_retries
    )
    report = downloader.download(args.start_year, args.end_year, args.only_round)
    print(
        json.dumps(
            {
                "downloaded_races": report["downloaded_races"],
                "failed_races": report["failed_races"],
                "report": str(downloader.output_dir / "download_report.json"),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
