from __future__ import annotations

import json
import urllib.error
import urllib.parse
from dataclasses import fields
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from slipstream.data.openf1_timing import (
    JOLPICA_SESSIONS_URL,
    OPENF1_BASE_URL,
    DataContractError,
    OpenF1TimingDownloader,
    TimingRace,
    download_rounds,
)


class FakeResponse:
    def __init__(self, payload: Any) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self) -> bytes:
        return self._body


class FakeTransport:
    def __init__(self, routes: dict[str, Any]) -> None:
        self.routes = routes
        self.urls: list[str] = []

    def __call__(self, request: urllib.request.Request, timeout: float) -> FakeResponse:
        del timeout
        self.urls.append(request.full_url)
        if request.full_url not in self.routes:
            raise AssertionError(f"Unexpected request: {request.full_url}")
        return FakeResponse(self.routes[request.full_url])


def _url(base: str, **params: object) -> str:
    return f"{base}?{urllib.parse.urlencode(params)}"


def _session(date_end: str = "2024-03-02T18:00:00+00:00") -> dict[str, Any]:
    return {
        "session_key": 9472,
        "session_name": "Race",
        "meeting_name": "Bahrain Grand Prix",
        "location": "Sakhir",
        "date_start": "2024-03-02T15:00:00+00:00",
        "date_end": date_end,
        "gmt_offset": "+03:00",
        "is_cancelled": False,
    }


def _jolpica(scheduled_laps: int) -> dict[str, Any]:
    return {
        "metadata": {"source": "synthetic"},
        "data": [
            {
                "round": {"number": 1},
                "scheduled_laps": scheduled_laps,
                "is_cancelled": False,
                "timestamp": "2024-03-02T15:00:00Z",
            }
        ],
    }


def _routes(
    *,
    session: dict[str, Any] | None = None,
    jolpica: dict[str, Any] | None = None,
    laps: list[dict[str, Any]],
    positions: list[dict[str, Any]],
    race_control: list[dict[str, Any]],
    session_result: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    selected = _session() if session is None else session
    routes = {
        _url(OPENF1_BASE_URL + "/sessions", year=2024, session_name="Race"): [selected],
        _url(JOLPICA_SESSIONS_URL, year=2024, session_type="R"): (
            _jolpica(57) if jolpica is None else jolpica
        ),
        _url(OPENF1_BASE_URL + "/laps", session_key=9472): laps,
        _url(OPENF1_BASE_URL + "/position", session_key=9472): positions,
        _url(OPENF1_BASE_URL + "/race_control", session_key=9472): race_control,
    }
    if session_result is not None:
        routes[_url(OPENF1_BASE_URL + "/session_result", session_key=9472)] = session_result
    return routes


def test_race_uses_jolpica_distance_and_race_control_times(tmp_path: Path) -> None:
    laps = [
        {
            "driver_number": 1,
            "lap_number": 2,
            "date_start": "2024-03-02T15:05:12.341000+00:00",
            "lap_duration": 95.25,
            "is_pit_out_lap": False,
        },
        {
            "driver_number": 44,
            "lap_number": 1,
            "date_start": "2024-03-02T15:03:42.841000+00:00",
            "lap_duration": None,
            "is_pit_out_lap": True,
        },
        {
            "driver_number": 1,
            "lap_number": 1,
            "date_start": "2024-03-02T15:03:42.341000+00:00",
            "lap_duration": 90.0,
            "is_pit_out_lap": False,
        },
        {
            "driver_number": 1,
            "lap_number": 1,
            "date_start": "2024-03-02T15:03:42.341000+00:00",
            "lap_duration": 90.0,
            "is_pit_out_lap": False,
        },
    ]
    positions = [
        {"driver_number": 44, "position": 2, "date": "2024-03-02T15:04:00Z"},
        {"driver_number": 1, "position": 1, "date": "2024-03-02T15:04:00Z"},
        {"driver_number": 1, "position": 2, "date": "2024-03-02T15:03:50Z"},
    ]
    race_control = [
        {
            "date": "2024-03-02T16:35:26+00:00",
            "lap_number": 57,
            "category": "Flag",
            "flag": "CHEQUERED",
            "scope": "Track",
            "message": "CHEQUERED FLAG",
        },
        {
            "date": "2024-03-02T15:03:42.341000+00:00",
            "lap_number": None,
            "category": "SessionStatus",
            "flag": None,
            "scope": None,
            "message": "SESSION STARTED",
        },
        {
            "date": "2024-03-02T16:35:26+00:00",
            "lap_number": 57,
            "category": "Flag",
            "flag": "CHEQUERED",
            "scope": "Track",
            "message": "CHEQUERED FLAG",
        },
    ]
    transport = FakeTransport(
        _routes(laps=laps, positions=positions, race_control=race_control)
    )
    downloader = OpenF1TimingDownloader(tmp_path / "timing", opener=transport)

    race = downloader.load_round(2024, 1)

    assert race.session_key == 9472
    assert race.scheduled_laps == 57
    assert race.laps["lap_number"].max() == 2  # Never infer distance from winner laps.
    assert race.scheduled_start == pd.Timestamp("2024-03-02T15:00:00Z")
    assert race.actual_start == pd.Timestamp("2024-03-02T15:03:42.341Z")
    assert race.actual_finish == pd.Timestamp("2024-03-02T16:35:26Z")
    assert race.actual_finish != pd.Timestamp("2024-03-02T18:00:00Z")
    assert race.laps[["driver_number", "lap_number"]].values.tolist() == [
        [1, 1],
        [1, 2],
        [44, 1],
    ]
    assert len(race.laps) == 3
    assert len(race.race_control) == 2
    assert str(race.laps["lap_start"].dtype) == "datetime64[ns, UTC]"
    assert str(race.laps["lap_duration"].dtype) == "float64"
    assert str(race.laps["is_pit_out_lap"].dtype) == "boolean"
    assert str(race.race_control["lap_number"].dtype) == "Int64"
    assert race.race_control["lap_number"].isna().sum() == 1

    saved = race.save(tmp_path / "race")
    event = json.loads((saved / "event.json").read_text(encoding="utf-8"))
    assert event["scheduled_laps_source"] == "Jolpica"
    assert event["actual_start_source"] == "race_control_session_started"
    assert event["actual_finish_source"] == "race_control_chequered"
    assert {path.name for path in saved.iterdir()} == {
        "event.json",
        "laps.parquet",
        "positions.parquet",
        "race_control.parquet",
    }

    loaded = TimingRace.load(saved)
    scalar_fields = [field.name for field in fields(TimingRace) if field.name not in {
        "laps", "positions", "race_control"
    }]
    assert [getattr(loaded, name) for name in scalar_fields] == [
        getattr(race, name) for name in scalar_fields
    ]
    pd.testing.assert_frame_equal(loaded.laps, race.laps)
    pd.testing.assert_frame_equal(loaded.positions, race.positions)
    pd.testing.assert_frame_equal(loaded.race_control, race.race_control)


def test_start_and_finish_fallbacks_ignore_date_end(tmp_path: Path) -> None:
    laps = [
        {
            "driver_number": 2,
            "lap_number": 1,
            "date_start": "2024-03-02T15:00:05Z",
            "lap_duration": 90.0,
        },
        {
            "driver_number": 1,
            "lap_number": 1,
            "date_start": "2024-03-02T15:00:04Z",
            "lap_duration": 90.0,
        },
        {
            "driver_number": 2,
            "lap_number": 2,
            "date_start": "2024-03-02T15:01:35Z",
            "lap_duration": 100.0,
        },
        {
            "driver_number": 1,
            "lap_number": 2,
            "date_start": "2024-03-02T15:01:34Z",
            "lap_duration": 92.5,
        },
    ]
    positions = []  # Chequered fallback must not depend on a final leader record.
    race_control = [
        {
            "date": "2024-03-02T15:01:10Z",
            "category": "Other",
            "flag": None,
            "scope": "Driver",
            "message": "TRACK LIMITS",
        }
    ]
    downloader = OpenF1TimingDownloader(
        tmp_path,
        opener=FakeTransport(
            _routes(
                jolpica=_jolpica(2),
                laps=laps,
                positions=positions,
                race_control=race_control,
            )
        ),
    )

    race = downloader.load_round(2024, 1)

    assert race.actual_start == pd.Timestamp("2024-03-02T15:00:04Z")
    # The leader's lap ends at 15:03:06.5; the other driver's ends at 15:03:15.
    assert race.actual_finish == pd.Timestamp("2024-03-02T15:03:06.500Z")
    assert race.actual_finish != pd.Timestamp(_session()["date_end"])
    saved = race.save(tmp_path / "fallback")
    event = json.loads((saved / "event.json").read_text(encoding="utf-8"))
    assert event["actual_start_source"] == "earliest_lap_1_fallback"
    assert event["actual_finish_source"] == "leader_final_lap_fallback"


def test_official_result_fallback_repairs_conflicting_schedule(tmp_path: Path) -> None:
    started = "2024-03-02T15:03:42.341000+00:00"
    downloader = OpenF1TimingDownloader(
        tmp_path,
        opener=FakeTransport(
            _routes(
                jolpica=_jolpica(3),
                laps=[
                    {
                        "driver_number": 1,
                        "lap_number": 1,
                        "date_start": started,
                        "lap_duration": 90.0,
                    }
                ],
                positions=[],
                race_control=[
                    {
                        "date": started,
                        "category": "SessionStatus",
                        "message": "SESSION STARTED",
                    }
                ],
                session_result=[
                    {"position": 1, "duration": 100.0, "number_of_laps": 2}
                ],
            )
        ),
    )

    race = downloader.load_round(2024, 1)

    assert race.scheduled_laps == 2
    assert race.scheduled_laps_source == "OpenF1 session_result (Jolpica mismatch)"
    assert race.actual_finish == pd.Timestamp("2024-03-02T15:05:22.341Z")
    assert race.actual_finish_source == "openf1_session_result_duration"
    saved = race.save(tmp_path / "official-result")
    loaded = TimingRace.load(saved)
    assert loaded.scheduled_laps == 2
    assert loaded.actual_finish_source == "openf1_session_result_duration"


def test_finish_never_falls_back_to_session_date_end(tmp_path: Path) -> None:
    laps = [
        {
            "driver_number": 1,
            "lap_number": 1,
            "date_start": "2024-03-02T15:00:04Z",
            "lap_duration": 90.0,
        }
    ]
    positions = [
        {"driver_number": 1, "position": 1, "date": "2024-03-02T15:02:00Z"}
    ]
    downloader = OpenF1TimingDownloader(
        tmp_path,
        opener=FakeTransport(
            _routes(
                jolpica=_jolpica(2),
                laps=laps,
                positions=positions,
                race_control=[],
                session_result=[],
            )
        ),
    )

    with pytest.raises(DataContractError, match="No chequered"):
        downloader.load_round(2024, 1)


def test_schedule_filters_cancellations_and_sorts_rounds(tmp_path: Path) -> None:
    later = {
        **_session(),
        "session_key": 9500,
        "meeting_name": "Saudi Arabian Grand Prix",
        "date_start": "2024-03-09T17:00:00+00:00",
    }
    cancelled = {
        **_session(),
        "session_key": 9000,
        "date_start": "2024-02-01T15:00:00+00:00",
        "is_cancelled": True,
    }
    jolpica = _jolpica(57)
    jolpica["data"].append(
        {
            "round": {"number": 2},
            "scheduled_laps": 50,
            "is_cancelled": False,
            "timestamp": "2024-03-09T17:00:00Z",
        }
    )
    transport = FakeTransport(
        {
            _url(OPENF1_BASE_URL + "/sessions", year=2024, session_name="Race"): [
                later,
                cancelled,
                _session(),
            ],
            _url(JOLPICA_SESSIONS_URL, year=2024, session_type="R"): jolpica,
        }
    )
    downloader = OpenF1TimingDownloader(tmp_path, opener=transport)

    schedule = downloader.schedule(2024)

    assert schedule["round"].tolist() == [1, 2]
    assert schedule["session_key"].tolist() == [9472, 9500]
    assert schedule["scheduled_laps"].tolist() == [57, 50]


def test_http_429_honors_retry_after_and_retries(tmp_path: Path) -> None:
    url = "https://example.test/timing"
    error = urllib.error.HTTPError(
        url, 429, "Too Many Requests", {"Retry-After": "2"}, None
    )

    class RetryTransport:
        def __init__(self) -> None:
            self.calls = 0

        def __call__(self, request: urllib.request.Request, timeout: float) -> FakeResponse:
            del request, timeout
            self.calls += 1
            if self.calls == 1:
                raise error
            return FakeResponse({"ok": True})

    delays: list[float] = []
    transport = RetryTransport()
    downloader = OpenF1TimingDownloader(
        tmp_path, max_retries=1, opener=transport, sleep=delays.append
    )

    assert downloader._get_json(url) == {"ok": True}
    assert transport.calls == 2
    assert delays == [2.0]


def test_batch_report_records_coverage_and_continues(tmp_path: Path) -> None:
    class BatchDownloader:
        def __init__(self, output_dir: Path) -> None:
            self.output_dir = output_dir
            self.attempted: list[int] = []

        def schedule(self, year: int) -> pd.DataFrame:
            assert year == 2024
            return pd.DataFrame(
                [
                    {"round": 1, "event_name": "First"},
                    {"round": 2, "event_name": "Second"},
                ]
            )

        def fetch_round(self, year: int, round_number: int) -> dict[str, Any]:
            assert year == 2024
            self.attempted.append(round_number)
            if round_number == 2:
                raise RuntimeError("synthetic failure")
            return {
                "year": year,
                "round": round_number,
                "event_name": "First",
                "field_coverage": {field.name: True for field in fields(TimingRace)},
            }

    downloader = BatchDownloader(tmp_path)
    report = download_rounds(downloader, 2024, 2024)  # type: ignore[arg-type]

    assert downloader.attempted == [1, 2]
    assert report["downloaded_races"] == 1
    assert report["failed_races"] == 1
    assert [race["status"] for race in report["races"]] == ["downloaded", "failed"]
    assert report["races"][1]["error"] == "synthetic failure"
    assert report["field_coverage"]["scheduled_laps"] == {
        "present": 1,
        "total": 1,
        "fraction": 1.0,
    }
    on_disk = json.loads((tmp_path / "download_report.json").read_text(encoding="utf-8"))
    assert on_disk == report
