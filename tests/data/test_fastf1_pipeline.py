from __future__ import annotations

import json
from pathlib import Path

import fastf1
import pandas as pd
import pytest

import slipstream.data.fastf1_pipeline as pipeline_module
from slipstream.data.fastf1_pipeline import DataContractError, FastF1Pipeline, download_rounds


class FakeResponse:
    def __init__(self, pages: list[pd.DataFrame]) -> None:
        self.pages = pages
        self.page_index = 0
        self.total_results = sum(len(page) for page in pages)
        self.content = [pages[0]] if pages else []

    @property
    def is_complete(self) -> bool:
        return self.page_index == len(self.pages) - 1

    def get_next_result_page(self) -> FakeResponse:
        self.page_index += 1
        self.content = [self.pages[self.page_index]]
        return self


class FakeErgast:
    def __init__(self, race_results: pd.DataFrame, paginate_laps: bool = False) -> None:
        self.race_results = race_results
        self.paginate_laps = paginate_laps

    def get_qualifying_results(self, *args: object, **kwargs: object) -> FakeResponse:
        return FakeResponse([_qualifying_results()])

    def get_race_results(self, *args: object, **kwargs: object) -> FakeResponse:
        return FakeResponse([self.race_results])

    def get_lap_times(self, *args: object, **kwargs: object) -> FakeResponse:
        laps = _laps()
        pages = [laps.iloc[:1], laps.iloc[1:]] if self.paginate_laps else [laps]
        return FakeResponse(pages)

    def get_pit_stops(self, *args: object, **kwargs: object) -> FakeResponse:
        return FakeResponse([_pit_stops()])


def _schedule() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "RoundNumber": [1],
            "EventName": ["Test Grand Prix"],
            "OfficialEventName": ["Formula 1 Test Grand Prix 2025"],
            "Country": ["Testland"],
            "Location": ["Test Circuit"],
            "EventDate": [pd.Timestamp("2025-03-16T05:00:00Z")],
            "EventFormat": ["conventional"],
        }
    )


def _drivers() -> dict[str, list[object]]:
    return {
        "driverId": ["max_verstappen", "norris"],
        "driverNumber": [1, 1],
        "driverCode": ["VER", "NOR"],
        "constructorId": ["red_bull", "mclaren"],
        "constructorName": ["Red Bull Racing", "McLaren"],
        "givenName": ["Max", "Lando"],
        "familyName": ["Verstappen", "Norris"],
    }


def _qualifying_results() -> pd.DataFrame:
    return pd.DataFrame(
        {
            **_drivers(),
            "position": [1, 2],
            "Q1": pd.to_timedelta([82.0, 82.2], unit="s"),
            "Q2": pd.to_timedelta([81.5, 81.7], unit="s"),
            "Q3": pd.to_timedelta([81.0, 81.3], unit="s"),
        }
    )


def _race_results() -> pd.DataFrame:
    return pd.DataFrame(
        {
            **_drivers(),
            "position": [2, 1],
            "positionText": ["2", "1"],
            "grid": [1, 2],
            "points": [18.0, 25.0],
            "status": ["Finished", "Finished"],
            "totalRaceTime": pd.to_timedelta([5402.0, 5400.0], unit="s"),
            "laps": [58, 58],
        }
    )


def _laps() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "number": [1, 1],
            "driverId": ["max_verstappen", "norris"],
            "position": [2, 1],
            "time": pd.to_timedelta([90.0, 89.5], unit="s"),
        }
    )


def _pit_stops() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "driverId": ["norris"],
            "stop": [1],
            "lap": [20],
            "duration": pd.to_timedelta([25.0], unit="s"),
        }
    )


def _patch_source(
    monkeypatch: pytest.MonkeyPatch,
    race_results: pd.DataFrame | None = None,
    paginate_laps: bool = False,
) -> None:
    source = FakeErgast(
        _race_results() if race_results is None else race_results,
        paginate_laps=paginate_laps,
    )
    monkeypatch.setattr(pipeline_module, "Ergast", lambda: source)
    monkeypatch.setattr(
        fastf1,
        "get_event_schedule",
        lambda year, include_testing: _schedule(),
    )


def test_grid_file_cannot_leak_race_outcomes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_source(monkeypatch)
    pipeline = FastF1Pipeline(tmp_path / "cache", tmp_path / "output")

    summary = pipeline.fetch_round(2025, 1)
    saved = Path(summary["output"])

    grid = pd.read_parquet(saved / "grid.parquet")
    results = pd.read_parquet(saved / "race_results.parquet")
    forbidden = {"finish_position", "points", "finish_status", "race_time", "completed_laps"}
    assert forbidden.isdisjoint(grid.columns)
    assert "driver_number" not in grid.columns
    assert grid["grid_position"].tolist() == [1, 2]
    assert results["finish_position"].tolist() == [2, 1]
    assert len(pd.read_parquet(saved / "laps.parquet")) == 2
    assert len(pd.read_parquet(saved / "pit_stops.parquet")) == 1
    assert json.loads((saved / "event.json").read_text())["season"] == 2025


def test_lap_download_follows_every_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_source(monkeypatch, paginate_laps=True)
    pipeline = FastF1Pipeline(tmp_path / "cache", tmp_path / "output")

    dataset = pipeline.load_round(2025, 1)

    assert len(dataset.laps) == 2
    assert dataset.laps["driver_id"].tolist() == ["max_verstappen", "norris"]


def test_schedule_excludes_testing_and_enforces_supported_years(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_source(monkeypatch)
    monkeypatch.setattr(
        fastf1,
        "get_event_schedule",
        lambda year, include_testing: pd.DataFrame({"RoundNumber": [0, 1, 2]}),
    )
    pipeline = FastF1Pipeline(tmp_path / "cache", tmp_path / "output")

    assert pipeline.schedule(2025)["RoundNumber"].tolist() == [1, 2]
    with pytest.raises(ValueError, match="outside the supported"):
        pipeline.schedule(2017)
    with pytest.raises(ValueError, match="outside the supported"):
        pipeline.schedule(2027)


def test_empty_race_results_are_not_saved_as_completed_races(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_source(monkeypatch, race_results=_race_results().iloc[0:0])
    pipeline = FastF1Pipeline(tmp_path / "cache", tmp_path / "output")

    with pytest.raises(DataContractError, match="No race results"):
        pipeline.load_round(2025, 1)


def test_batch_download_records_failure_and_continues(capsys: pytest.CaptureFixture[str]) -> None:
    class BatchPipeline:
        def schedule(self, year: int) -> pd.DataFrame:
            return pd.DataFrame(
                {
                    "RoundNumber": [1, 2, 3],
                    "EventName": ["First", "Second", "Third"],
                }
            )

        def fetch_round(self, year: int, round_number: int) -> dict[str, object]:
            if round_number == 2:
                raise DataContractError("missing source data")
            return {"season": year, "round": round_number, "event": f"Race {round_number}"}

    report = download_rounds(BatchPipeline(), 2025, 2025)

    assert report["downloaded_races"] == 2
    assert report["failed_races"] == 1
    assert [race["round"] for race in report["races"] if race["status"] == "downloaded"] == [1, 3]
    assert report["races"][1]["error"] == "missing source data"
    assert len(capsys.readouterr().out.splitlines()) == 3
