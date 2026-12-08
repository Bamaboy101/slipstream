from __future__ import annotations

from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pytest

from slipstream.data.fastf1_pipeline import DataContractError, FastF1Pipeline, RaceDataset
from slipstream.data.jolpica_dump import DumpFastF1Pipeline, JolpicaDump


def _tables() -> dict[str, pd.DataFrame]:
    return {
        "season": pd.DataFrame({"id": [1], "year": [2025]}),
        "round": pd.DataFrame(
            {
                "id": [1],
                "season_id": [1],
                "circuit_id": [1],
                "number": [1],
                "name": ["Test Grand Prix"],
            }
        ),
        "circuit": pd.DataFrame(
            {
                "id": [1],
                "country": ["Testland"],
                "locality": ["Testville"],
                "name": ["Test Circuit"],
            }
        ),
        "session": pd.DataFrame(
            {
                "id": [1, 2, 3, 4],
                "round_id": [1, 1, 1, 1],
                "type": ["Q1", "Q2", "Q3", "R"],
                "timestamp": [None, None, None, "2025-03-16 04:00:00+00:00"],
                "is_cancelled": [False, False, False, False],
            }
        ),
        "roundentry": pd.DataFrame(
            {"id": [1, 2], "round_id": [1, 1], "team_driver_id": [1, 2]}
        ),
        "teamdriver": pd.DataFrame(
            {
                "id": [1, 2],
                "driver_id": [1, 2],
                "team_id": [1, 2],
                "season_id": [1, 1],
            }
        ),
        "driver": pd.DataFrame(
            {
                "id": [1, 2],
                "reference": ["driver_a", "driver_b"],
                "abbreviation": ["DRA", "DRB"],
                "forename": ["Alice", "Bob"],
                "surname": ["Alpha", "Beta"],
            }
        ),
        "team": pd.DataFrame(
            {
                "id": [1, 2],
                "reference": ["team_a", "team_b"],
                "name": ["Team A", "Team B"],
            }
        ),
        "sessionentry": pd.DataFrame(
            {
                "id": [1, 2, 3, 4, 5, 7, 8],
                "round_entry_id": [1, 2, 1, 2, 1, 1, 2],
                "session_id": [1, 1, 2, 2, 3, 4, 4],
                "position": [1, 2, 2, 4, 3, 2, 1],
                "grid": [None, None, None, None, None, 1, 2],
                "points": [None, None, None, None, None, 18, 25],
                "laps_completed": [None, None, None, None, None, 1, 1],
                "detail": [None, None, None, None, None, "Finished", "Finished"],
                "time": [None, None, None, None, None, "00:01:40.000", "00:01:39.000"],
                "is_classified": [True] * 7,
            }
        ),
        "lap": pd.DataFrame(
            {
                "id": [1, 2, 3, 4, 5, 6, 7, 8, 9],
                "session_entry_id": [1, 1, 1, 2, 3, 4, 5, 7, 8],
                "number": [1, 2, 3, 1, 1, 1, 1, 1, 1],
                "position": [1, 1, 1, 2, 2, 4, 3, 2, 1],
                "time": [
                    "00:01:31.000",
                    "00:01:30.500",
                    "00:01:20.000",
                    "00:01:32.000",
                    "00:01:29.500",
                    "00:01:30.000",
                    "00:01:28.250",
                    "00:01:35.000",
                    "00:01:34.000",
                ],
                "is_deleted": [False, False, True, False, False, False, False, False, False],
            }
        ),
        "pitstop": pd.DataFrame(
            {
                "id": [1],
                "session_entry_id": [7],
                "lap_id": [8],
                "number": [1],
                "duration": ["00:00:23.456"],
            }
        ),
    }


def _write_archive(path: Path, tables: dict[str, pd.DataFrame]) -> Path:
    with ZipFile(path, "w") as archive:
        for name, frame in tables.items():
            archive.writestr(f"formula_one_{name}.csv", frame.to_csv(index=False))
    return path


def test_load_round_derives_qualifying_and_keeps_grid_separate(tmp_path: Path) -> None:
    archive = _write_archive(tmp_path / "dump.zip", _tables())

    dataset = JolpicaDump(archive).load_round(2025, 1)

    assert len(dataset.qualifying) == 2
    assert len(dataset.grid) == 2
    assert len(dataset.results) == 2
    assert dataset.results["finish_position"].tolist() == [2, 1]
    assert dataset.results["finish_position"].is_unique

    qualifying = dataset.qualifying.set_index("driver_id")
    assert qualifying.loc["driver_a", "qualifying_position"] == 3
    assert qualifying.loc["driver_b", "qualifying_position"] == 4
    assert qualifying.loc["driver_a", "q1_time"] == pd.Timedelta(seconds=90.5)
    assert qualifying.loc["driver_a", "q2_time"] == pd.Timedelta(seconds=89.5)
    assert qualifying.loc["driver_a", "q3_time"] == pd.Timedelta(seconds=88.25)
    assert qualifying.loc["driver_b", "q1_time"] == pd.Timedelta(seconds=92)
    assert qualifying.loc["driver_b", "q2_time"] == pd.Timedelta(seconds=90)
    assert pd.isna(qualifying.loc["driver_b", "q3_time"])

    grid = dataset.grid.set_index("driver_id")
    results = dataset.results.set_index("driver_id")
    assert grid.loc["driver_a", "grid_position"] == 1
    assert results.loc["driver_a", "grid_position"] == 1
    assert results.loc["driver_a", "finish_position"] == 2
    assert results.loc["driver_a", "points"] == 18
    assert results.loc["driver_a", "race_time"] == pd.Timedelta(seconds=100)
    assert "finish_position" not in dataset.grid.columns
    assert "points" not in dataset.grid.columns
    assert dataset.event["event_format"] == "conventional"
    assert dataset.event["event_date"] == "2025-03-16T04:00:00+00:00"

    assert len(dataset.laps) == 2
    assert dataset.laps["lap_time"].tolist() == [
        pd.Timedelta(seconds=95),
        pd.Timedelta(seconds=94),
    ]
    assert len(dataset.pit_stops) == 1
    assert dataset.pit_stops.loc[0, "driver_id"] == "driver_a"
    assert dataset.pit_stops.loc[0, "lap_number"] == 1
    assert dataset.pit_stops.loc[0, "pit_stop_duration"] == pd.Timedelta(seconds=23.456)
    assert "car_number" not in dataset.results.columns

    saved = dataset.save(tmp_path / "saved")
    assert isinstance(dataset, RaceDataset)
    pd.testing.assert_frame_equal(pd.read_parquet(saved / "grid.parquet"), dataset.grid)
    pd.testing.assert_frame_equal(
        pd.read_parquet(saved / "qualifying.parquet"), dataset.qualifying
    )


def test_incomplete_round_raises_instead_of_fabricating_data(tmp_path: Path) -> None:
    tables = _tables()
    tables["lap"] = tables["lap"].loc[tables["lap"]["session_entry_id"] < 7].copy()
    archive = _write_archive(tmp_path / "incomplete.zip", tables)

    with pytest.raises(DataContractError, match="no race laps"):
        JolpicaDump(archive).load_round(2025, 1)


def test_pipeline_falls_back_for_absent_and_incomplete_rounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tables = _tables()
    tables["lap"] = tables["lap"].loc[tables["lap"]["session_entry_id"] < 7].copy()
    archive = _write_archive(tmp_path / "dump.zip", tables)
    fallback = object()
    calls: list[tuple[int, int]] = []

    def fake_init(self: FastF1Pipeline, cache_dir: Path, output_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.output_dir = output_dir

    def fake_load(self: FastF1Pipeline, year: int, round_number: int) -> object:
        calls.append((year, round_number))
        return fallback

    monkeypatch.setattr(FastF1Pipeline, "__init__", fake_init)
    monkeypatch.setattr(FastF1Pipeline, "load_round", fake_load)
    pipeline = DumpFastF1Pipeline(tmp_path / "cache", tmp_path / "output", archive)

    assert pipeline.load_round(2025, 1) is fallback
    assert pipeline.load_round(2025, 2) is fallback
    assert calls == [(2025, 1), (2025, 2)]


def test_pipeline_uses_complete_dump_without_calling_fastf1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = _write_archive(tmp_path / "dump.zip", _tables())

    def fake_init(self: FastF1Pipeline, cache_dir: Path, output_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.output_dir = output_dir

    monkeypatch.setattr(FastF1Pipeline, "__init__", fake_init)
    monkeypatch.setattr(
        FastF1Pipeline,
        "load_round",
        lambda *args: pytest.fail("FastF1 should not be called for a complete dump round"),
    )
    pipeline = DumpFastF1Pipeline(tmp_path / "cache", tmp_path / "output", archive)

    assert len(pipeline.load_round(2025, 1).grid) == 2


def test_unused_reserve_and_race_only_starter_are_supported(tmp_path: Path) -> None:
    tables = _tables()
    tables["roundentry"] = pd.concat(
        [
            tables["roundentry"],
            pd.DataFrame(
                {"id": [3, 4], "round_id": [1, 1], "team_driver_id": [3, 4]}
            ),
        ],
        ignore_index=True,
    )
    tables["teamdriver"] = pd.concat(
        [
            tables["teamdriver"],
            pd.DataFrame(
                {
                    "id": [3, 4],
                    "driver_id": [3, 4],
                    "team_id": [3, 1],
                    "season_id": [1, 1],
                }
            ),
        ],
        ignore_index=True,
    )
    tables["driver"] = pd.concat(
        [
            tables["driver"],
            pd.DataFrame(
                {
                    "id": [3, 4],
                    "reference": ["driver_c", "reserve"],
                    "abbreviation": ["DRC", None],
                    "forename": ["Chris", "Riley"],
                    "surname": ["Charlie", "Reserve"],
                }
            ),
        ],
        ignore_index=True,
    )
    tables["team"] = pd.concat(
        [
            tables["team"],
            pd.DataFrame({"id": [3], "reference": ["team_c"], "name": ["Team C"]}),
        ],
        ignore_index=True,
    )
    tables["sessionentry"] = pd.concat(
        [
            tables["sessionentry"],
            pd.DataFrame(
                {
                    "id": [9],
                    "round_entry_id": [3],
                    "session_id": [4],
                    "position": [3],
                    "grid": [3],
                    "points": [15],
                    "laps_completed": [1],
                    "detail": ["Finished"],
                    "time": ["00:01:41.000"],
                    "is_classified": [True],
                }
            ),
        ],
        ignore_index=True,
    )
    tables["lap"] = pd.concat(
        [
            tables["lap"],
            pd.DataFrame(
                {
                    "id": [10],
                    "session_entry_id": [9],
                    "number": [1],
                    "position": [3],
                    "time": ["00:01:36.000"],
                    "is_deleted": [False],
                }
            ),
        ],
        ignore_index=True,
    )
    archive = _write_archive(tmp_path / "edge-cases.zip", tables)

    dataset = JolpicaDump(archive).load_round(2025, 1)

    assert len(dataset.grid) == 3
    assert len(dataset.qualifying) == 2
    assert len(dataset.results) == 3
    assert dataset.results["finish_position"].tolist() == [2, 1, 3]
    assert "driver_c" in set(dataset.grid["driver_id"])
    assert "reserve" not in set(dataset.grid["driver_id"])
