from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from slipstream.backtests.finishing_order import _grid_baseline
from slipstream.models.finishing_order import (
    FEATURE_NAMES,
    FinishingOrderModel,
    Race,
    RaceExample,
    build_examples,
)


def _race(season: int, round_number: int, actual: list[float]) -> Race:
    pre_race = pd.DataFrame(
        {
            "driver_id": ["driver_a", "driver_b"],
            "driver_code": ["AAA", "BBB"],
            "team_id": ["team_a", "team_b"],
            "team_name": ["Team A", "Team B"],
            "grid_position": [1, 2],
            "qualifying_position": [1, 2],
            "q1_time": pd.to_timedelta([80.0, 80.5], unit="s"),
            "q2_time": pd.to_timedelta([79.5, 80.0], unit="s"),
            "q3_time": pd.to_timedelta([79.0, 79.5], unit="s"),
        }
    )
    return Race(
        season,
        round_number,
        "Test Grand Prix",
        pre_race,
        pd.Series(actual, name="actual_finish"),
    )


def test_walk_forward_history_uses_earlier_races_but_never_current_results() -> None:
    training = [_race(2024, 1, [1, 2]), _race(2024, 2, [2, 1])]
    _, history = build_examples(training, update_history=True, recent_window=2)
    test = [_race(2025, 1, [2, 1]), _race(2025, 2, [1, 2])]

    examples, _ = build_examples(
        test,
        history,
        update_history=True,
        recent_window=2,
    )

    first = examples[0].features["driver_recent_finish"].to_numpy()
    second = examples[1].features["driver_recent_finish"].to_numpy()
    assert first[0] == 6.6
    assert second[0] == 6.8
    assert "finish_position" not in test[0].pre_race.columns


def _example(actual: list[float] | None = None) -> RaceExample:
    features = pd.DataFrame(0.0, index=range(4), columns=FEATURE_NAMES)
    features["qualifying_gap_seconds"] = [0.0, 0.5, 1.0, 1.5]
    drivers = pd.DataFrame(
        {
            "driver_id": ["a", "b", "c", "d"],
            "driver_code": ["AAA", "BBB", "CCC", "DDD"],
            "team_id": ["one", "two", "three", "four"],
            "team_name": ["One", "Two", "Three", "Four"],
            "grid_position": [1, 2, 3, 4],
            "qualifying_position": [1, 2, 3, 4],
            "effective_grid_position": [1.0, 2.0, 3.0, 4.0],
            "grid_anchor_score": -np.log([1.0, 2.0, 3.0, 4.0]),
        }
    )
    return RaceExample(
        2025,
        1,
        "Test Grand Prix",
        drivers,
        features,
        np.asarray(actual if actual is not None else [1, 2, 3, 4], dtype=float),
    )


def test_zero_adjustment_reproduces_grid_and_probabilities_are_coherent() -> None:
    weights = np.zeros(len(FEATURE_NAMES))
    model = FinishingOrderModel(
        FEATURE_NAMES,
        np.zeros(len(FEATURE_NAMES)),
        np.zeros(len(FEATURE_NAMES)),
        np.ones(len(FEATURE_NAMES)),
        weights,
        (2018, 2024),
        recent_window=5,
        l2=1.0,
    )

    prediction = model.predict(_example(actual=[4, 3, 2, 1]), samples=2000, seed=42)

    np.testing.assert_allclose(prediction.position_probabilities.sum(axis=1), 1.0)
    np.testing.assert_allclose(prediction.position_probabilities.sum(axis=0), 1.0)
    assert prediction.table["predicted_position"].tolist() == [1, 2, 3, 4]


def test_fit_learns_that_larger_qualifying_gap_is_slower() -> None:
    model = FinishingOrderModel.fit([_example() for _ in range(5)], l2=0.1)

    assert model.weights[FEATURE_NAMES.index("qualifying_gap_seconds")] < 0
    prediction = model.predict(_example(), samples=500, seed=7)
    assert prediction.table.iloc[0]["predicted_position"] == 1


def test_pit_lane_start_is_behind_numbered_grid() -> None:
    race = _race(2025, 1, [1, 2])
    expanded = pd.concat([race.pre_race.iloc[:1], race.pre_race], ignore_index=True)
    expanded["driver_id"] = ["driver_c", "driver_a", "driver_b"]
    expanded["driver_code"] = ["CCC", "AAA", "BBB"]
    expanded["team_id"] = ["team_c", "team_a", "team_b"]
    expanded["grid_position"] = [1, 0, 2]
    expanded["qualifying_position"] = [2, 1, 3]
    race = Race(2025, 1, "Test Grand Prix", expanded, pd.Series([1.0, 3.0, 2.0]))

    examples, _ = build_examples([race], update_history=False)

    assert examples[0].drivers["effective_grid_position"].tolist() == [1.0, 3.0, 2.0]
    assert _grid_baseline(examples[0]).tolist() == [1, 3, 2]


@pytest.mark.parametrize("dtype", ["object", "datetime64[ns]"])
def test_empty_qualifying_times_are_missing_durations(dtype: str) -> None:
    race = _race(2025, 1, [1, 2])
    for column in ("q1_time", "q2_time", "q3_time"):
        race.pre_race[column] = pd.Series([pd.NaT, pd.NaT], dtype=dtype)

    examples, _ = build_examples([race], update_history=False)

    assert examples[0].features["qualifying_time_missing"].tolist() == [1.0, 1.0]
    assert examples[0].features["qualifying_gap_seconds"].isna().all()


def test_saved_model_preserves_anchor_and_selected_settings(tmp_path: Path) -> None:
    model = FinishingOrderModel.fit(
        [_example() for _ in range(3)],
        recent_window=10,
        l2=10.0,
    )
    destination = tmp_path / "model.json"
    model.save(destination)

    restored = FinishingOrderModel.load(destination)

    assert restored.recent_window == 10
    assert restored.l2 == 10.0
    expected = model.predict(_example(), samples=200, seed=11)
    actual = restored.predict(_example(), samples=200, seed=11)
    pd.testing.assert_frame_equal(expected.table, actual.table)
    pd.testing.assert_frame_equal(expected.position_probabilities, actual.position_probabilities)
