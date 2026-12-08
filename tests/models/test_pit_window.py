from __future__ import annotations

from pathlib import Path

import pandas as pd

from slipstream.backtests.pit_window import evaluate
from slipstream.models.pit_window import (
    PitHistory,
    PitRace,
    PitWindowPredictor,
    build_history,
)


def _race(round_number: int, stops: dict[str, int], location: str = "Test Circuit") -> PitRace:
    drivers = pd.DataFrame(
        {
            "driver_id": ["driver_a", "driver_b"],
            "driver_code": ["AAA", "BBB"],
            "team_id": ["team_a", "team_b"],
            "team_name": ["Team A", "Team B"],
        }
    )
    return PitRace(2024, round_number, "Test Grand Prix", location, drivers, stops)


def test_predictions_use_only_history_available_before_each_race() -> None:
    first = _race(1, {"driver_a": 10, "driver_b": 20})
    second = _race(2, {"driver_a": 12, "driver_b": 22})
    history = build_history([first])
    predictor = PitWindowPredictor(recent_window=3, driver_weight=0.5, half_width=2)

    prediction = predictor.predict_race(second, history).set_index("driver_id")

    assert prediction.loc["driver_a", "reference_median_lap"] == 15
    assert prediction.loc["driver_a", "driver_median_lap"] == 10
    assert prediction.loc["driver_a", "predicted_first_stop_lap"] == 13
    assert prediction.loc["driver_b", "predicted_first_stop_lap"] == 18
    assert prediction.loc["driver_a", "window_start"] == 11
    assert prediction.loc["driver_a", "window_end"] == 15


def test_walk_forward_evaluation_updates_after_prediction_and_reports_no_stops() -> None:
    races = [
        _race(1, {"driver_a": 10}),
        _race(2, {"driver_a": 14, "driver_b": 30}),
    ]
    predictor = PitWindowPredictor(recent_window=3, driver_weight=0.0, half_width=2)

    report, per_race, predictions = evaluate(predictor, races, PitHistory.empty())

    assert report["overall"]["races"] == 2
    assert report["overall"]["drivers_with_stops"] == 3
    assert report["overall"]["no_stop_drivers"] == 1
    assert len(per_race) == 2
    assert per_race["races"].tolist() == [1, 1]
    assert predictions.loc[2, "reference_median_lap"] == 10


def test_saved_model_preserves_configuration_and_history(tmp_path: Path) -> None:
    history = build_history([_race(1, {"driver_a": 10, "driver_b": 20})])
    predictor = PitWindowPredictor(recent_window=5, driver_weight=0.25, half_width=3)
    destination = tmp_path / "pit.json"
    predictor.save(destination, history)

    restored, restored_history = PitWindowPredictor.load(destination)

    assert restored == predictor
    expected = predictor.predict_race(_race(2, {}), history)
    actual = restored.predict_race(_race(2, {}), restored_history)
    pd.testing.assert_frame_equal(expected, actual)
