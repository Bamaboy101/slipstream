from __future__ import annotations

import pandas as pd

from slipstream.models.pre_race_finish import DurationHistory, predict_finish
from tests.models.race_fixtures import _race


def test_finish_estimate_uses_median_duration_and_local_offset() -> None:
    history = DurationHistory()
    history.update("Test Circuit", 3600)
    history.update("Test Circuit", 5400)
    history.update("Test Circuit", 7200)
    race = _race(lap_count=2)

    result = predict_finish(race, history)

    expected = race.scheduled_start + pd.Timedelta(seconds=5400)
    assert result["expected_finish_utc"] == expected.isoformat()
    assert result["expected_finish_local"] == expected.tz_convert("UTC+03:00").isoformat()
    assert result["median_duration_seconds"] == 5400
