from __future__ import annotations

from pathlib import Path

import pytest

from slipstream.predict import predict_race


def test_prediction_contains_all_four_approved_outputs() -> None:
    result = predict_race(
        2026,
        23,
        Path("/tmp/slipstream_pro/data/f1"),
        Path("/tmp/slipstream_pro/data/timing"),
        samples=100,
        ensure_data=False,
    )

    assert len(result["finishing_order"]) == 22
    assert len(result["pit_windows"]) == 22
    assert 0 <= result["risks"]["safety_car_probability"] <= 1
    assert 0 <= result["risks"]["rain_probability"] <= 1
    assert result["finish_estimate"]["expected_finish_utc"]
    assert result["finish_estimate"]["expected_finish_local"]
    assert sum(row["win_probability"] for row in result["finishing_order"]) == pytest.approx(1.0)
    assert all(0 <= row["podium_probability"] <= 1 for row in result["finishing_order"])
