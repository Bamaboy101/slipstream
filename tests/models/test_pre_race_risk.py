from __future__ import annotations

from dataclasses import replace

import pandas as pd

from slipstream.models.pre_race_risk import PreRaceRiskHistory, build_history, predict_pre_race_risk
from tests.models.race_fixtures import _race


def test_history_counts_only_completed_races() -> None:
    first = _race(lap_count=2)
    second = _race(lap_count=2)
    history = PreRaceRiskHistory()
    first_control = first.race_control.copy()
    first_control["message"] = ["SAFETY CAR DEPLOYED", "CHEQUERED FLAG"]
    first = replace(first, race_control=first_control)
    history.update(first, pd.DataFrame({"rainfall": [1, 1]}))
    history.update(second, pd.DataFrame({"rainfall": [0, 0]}))

    rates = history.rates(first.location)

    assert rates["safety_car"] == 0.5
    assert rates["rain"] == 0.5


def test_pre_race_risk_output_is_probability() -> None:
    race = _race(lap_count=2)
    history = build_history([race], {race.session_key: pd.DataFrame({"rainfall": [1]})})

    result = predict_pre_race_risk(race, history)

    assert 0.0 <= result["safety_car_probability"] <= 1.0
    assert 0.0 <= result["rain_probability"] <= 1.0
