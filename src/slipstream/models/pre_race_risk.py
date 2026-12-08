"""Pre race safety car and rain frequencies from completed public races."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

import pandas as pd



@dataclass(slots=True)
class EventStats:
    races: int = 0
    safety_car_races: int = 0
    rain_races: int = 0


@dataclass(slots=True)
class PreRaceRiskHistory:
    circuits: dict[str, EventStats] = field(default_factory=dict)
    overall: EventStats = field(default_factory=EventStats)

    def copy(self) -> PreRaceRiskHistory:
        return copy.deepcopy(self)

    def update(self, race: Any, weather: pd.DataFrame | None = None) -> None:
        safety_car = any(
            str(row.message).upper().startswith("SAFETY CAR DEPLOYED")
            for row in race.race_control.itertuples()
            if not pd.isna(row.date)
        )
        rain = False
        if weather is not None and not weather.empty:
            rain = pd.to_numeric(weather["rainfall"], errors="coerce").gt(0).any()
        for stats in (self.circuits.setdefault(race.location, EventStats()), self.overall):
            stats.races += 1
            stats.safety_car_races += int(safety_car)
            stats.rain_races += int(rain)

    def rates(self, location: str) -> dict[str, float]:
        circuit = self.circuits.get(location, EventStats())
        result: dict[str, float] = {}
        for name in ("safety_car", "rain"):
            local = getattr(circuit, f"{name}_races")
            global_ = getattr(self.overall, f"{name}_races")
            local_rate = local / circuit.races if circuit.races else 0.0
            global_rate = global_ / self.overall.races if self.overall.races else 0.0
            result[name] = (local + 5.0 * global_rate) / (circuit.races + 5.0)
        return result


def build_history(races: list[Any], weather: dict[int, pd.DataFrame]) -> PreRaceRiskHistory:
    history = PreRaceRiskHistory()
    for race in sorted(races, key=lambda item: (item.year, item.round)):
        history.update(race, weather.get(race.session_key))
    return history


def predict_pre_race_risk(race: Any, history: PreRaceRiskHistory) -> dict[str, Any]:
    probabilities = history.rates(race.location)
    return {
        "safety_car_probability": probabilities["safety_car"],
        "rain_probability": probabilities["rain"],
        "basis": "Shrunk circuit and global event frequencies from completed races",
    }
