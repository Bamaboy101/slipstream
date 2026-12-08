"""Simple walk-forward first-pit-window predictions from historical medians."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from slipstream.data.fastf1_pipeline import DataContractError

FALLBACK_FIRST_STOP_LAP = 20.0


@dataclass(frozen=True, slots=True)
class PitRace:
    season: int
    round: int
    event_name: str
    location: str
    drivers: pd.DataFrame
    actual_first_stops: dict[str, int]


@dataclass(slots=True)
class PitHistory:
    circuits: dict[str, list[float]]
    drivers: dict[str, list[float]]
    all_stops: list[float]

    @classmethod
    def empty(cls) -> PitHistory:
        return cls({}, {}, [])

    def copy(self) -> PitHistory:
        return copy.deepcopy(self)

    def update(self, race: PitRace) -> None:
        for driver_id, lap in race.actual_first_stops.items():
            value = float(lap)
            self.circuits.setdefault(race.location, []).append(value)
            self.drivers.setdefault(driver_id, []).append(value)
            self.all_stops.append(value)

    def to_dict(self) -> dict[str, Any]:
        return {
            "circuits": self.circuits,
            "drivers": self.drivers,
            "all_stops": self.all_stops,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> PitHistory:
        return cls(
            {key: list(map(float, values)) for key, values in value["circuits"].items()},
            {key: list(map(float, values)) for key, values in value["drivers"].items()},
            list(map(float, value["all_stops"])),
        )


@dataclass(frozen=True, slots=True)
class PitWindowPredictor:
    recent_window: int
    driver_weight: float
    half_width: int

    def __post_init__(self) -> None:
        if self.recent_window < 1:
            raise ValueError("Recent window must be at least one stop")
        if not 0.0 <= self.driver_weight <= 1.0:
            raise ValueError("Driver weight must be between zero and one")
        if self.half_width < 1:
            raise ValueError("Window half-width must be at least one lap")

    def predict_race(self, race: PitRace, history: PitHistory) -> pd.DataFrame:
        predictions = race.drivers.loc[
            :, ["driver_id", "driver_code", "team_id", "team_name"]
        ].copy()
        circuit_values = history.circuits.get(race.location, [])
        reference_values = circuit_values or history.all_stops
        reference_median = (
            float(np.median(reference_values))
            if reference_values
            else FALLBACK_FIRST_STOP_LAP
        )
        centers: list[float] = []
        driver_medians: list[float] = []
        driver_stop_counts: list[int] = []
        for driver_id in predictions["driver_id"]:
            values = history.drivers.get(driver_id, [])[-self.recent_window :]
            driver_stop_counts.append(len(values))
            if values and self.driver_weight > 0.0:
                driver_median = float(np.median(values))
                center = (
                    (1.0 - self.driver_weight) * reference_median
                    + self.driver_weight * driver_median
                )
                driver_medians.append(driver_median)
            else:
                center = reference_median
                driver_medians.append(float("nan"))
            centers.append(center)

        predicted_laps = [max(1, int(np.floor(center + 0.5))) for center in centers]
        predictions["circuit"] = race.location
        predictions["reference_median_lap"] = reference_median
        predictions["driver_median_lap"] = driver_medians
        predictions["driver_history_stops"] = driver_stop_counts
        predictions["predicted_first_stop_lap"] = predicted_laps
        predictions["window_start"] = [
            max(1, lap - self.half_width) for lap in predicted_laps
        ]
        predictions["window_end"] = [lap + self.half_width for lap in predicted_laps]
        return predictions

    def save(self, destination: Path, history: PitHistory) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        value = {
            "model_type": "historical_median_first_pit_window",
            "recent_window": self.recent_window,
            "driver_weight": self.driver_weight,
            "half_width": self.half_width,
            "history": history.to_dict(),
        }
        destination.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, source: Path) -> tuple[PitWindowPredictor, PitHistory]:
        value = json.loads(source.read_text(encoding="utf-8"))
        if value.get("model_type") != "historical_median_first_pit_window":
            raise ValueError("Not a Slipstream pit-window model")
        predictor = cls(
            int(value["recent_window"]),
            float(value["driver_weight"]),
            int(value["half_width"]),
        )
        return predictor, PitHistory.from_dict(value["history"])


def load_pit_races(data_root: Path, start_year: int, end_year: int) -> list[PitRace]:
    races: list[PitRace] = []
    for year_dir in sorted(data_root.iterdir()):
        if not year_dir.is_dir() or not year_dir.name.isdigit():
            continue
        season = int(year_dir.name)
        if not start_year <= season <= end_year:
            continue
        for round_dir in sorted(year_dir.iterdir()):
            if not round_dir.is_dir() or not round_dir.name.isdigit():
                continue
            event_path = round_dir / "event.json"
            if not event_path.exists():
                continue
            event = json.loads(event_path.read_text(encoding="utf-8"))
            drivers = pd.read_parquet(round_dir / "grid.parquet")
            pit_stops = pd.read_parquet(round_dir / "pit_stops.parquet")
            if drivers["driver_id"].duplicated().any():
                raise DataContractError(
                    f"Duplicate grid drivers for {season} round {int(round_dir.name)}"
                )
            first_stops: dict[str, int] = {}
            if not pit_stops.empty:
                numeric_laps = pd.to_numeric(pit_stops["lap_number"], errors="coerce")
                for driver_id, group in pit_stops.assign(_lap=numeric_laps).groupby(
                    "driver_id", sort=False
                ):
                    first_lap = group["_lap"].min()
                    if pd.notna(first_lap):
                        first_stops[str(driver_id)] = int(first_lap)
            races.append(
                PitRace(
                    season,
                    int(round_dir.name),
                    str(event["event_name"]),
                    str(event["location"]),
                    drivers,
                    first_stops,
                )
            )
    if not races:
        raise ValueError(f"No pit-stop races found for {start_year}–{end_year}")
    return sorted(races, key=lambda race: (race.season, race.round))


def build_history(races: Iterable[PitRace]) -> PitHistory:
    history = PitHistory.empty()
    for race in sorted(races, key=lambda item: (item.season, item.round)):
        history.update(race)
    return history
