"""Simple pre race finish estimate from circuit duration history."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from slipstream.data.openf1_timing import TimingRace


@dataclass(slots=True)
class DurationHistory:
    durations: dict[str, list[float]] = field(default_factory=dict)
    overall: list[float] = field(default_factory=list)

    def update(self, location: str, duration_seconds: float) -> None:
        self.durations.setdefault(location, []).append(duration_seconds)
        self.overall.append(duration_seconds)

    def median(self, location: str) -> float:
        values = self.durations.get(location) or self.overall
        if not values:
            return 5400.0
        return float(np.median(values))


def update_from_results(location: str, results: pd.DataFrame, history: DurationHistory) -> None:
    winner = results.loc[results["finish_position"].eq(1)]
    if winner.empty:
        return
    race_time = winner.iloc[0]["race_time"]
    if pd.notna(race_time):
        history.update(location, float(race_time.total_seconds()))


def update_from_timing(race: TimingRace, history: DurationHistory) -> None:
    seconds = (race.actual_finish - race.actual_start).total_seconds()
    history.update(race.location, seconds)


def predict_finish(race: TimingRace, history: DurationHistory) -> dict[str, Any]:
    seconds = history.median(race.location)
    expected_utc = race.scheduled_start + pd.to_timedelta(seconds, unit="s")
    offset = _offset(race.gmt_offset)
    return {
        "expected_finish_utc": expected_utc.isoformat(),
        "expected_finish_local": expected_utc.tz_convert(offset).isoformat(),
        "median_duration_seconds": seconds,
        "basis": "Circuit median race duration from completed races",
    }


def _offset(value: str) -> Any:
    parts = value.split(":")
    sign = -1 if value.startswith("-") else 1
    minutes = sign * (abs(int(parts[0])) * 60 + int(parts[1]))
    return timezone(timedelta(minutes=minutes))
