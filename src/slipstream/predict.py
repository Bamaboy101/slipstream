"""Generate the four approved pre race predictions from public data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from slipstream.data.bootstrap import ensure_all, load_weather
from slipstream.data.openf1_timing import TimingRace
from slipstream.models.finishing_order import FinishingOrderModel, build_examples, load_races
from slipstream.models.pit_window import PitWindowPredictor, build_history as build_pit_history, load_pit_races
from slipstream.models.pre_race_finish import DurationHistory, predict_finish, update_from_results, update_from_timing
from slipstream.models.pre_race_risk import build_history as build_risk_history, predict_pre_race_risk


def predict_race(
    year: int,
    round_number: int,
    data_dir: Path = Path("data/f1"),
    timing_dir: Path = Path("data/timing"),
    *,
    samples: int = 4000,
    ensure_data: bool = True,
) -> dict[str, Any]:
    if ensure_data:
        ensure_all(data_dir, timing_dir, year, round_number)
    train_races = load_races(data_dir, 2018, 2024)
    target = next(
        race for race in load_races(data_dir, year, year) if race.round == round_number
    )
    if target is None:
        raise ValueError(f"No public data for {year} round {round_number}")
    timing_race = TimingRace.load(timing_dir / str(year) / f"{round_number:02d}")

    examples, history = build_examples(train_races, update_history=True, recent_window=5)
    target_examples, _ = build_examples([target], history, update_history=False, recent_window=5)
    model = FinishingOrderModel.fit(examples, recent_window=5, l2=100.0)
    prediction = model.predict(target_examples[0], samples=samples, seed=year * 100 + round_number)
    finishing = prediction.table.loc[
        :,
        ["driver_id", "driver_code", "team_name", "predicted_position", "expected_position", "win_probability"],
    ].copy()
    finishing["podium_probability"] = prediction.position_probabilities.loc[:, [1, 2, 3]].sum(axis=1).to_numpy()

    pit_target = next(race for race in load_pit_races(data_dir, year, year) if race.round == round_number)
    pit_history = build_pit_history(load_pit_races(data_dir, 2018, 2024))
    pit_predictor = PitWindowPredictor(recent_window=3, driver_weight=0.5, half_width=5)
    pit_windows = pit_predictor.predict_race(pit_target, pit_history)

    earlier_timing = _load_timing_before(timing_dir, year, round_number)
    weather = load_weather(earlier_timing, timing_dir)
    risk_history = build_risk_history(earlier_timing, weather)
    risks = predict_pre_race_risk(timing_race, risk_history)

    duration_history = _duration_history(data_dir, timing_dir, year, round_number)
    finish = predict_finish(timing_race, duration_history)
    return {
        "race": {"year": year, "round": round_number, "event": timing_race.event_name},
        "finishing_order": finishing.to_dict("records"),
        "pit_windows": pit_windows.to_dict("records"),
        "risks": risks,
        "finish_estimate": finish,
        "model": {
            "finishing_order": "Grid anchored Plackett Luce, 5 race form window, L2 100",
            "pit_windows": "Circuit and driver medians, last 3 stops, 50 percent driver weight, plus or minus 5 laps",
            "risks": "Shrunk circuit and global safety car and rain frequencies",
            "finish_estimate": "Circuit median race duration",
        },
    }


def _load_timing_before(timing_root: Path, year: int, round_number: int) -> list[TimingRace]:
    races: list[TimingRace] = []
    for season in range(2023, year + 1):
        year_dir = timing_root / str(season)
        if not year_dir.exists():
            continue
        for round_dir in sorted(year_dir.iterdir()):
            if not round_dir.is_dir() or not round_dir.name.isdigit():
                continue
            if (season, int(round_dir.name)) < (year, round_number) and (round_dir / "event.json").exists():
                races.append(TimingRace.load(round_dir))
    return races


def _duration_history(data_root: Path, timing_root: Path, year: int, round_number: int) -> DurationHistory:
    history = DurationHistory()
    for season in range(2018, 2023):
        season_dir = data_root / str(season)
        if not season_dir.exists():
            continue
        for round_dir in sorted(season_dir.iterdir()):
            if not round_dir.is_dir() or not round_dir.name.isdigit():
                continue
            event = json.loads((round_dir / "event.json").read_text(encoding="utf-8"))
            results = pd.read_parquet(round_dir / "race_results.parquet")
            update_from_results(str(event["location"]), results, history)
    for race in _load_timing_before(timing_root, year, round_number):
        update_from_timing(race, history)
    return history


def _json_safe(value: Any) -> Any:
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("year", type=int)
    parser.add_argument("round", type=int)
    parser.add_argument("--data-dir", type=Path, default=Path("data/f1"))
    parser.add_argument("--timing-dir", type=Path, default=Path("data/timing"))
    parser.add_argument("--samples", type=int, default=4000)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = predict_race(args.year, args.round, args.data_dir, args.timing_dir, samples=args.samples)
    if args.json:
        print(json.dumps(_json_safe(result), indent=2))
        return
    finishing = pd.DataFrame(result["finishing_order"])
    print("FINISHING ORDER")
    print(finishing.to_string(index=False, formatters={"win_probability": "{:.1%}".format, "podium_probability": "{:.1%}".format, "expected_position": "{:.2f}".format}))
    print("\nPIT WINDOWS")
    print(pd.DataFrame(result["pit_windows"])[["driver_code", "team_name", "predicted_first_stop_lap", "window_start", "window_end"]].to_string(index=False))
    print("\nPRE RACE RISKS")
    print(f"Safety car: {result['risks']['safety_car_probability']:.1%}")
    print(f"Rain: {result['risks']['rain_probability']:.1%}")
    print("\nSIMPLE FINISH ESTIMATE")
    print(f"UTC: {result['finish_estimate']['expected_finish_utc']}")
    print(f"Local: {result['finish_estimate']['expected_finish_local']}")


if __name__ == "__main__":
    main()
