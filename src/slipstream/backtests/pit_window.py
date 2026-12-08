"""Tune a simple pit-window baseline on 2024 and test walk-forward on 2025–2026."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from slipstream.models.pit_window import (
    PitHistory,
    PitRace,
    PitWindowPredictor,
    build_history,
    load_pit_races,
)

RECENT_WINDOWS = (3, 5, 10)
DRIVER_WEIGHTS = (0.0, 0.25, 0.5)
HALF_WIDTHS = (1, 2, 3, 4, 5)
COVERAGE_TARGET = 0.70


def evaluate(
    predictor: PitWindowPredictor,
    races: list[PitRace],
    history: PitHistory,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Evaluate chronologically, updating history only after each race is predicted."""
    predictions: list[pd.DataFrame] = []
    for race in sorted(races, key=lambda item: (item.season, item.round)):
        table = predictor.predict_race(race, history)
        table.insert(0, "round", race.round)
        table.insert(0, "season", race.season)
        table["event_name"] = race.event_name
        table["actual_first_stop_lap"] = table["driver_id"].map(race.actual_first_stops)
        table["absolute_lap_error"] = (
            table["predicted_first_stop_lap"] - table["actual_first_stop_lap"]
        ).abs()
        table["covered"] = (
            table["actual_first_stop_lap"].between(table["window_start"], table["window_end"])
        )
        table["window_width"] = table["window_end"] - table["window_start"]
        predictions.append(table)
        history.update(race)

    combined = pd.concat(predictions, ignore_index=True)
    report = {
        "races": len(races),
        "overall": _summarize(combined),
        "by_season": {
            str(season): _summarize(group)
            for season, group in combined.groupby("season", sort=True)
        },
    }
    per_race = pd.DataFrame(
        [
            {
                "season": season,
                "round": round_number,
                "event_name": event_name,
                **_summarize(group),
            }
            for (season, round_number, event_name), group in combined.groupby(
                ["season", "round", "event_name"], sort=True, dropna=False
            )
        ]
    )
    return report, per_race, combined


def _summarize(frame: pd.DataFrame) -> dict[str, Any]:
    scored = frame.loc[frame["actual_first_stop_lap"].notna()]
    races = frame[["season", "round"]].drop_duplicates()
    return {
        "races": len(races),
        "starters": len(frame),
        "drivers_with_stops": len(scored),
        "no_stop_drivers": int(frame["actual_first_stop_lap"].isna().sum()),
        "mean_absolute_lap_error": float(scored["absolute_lap_error"].mean()),
        "median_absolute_lap_error": float(scored["absolute_lap_error"].median()),
        "window_coverage": float(scored["covered"].mean()),
        "mean_window_width": float(scored["window_width"].mean()),
    }


def tune(
    data_dir: Path,
    tuning_output: Path,
    report_output: Path,
) -> dict[str, Any]:
    development = load_pit_races(data_dir, 2018, 2024)
    tuning_races = [race for race in development if race.season <= 2023]
    validation_races = [race for race in development if race.season == 2024]
    base_history = build_history(tuning_races)

    candidates: list[dict[str, Any]] = []
    configurations = [(3, 0.0)] + [
        (window, weight)
        for weight in DRIVER_WEIGHTS
        if weight > 0.0
        for window in RECENT_WINDOWS
    ]
    for recent_window, driver_weight in configurations:
        predictor = PitWindowPredictor(recent_window, driver_weight, half_width=3)
        evaluation, _, _ = evaluate(predictor, validation_races, base_history.copy())
        candidate = {
            "recent_window": recent_window,
            "driver_weight": driver_weight,
            "validation": evaluation["overall"],
        }
        candidates.append(candidate)
        print(json.dumps(candidate), flush=True)

    center = min(
        candidates,
        key=lambda candidate: (
            candidate["validation"]["mean_absolute_lap_error"],
            -candidate["validation"]["window_coverage"],
            candidate["driver_weight"],
            candidate["recent_window"],
        ),
    )
    interval_candidates: list[dict[str, Any]] = []
    for half_width in HALF_WIDTHS:
        predictor = PitWindowPredictor(
            center["recent_window"], center["driver_weight"], half_width
        )
        evaluation, _, _ = evaluate(predictor, validation_races, base_history.copy())
        interval_candidates.append(
            {
                "half_width": half_width,
                "window_coverage": evaluation["overall"]["window_coverage"],
                "mean_window_width": evaluation["overall"]["mean_window_width"],
            }
        )
    eligible = [
        candidate
        for candidate in interval_candidates
        if candidate["window_coverage"] >= COVERAGE_TARGET
    ]
    if eligible:
        interval = min(eligible, key=lambda candidate: candidate["half_width"])
    else:
        interval = max(
            interval_candidates,
            key=lambda candidate: (candidate["window_coverage"], -candidate["half_width"]),
        )

    configuration = {
        "model_type": "historical_median_first_pit_window",
        "training_seasons": [2018, 2023],
        "validation_season": 2024,
        "recent_window": center["recent_window"],
        "driver_weight": center["driver_weight"],
        "half_width": interval["half_width"],
        "coverage_target": COVERAGE_TARGET,
        "center_selection_rule": "lowest MAE, then highest coverage, then lower driver weight",
        "interval_selection_rule": "narrowest window reaching 70% coverage; otherwise highest coverage",
        "validation": center["validation"],
        "selected_interval": interval,
    }
    report = {
        "training_seasons": [2018, 2023],
        "validation_season": 2024,
        "coverage_target": COVERAGE_TARGET,
        "center_candidates": candidates,
        "interval_candidates": interval_candidates,
        "selected": configuration,
    }
    tuning_output.parent.mkdir(parents=True, exist_ok=True)
    tuning_output.write_text(json.dumps(configuration, indent=2) + "\n", encoding="utf-8")
    report_output.parent.mkdir(parents=True, exist_ok=True)
    report_output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return configuration


def _write_markdown(report: dict[str, Any], destination: Path) -> None:
    metrics = report["overall"]
    settings = report["selected_settings"]
    lines = [
        "# Simple first-pit-window baseline",
        "",
        "Training history: 2018–2024. Held-out testing: 2025–2026, walk-forward.",
        "Settings were selected on 2024 only. Lap error and coverage are conditional "
        "on a driver making at least one stop; no-stop drivers are reported separately.",
        "",
        f"Selected settings: driver weight {settings['driver_weight']}, "
        f"recent window {settings['recent_window']} stops, "
        f"half-width {settings['half_width']} laps.",
        "",
        "| Metric | Result |",
        "|---|---:|",
        f"| Test races | {metrics['races']} |",
        f"| Drivers with stops | {metrics['drivers_with_stops']} |",
        f"| No-stop drivers | {metrics['no_stop_drivers']} |",
        f"| Mean absolute first-stop error | {metrics['mean_absolute_lap_error']:.3f} laps |",
        f"| Median absolute first-stop error | {metrics['median_absolute_lap_error']:.3f} laps |",
        f"| Window coverage | {metrics['window_coverage']:.1%} |",
        f"| Mean window width | {metrics['mean_window_width']:.2f} laps |",
        "",
    ]
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines), encoding="utf-8")


def _build_tuning_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Tune the pit-window baseline on 2024 only")
    parser.add_argument("--data-dir", type=Path, default=Path("data/f1"))
    parser.add_argument(
        "--tuning-output", type=Path, default=Path("models/pit_window_tuning.json")
    )
    parser.add_argument(
        "--report-output", type=Path, default=Path("backtests/pit_window_tuning_2024.json")
    )
    return parser


def tune_main() -> None:
    args = _build_tuning_parser().parse_args()
    configuration = tune(args.data_dir, args.tuning_output, args.report_output)
    print(json.dumps({"selected": configuration}, indent=2), flush=True)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/f1"))
    parser.add_argument(
        "--tuning-input", type=Path, default=Path("models/pit_window_tuning.json")
    )
    parser.add_argument(
        "--model-output", type=Path, default=Path("models/pit_window_baseline.json")
    )
    parser.add_argument(
        "--report-output", type=Path, default=Path("backtests/pit_window_baseline.json")
    )
    parser.add_argument(
        "--markdown-output", type=Path, default=Path("backtests/pit_window_baseline.md")
    )
    parser.add_argument(
        "--predictions-output",
        type=Path,
        default=Path("artifacts/backtests/pit_window_predictions.csv"),
    )
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    configuration = json.loads(args.tuning_input.read_text(encoding="utf-8"))
    if (
        configuration.get("training_seasons") != [2018, 2023]
        or configuration.get("validation_season") != 2024
        or configuration.get("recent_window") not in RECENT_WINDOWS
        or configuration.get("driver_weight") not in DRIVER_WEIGHTS
        or configuration.get("half_width") not in HALF_WIDTHS
        or configuration.get("coverage_target") != COVERAGE_TARGET
    ):
        raise ValueError("Pit-window tuning file does not satisfy the 2024 protocol")
    predictor = PitWindowPredictor(
        int(configuration["recent_window"]),
        float(configuration["driver_weight"]),
        int(configuration["half_width"]),
    )
    train_races = load_pit_races(args.data_dir, 2018, 2024)
    history = build_history(train_races)
    predictor.save(args.model_output, history)

    # Held-out races are loaded only after tuning and the final history are saved.
    test_races = load_pit_races(args.data_dir, 2025, 2026)
    report, per_race, predictions = evaluate(predictor, test_races, history)
    report.update(
        {
            "training_seasons": [2018, 2024],
            "test_seasons": [2025, 2026],
            "test_history": "Walk-forward; only races before each predicted race are used",
            "selected_settings": configuration,
        }
    )
    args.report_output.parent.mkdir(parents=True, exist_ok=True)
    args.report_output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _write_markdown(report, args.markdown_output)
    args.predictions_output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.predictions_output, index=False)
    per_race.to_csv(
        args.predictions_output.with_name("pit_window_by_race.csv"), index=False
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
