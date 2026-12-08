"""Train through 2024 and compare pre-race rankings with the grid on 2025–2026."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from slipstream.models.finishing_order import (
    FinishingOrderModel,
    RaceExample,
    build_examples,
    load_races,
)

TRAIN_START = 2018
TUNING_TRAIN_END = 2023
VALIDATION_YEAR = 2024
TRAIN_END = 2024
TEST_START = 2025
TEST_END = 2026
RECENT_WINDOWS = (3, 5, 10)
L2_VALUES = (0.1, 1.0, 10.0, 100.0)


def _grid_baseline(example: RaceExample) -> np.ndarray:
    order = example.drivers.sort_values(
        ["effective_grid_position", "driver_id"], kind="stable"
    ).index.to_numpy()
    predicted = np.empty(len(order), dtype=int)
    predicted[order] = np.arange(1, len(order) + 1)
    return predicted


def _race_row(
    example: RaceExample,
    model_position: np.ndarray,
    grid_position: np.ndarray,
) -> dict[str, Any]:
    actual = example.actual_finish
    model_error = np.abs(model_position - actual)
    grid_error = np.abs(grid_position - actual)
    model_podium = set(example.drivers.loc[model_position <= 3, "driver_id"])
    grid_podium = set(example.drivers.loc[grid_position <= 3, "driver_id"])
    actual_podium = set(example.drivers.loc[actual <= 3, "driver_id"])
    return {
        "season": example.season,
        "round": example.round,
        "event_name": example.event_name,
        "drivers": len(actual),
        "model_absolute_error_sum": float(model_error.sum()),
        "grid_absolute_error_sum": float(grid_error.sum()),
        "model_mae": float(model_error.mean()),
        "grid_mae": float(grid_error.mean()),
        "model_spearman": float(pd.Series(model_position).corr(pd.Series(actual), method="spearman")),
        "grid_spearman": float(pd.Series(grid_position).corr(pd.Series(actual), method="spearman")),
        "model_winner": bool(np.argmin(model_position) == np.argmin(actual)),
        "grid_winner": bool(np.argmin(grid_position) == np.argmin(actual)),
        "model_podium_overlap": len(model_podium & actual_podium) / 3.0,
        "grid_podium_overlap": len(grid_podium & actual_podium) / 3.0,
    }


def _summarize(rows: list[dict[str, Any]]) -> dict[str, dict[str, float | int]]:
    races = len(rows)
    drivers = sum(row["drivers"] for row in rows)
    return {
        "model": {
            "races": races,
            "driver_results": drivers,
            "mean_absolute_position_error": sum(row["model_absolute_error_sum"] for row in rows)
            / drivers,
            "mean_spearman_correlation": float(np.mean([row["model_spearman"] for row in rows])),
            "winner_accuracy": float(np.mean([row["model_winner"] for row in rows])),
            "mean_podium_overlap": float(np.mean([row["model_podium_overlap"] for row in rows])),
        },
        "finish_equals_grid": {
            "races": races,
            "driver_results": drivers,
            "mean_absolute_position_error": sum(row["grid_absolute_error_sum"] for row in rows)
            / drivers,
            "mean_spearman_correlation": float(np.mean([row["grid_spearman"] for row in rows])),
            "winner_accuracy": float(np.mean([row["grid_winner"] for row in rows])),
            "mean_podium_overlap": float(np.mean([row["grid_podium_overlap"] for row in rows])),
        },
    }


def evaluate(
    model: FinishingOrderModel,
    examples: list[RaceExample],
    *,
    samples: int,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    predictions: list[pd.DataFrame] = []
    for example in examples:
        seed = 2_000_000 + example.season * 100 + example.round
        prediction = model.predict(example, samples=samples, seed=seed)
        model_position = prediction.table["predicted_position"].to_numpy()
        grid_position = _grid_baseline(example)
        rows.append(_race_row(example, model_position, grid_position))
        table = prediction.table.loc[
            :,
            [
                "driver_id",
                "driver_code",
                "team_id",
                "team_name",
                "predicted_position",
                "expected_position",
                "win_probability",
            ],
        ].copy()
        table.insert(0, "round", example.round)
        table.insert(0, "season", example.season)
        table["actual_position"] = example.actual_finish
        table["grid_baseline_position"] = grid_position
        predictions.append(table)

    per_race = pd.DataFrame(rows)
    by_season = {
        str(season): _summarize(group.to_dict("records"))
        for season, group in per_race.groupby("season", sort=True)
    }
    report = {
        "probability_samples_per_race": samples,
        "test_races": len(examples),
        "overall": _summarize(rows),
        "by_season": by_season,
    }
    return report, per_race, pd.concat(predictions, ignore_index=True)


def tune(
    data_dir: Path,
    tuning_output: Path,
    report_output: Path,
    *,
    samples: int = 4000,
) -> dict[str, Any]:
    """Select settings using only 2018–2023 training and 2024 validation races."""
    development_races = load_races(data_dir, TRAIN_START, VALIDATION_YEAR)
    tuning_races = [race for race in development_races if race.season <= TUNING_TRAIN_END]
    validation_races = [race for race in development_races if race.season == VALIDATION_YEAR]
    if not tuning_races or not validation_races:
        raise ValueError("Tuning requires complete 2018–2023 training and 2024 validation data")

    candidates: list[dict[str, Any]] = []
    for recent_window in RECENT_WINDOWS:
        train_examples, history = build_examples(
            tuning_races,
            update_history=True,
            recent_window=recent_window,
        )
        validation_examples, _ = build_examples(
            validation_races,
            history,
            update_history=True,
            recent_window=recent_window,
        )
        for l2 in L2_VALUES:
            model = FinishingOrderModel.fit(
                train_examples,
                recent_window=recent_window,
                l2=l2,
            )
            evaluation, _, _ = evaluate(model, validation_examples, samples=samples)
            candidate = {
                "recent_window": recent_window,
                "l2": l2,
                "validation": evaluation["overall"]["model"],
            }
            candidates.append(candidate)
            print(json.dumps(candidate), flush=True)

    selected = min(
        candidates,
        key=lambda candidate: (
            candidate["validation"]["mean_absolute_position_error"],
            -candidate["validation"]["mean_spearman_correlation"],
            -candidate["l2"],
            candidate["recent_window"],
        ),
    )
    configuration = {
        "grid_anchor": "negative_log_effective_grid_position",
        "training_seasons": [TRAIN_START, TUNING_TRAIN_END],
        "validation_season": VALIDATION_YEAR,
        "selection_rule": "lowest MAE, then highest Spearman, then stronger L2, then shorter window",
        **selected,
    }
    report = {
        "training_seasons": [TRAIN_START, TUNING_TRAIN_END],
        "validation_season": VALIDATION_YEAR,
        "candidate_recent_windows": list(RECENT_WINDOWS),
        "candidate_l2_values": list(L2_VALUES),
        "selection_rule": configuration["selection_rule"],
        "candidates": candidates,
        "selected": configuration,
    }
    tuning_output.parent.mkdir(parents=True, exist_ok=True)
    tuning_output.write_text(json.dumps(configuration, indent=2) + "\n", encoding="utf-8")
    report_output.parent.mkdir(parents=True, exist_ok=True)
    report_output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return configuration


def _write_markdown(report: dict[str, Any], destination: Path) -> None:
    overall = report["overall"]
    model = overall["model"]
    grid = overall["finish_equals_grid"]
    improvement = 100.0 * (
        grid["mean_absolute_position_error"] - model["mean_absolute_position_error"]
    ) / grid["mean_absolute_position_error"]
    if abs(improvement) < 0.05:
        comparison = "The model and grid baseline have the same mean absolute position error."
    elif improvement > 0:
        comparison = (
            f"The model's mean absolute position error is **{improvement:.1f}%** "
            "lower than the grid baseline."
        )
    else:
        comparison = (
            f"The model's mean absolute position error is **{-improvement:.1f}%** "
            "higher than the grid baseline."
        )
    lines = [
        "# Pre-race finishing-order baseline",
        "",
        f"Training: {TRAIN_START}–{TRAIN_END}. Held-out testing: {TEST_START}–{TEST_END}.",
        "Driver and team form is walk-forward: only races before each predicted race are used.",
        "Only the fixed grid anchor, qualifying gaps, and earlier-race form are used.",
        f"Settings selected on 2024: {report['selected_settings']['recent_window']}-race form window, "
        f"L2={report['selected_settings']['l2']}.",
        "",
        f"Test coverage: **{report['test_races']} races**, "
        f"**{model['driver_results']} driver results**.",
        "",
        "| Metric | Slipstream model | Finish = grid |",
        "|---|---:|---:|",
        f"| Mean absolute position error (lower is better) | {model['mean_absolute_position_error']:.3f} | {grid['mean_absolute_position_error']:.3f} |",
        f"| Mean Spearman correlation (higher is better) | {model['mean_spearman_correlation']:.3f} | {grid['mean_spearman_correlation']:.3f} |",
        f"| Winner accuracy | {model['winner_accuracy']:.1%} | {grid['winner_accuracy']:.1%} |",
        f"| Mean podium overlap | {model['mean_podium_overlap']:.1%} | {grid['mean_podium_overlap']:.1%} |",
        "",
        comparison,
        "",
        "Pit-lane or missing grid positions are placed after the numbered grid, "
        "using qualifying order to break ties.",
        "",
    ]
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines), encoding="utf-8")


def _build_tuning_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Tune the grid-anchored ranker on 2024 only")
    parser.add_argument("--data-dir", type=Path, default=Path("data/f1"))
    parser.add_argument(
        "--tuning-output", type=Path, default=Path("models/finishing_order_tuning.json")
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        default=Path("backtests/finishing_order_tuning_2024.json"),
    )
    parser.add_argument("--samples", type=int, default=4000)
    return parser


def tune_main() -> None:
    args = _build_tuning_parser().parse_args()
    configuration = tune(
        args.data_dir,
        args.tuning_output,
        args.report_output,
        samples=args.samples,
    )
    print(json.dumps({"selected": configuration}, indent=2), flush=True)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/f1"))
    parser.add_argument(
        "--tuning-input", type=Path, default=Path("models/finishing_order_tuning.json")
    )
    parser.add_argument(
        "--model-output",
        type=Path,
        default=Path("models/pre_race_finishing_order.json"),
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        default=Path("backtests/finishing_order_baseline.json"),
    )
    parser.add_argument(
        "--markdown-output",
        type=Path,
        default=Path("backtests/finishing_order_baseline.md"),
    )
    parser.add_argument(
        "--predictions-output",
        type=Path,
        default=Path("artifacts/backtests/finishing_order_predictions.csv"),
    )
    parser.add_argument("--samples", type=int, default=4000)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    configuration = json.loads(args.tuning_input.read_text(encoding="utf-8"))
    if (
        configuration.get("training_seasons") != [TRAIN_START, TUNING_TRAIN_END]
        or configuration.get("validation_season") != VALIDATION_YEAR
        or configuration.get("grid_anchor") != "negative_log_effective_grid_position"
        or configuration.get("recent_window") not in RECENT_WINDOWS
        or configuration.get("l2") not in L2_VALUES
    ):
        raise ValueError("Tuning file does not satisfy the preregistered 2024 validation protocol")
    recent_window = int(configuration["recent_window"])
    l2 = float(configuration["l2"])

    train_races = load_races(args.data_dir, TRAIN_START, TRAIN_END)
    train_examples, history = build_examples(
        train_races,
        update_history=True,
        recent_window=recent_window,
    )
    model = FinishingOrderModel.fit(
        train_examples,
        recent_window=recent_window,
        l2=l2,
    )
    model.save(args.model_output)

    # The held-out files are first loaded only after tuning and final training are complete.
    test_races = load_races(args.data_dir, TEST_START, TEST_END)
    test_examples, _ = build_examples(
        test_races,
        history,
        update_history=True,
        recent_window=recent_window,
    )
    report, per_race, predictions = evaluate(model, test_examples, samples=args.samples)
    report.update(
        {
            "training_seasons": [TRAIN_START, TRAIN_END],
            "test_seasons": [TEST_START, TEST_END],
            "test_history": "Walk-forward; only races before each predicted race are used",
            "training_races": len(train_examples),
            "selected_settings": configuration,
        }
    )
    args.report_output.parent.mkdir(parents=True, exist_ok=True)
    args.report_output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _write_markdown(report, args.markdown_output)
    args.predictions_output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.predictions_output, index=False)
    per_race_path = args.predictions_output.with_name("finishing_order_by_race.csv")
    per_race.to_csv(per_race_path, index=False)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
