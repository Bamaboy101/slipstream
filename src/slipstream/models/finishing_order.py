"""Pre-race finishing-order model with explicit historical-data cutoffs."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from slipstream.data.fastf1_pipeline import DataContractError

FEATURE_NAMES = (
    "qualifying_gap_seconds",
    "qualifying_time_missing",
    "driver_recent_finish",
    "driver_recent_positions_gained",
    "driver_experience",
    "team_recent_finish",
    "team_recent_positions_gained",
    "team_experience",
)


@dataclass(frozen=True, slots=True)
class Race:
    season: int
    round: int
    event_name: str
    pre_race: pd.DataFrame
    finish_position: pd.Series


@dataclass(frozen=True, slots=True)
class RaceExample:
    season: int
    round: int
    event_name: str
    drivers: pd.DataFrame
    features: pd.DataFrame
    actual_finish: np.ndarray


@dataclass(frozen=True, slots=True)
class RacePrediction:
    table: pd.DataFrame
    position_probabilities: pd.DataFrame


@dataclass(slots=True)
class _HistoryRecord:
    count: int = 0
    results: list[tuple[float, float]] = field(default_factory=list)

    def snapshot(self, recent_window: int, prior_strength: float) -> tuple[float, float, float]:
        recent = self.results[-recent_window:]
        count = len(recent)
        mean_finish = (
            sum(result[0] for result in recent) + prior_strength * 10.0
        ) / (count + prior_strength)
        mean_gain = sum(result[1] for result in recent) / count if count else 0.0
        return mean_finish, mean_gain, float(np.log1p(self.count))

    def update(self, finish: float, positions_gained: float) -> None:
        self.count += 1
        self.results.append((finish, positions_gained))


History = dict[str, dict[str, _HistoryRecord]]


def load_races(data_root: Path, start_year: int, end_year: int) -> list[Race]:
    """Load complete local rounds without putting race outcomes in pre-race tables."""
    races: list[Race] = []
    if not data_root.exists():
        raise FileNotFoundError(f"F1 data directory does not exist: {data_root}")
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
            races.append(_load_race(round_dir, season, int(round_dir.name), event_path))
    if not races:
        raise ValueError(f"No complete races found in {data_root} for {start_year}–{end_year}")
    return sorted(races, key=lambda race: (race.season, race.round))


def _load_race(round_dir: Path, season: int, round_number: int, event_path: Path) -> Race:
    event = json.loads(event_path.read_text(encoding="utf-8"))
    grid = pd.read_parquet(round_dir / "grid.parquet")
    qualifying = pd.read_parquet(round_dir / "qualifying.parquet")
    results = pd.read_parquet(round_dir / "race_results.parquet")
    for name, frame in (("grid", grid), ("qualifying", qualifying), ("results", results)):
        if frame["driver_id"].duplicated().any():
            raise DataContractError(f"Duplicate drivers in {name} for {season} round {round_number}")

    qualifying_inputs = qualifying.loc[
        :, ["driver_id", "qualifying_position", "q1_time", "q2_time", "q3_time"]
    ]
    pre_race = grid.merge(
        qualifying_inputs,
        on="driver_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_qualifying"),
    )
    finish = results.loc[:, ["driver_id", "finish_position"]].copy()
    finish["finish_position"] = pd.to_numeric(finish["finish_position"], errors="coerce")
    pre_race = pre_race.merge(finish, on="driver_id", how="left", validate="one_to_one")
    if pre_race["finish_position"].isna().any():
        missing = pre_race.loc[pre_race["finish_position"].isna(), "driver_id"].tolist()
        raise DataContractError(
            f"Missing official finishing positions for {season} round {round_number}: {missing}"
        )
    finish_position = pre_race.pop("finish_position").astype(float)
    finish_position.name = "actual_finish"
    if finish_position.duplicated().any():
        raise DataContractError(f"Duplicate finishing positions for {season} round {round_number}")
    return Race(season, round_number, str(event["event_name"]), pre_race, finish_position)


def build_examples(
    races: Iterable[Race],
    history: History | None = None,
    *,
    update_history: bool,
    recent_window: int = 5,
) -> tuple[list[RaceExample], History]:
    """Create walk-forward features; never use the current race or later races."""
    if recent_window < 1:
        raise ValueError("Recent-form window must be at least one race")
    active_history: History = history if history is not None else {"driver": {}, "team": {}}
    examples: list[RaceExample] = []
    for race in sorted(races, key=lambda item: (item.season, item.round)):
        frame = race.pre_race
        field_size = len(frame)
        if field_size < 2:
            raise DataContractError(f"Too few drivers for {race.season} round {race.round}")
        effective_grid = _effective_grid_positions(frame)
        qualifying_times = frame.loc[:, ["q1_time", "q2_time", "q3_time"]].astype(object).apply(
            pd.to_timedelta, errors="coerce"
        )
        best_qualifying = qualifying_times.min(axis=1)
        pole_time = best_qualifying.min()
        qualifying_gap = (best_qualifying - pole_time).dt.total_seconds()

        driver_records = [
            active_history["driver"].get(driver_id, _HistoryRecord())
            for driver_id in frame["driver_id"]
        ]
        team_records = [
            active_history["team"].get(team_id, _HistoryRecord()) for team_id in frame["team_id"]
        ]
        driver_stats = [
            record.snapshot(recent_window, prior_strength=3.0) for record in driver_records
        ]
        team_stats = [
            record.snapshot(recent_window, prior_strength=5.0) for record in team_records
        ]

        features = pd.DataFrame(
            {
                "qualifying_gap_seconds": qualifying_gap,
                "qualifying_time_missing": best_qualifying.isna().astype(float),
                "driver_recent_finish": [values[0] for values in driver_stats],
                "driver_recent_positions_gained": [values[1] for values in driver_stats],
                "driver_experience": [values[2] for values in driver_stats],
                "team_recent_finish": [values[0] for values in team_stats],
                "team_recent_positions_gained": [values[1] for values in team_stats],
                "team_experience": [values[2] for values in team_stats],
            },
            index=frame.index,
        ).loc[:, FEATURE_NAMES]
        drivers = frame.loc[
            :,
            [
                "driver_id",
                "driver_code",
                "team_id",
                "team_name",
                "grid_position",
                "qualifying_position",
            ],
        ].copy()
        drivers["effective_grid_position"] = effective_grid
        drivers["grid_anchor_score"] = -np.log(effective_grid.to_numpy(dtype=float))
        actual_finish = race.finish_position.to_numpy(dtype=float)
        examples.append(
            RaceExample(
                race.season,
                race.round,
                race.event_name,
                drivers,
                features,
                actual_finish,
            )
        )

        if update_history:
            team_results: dict[str, list[tuple[float, float]]] = {}
            for index, driver_id in enumerate(frame["driver_id"]):
                finish = float(actual_finish[index])
                positions_gained = float(effective_grid.iloc[index] - finish)
                driver_record = active_history["driver"].setdefault(driver_id, _HistoryRecord())
                driver_record.update(finish, positions_gained)
                team_id = str(frame["team_id"].iloc[index])
                team_results.setdefault(team_id, []).append((finish, positions_gained))
            for team_id, results in team_results.items():
                team_record = active_history["team"].setdefault(team_id, _HistoryRecord())
                team_record.update(
                    float(np.mean([result[0] for result in results])),
                    float(np.mean([result[1] for result in results])),
                )
    return examples, active_history


def _effective_grid_positions(frame: pd.DataFrame) -> pd.Series:
    """Place pit-lane/missing-grid drivers after the numbered grid, ordered by qualifying."""
    grid = pd.to_numeric(frame["grid_position"], errors="coerce")
    effective = grid.where(grid > 0).astype(float)
    unnumbered = frame.loc[effective.isna()].copy()
    if not unnumbered.empty:
        qualifying = pd.to_numeric(unnumbered["qualifying_position"], errors="coerce")
        order = qualifying.fillna(float(len(frame)) + 1.0).sort_values(kind="stable").index
        next_position = int(effective.max()) + 1 if effective.notna().any() else 1
        for offset, index in enumerate(order):
            effective.loc[index] = next_position + offset
    return effective


class FinishingOrderModel:
    """Grid-anchored Plackett–Luce model with Monte Carlo position probabilities."""

    def __init__(
        self,
        feature_names: tuple[str, ...],
        medians: np.ndarray,
        means: np.ndarray,
        scales: np.ndarray,
        weights: np.ndarray,
        training_seasons: tuple[int, int],
        recent_window: int,
        l2: float,
    ) -> None:
        self.feature_names = feature_names
        self.medians = medians
        self.means = means
        self.scales = scales
        self.weights = weights
        self.training_seasons = training_seasons
        self.recent_window = recent_window
        self.l2 = l2

    @classmethod
    def fit(
        cls,
        examples: list[RaceExample],
        *,
        recent_window: int = 5,
        l2: float = 1.0,
        max_iterations: int = 500,
    ) -> FinishingOrderModel:
        if not examples:
            raise ValueError("At least one training race is required")
        all_features = pd.concat([example.features for example in examples], ignore_index=True)
        medians = all_features.median(axis=0).fillna(0.0).to_numpy(dtype=float)
        filled = all_features.fillna(pd.Series(medians, index=all_features.columns))
        means = filled.mean(axis=0).to_numpy(dtype=float)
        scales = filled.std(axis=0, ddof=0).to_numpy(dtype=float)
        scales = np.where(scales > 1e-8, scales, 1.0)
        ordered = [
            _OrderedRace(
                (
                    example.features.fillna(pd.Series(medians, index=FEATURE_NAMES)).to_numpy(float)
                    - means
                )
                / scales,
                example.drivers["grid_anchor_score"].to_numpy(dtype=float),
                np.argsort(example.actual_finish, kind="stable"),
            )
            for example in examples
        ]

        def objective(weights: np.ndarray) -> tuple[float, np.ndarray]:
            loss = 0.5 * l2 * float(weights @ weights)
            gradient = l2 * weights.copy()
            for race in ordered:
                matrix = race.matrix[race.order]
                scores = race.base_scores[race.order] + matrix @ weights
                max_score = float(np.max(scores))
                exp_scores = np.exp(scores - max_score)
                suffix_mass = np.cumsum(exp_scores[::-1])[::-1]
                suffix_features = np.cumsum((exp_scores[:, None] * matrix)[::-1], axis=0)[::-1]
                normalizers = max_score + np.log(suffix_mass)
                expected_features = suffix_features[:-1] / suffix_mass[:-1, None]
                loss += float(np.sum(normalizers[:-1] - scores[:-1]))
                gradient += expected_features.sum(axis=0) - matrix[:-1].sum(axis=0)
            loss /= len(ordered)
            gradient /= len(ordered)
            return float(loss), gradient

        result = minimize(
            objective,
            np.zeros(len(FEATURE_NAMES), dtype=float),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": max_iterations, "ftol": 1e-10},
        )
        if not result.success:
            raise RuntimeError(f"Finishing-order optimization failed: {result.message}")
        seasons = [example.season for example in examples]
        return cls(
            FEATURE_NAMES,
            medians,
            means,
            scales,
            np.asarray(result.x, dtype=float),
            (min(seasons), max(seasons)),
            recent_window,
            l2,
        )

    def _transform(self, features: pd.DataFrame) -> np.ndarray:
        aligned = features.loc[:, self.feature_names]
        filled = aligned.fillna(pd.Series(self.medians, index=self.feature_names))
        return (filled.to_numpy(dtype=float) - self.means) / self.scales

    def predict(self, example: RaceExample, *, samples: int = 4000, seed: int = 0) -> RacePrediction:
        if samples < 1:
            raise ValueError("Probability samples must be at least 1")
        scores = (
            example.drivers["grid_anchor_score"].to_numpy(dtype=float)
            + self._transform(example.features) @ self.weights
        )
        driver_count = len(scores)
        rng = np.random.default_rng(seed)
        gumbel_scores = scores + rng.gumbel(size=(samples, driver_count))
        orders = np.argsort(-gumbel_scores, axis=1)
        counts = np.zeros((driver_count, driver_count), dtype=np.int64)
        position_indices = np.tile(np.arange(driver_count), samples)
        np.add.at(counts, (orders.ravel(), position_indices), 1)
        probabilities = counts / samples
        probability_frame = pd.DataFrame(
            probabilities,
            index=example.drivers["driver_id"],
            columns=range(1, driver_count + 1),
        )
        expected = probabilities @ np.arange(1, driver_count + 1)
        order = np.argsort(expected, kind="stable")
        predicted_position = np.empty(driver_count, dtype=int)
        predicted_position[order] = np.arange(1, driver_count + 1)
        table = example.drivers.copy()
        table["predicted_position"] = predicted_position
        table["expected_position"] = expected
        table["win_probability"] = probabilities[:, 0]
        return RacePrediction(table, probability_frame)

    def save(self, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        value = {
            "model_type": "linear_plackett_luce",
            "feature_names": list(self.feature_names),
            "medians": self.medians.tolist(),
            "means": self.means.tolist(),
            "scales": self.scales.tolist(),
            "weights": self.weights.tolist(),
            "training_seasons": list(self.training_seasons),
            "grid_anchor": "negative_log_effective_grid_position",
            "recent_window": self.recent_window,
            "l2": self.l2,
        }
        destination.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, source: Path) -> FinishingOrderModel:
        value = json.loads(source.read_text(encoding="utf-8"))
        if value.get("model_type") != "linear_plackett_luce":
            raise ValueError("Not a Slipstream Plackett–Luce model file")
        if value.get("grid_anchor") != "negative_log_effective_grid_position":
            raise ValueError("Model file does not use the effective-grid anchor")
        return cls(
            tuple(value["feature_names"]),
            np.asarray(value["medians"], dtype=float),
            np.asarray(value["means"], dtype=float),
            np.asarray(value["scales"], dtype=float),
            np.asarray(value["weights"], dtype=float),
            tuple(value["training_seasons"]),
            int(value["recent_window"]),
            float(value["l2"]),
        )


@dataclass(frozen=True, slots=True)
class _OrderedRace:
    matrix: np.ndarray
    base_scores: np.ndarray
    order: np.ndarray
