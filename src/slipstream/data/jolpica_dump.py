"""Load normalized race datasets from a public Jolpica CSV archive."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from zipfile import BadZipFile, ZipFile

import pandas as pd

from slipstream.data.fastf1_pipeline import DataContractError, FastF1Pipeline, RaceDataset

_DRIVER_COLUMNS = [
    "driver_id",
    "driver_code",
    "team_id",
    "team_name",
    "first_name",
    "last_name",
]
_REQUIRED_COLUMNS = {
    "season": ("id", "year"),
    "round": ("id", "season_id", "circuit_id", "number", "name"),
    "circuit": ("id", "country", "locality", "name"),
    "session": ("id", "round_id", "type", "timestamp", "is_cancelled"),
    "roundentry": ("id", "round_id", "team_driver_id"),
    "teamdriver": ("id", "driver_id", "team_id", "season_id"),
    "driver": ("id", "reference", "abbreviation", "forename", "surname"),
    "team": ("id", "reference", "name"),
    "sessionentry": (
        "id",
        "round_entry_id",
        "session_id",
        "position",
        "grid",
        "points",
        "laps_completed",
        "detail",
        "time",
        "is_classified",
    ),
    "lap": ("id", "session_entry_id", "number", "position", "time", "is_deleted"),
    "pitstop": ("id", "session_entry_id", "lap_id", "number", "duration"),
}


class JolpicaDump:
    """A local, bulk-loading source for completed Jolpica rounds."""

    def __init__(self, archive_path: str | Path) -> None:
        self.archive_path = Path(archive_path)
        self.tables: dict[str, pd.DataFrame] = {}
        try:
            with ZipFile(self.archive_path) as archive:
                members = archive.namelist()
                for table, required in _REQUIRED_COLUMNS.items():
                    filename_options = {f"{table}.csv", f"formula_one_{table}.csv"}
                    matches = [
                        member
                        for member in members
                        if Path(member).name in filename_options
                    ]
                    if len(matches) != 1:
                        raise DataContractError(
                            f"Jolpica dump must contain exactly one {table}.csv table"
                        )
                    try:
                        with archive.open(matches[0]) as stream:
                            frame = pd.read_csv(stream, low_memory=False)
                    except (OSError, UnicodeError, ValueError) as error:
                        raise DataContractError(
                            f"Could not read Jolpica dump table {table}.csv: {error}"
                        ) from error
                    missing = [name for name in required if name not in frame.columns]
                    if missing:
                        raise DataContractError(
                            f"Jolpica dump table {table}.csv is missing columns: "
                            + ", ".join(missing)
                        )
                    if frame["id"].isna().any() or frame["id"].duplicated().any():
                        raise DataContractError(
                            f"Jolpica dump table {table}.csv has null or duplicate ids"
                        )
                    self.tables[table] = frame
        except BadZipFile as error:
            raise DataContractError(
                f"Invalid Jolpica CSV archive: {self.archive_path}"
            ) from error

    def has_round(self, year: int, round_number: int) -> bool:
        """Return whether the archive contains a calendar entry for this round."""
        seasons = self.tables["season"]
        season_ids = seasons.loc[seasons["year"].eq(year), "id"]
        if season_ids.empty:
            return False
        rounds = self.tables["round"]
        matches = rounds.loc[
            rounds["season_id"].isin(season_ids) & rounds["number"].eq(round_number)
        ]
        return not matches.empty

    def load_round(self, year: int, round_number: int) -> RaceDataset:
        """Build one dataset, rejecting incomplete or internally inconsistent data."""
        if round_number < 1:
            raise ValueError("Round number must be at least 1")

        season = self._one(
            self.tables["season"].loc[self.tables["season"]["year"].eq(year)],
            f"season {year}",
        )
        rounds = self.tables["round"]
        round_row = self._one(
            rounds.loc[
                rounds["season_id"].eq(season["id"])
                & rounds["number"].eq(round_number)
            ],
            f"{year} round {round_number}",
        )
        circuits = self.tables["circuit"]
        circuit = self._one(
            circuits.loc[circuits["id"].eq(round_row["circuit_id"])],
            f"circuit for {year} round {round_number}",
        )

        sessions = self.tables["session"]
        round_sessions = sessions.loc[sessions["round_id"].eq(round_row["id"])].copy()
        race_sessions = round_sessions.loc[round_sessions["type"].eq("R")]
        race_session = self._one(race_sessions, f"race session for {year} round {round_number}")
        if _boolean(race_session["is_cancelled"], "session.is_cancelled"):
            raise DataContractError(f"Jolpica dump race session for {year} round {round_number} is cancelled")

        drivers = self._round_drivers(round_row, season, round_sessions)
        entries = self._session_entries(round_sessions, drivers)
        race_entries = entries.loc[entries["session_type"].eq("R")].copy()
        if race_entries.empty:
            raise DataContractError(f"Jolpica dump has no race results for {year} round {round_number}")
        self._check_entry_uniqueness(race_entries, "race")
        qualifying_entries = entries.loc[
            entries["session_type"].isin(("Q1", "Q2", "Q3"))
        ].copy()
        if qualifying_entries.empty:
            raise DataContractError(
                f"Jolpica dump has no qualifying results for {year} round {round_number}"
            )
        self._check_entry_uniqueness(qualifying_entries, "qualifying")
        qualifying = self._qualifying(qualifying_entries, year, round_number)
        grid = self._keyed(
            race_entries.loc[:, [*_DRIVER_COLUMNS, "grid"]]
            .rename(columns={"grid": "grid_position"})
            .copy(),
            year,
            round_number,
        )
        grid["grid_position"] = _integer(grid["grid_position"], "race grid")

        results = self._results(race_entries, year, round_number)
        laps = self._race_laps(race_entries, year, round_number)
        pit_stops = self._pit_stops(race_entries, year, round_number)

        try:
            event_date = pd.Timestamp(race_session["timestamp"]).isoformat()
        except (TypeError, ValueError) as error:
            raise DataContractError("Jolpica dump race session has an invalid timestamp") from error
        if race_session["timestamp"] is pd.NaT or pd.isna(race_session["timestamp"]):
            raise DataContractError("Jolpica dump race session has no timestamp")
        session_types = set(round_sessions["type"].dropna().astype(str).str.upper())
        metadata = {
            "season": year,
            "round": round_number,
            "event_name": str(round_row["name"]),
            "official_event_name": str(round_row["name"]),
            "country": str(circuit["country"]),
            "location": str(circuit["locality"]),
            "event_date": event_date,
            "event_format": (
                "sprint" if session_types.intersection({"S", "SR", "SPRINT"}) else "conventional"
            ),
            "source": "Jolpica public Formula 1 CSV dump",
        }
        return RaceDataset(
            event=metadata,
            qualifying=qualifying,
            grid=grid,
            results=results,
            laps=laps,
            pit_stops=pit_stops,
        )

    def _one(self, frame: pd.DataFrame, description: str) -> pd.Series[Any]:
        if len(frame) != 1:
            raise DataContractError(
                f"Jolpica dump expected exactly one {description}, found {len(frame)}"
            )
        return frame.iloc[0]

    def _round_drivers(
        self,
        round_row: pd.Series[Any],
        season: pd.Series[Any],
        sessions: pd.DataFrame,
    ) -> pd.DataFrame:
        session_ids = sessions.loc[
            sessions["type"].isin(("Q1", "Q2", "Q3", "R")), "id"
        ]
        sessionentries = self.tables["sessionentry"]
        participant_ids = sessionentries.loc[
            sessionentries["session_id"].isin(session_ids), "round_entry_id"
        ].unique()
        roundentries = self.tables["roundentry"]
        selected = roundentries.loc[
            roundentries["round_id"].eq(round_row["id"])
            & roundentries["id"].isin(participant_ids)
        ][["id", "team_driver_id"]].rename(columns={"id": "round_entry_id"})
        if selected.empty:
            raise DataContractError("Jolpica dump round has no participating entries")

        teamdrivers = self.tables["teamdriver"].rename(columns={"id": "team_driver_id"})
        drivers = self.tables["driver"].rename(
            columns={
                "id": "driver_table_id",
                "reference": "driver_id",
                "abbreviation": "driver_code",
                "forename": "first_name",
                "surname": "last_name",
            }
        )
        teams = self.tables["team"].rename(
            columns={"id": "team_table_id", "reference": "team_id", "name": "team_name"}
        )
        try:
            selected = selected.merge(
                teamdrivers[
                    ["team_driver_id", "driver_id", "team_id", "season_id"]
                ].rename(columns={"driver_id": "driver_table_id", "team_id": "team_table_id"}),
                on="team_driver_id",
                how="left",
                validate="many_to_one",
            )
            selected = selected.merge(
                drivers[
                    [
                        "driver_table_id",
                        "driver_id",
                        "driver_code",
                        "first_name",
                        "last_name",
                    ]
                ],
                on="driver_table_id",
                how="left",
                validate="many_to_one",
            )
            selected = selected.merge(
                teams[["team_table_id", "team_id", "team_name"]],
                on="team_table_id",
                how="left",
                validate="many_to_one",
            )
        except ValueError as error:
            raise DataContractError(f"Invalid Jolpica dump driver relationships: {error}") from error
        if selected[_DRIVER_COLUMNS].isna().any().any():
            raise DataContractError("Jolpica dump round contains an unresolved driver or team")
        if not selected["season_id"].eq(season["id"]).all():
            raise DataContractError("Jolpica dump round entry belongs to a different season")
        if selected["driver_id"].duplicated().any():
            raise DataContractError("Jolpica dump round contains duplicate drivers")
        selected = selected.copy()
        for column in _DRIVER_COLUMNS:
            selected[column] = selected[column].astype(str)
        return selected[["round_entry_id", *_DRIVER_COLUMNS]]

    def _session_entries(
        self, sessions: pd.DataFrame, drivers: pd.DataFrame
    ) -> pd.DataFrame:
        sessions = sessions.loc[sessions["type"].isin(("Q1", "Q2", "Q3", "R"))]
        sessionentries = self.tables["sessionentry"]
        selected = sessionentries.loc[sessionentries["session_id"].isin(sessions["id"])].copy()
        selected = selected.rename(columns={"id": "session_entry_id"})
        session_info = sessions[["id", "type"]].rename(
            columns={"id": "session_id", "type": "session_type"}
        )
        try:
            selected = selected.merge(
                session_info, on="session_id", how="left", validate="many_to_one"
            )
            selected = selected.merge(
                drivers,
                on="round_entry_id",
                how="left",
                validate="many_to_one",
            )
        except ValueError as error:
            raise DataContractError(f"Invalid Jolpica dump session relationships: {error}") from error
        if selected["driver_id"].isna().any():
            raise DataContractError("Jolpica dump session entry has no matching round entry")
        return selected

    @staticmethod
    def _check_entry_uniqueness(entries: pd.DataFrame, description: str) -> None:
        if entries.duplicated(["session_id", "driver_id"]).any():
            raise DataContractError(
                f"Jolpica dump has duplicate {description} entries for a driver"
            )

    def _qualifying(
        self, entries: pd.DataFrame, year: int, round_number: int
    ) -> pd.DataFrame:
        stage = entries["session_type"].map({"Q1": 1, "Q2": 2, "Q3": 3})
        selected = (
            entries.assign(_stage=stage)
            .sort_values(["driver_id", "_stage"], kind="stable")
            .drop_duplicates("driver_id", keep="last")
            .copy()
        )
        selected = selected.rename(columns={"position": "qualifying_position"})
        selected["qualifying_position"] = _integer(
            selected["qualifying_position"], "qualifying position"
        )

        laps = self.tables["lap"].rename(columns={"id": "lap_id"})
        qualifying_laps = laps.loc[
            laps["session_entry_id"].isin(entries["session_entry_id"])
        ].copy()
        deleted = qualifying_laps["is_deleted"].map(
            lambda value: _boolean(value, "lap.is_deleted")
        )
        qualifying_laps = qualifying_laps.loc[~deleted].copy()
        qualifying_laps["lap_time"] = _timedeltas(
            qualifying_laps["time"], "qualifying lap time"
        )
        lap_entries = entries[
            ["session_entry_id", "driver_id", "session_type"]
        ]
        qualifying_laps = qualifying_laps.merge(
            lap_entries,
            on="session_entry_id",
            how="left",
            validate="many_to_one",
        )
        minima = (
            qualifying_laps.groupby(["driver_id", "session_type"], sort=False)["lap_time"]
            .min()
            .unstack("session_type")
        )
        for session_type, output_column in (
            ("Q1", "q1_time"),
            ("Q2", "q2_time"),
            ("Q3", "q3_time"),
        ):
            if session_type in minima.columns:
                selected[output_column] = selected["driver_id"].map(minima[session_type])
            else:
                selected[output_column] = pd.NaT
            selected[output_column] = pd.to_timedelta(
                selected[output_column].astype(object), errors="coerce"
            )
        columns = [
            *_DRIVER_COLUMNS,
            "qualifying_position",
            "q1_time",
            "q2_time",
            "q3_time",
        ]
        result = self._keyed(selected.loc[:, columns], year, round_number)
        return result.sort_values("qualifying_position", na_position="last").reset_index(drop=True)

    def _results(
        self, entries: pd.DataFrame, year: int, round_number: int
    ) -> pd.DataFrame:
        results = entries.copy()
        results["finish_position"] = _integer(results["position"], "finish position")
        results["classified_position"] = results["finish_position"].astype("string")
        results["grid_position"] = _integer(results["grid"], "race grid")
        results["points"] = _numeric(results["points"], "race points")
        results["finish_status"] = results["detail"].astype("string")
        results["race_time"] = _timedeltas(results["time"], "race time")
        results["completed_laps"] = _integer(results["laps_completed"], "completed laps")
        columns = [
            *_DRIVER_COLUMNS,
            "finish_position",
            "classified_position",
            "grid_position",
            "points",
            "finish_status",
            "race_time",
            "completed_laps",
        ]
        return self._keyed(results.loc[:, columns], year, round_number)

    def _race_laps(
        self, entries: pd.DataFrame, year: int, round_number: int
    ) -> pd.DataFrame:
        laps = self.tables["lap"].rename(columns={"id": "lap_id"})
        selected = laps.loc[
            laps["session_entry_id"].isin(entries["session_entry_id"])
        ].copy()
        if selected.empty:
            raise DataContractError("Jolpica dump returned no race laps")
        try:
            selected = selected.merge(
                entries[["session_entry_id", *_DRIVER_COLUMNS]],
                on="session_entry_id",
                how="left",
                validate="many_to_one",
            )
        except ValueError as error:
            raise DataContractError(f"Invalid Jolpica dump race laps: {error}") from error
        selected["lap_number"] = _integer(selected["number"], "lap number")
        selected["track_position"] = _integer(selected["position"], "track position")
        selected["lap_time"] = _timedeltas(selected["time"], "race lap time")
        columns = [*_DRIVER_COLUMNS, "lap_number", "track_position", "lap_time"]
        return self._keyed(selected.loc[:, columns], year, round_number)

    def _pit_stops(
        self, entries: pd.DataFrame, year: int, round_number: int
    ) -> pd.DataFrame:
        columns = [
            *_DRIVER_COLUMNS,
            "pit_stop_number",
            "lap_number",
            "pit_stop_duration",
        ]
        pitstops = self.tables["pitstop"].rename(columns={"id": "pit_stop_id"})
        selected = pitstops.loc[
            pitstops["session_entry_id"].isin(entries["session_entry_id"])
        ].copy()
        if selected.empty:
            return self._keyed(pd.DataFrame(columns=columns), year, round_number)
        try:
            selected = selected.merge(
                entries[["session_entry_id", *_DRIVER_COLUMNS]],
                on="session_entry_id",
                how="left",
                validate="many_to_one",
            )
            lap_numbers = self.tables["lap"][["id", "session_entry_id", "number"]].rename(
                columns={"id": "lap_id", "number": "lap_number"}
            )
            selected = selected.merge(
                lap_numbers,
                on="lap_id",
                how="left",
                validate="many_to_one",
                suffixes=("", "_lap"),
            )
        except ValueError as error:
            raise DataContractError(f"Invalid Jolpica dump pit stops: {error}") from error
        if selected["lap_number"].isna().any() or not selected["session_entry_id"].eq(
            selected["session_entry_id_lap"]
        ).all():
            raise DataContractError("Jolpica dump pit stop has an invalid race lap reference")
        selected["pit_stop_number"] = _integer(selected["number"], "pit stop number")
        selected["lap_number"] = _integer(selected["lap_number"], "pit stop lap number")
        selected["pit_stop_duration"] = _timedeltas(selected["duration"], "pit stop duration")
        return self._keyed(selected.loc[:, columns], year, round_number)

    @staticmethod
    def _keyed(frame: pd.DataFrame, year: int, round_number: int) -> pd.DataFrame:
        keyed = frame.copy().reset_index(drop=True)
        keyed.insert(0, "round", round_number)
        keyed.insert(0, "season", year)
        return keyed


class DumpFastF1Pipeline(FastF1Pipeline):
    """Prefer complete local dump rounds and use FastF1 for everything else."""

    def __init__(
        self, cache_dir: Path, output_dir: Path, archive_path: str | Path
    ) -> None:
        super().__init__(cache_dir, output_dir)
        self.dump = JolpicaDump(archive_path)

    def load_round(self, year: int, round_number: int) -> RaceDataset:
        self.validate_season(year)
        if round_number < 1:
            raise ValueError("Round number must be at least 1")
        if self.dump.has_round(year, round_number):
            try:
                return self.dump.load_round(year, round_number)
            except DataContractError:
                # An archive snapshot can end midway through a round. The live
                # source remains authoritative for those incomplete rounds.
                pass
        return super().load_round(year, round_number)


def _numeric(series: pd.Series[Any], description: str) -> pd.Series[Any]:
    try:
        return pd.to_numeric(series, errors="raise")
    except (TypeError, ValueError) as error:
        raise DataContractError(f"Jolpica dump has invalid {description}") from error


def _integer(series: pd.Series[Any], description: str) -> pd.Series[Any]:
    numeric = _numeric(series, description)
    try:
        return numeric.astype("Int64")
    except (TypeError, ValueError) as error:
        raise DataContractError(f"Jolpica dump has invalid {description}") from error


def _timedeltas(series: pd.Series[Any], description: str) -> pd.Series[Any]:
    def parse(value: Any) -> pd.Timedelta:
        if pd.isna(value):
            return pd.NaT
        text = str(value).strip()
        try:
            if ":" not in text:
                return pd.to_timedelta(float(text), unit="seconds")
            return pd.to_timedelta(text)
        except (TypeError, ValueError) as error:
            raise DataContractError(
                f"Jolpica dump has invalid {description}: {value!r}"
            ) from error

    return series.map(parse)


def _boolean(value: Any, description: str) -> bool:
    if isinstance(value, bool):
        return value
    if pd.isna(value):
        raise DataContractError(f"Jolpica dump has missing {description}")
    normalized = str(value).strip().lower()
    if normalized in {"t", "true", "1", "yes"}:
        return True
    if normalized in {"f", "false", "0", "no"}:
        return False
    raise DataContractError(f"Jolpica dump has invalid {description}: {value!r}")
