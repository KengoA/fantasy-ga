"""
LineupGenerator to read csv files, optimize the player lineup, and return the list of lineups.
"""

import csv
from collections.abc import Sequence
from typing import Any

from fantasy_ga.backends import EngineBackend, get_backend
from fantasy_ga.configs import (
    POSITIONS,
    SALARY_CAPS,
    ContestConfig,
    League,
    ModelConfig,
    Site,
)


def _encode_teams(teams: Sequence[str | int]) -> list[int]:
    label_to_id: dict[str | int, int] = {}
    encoded: list[int] = []
    next_id = 0
    for raw in teams:
        if isinstance(raw, str):
            key: str | int = raw.strip()
            if not key:
                encoded.append(next_id)
                next_id += 1
                continue
        else:
            key = int(raw)
        tid = label_to_id.get(key)
        if tid is None:
            tid = next_id
            label_to_id[key] = tid
            next_id += 1
        encoded.append(tid)
    return encoded


class LineupGenerator:
    def __init__(
        self,
        cc: ContestConfig,
        mc: ModelConfig,
        backend: str | EngineBackend = "auto",
    ):
        """
        Initialize the LineupGenerator.

        Args:
            cc (ContestConfig): Contest configuration including site and league information.
            mc (ModelConfig): Model configuration including parameters for the genetic algorithm.
            backend (str | EngineBackend): Compute backend ("auto", "rust", "numpy", or EngineBackend instance).
        """
        self._cc: ContestConfig = cc
        self._mc: ModelConfig = mc
        self._positions: list[str] = POSITIONS[self._cc.site][self._cc.league]
        self._salary_cap: int = SALARY_CAPS[self._cc.site][self._cc.league]
        self._backend: EngineBackend = get_backend(backend)
        self.id_to_name: dict = {}
        self.id_to_salary: dict = {}
        self.id_to_team: dict[int, str] = {}
        self._internal_to_external_id: dict[int, str] = {}
        self.m: Any = None
        self._loaded_m: Any = None
        self._team_ids: list[int] | None = None
        self._loaded_teams: list[int] | None = None
        self.lineups: Any = []
        self.scores: Any = []
        self.pos_start_idx: int = 3

    def _sync_backend(self) -> None:
        if self.m is not self._loaded_m or self._team_ids is not self._loaded_teams:
            self._backend.set_matrix(self.m, self.pos_start_idx, self._salary_cap)
            if (
                self._cc.max_players_per_team is not None
                or self._cc.min_teams is not None
            ):
                if self._team_ids is None:
                    raise ValueError(
                        "Team constraints require player team data (via read_csv or set_matrix(..., teams=...))"
                    )
                setter = getattr(self._backend, "set_team_constraints", None)
                if setter is None:
                    raise NotImplementedError(
                        f"Backend {type(self._backend).__name__} does not support team constraints"
                    )
                setter(
                    self._team_ids,
                    self._cc.max_players_per_team,
                    self._cc.min_teams,
                )
            self._loaded_m = self.m
            self._loaded_teams = self._team_ids

    def encode_position(self, s: str) -> list[int]:
        """
        Encode a position name in a string format into a binary vector representation.
        For example, PG/SG (Point Guard/Shooting Guard) is [1,1,0,0,0,0,0,1] where the first two 1s represent
        PG and SG and the last one UTIL (Utility) which is 1 for any position.

        Args:
            s (str): position name

        Returns:
            list[int]: a binary vector of positions where 1 represents this position being applicable
        """
        res = [0] * len(self._positions)
        for pos in s.split("/"):
            for i in range(len(self._positions)):
                if pos in self._positions[i].split("/"):
                    res[i] = 1
                    # break if no duplicate positions allowed in the lineup
                    if len(self._positions) == len(set(self._positions)):
                        break
        return res

    def _expand_fd_positions(self, pos_str: str) -> str:
        """Add FLEX/UTIL eligibility when FanDuel CSV omits Roster Position."""
        positions = set(pos_str.split("/"))
        if self._cc.league == League.NFL and positions & {"RB", "WR", "TE"}:
            return f"{pos_str}/FLEX"
        if self._cc.league == League.MLB and not positions <= {"P"}:
            return f"{pos_str}/UTIL"
        if self._cc.league == League.NHL and not positions <= {"G"}:
            return f"{pos_str}/UTIL"
        return pos_str

    def read_csv(self, filepath: str):
        """
        Read a CSV file from contest sites and constructs dictionary for player name, id, and salary
        and sets the player matrix consisting of name, id, salary and the position vector.

        Args:
            filepath (str): Path to the CSV file
        """
        with open(filepath) as f:
            reader = csv.DictReader(f)
            players = []
            raw_teams: list[str] = []
            if self._cc.site == Site.DK:
                for row in reader:
                    player_id = int(row["ID"])
                    salary = int(row["Salary"])
                    team = (row.get("TeamAbbrev") or "").strip()
                    self.id_to_name[player_id] = row["Name"]
                    self.id_to_salary[player_id] = salary
                    self.id_to_team[player_id] = team
                    raw_teams.append(team)
                    players.append(
                        [player_id, salary, float(row["AvgPointsPerGame"])]
                        + self.encode_position(row["Roster Position"])
                    )
            elif self._cc.site == Site.FD:
                for idx, row in enumerate(reader):
                    salary = int(row["Salary"])
                    fpts = float(row["FPPG"] or 0.0)
                    team = (row.get("Team") or "").strip()
                    name = (
                        row.get("Nickname")
                        or f"{row.get('First Name', '')} {row.get('Last Name', '')}".strip()
                    )
                    pos_str = row.get("Roster Position") or self._expand_fd_positions(
                        row["Position"]
                    )
                    self._internal_to_external_id[idx] = row["Id"]
                    self.id_to_name[idx] = name
                    self.id_to_salary[idx] = salary
                    self.id_to_team[idx] = team
                    raw_teams.append(team)
                    players.append([idx, salary, fpts] + self.encode_position(pos_str))
            else:
                raise ValueError(f"Unsupported site: {self._cc.site}")
        self.set_matrix(players, teams=raw_teams if any(raw_teams) else None)

    def set_matrix(self, m: Any, teams: Sequence[str | int] | None = None):
        """
        Set the player matrix directly using a 2D sequence or numpy array.

        Args:
            m (Sequence[Sequence[float]] | np.ndarray): Player matrix where each row consists of id, salary, fpts followed by a vector of positions for the corresponding sport.
            teams (Sequence[str | int], optional): Team identifier per player row for team-stacking constraints.
        """
        if teams is not None:
            if len(teams) != len(m):
                raise ValueError(
                    f"teams length ({len(teams)}) must match player count ({len(m)})"
                )
            self._team_ids = _encode_teams(teams)
        else:
            self._team_ids = None
        self.m = m
        self._loaded_m = None
        self._sync_backend()

    def export_csv(self, filepath: str, top_n: int = None, min_diff: int = 1):
        """
        Export the lineups in a CSV format submittable in the contest.

        Args:
            filepath (str): Path to the output CSV file
            top_n (int, optional): Top N lineups to output. Defaults to None.
            min_diff (int, optional): Minimum differing players between exported lineups. Defaults to 1.
        """
        n = top_n if top_n else min(500, len(self.lineups))
        lineups, _ = self.get_top_n_lineups(n, min_diff=min_diff)

        with open(filepath, "w") as f:
            w = csv.writer(f)
            w.writerow(self._positions)
            for lineup in lineups:
                w.writerow(
                    [
                        self._internal_to_external_id.get(int(_id), int(_id))
                        for _id in lineup
                    ]
                )

    def get_top_n_lineups(self, n: int, min_diff: int = 1) -> tuple[Any, Any]:
        """
        Get the top N lineups based on predicted Fantasy Point totals.

        Args:
            n (int): Number of lineups to return
            min_diff (int, optional): Minimum differing players between returned lineups (0 allows duplicates). Defaults to 1.

        Returns:
            tuple: `(lineups, scores)` sorted by highest to lowest FPTS scores
        """
        is_numpy = hasattr(self.scores, "argsort") and hasattr(self.lineups, "take")
        if is_numpy:
            sorted_idx = (-self.scores).argsort().astype(int)
        else:
            sorted_idx = sorted(
                range(len(self.scores)), key=lambda i: self.scores[i], reverse=True
            )

        if min_diff <= 0:
            selected = sorted_idx[:n]
        else:
            selected = []
            selected_sets: list[frozenset[int]] = []
            for idx in sorted_idx:
                player_set = frozenset(int(pid) for pid in self.lineups[idx])
                if all(len(player_set - s) >= min_diff for s in selected_sets):
                    selected.append(int(idx))
                    selected_sets.append(player_set)
                    if len(selected) == n:
                        break

        if is_numpy:
            return (
                self.lineups.take(selected, 0),
                self.scores.take(selected, 0),
            )
        return (
            [self.lineups[i] for i in selected],
            [self.scores[i] for i in selected],
        )

    def calc_scores(self):
        """
        Calculate scores for each lineup based on salary cap and position constraints.
        """
        self._sync_backend()
        self.scores = self._backend.calc_scores(self.lineups)

    def create_random_lineups(self) -> Any:
        """
        Create random lineups.

        Returns:
            list[list[int]] | np.ndarray: Random lineups satisfying the position constraints.
        """
        self._sync_backend()
        return self._backend.create_random_lineups(self._mc.n_pop)

    def breed(self):
        """
        Create new lineups by randomising the elements from the top two lineups in terms of scores.
        """
        self._sync_backend()
        self.lineups = self._backend.breed(self.lineups, self.scores, self._mc.n_breed)

    def mutate(self):
        """
        Create new lineups by randomly swapping elements
        """
        self._sync_backend()
        self.lineups = self._backend.mutate(self.lineups, self._mc.n_mutate)

    def evolve(self):
        """
        Repeat the breed and mutate processes
        """
        for _ in range(self._mc.n_gen):
            self.breed()
            self.mutate()
            self.calc_scores()

    def fit(self):
        """
        Repeat the evolve process with several initial populations
        """
        self._sync_backend()
        self.lineups, self.scores = self._backend.fit(
            self._mc.n_pop,
            self._mc.n_gen,
            self._mc.n_breed,
            self._mc.n_mutate,
            self._mc.n_compound,
        )
