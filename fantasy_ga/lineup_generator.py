"""
LineupGenerator to read csv files, optimize the player lineup, and return the list of lineups.
"""

import csv

import numpy as np

from fantasy_ga.configs import (
    POSITIONS,
    SALARY_CAPS,
    ContestConfig,
    League,
    ModelConfig,
    Site,
)


class LineupGenerator:
    def __init__(
        self,
        cc: ContestConfig,
        mc: ModelConfig,
    ):
        """
        Initialize the LineupGenerator.

        Args:
            cc (ContestConfig): Contest configuration including site and league information.
            mc (ModelConfig): Model configuration including parameters for the genetic algorithm.
        """
        self._cc: ContestConfig = cc
        self._mc: ModelConfig = mc
        self._positions: list[str] = POSITIONS[self._cc.site][self._cc.league]
        self._salary_cap: int = SALARY_CAPS[self._cc.site][self._cc.league]
        self.id_to_name: dict = {}
        self.id_to_salary: dict = {}
        self._internal_to_external_id: dict[int, str] = {}
        self.m: np.ndarray = None
        self.lineups: np.ndarray = []
        self.scores: np.ndarray = []
        self.pos_start_idx: int = 3
        self._rng = np.random.default_rng()
        self._ids: np.ndarray | None = None
        self._salaries: np.ndarray | None = None
        self._fpts: np.ndarray | None = None
        self._pos_matrix: np.ndarray | None = None
        self._pos_candidates: list[np.ndarray] = []
        self._sorted_order: np.ndarray | None = None
        self._sorted_ids: np.ndarray | None = None

    def _prepare_matrix(self) -> None:
        """Precompute vectorized lookup tables from self.m."""
        self._ids = self.m[:, 0].astype(int)
        self._salaries = self.m[:, 1]
        self._fpts = self.m[:, 2]
        self._pos_matrix = self.m[:, self.pos_start_idx :].astype(bool)
        self._pos_candidates = [
            np.flatnonzero(self._pos_matrix[:, j])
            for j in range(self._pos_matrix.shape[1])
        ]
        self._sorted_order = np.argsort(self._ids)
        self._sorted_ids = self._ids[self._sorted_order]

    def _ids_to_rows(self, lineups: np.ndarray) -> np.ndarray:
        """Map an array of player IDs to 0-based row indices in self.m."""
        if self._sorted_ids is None:
            self._prepare_matrix()
        return self._sorted_order[
            np.searchsorted(self._sorted_ids, lineups.astype(int))
        ]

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
            if self._cc.site == Site.DK:
                for row in reader:
                    player_id = int(row["ID"])
                    salary = int(row["Salary"])
                    self.id_to_name[player_id] = row["Name"]
                    self.id_to_salary[player_id] = salary
                    players.append(
                        [player_id, salary, float(row["AvgPointsPerGame"])]
                        + self.encode_position(row["Roster Position"])
                    )
            elif self._cc.site == Site.FD:
                for idx, row in enumerate(reader):
                    salary = int(row["Salary"])
                    fpts = float(row["FPPG"] or 0.0)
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
                    players.append([idx, salary, fpts] + self.encode_position(pos_str))
            else:
                raise ValueError(f"Unsupported site: {self._cc.site}")
        self.m = np.array(players)
        self._prepare_matrix()

    def set_matrix(self, m: np.array):
        """
        Set the player matrix directly using numpy array.

        Args:
            m (np.array): Player matrix where each row consists of id, salary, fpts followed by a vector of positions for the corresponding sport.
        """
        self.m = m
        self._prepare_matrix()

    def export_csv(self, filepath: str, top_n: int = None):
        """
        Export the lineups in a CSV format submittable in the contest.

        Args:
            filepath (str): Path to the output CSV file
            top_n (int, optional): Top N lineups to output. Defaults to None.
        """
        n = top_n if top_n else min(500, len(self.lineups))
        lineups, _ = self.get_top_n_lineups(n)

        with open(filepath, "w") as f:
            w = csv.writer(f)
            w.writerow(self._positions)
            for lineup in lineups:
                w.writerow(
                    [
                        self._internal_to_external_id.get(_id, _id)
                        for _id in lineup.astype(int)
                    ]
                )

    def get_top_n_lineups(self, n: int) -> np.ndarray:
        """
        Get the top N lineups based on predicted Fantasy Point totals.

        Args:
            n (int): Number of lineups to return

        Returns:
            np.ndarray: An array of lineups sorted by highest to lowest FPTS scores
        """
        top_n_scores = (-self.scores).argsort()[:n]
        return (
            self.lineups.take(top_n_scores.astype(int), 0),
            self.scores.take(top_n_scores.astype(int), 0),
        )

    def calc_scores(self):
        """
        Calculate scores for each lineup based on salary cap and position constraints.
        """
        if len(self.lineups) == 0:
            self.scores = np.empty(0, dtype=float)
            return
        rows = self._ids_to_rows(self.lineups)
        salaries = self._salaries[rows].sum(axis=1)
        fpts = self._fpts[rows].sum(axis=1)
        sorted_r = np.sort(rows, axis=1)
        all_unique = np.all(sorted_r[:, 1:] != sorted_r[:, :-1], axis=1)
        valid = (salaries <= self._salary_cap) & all_unique
        self.scores = np.where(valid, fpts, -1.0)

    def create_random_lineups(self) -> np.ndarray:
        """
        Create random lineups.

        Returns:
            np.array: An array of random lineups satisfying the position constraints.
        """
        if self._pos_matrix is None:
            self._prepare_matrix()

        n_pop = self._mc.n_pop
        n_pos = len(self._pos_candidates)
        if n_pop == 0:
            return np.empty((0, n_pos), dtype=self._ids.dtype)

        rows = np.empty((n_pop, n_pos), dtype=np.intp)
        for j, cands in enumerate(self._pos_candidates):
            rows[:, j] = cands[self._rng.integers(0, len(cands), size=n_pop)]

        sorted_r = np.sort(rows, axis=1)
        dup_idx = np.flatnonzero(np.any(sorted_r[:, 1:] == sorted_r[:, :-1], axis=1))
        while len(dup_idx) > 0:
            n_dup = len(dup_idx)
            for j, cands in enumerate(self._pos_candidates):
                rows[dup_idx, j] = cands[self._rng.integers(0, len(cands), size=n_dup)]
            sorted_r = np.sort(rows[dup_idx], axis=1)
            still_dup = np.any(sorted_r[:, 1:] == sorted_r[:, :-1], axis=1)
            dup_idx = dup_idx[still_dup]

        return self._ids[rows]

    def breed(self):
        """
        Create new lineups by randomising the elements from the top two lineups in terms of scores.
        """
        parents_idx = (-self.scores).argsort()[:2]
        parents = self.lineups.take(parents_idx, 0)

        if np.array_equal(*parents):
            self.lineups = parents
            return

        n_pos = len(self._positions)
        mask = self._rng.integers(0, 2, size=(self._mc.n_breed, n_pos))
        new_lineups = parents[mask, np.arange(n_pos)]
        self.lineups = np.vstack([parents, new_lineups])

    def mutate(self):
        """
        Create new lineups by randomly swapping elements
        """
        n_mutate = self._mc.n_mutate
        if n_mutate == 0 or len(self.lineups) == 0:
            return
        if self._pos_matrix is None:
            self._prepare_matrix()

        mutate_idx = self._rng.integers(0, self.lineups.shape[0], size=n_mutate)
        mutated = self.lineups[mutate_idx].copy()
        orig_rows = self._ids_to_rows(mutated)
        n_players = self.m.shape[0]
        n_pos = len(self._positions)

        for i in range(n_mutate):
            while True:
                mutant_row = int(self._rng.integers(0, n_players))
                pos_slot = int(self._rng.integers(0, n_pos))
                orig_row = int(orig_rows[i, pos_slot])
                shared = np.flatnonzero(
                    self._pos_matrix[mutant_row] & self._pos_matrix[orig_row]
                )
                if len(shared) > 0:
                    swap_pos = int(shared[self._rng.integers(0, len(shared))])
                    mutated[i, swap_pos] = self._ids[mutant_row]
                    break

        self.lineups = np.vstack([self.lineups, mutated])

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
        self.lineups = self.create_random_lineups()
        for _ in range(self._mc.n_compound):
            self.calc_scores()
            self.evolve()
            self.lineups = np.vstack([self.lineups, self.create_random_lineups()])
        self.calc_scores()
