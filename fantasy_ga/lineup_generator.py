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

    def set_matrix(self, m: np.array):
        """
        Set the player matrix directly using numpy array.

        Args:
            m (np.array): Player matrix where each row consists of id, salary, fpts followed by a vector of positions for the corresponding sport.
        """
        self.m = m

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
        scores = []
        for lineup in self.lineups:
            sal, fpts = self.m[np.isin(self.m[:, 0], lineup.astype(int))][
                :, [1, 2]
            ].sum(axis=0)
            scores.append(fpts) if sal <= self._salary_cap and len(
                np.unique(lineup)
            ) == len(self._positions) else scores.append(-1)
        self.scores = np.array(scores)

    def create_random_lineups(self) -> np.ndarray:
        """
        Create random lineups.

        Returns:
            np.array: An array of random lineups satisfying the position constraints.
        """
        lineups = []

        for _ in range(self._mc.n_pop):
            lineup = []
            for pos_key in range(self.pos_start_idx, self.m.shape[1]):
                candidate_ids = self.m[self.m[:, pos_key] == 1][:, 0]
                searching = True
                while searching:
                    candidate = np.random.choice(candidate_ids)
                    if candidate not in lineup:
                        lineup.append(candidate)
                        searching = False
            lineups.append(lineup)
        return np.array(lineups)

    def breed(self):
        """
        Create new lineups by randomising the elements from the top two lineups in terms of scores.
        """
        new_lineups = []
        parents_idx = (-self.scores).argsort()[:2]
        parents = self.lineups.take(parents_idx, 0)

        for _ in range(self._mc.n_breed):
            if np.array_equal(*parents):
                self.lineups = parents
                return
            else:
                breed_idx = np.random.choice(2, len(self._positions))
                new_lineups.append([parents[p, idx] for idx, p in enumerate(breed_idx)])
        self.lineups = np.vstack([parents, np.array(new_lineups)])

    def mutate(self):
        """
        Create new lineups by randomly swapping elements
        """
        mutate_idx = np.random.choice(self.lineups.shape[0], self._mc.n_mutate)

        for idx in mutate_idx:
            searching = True
            while searching:
                # Search for two rows where positions are swappable
                mutant = self.m[np.random.choice(self.m.shape[0]), :]
                original = self.m[
                    self.m[:, 0] == np.random.choice(self.lineups[idx]).astype(int), :
                ][0]
                eligible_pos = np.where(
                    mutant[self.pos_start_idx :].astype(bool)
                    & original[self.pos_start_idx :].astype(bool)
                )[0]
                if len(eligible_pos) > 0:
                    searching = False
            swap_pos = np.random.choice(eligible_pos)
            self.lineups = np.vstack([self.lineups, self.lineups[idx]])
            self.lineups[-1, swap_pos] = mutant[0]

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
