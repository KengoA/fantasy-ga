"""Vectorized NumPy implementation of the GA engine backend."""

import numpy as np


class NumPyBackend:
    """Default vectorized NumPy backend for LineupGenerator."""

    def __init__(self) -> None:
        self._rng = np.random.default_rng()
        self._salary_cap: int = 0
        self._pos_start_idx: int = 3
        self._n_pos: int = 0
        self._ids: np.ndarray | None = None
        self._salaries: np.ndarray | None = None
        self._fpts: np.ndarray | None = None
        self._pos_matrix: np.ndarray | None = None
        self._pos_candidates: list[np.ndarray] = []
        self._sorted_order: np.ndarray | None = None
        self._sorted_ids: np.ndarray | None = None

    def set_matrix(
        self, m: list[list[float]] | np.ndarray, pos_start_idx: int, salary_cap: int
    ) -> None:
        arr = np.asarray(m)
        self._pos_start_idx = pos_start_idx
        self._salary_cap = salary_cap
        self._ids = arr[:, 0].astype(int)
        self._salaries = arr[:, 1]
        self._fpts = arr[:, 2]
        self._pos_matrix = arr[:, pos_start_idx:].astype(bool)
        self._n_pos = self._pos_matrix.shape[1]
        self._pos_candidates = [
            np.flatnonzero(self._pos_matrix[:, j]) for j in range(self._n_pos)
        ]
        self._sorted_order = np.argsort(self._ids)
        self._sorted_ids = self._ids[self._sorted_order]

    def _ids_to_rows(self, lineups: np.ndarray) -> np.ndarray:
        return self._sorted_order[
            np.searchsorted(self._sorted_ids, lineups.astype(int))
        ]

    def create_random_lineups(self, n_pop: int) -> np.ndarray:
        if n_pop == 0:
            return np.empty((0, self._n_pos), dtype=self._ids.dtype)

        rows = np.empty((n_pop, self._n_pos), dtype=np.intp)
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

    def calc_scores(self, lineups: np.ndarray) -> np.ndarray:
        if len(lineups) == 0:
            return np.empty(0, dtype=float)
        rows = self._ids_to_rows(lineups)
        salaries = self._salaries[rows].sum(axis=1)
        fpts = self._fpts[rows].sum(axis=1)
        sorted_r = np.sort(rows, axis=1)
        all_unique = np.all(sorted_r[:, 1:] != sorted_r[:, :-1], axis=1)
        valid = (salaries <= self._salary_cap) & all_unique
        return np.where(valid, fpts, -1.0)

    def breed(
        self, lineups: np.ndarray, scores: np.ndarray, n_breed: int
    ) -> np.ndarray:
        if len(scores) == 0:
            return lineups
        n_elites = min(len(scores), max(2, n_breed // 4))
        elite_idx = (-scores).argsort()[:n_elites]
        elites = lineups.take(elite_idx, 0)
        if n_breed == 0:
            return elites

        p1 = elites[self._rng.integers(0, n_elites, size=n_breed)]
        p2 = elites[self._rng.integers(0, n_elites, size=n_breed)]
        mask = self._rng.integers(0, 2, size=(n_breed, self._n_pos), dtype=bool)
        new_lineups = np.where(mask, p1, p2)
        return np.vstack([elites, new_lineups])

    def mutate(self, lineups: np.ndarray, n_mutate: int) -> np.ndarray:
        if n_mutate == 0 or len(lineups) == 0:
            return lineups

        mutate_idx = self._rng.integers(0, lineups.shape[0], size=n_mutate)
        mutated = lineups[mutate_idx].copy()
        orig_rows = self._ids_to_rows(mutated)
        n_players = len(self._ids)

        for i in range(n_mutate):
            n_swaps = 2 if (i % 2 == 1 and self._n_pos >= 2) else 1
            for _ in range(n_swaps):
                while True:
                    mutant_row = int(self._rng.integers(0, n_players))
                    pos_slot = int(self._rng.integers(0, self._n_pos))
                    orig_row = int(orig_rows[i, pos_slot])
                    shared = np.flatnonzero(
                        self._pos_matrix[mutant_row] & self._pos_matrix[orig_row]
                    )
                    if len(shared) > 0:
                        swap_pos = int(shared[self._rng.integers(0, len(shared))])
                        mutated[i, swap_pos] = self._ids[mutant_row]
                        orig_rows[i, swap_pos] = mutant_row
                        break

        return np.vstack([lineups, mutated])

    def fit(
        self,
        n_pop: int,
        n_gen: int,
        n_breed: int,
        n_mutate: int,
        n_compound: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        lineups = self.create_random_lineups(n_pop)
        for _ in range(n_compound):
            scores = self.calc_scores(lineups)
            for _ in range(n_gen):
                lineups = self.breed(lineups, scores, n_breed)
                lineups = self.mutate(lineups, n_mutate)
                scores = self.calc_scores(lineups)
            lineups = np.vstack([lineups, self.create_random_lineups(n_pop)])
        scores = self.calc_scores(lineups)
        return lineups, scores
