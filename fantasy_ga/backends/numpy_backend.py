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

    def _create_random_rows(self, n_pop: int) -> np.ndarray:
        if n_pop == 0:
            return np.empty((0, self._n_pos), dtype=np.intp)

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

        return rows

    def _calc_scores_rows(self, rows: np.ndarray) -> np.ndarray:
        if len(rows) == 0:
            return np.empty(0, dtype=float)
        salaries = self._salaries[rows].sum(axis=1)
        fpts = self._fpts[rows].sum(axis=1)
        sorted_r = np.sort(rows, axis=1)
        all_unique = np.all(sorted_r[:, 1:] != sorted_r[:, :-1], axis=1)
        valid = (salaries <= self._salary_cap) & all_unique
        return np.where(valid, fpts, -1.0)

    def _breed_rows(
        self, rows: np.ndarray, scores: np.ndarray, n_breed: int
    ) -> np.ndarray:
        if len(scores) == 0:
            return rows
        n_elites = min(len(scores), max(2, n_breed // 4))
        elite_idx = np.argpartition(-scores, n_elites - 1)[:n_elites]
        elites = rows[elite_idx]
        if n_breed == 0:
            return elites

        p1 = elites[self._rng.integers(0, n_elites, size=n_breed)]
        p2 = elites[self._rng.integers(0, n_elites, size=n_breed)]
        mask = self._rng.integers(0, 2, size=(n_breed, self._n_pos), dtype=bool)
        new_rows = np.where(mask, p1, p2)
        return np.vstack([elites, new_rows])

    def _mutate_rows(self, rows: np.ndarray, n_mutate: int) -> np.ndarray:
        if n_mutate == 0 or len(rows) == 0:
            return rows

        mutate_idx = self._rng.integers(0, rows.shape[0], size=n_mutate)
        mutated = rows[mutate_idx].copy()

        # First swap for all n_mutate lineups
        slots1 = self._rng.integers(0, self._n_pos, size=n_mutate)
        for j, cands in enumerate(self._pos_candidates):
            mask = slots1 == j
            count = int(mask.sum())
            if count:
                mutated[mask, j] = cands[self._rng.integers(0, len(cands), size=count)]

        # Second swap on odd indices (when n_pos >= 2)
        if self._n_pos >= 2 and n_mutate > 1:
            odd_idx = np.arange(1, n_mutate, 2)
            slots2 = self._rng.integers(0, self._n_pos, size=len(odd_idx))
            for j, cands in enumerate(self._pos_candidates):
                sub = odd_idx[slots2 == j]
                if len(sub):
                    mutated[sub, j] = cands[
                        self._rng.integers(0, len(cands), size=len(sub))
                    ]

        return np.vstack([rows, mutated])

    def create_random_lineups(self, n_pop: int) -> np.ndarray:
        return self._ids[self._create_random_rows(n_pop)]

    def calc_scores(self, lineups: np.ndarray) -> np.ndarray:
        return self._calc_scores_rows(self._ids_to_rows(lineups))

    def breed(
        self, lineups: np.ndarray, scores: np.ndarray, n_breed: int
    ) -> np.ndarray:
        return self._ids[self._breed_rows(self._ids_to_rows(lineups), scores, n_breed)]

    def mutate(self, lineups: np.ndarray, n_mutate: int) -> np.ndarray:
        return self._ids[self._mutate_rows(self._ids_to_rows(lineups), n_mutate)]

    def fit(
        self,
        n_pop: int,
        n_gen: int,
        n_breed: int,
        n_mutate: int,
        n_compound: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        rows = self._create_random_rows(n_pop)
        for _ in range(n_compound):
            scores = self._calc_scores_rows(rows)
            for _ in range(n_gen):
                rows = self._breed_rows(rows, scores, n_breed)
                rows = self._mutate_rows(rows, n_mutate)
                scores = self._calc_scores_rows(rows)
            rows = np.vstack([rows, self._create_random_rows(n_pop)])
        scores = self._calc_scores_rows(rows)
        return self._ids[rows], scores
