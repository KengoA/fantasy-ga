"""Vectorized NumPy implementation of the GA engine backend."""

from collections.abc import Sequence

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
        self._team_ids: np.ndarray | None = None
        self._max_per_team: int | None = None
        self._min_teams: int | None = None

    def set_matrix(
        self, m: list[list[float]] | np.ndarray, pos_start_idx: int, salary_cap: int
    ) -> None:
        arr = np.asarray(m, dtype=float)
        self._pos_start_idx = pos_start_idx
        self._salary_cap = salary_cap
        self._team_ids = None
        self._max_per_team = None
        self._min_teams = None
        if arr.size == 0 or len(arr) == 0:
            self._n_pos = 0
            self._ids = np.empty(0, dtype=int)
            self._salaries = np.empty(0, dtype=float)
            self._fpts = np.empty(0, dtype=float)
            self._pos_matrix = np.empty((0, 0), dtype=bool)
            self._pos_candidates = []
            self._sorted_order = np.empty(0, dtype=np.intp)
            self._sorted_ids = np.empty(0, dtype=int)
            return
        if arr.ndim != 2 or arr.shape[1] <= pos_start_idx:
            raise ValueError("Player matrix must be 2D with position columns")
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

    def set_team_constraints(
        self,
        team_ids: Sequence[int] | None,
        max_players_per_team: int | None = None,
        min_teams: int | None = None,
    ) -> None:
        if team_ids is None or (max_players_per_team is None and min_teams is None):
            self._team_ids = None
            self._max_per_team = None
            self._min_teams = None
            return
        t_arr = np.asarray(team_ids, dtype=int)
        if (
            self._ids is not None
            and len(self._ids) > 0
            and len(t_arr) != len(self._ids)
        ):
            raise ValueError(
                f"team_ids length ({len(t_arr)}) must match player count ({len(self._ids)})"
            )
        if np.any(t_arr < 0):
            raise ValueError("team_ids must be non-negative integers")
        self._team_ids = t_arr
        self._max_per_team = max_players_per_team
        self._min_teams = min_teams

    def _ensure_slots_nonempty(self) -> None:
        for j, cands in enumerate(self._pos_candidates):
            if len(cands) == 0:
                raise ValueError(f"Position slot {j} has no eligible players")

    def _ids_to_rows(self, lineups: np.ndarray) -> np.ndarray:
        target = np.asarray(lineups, dtype=int)
        if target.ndim != 2 or target.shape[1] != self._n_pos:
            raise ValueError(
                f"Lineups must have shape (N, {self._n_pos}), got {target.shape}"
            )
        assert self._sorted_ids is not None and self._sorted_order is not None
        raw_pos = np.searchsorted(self._sorted_ids, target)
        clipped = np.clip(raw_pos, 0, len(self._sorted_ids) - 1)
        if not np.array_equal(self._sorted_ids[clipped], target):
            raise ValueError("Unknown player ID in lineups")
        return self._sorted_order[clipped]

    def _fill_unique_row_fallback(self, slot: np.ndarray) -> bool:
        for _ in range(256):
            ok = True
            for j, cands in enumerate(self._pos_candidates):
                picked = int(cands[self._rng.integers(0, len(cands))])
                if picked in slot[:j]:
                    avail = [int(v) for v in cands if int(v) not in slot[:j]]
                    if not avail:
                        ok = False
                        break
                    picked = avail[int(self._rng.integers(0, len(avail)))]
                slot[j] = picked
            if ok:
                return True
        return False

    def _create_random_rows(self, n_pop: int) -> np.ndarray:
        self._ensure_slots_nonempty()

        rows = np.empty((n_pop, self._n_pos), dtype=np.intp)
        for j, cands in enumerate(self._pos_candidates):
            rows[:, j] = cands[self._rng.integers(0, len(cands), size=n_pop)]

        sorted_r = np.sort(rows, axis=1)
        dup_idx = np.flatnonzero(np.any(sorted_r[:, 1:] == sorted_r[:, :-1], axis=1))
        attempts = 0
        while len(dup_idx) > 0 and attempts < 128:
            attempts += 1
            n_dup = len(dup_idx)
            for j, cands in enumerate(self._pos_candidates):
                rows[dup_idx, j] = cands[self._rng.integers(0, len(cands), size=n_dup)]
            sorted_r = np.sort(rows[dup_idx], axis=1)
            still_dup = np.any(sorted_r[:, 1:] == sorted_r[:, :-1], axis=1)
            dup_idx = dup_idx[still_dup]

        for r_idx in dup_idx:
            if not self._fill_unique_row_fallback(rows[r_idx]):
                raise ValueError(
                    "Cannot satisfy unique player constraint for the given player pool"
                )

        return rows

    def _calc_scores_rows(self, rows: np.ndarray) -> np.ndarray:
        assert self._salaries is not None and self._fpts is not None
        salaries = self._salaries[rows].sum(axis=1)
        fpts = self._fpts[rows].sum(axis=1)
        sorted_r = np.sort(rows, axis=1)
        all_unique = np.all(sorted_r[:, 1:] != sorted_r[:, :-1], axis=1)
        valid = (salaries <= self._salary_cap) & all_unique
        if self._team_ids is not None:
            sorted_t = np.sort(self._team_ids[rows], axis=1)
            if self._min_teams is not None:
                n_distinct = 1 + np.sum(sorted_t[:, 1:] != sorted_t[:, :-1], axis=1)
                valid = valid & (n_distinct >= self._min_teams)
            if self._max_per_team is not None and self._max_per_team < self._n_pos:
                k = self._max_per_team
                valid = valid & (~np.any(sorted_t[:, k:] == sorted_t[:, :-k], axis=1))
        return np.where(valid, fpts, -1.0)

    def _breed_rows(
        self, rows: np.ndarray, scores: np.ndarray, n_breed: int
    ) -> np.ndarray:
        if len(scores) != len(rows):
            raise ValueError(
                f"scores length ({len(scores)}) must match lineups length ({len(rows)})"
            )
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
        if n_mutate == 0 or len(rows) == 0 or self._n_pos == 0:
            return rows
        self._ensure_slots_nonempty()

        mutate_idx = self._rng.integers(0, rows.shape[0], size=n_mutate)
        mutated = rows[mutate_idx].copy()

        slots1 = self._rng.integers(0, self._n_pos, size=n_mutate)
        for j, cands in enumerate(self._pos_candidates):
            mask = slots1 == j
            count = int(mask.sum())
            if count:
                mutated[mask, j] = cands[self._rng.integers(0, len(cands), size=count)]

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
        if n_pop <= 0 or self._n_pos == 0 or self._ids is None:
            return np.empty((0, self._n_pos), dtype=int)
        return self._ids[self._create_random_rows(n_pop)]

    def calc_scores(self, lineups: np.ndarray) -> np.ndarray:
        arr = np.asarray(lineups)
        if len(arr) == 0 or self._n_pos == 0:
            return np.empty(0, dtype=float)
        return self._calc_scores_rows(self._ids_to_rows(arr))

    def breed(
        self, lineups: np.ndarray, scores: np.ndarray, n_breed: int
    ) -> np.ndarray:
        arr = np.asarray(lineups)
        sc = np.asarray(scores, dtype=float)
        if len(arr) == 0 or len(sc) == 0 or self._n_pos == 0 or self._ids is None:
            return np.empty((0, self._n_pos), dtype=int)
        return self._ids[self._breed_rows(self._ids_to_rows(arr), sc, n_breed)]

    def mutate(self, lineups: np.ndarray, n_mutate: int) -> np.ndarray:
        arr = np.asarray(lineups)
        if len(arr) == 0 or self._n_pos == 0 or self._ids is None:
            return np.empty((0, self._n_pos), dtype=int)
        return self._ids[self._mutate_rows(self._ids_to_rows(arr), n_mutate)]

    def fit(
        self,
        n_pop: int,
        n_gen: int,
        n_breed: int,
        n_mutate: int,
        n_compound: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        if n_pop <= 0 or self._n_pos == 0 or self._ids is None:
            return np.empty((0, self._n_pos), dtype=int), np.empty(0, dtype=float)
        rows = self._create_random_rows(n_pop)
        for r in range(n_compound):
            scores = self._calc_scores_rows(rows)
            for _ in range(n_gen):
                rows = self._breed_rows(rows, scores, n_breed)
                rows = self._mutate_rows(rows, n_mutate)
                scores = self._calc_scores_rows(rows)
            if r + 1 < n_compound:
                rows = np.vstack([rows, self._create_random_rows(n_pop)])
        scores = self._calc_scores_rows(rows)
        return self._ids[rows], scores
