"""gars-backed EngineBackend for LineupGenerator."""

from __future__ import annotations

import random
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from gars import Expr, GASession


class GarsBackend:
    """Genetic algorithm backend powered by ``gars`` Expression IR and GASession."""

    def __init__(self) -> None:
        try:
            import gars  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "gars backend is not installed. Install it with: pip install fantasy-ga[gars]"
            ) from exc
        self._salary_cap: float = 0.0
        self._n_pos: int = 0
        self._ids: list[int] = []
        self._id_to_row: dict[int, int] = {}
        self._salaries: list[float] = []
        self._fpts: list[float] = []
        self._slots: list[list[int]] = []
        self._slot_sets: list[set[int]] = []
        self._expr: Expr | None = None
        self._session: GASession | None = None
        self._session_cfg: tuple[int, int] = (0, 0)
        self._py_rng = random.Random()

    def _to_ids(self, rows: list[list[int]]) -> list[list[int]]:
        return [[self._ids[r] for r in row] for row in rows]

    def _ids_to_rows(self, lineups: Any) -> list[list[int]]:
        rows_list = (
            lineups.tolist()
            if hasattr(lineups, "tolist")
            else [list(r) for r in lineups]
        )
        converted: list[list[int]] = []
        for row in rows_list:
            if len(row) != self._n_pos:
                raise ValueError(
                    f"Lineup has length {len(row)}, expected {self._n_pos}"
                )
            out_row: list[int] = []
            for pid in row:
                ipid = int(pid)
                idx = self._id_to_row.get(ipid)
                if idx is None:
                    raise ValueError(f"Unknown player ID: {ipid}")
                out_row.append(idx)
            converted.append(out_row)
        return converted

    def _is_domain_valid(self, row: list[int]) -> bool:
        return len(set(row)) == self._n_pos and all(
            r in self._slot_sets[j] for j, r in enumerate(row)
        )

    def _ensure_slots_nonempty(self) -> None:
        for j, s in enumerate(self._slots):
            if not s:
                raise ValueError(f"Position slot {j} has no eligible players")

    def set_matrix(self, m: Any, pos_start_idx: int, salary_cap: int) -> None:
        rows = m.tolist() if hasattr(m, "tolist") else [list(r) for r in m]
        self._salary_cap = float(salary_cap)
        if not rows:
            self._n_pos = 0
            self._ids = []
            self._id_to_row = {}
            self._salaries = []
            self._fpts = []
            self._slots = []
            self._slot_sets = []
            self._expr = None
            self._session = None
            return

        n_cols = len(rows[0])
        if n_cols <= pos_start_idx:
            raise ValueError("Player matrix has no position columns")
        for r_idx, r in enumerate(rows):
            if len(r) != n_cols:
                raise ValueError(
                    f"Player matrix row {r_idx} has length {len(r)}, expected {n_cols}"
                )

        self._n_pos = n_cols - pos_start_idx
        self._ids = [int(r[0]) for r in rows]
        self._id_to_row = {pid: idx for idx, pid in enumerate(self._ids)}
        self._salaries = [float(r[1]) for r in rows]
        self._fpts = [float(r[2]) for r in rows]
        self._slots = [
            [idx for idx, r in enumerate(rows) if r[pos_start_idx + j] != 0]
            for j in range(self._n_pos)
        ]
        self._slot_sets = [set(s) for s in self._slots]
        self._session = None
        self._session_cfg = (0, 0)

        from gars import genes, when

        sal = genes.sum_lookup(self._salaries)
        pts = genes.sum_lookup(self._fpts)
        self._expr = (
            when(sal <= self._salary_cap).then(pts).otherwise(self._salary_cap - sal)
        )

    def _get_or_make_session(
        self, n_pop: int, n_breed: int = 100, n_mutate: int = 100
    ) -> GASession:
        from gars import DiscreteConfig, DiscreteGA

        if self._session is None or self._session_cfg != (n_breed, n_mutate):
            assert self._expr is not None
            self._session = DiscreteGA(
                self._slots,
                DiscreteConfig(
                    n_pop=max(1, n_pop),
                    n_breed=n_breed,
                    n_mutate=n_mutate,
                    unique=True,
                    parallel_threshold=512,
                ),
            ).session(fitness_expr=self._expr, init_pop=False)
            self._session_cfg = (n_breed, n_mutate)
        return self._session

    def create_random_lineups(self, n_pop: int) -> list[list[int]]:
        if n_pop <= 0 or self._expr is None or self._n_pos == 0:
            return []
        self._ensure_slots_nonempty()
        from gars import DiscreteConfig, DiscreteGA

        self._session = DiscreteGA(
            self._slots,
            DiscreteConfig(n_pop=n_pop, unique=True, parallel_threshold=512),
        ).session(fitness_expr=self._expr)
        self._session_cfg = (100, 100)
        return self._to_ids(self._session.population)

    def calc_scores(self, lineups: Any) -> list[float]:
        if len(lineups) == 0 or self._expr is None or self._n_pos == 0:
            return []
        rows = self._ids_to_rows(lineups)
        valid_indices = [i for i, r in enumerate(rows) if self._is_domain_valid(r)]
        if len(valid_indices) == len(rows):
            self._ensure_slots_nonempty()
            sess = self._get_or_make_session(
                len(rows),
                n_breed=self._session_cfg[0] or 100,
                n_mutate=self._session_cfg[1] or 100,
            )
            sess.population = rows
            sess.evaluate()
            return sess.scores

        out = [-1.0] * len(rows)
        if valid_indices and all(self._slots):
            valid_rows = [rows[i] for i in valid_indices]
            sess = self._get_or_make_session(len(valid_rows))
            sess.population = valid_rows
            sess.evaluate()
            for idx, sc in zip(valid_indices, sess.scores):
                out[idx] = sc
        return out

    def breed(self, lineups: Any, scores: Any, n_breed: int) -> list[list[int]]:
        if (
            len(lineups) == 0
            or len(scores) == 0
            or self._expr is None
            or self._n_pos == 0
        ):
            return []
        rows = self._ids_to_rows(lineups)
        score_list = (
            scores.tolist() if hasattr(scores, "tolist") else [float(s) for s in scores]
        )
        if len(score_list) != len(rows):
            raise ValueError(
                f"scores length ({len(score_list)}) must match lineups length ({len(rows)})"
            )
        if n_breed < 0:
            raise ValueError("n_breed must be >= 0")

        if (
            n_breed > 0
            and all(self._slots)
            and all(self._is_domain_valid(r) for r in rows)
        ):
            sess = self._get_or_make_session(
                len(rows), n_breed=n_breed, n_mutate=self._session_cfg[1] or 100
            )
            sess.population = rows
            sess.evaluate()
            sess.breed()
            return self._to_ids(sess.population)

        n_elites = min(len(score_list), max(2, n_breed // 4))
        elite_idx = sorted(
            range(len(score_list)), key=lambda i: score_list[i], reverse=True
        )[:n_elites]
        elites = [rows[i][:] for i in elite_idx]
        if n_breed == 0:
            return self._to_ids(elites)

        out = [e[:] for e in elites]
        for _ in range(n_breed):
            p1 = elites[self._py_rng.randrange(n_elites)]
            p2 = elites[self._py_rng.randrange(n_elites)]
            out.append(
                [
                    p1[j] if self._py_rng.randrange(2) == 0 else p2[j]
                    for j in range(self._n_pos)
                ]
            )
        return self._to_ids(out)

    def mutate(self, lineups: Any, n_mutate: int) -> list[list[int]]:
        if len(lineups) == 0 or self._expr is None or self._n_pos == 0:
            return []
        if n_mutate < 0:
            raise ValueError("n_mutate must be >= 0")
        rows = self._ids_to_rows(lineups)
        if n_mutate == 0:
            return self._to_ids(rows)
        self._ensure_slots_nonempty()

        if all(self._is_domain_valid(r) for r in rows):
            sess = self._get_or_make_session(
                len(rows), n_breed=self._session_cfg[0] or 100, n_mutate=n_mutate
            )
            sess.population = rows
            sess.mutate()
            return self._to_ids(sess.population)

        out = [r[:] for r in rows]
        for i in range(n_mutate):
            buf = rows[self._py_rng.randrange(len(rows))][:]
            n_swaps = 2 if (i % 2 == 1 and self._n_pos >= 2) else 1
            for _ in range(n_swaps):
                pos = self._py_rng.randrange(self._n_pos)
                cands = self._slots[pos]
                buf[pos] = cands[self._py_rng.randrange(len(cands))]
            out.append(buf)
        return self._to_ids(out)

    def fit(
        self,
        n_pop: int,
        n_gen: int,
        n_breed: int,
        n_mutate: int,
        n_compound: int,
    ) -> tuple[list[list[int]], list[float]]:
        if n_pop <= 0 or self._expr is None or self._n_pos == 0:
            return [], []
        self._ensure_slots_nonempty()
        from gars import DiscreteConfig, DiscreteGA

        res = DiscreteGA(
            self._slots,
            DiscreteConfig(
                n_pop=n_pop,
                n_gen=n_gen,
                n_breed=n_breed,
                n_mutate=n_mutate,
                n_compound=n_compound,
                unique=True,
                parallel_threshold=512,
            ),
        ).fit(fitness_expr=self._expr)
        return self._to_ids(res.population), res.scores
