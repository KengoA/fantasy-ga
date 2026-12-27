"""gars-backed EngineBackend for LineupGenerator."""

from __future__ import annotations

import random
from collections.abc import Sequence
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
        self._team_ids: list[int] | None = None
        self._max_per_team: int | None = None
        self._min_teams: int | None = None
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

    def _rebuild_expr(self) -> None:
        self._session = None
        self._session_cfg = (0, 0)
        if self._n_pos == 0 or not self._salaries:
            self._expr = None
            return

        from gars import genes, when

        sal = genes.sum_lookup(self._salaries)
        pts = genes.sum_lookup(self._fpts)
        cond = sal <= self._salary_cap
        sal_excess = (
            when(sal > self._salary_cap).then(sal - self._salary_cap).otherwise(0.0)
        )
        penalty = -1.0 - sal_excess

        if self._team_ids is not None:
            if self._max_per_team is not None:
                team_max = genes.group_count_max(self._team_ids)
                cap_f = float(self._max_per_team)
                cond = cond & (team_max <= cap_f)
                penalty = penalty - when(team_max > cap_f).then(
                    (team_max - cap_f) * 1000.0
                ).otherwise(0.0)
            if self._min_teams is not None:
                n_teams = genes.count_distinct(self._team_ids)
                min_f = float(self._min_teams)
                cond = cond & (n_teams >= min_f)
                penalty = penalty - when(n_teams < min_f).then(
                    (min_f - n_teams) * 1000.0
                ).otherwise(0.0)

        self._expr = when(cond).then(pts).otherwise(penalty)

    def set_matrix(self, m: Any, pos_start_idx: int, salary_cap: int) -> None:
        rows = m.tolist() if hasattr(m, "tolist") else [list(r) for r in m]
        self._salary_cap = float(salary_cap)
        self._team_ids = None
        self._max_per_team = None
        self._min_teams = None
        if not rows:
            self._n_pos = 0
            self._ids = []
            self._id_to_row = {}
            self._salaries = []
            self._fpts = []
            self._slots = []
            self._slot_sets = []
            self._rebuild_expr()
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
        self._rebuild_expr()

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
            self._rebuild_expr()
            return
        t_list = [int(t) for t in team_ids]
        if self._ids and len(t_list) != len(self._ids):
            raise ValueError(
                f"team_ids length ({len(t_list)}) must match player count ({len(self._ids)})"
            )
        if any(t < 0 for t in t_list):
            raise ValueError("team_ids must be non-negative integers")
        self._team_ids = t_list
        self._max_per_team = max_players_per_team
        self._min_teams = min_teams
        self._rebuild_expr()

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
            return self._expr.eval_batch(rows, parallel_threshold=512)

        out = [-1.0] * len(rows)
        if valid_indices:
            valid_rows = [rows[i] for i in valid_indices]
            for idx, sc in zip(
                valid_indices,
                self._expr.eval_batch(valid_rows, parallel_threshold=512),
            ):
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
            sess.tell(score_list)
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
