"""gars-backed EngineBackend for LineupGenerator."""

from __future__ import annotations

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
        self._expr: Expr | None = None
        self._session: GASession | None = None

    def _to_ids(self, rows: list[list[int]]) -> list[list[int]]:
        return [[self._ids[r] for r in row] for row in rows]

    def set_matrix(self, m: Any, pos_start_idx: int, salary_cap: int) -> None:
        rows = m.tolist() if hasattr(m, "tolist") else [list(r) for r in m]
        self._salary_cap = float(salary_cap)
        self._n_pos = (len(rows[0]) - pos_start_idx) if rows else 0
        self._ids = [int(r[0]) for r in rows]
        self._id_to_row = {pid: idx for idx, pid in enumerate(self._ids)}
        self._salaries = [float(r[1]) for r in rows]
        self._fpts = [float(r[2]) for r in rows]
        self._slots = [
            [idx for idx, r in enumerate(rows) if r[pos_start_idx + j] == 1]
            for j in range(self._n_pos)
        ]
        self._session = None
        if self._n_pos > 0 and rows:
            from gars import genes, when

            sal = genes.sum_lookup(self._salaries)
            pts = genes.sum_lookup(self._fpts)
            self._expr = (
                when(sal <= self._salary_cap)
                .then(pts)
                .otherwise(self._salary_cap - sal)
            )
        else:
            self._expr = None

    def create_random_lineups(self, n_pop: int) -> list[list[int]]:
        if n_pop <= 0 or self._expr is None or self._n_pos == 0:
            return []
        from gars import DiscreteConfig, DiscreteGA

        self._session = DiscreteGA(
            self._slots,
            DiscreteConfig(n_pop=n_pop, unique=True, parallel_threshold=512),
        ).session(fitness_expr=self._expr)
        return self._to_ids(self._session.population)

    def calc_scores(self, lineups: Any) -> list[float]:
        if len(lineups) == 0 or self._expr is None:
            return []
        if self._session is None:
            from gars import DiscreteConfig, DiscreteGA

            self._session = DiscreteGA(
                self._slots,
                DiscreteConfig(
                    n_pop=max(1, len(lineups)), unique=True, parallel_threshold=512
                ),
            ).session(fitness_expr=self._expr, init_pop=False)
        rows_list = (
            lineups.tolist()
            if hasattr(lineups, "tolist")
            else [list(r) for r in lineups]
        )
        self._session.population = [
            [self._id_to_row.get(int(pid), int(pid)) for pid in row]
            for row in rows_list
        ]
        self._session.evaluate()
        return self._session.scores

    def breed(self, lineups: Any, scores: Any, n_breed: int) -> list[list[int]]:
        if self._session is None or len(lineups) == 0:
            return []
        self._session.breed()
        return self._to_ids(self._session.population)

    def mutate(self, lineups: Any, n_mutate: int) -> list[list[int]]:
        if self._session is None or len(lineups) == 0:
            return []
        self._session.mutate()
        return self._to_ids(self._session.population)

    def fit(
        self,
        n_pop: int,
        n_gen: int,
        n_breed: int,
        n_mutate: int,
        n_compound: int,
    ) -> tuple[list[list[int]], list[float]]:
        if self._expr is None or self._n_pos == 0:
            return [], []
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
