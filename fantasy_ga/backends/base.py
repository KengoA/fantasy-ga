"""Abstract interface for LineupGenerator compute backends."""

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class EngineBackend(Protocol):
    """Protocol implemented by interchangeable GA engine backends (e.g., NumPy, Rust)."""

    def set_matrix(self, m: Any, pos_start_idx: int, salary_cap: int) -> None:
        """Load the player matrix and contest constraints into the backend."""
        ...

    def create_random_lineups(self, n_pop: int) -> Any:
        """Generate `n_pop` random valid-position lineups."""
        ...

    def calc_scores(self, lineups: Any) -> Any:
        """Score each lineup based on salary cap and unique-player constraints."""
        ...

    def breed(self, lineups: Any, scores: Any, n_breed: int) -> Any:
        """Breed `n_breed` child lineups from the top two scoring parents."""
        ...

    def mutate(self, lineups: Any, n_mutate: int) -> Any:
        """Append `n_mutate` mutated lineups."""
        ...

    def fit(
        self,
        n_pop: int,
        n_gen: int,
        n_breed: int,
        n_mutate: int,
        n_compound: int,
    ) -> tuple[Any, Any]:
        """Run the full genetic algorithm loop and return `(lineups, scores)`."""
        ...
