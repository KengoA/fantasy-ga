"""Backend registry and factory for LineupGenerator."""

from fantasy_ga.backends.base import EngineBackend
from fantasy_ga.backends.rust_backend import load_rust_backend


def get_backend(backend: str | EngineBackend = "auto") -> EngineBackend:
    """Resolve a backend name or instance into an EngineBackend."""
    if isinstance(backend, EngineBackend):
        return backend
    if backend == "gars":
        from fantasy_ga.backends.gars_backend import GarsBackend

        return GarsBackend()
    if backend == "numpy":
        from fantasy_ga.backends.numpy_backend import NumPyBackend

        return NumPyBackend()
    if backend == "rust":
        return load_rust_backend()
    if backend == "auto":
        try:
            return load_rust_backend()
        except ImportError:
            try:
                from fantasy_ga.backends.gars_backend import GarsBackend

                return GarsBackend()
            except ImportError:
                from fantasy_ga.backends.numpy_backend import NumPyBackend

                return NumPyBackend()
    raise ValueError(f"Unknown backend: {backend!r}")


__all__ = ["EngineBackend", "get_backend", "load_rust_backend"]
