"""Rust (PyO3) backend loader."""

from typing import Any


def load_rust_backend() -> Any:
    """Import and instantiate the optional PyO3 Rust backend."""
    try:
        from fantasy_ga_rs import RustBackend
    except ImportError as exc:
        raise ImportError(
            "Rust backend is not installed. Install it with: pip install fantasy-ga[rust]"
        ) from exc
    return RustBackend()
