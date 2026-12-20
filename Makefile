lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .

test:
	uv run pytest --cov=fantasy_ga --cov-report=term-missing --cov-fail-under=100 tests/

benchmark:
	uv run python scripts/benchmark.py
