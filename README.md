# fantasy-ga

[![Downloads](https://static.pepy.tech/badge/fantasy-ga)](https://pepy.tech/project/fantasy-ga) [![Downloads](https://static.pepy.tech/badge/fantasy-ga/month)](https://pepy.tech/project/fantasy-ga)

**fantasy-ga** is a Python library and CLI tool that uses a genetic algorithm to generate optimal daily fantasy sports (DFS) lineups, with interchangeable Rust (`fantasy-ga-rs`), `gars`, and NumPy compute backends.

| Platform | NBA | NFL | MLB | NHL |
|---|:---:|:---:|:---:|:---:|
| DraftKings (`Site.DK`) | ✅ | ✅ | ✅ | ✅ |
| FanDuel (`Site.FD`) | ✅ | ✅ | ✅ | ✅ |

---

## Installation

Install with the `gars` backend (generic Rust solver, no NumPy required), the dedicated `rust` backend (`fantasy-ga-rs`), or the `numpy` backend:

```bash
pip install "fantasy-ga[gars]"
# or
pip install "fantasy-ga[rust]"
# or
pip install "fantasy-ga[numpy]"
```

Requires Python `>=3.11`.

---

## Quickstart

### Python API

`LineupGenerator` reads player pool CSVs exported from DraftKings or FanDuel, optimizes lineups, and exports contest-ready CSVs:

```python
from fantasy_ga import ContestConfig, League, LineupGenerator, ModelConfig, Site

data_path = "examples/DraftKings/NBA/DKSalariesExample.csv"
export_path = "examples/DraftKings/NBA/export.csv"

cc = ContestConfig(Site.DK, League.NBA)
mc = ModelConfig(
    n_pop=1000,  # initial population of random lineups
    n_gen=16,  # evolution generations per compound round
    n_breed=30,  # child lineups created per generation
    n_mutate=30,  # mutations applied per generation
    n_compound=5,  # compound rounds with fresh random populations
)

model = LineupGenerator(cc, mc)  # defaults to backend="auto" (Rust -> gars -> NumPy)
model.read_csv(data_path)
model.fit()
model.export_csv(export_path, top_n=3)

lineups, scores = model.get_top_n_lineups(1)
print(
    f"[Best Lineup]\n"
    f"Players: {[model.id_to_name[int(pid)] for pid in lineups[0]]}\n"
    f"Salary Total: ${sum(model.id_to_salary[int(pid)] for pid in lineups[0]):,}\n"
    f"Expected FPTS: {scores[0]:.2f}"
)
```

### Custom Player Matrix (`set_matrix`)

Instead of reading a CSV, you can pass a 2D Python list directly to `set_matrix()`, where the first three columns are `id`, `salary`, `fpts`, followed by one binary eligibility column per roster slot (e.g. `PG,SG,SF,PF,C,G,F,UTIL` for DraftKings NBA):

```python
cc = ContestConfig(Site.DK, League.NBA)
mc = ModelConfig()  # use defaults
m = [
    [0, 6600, 36.46503, 0, 0, 0, 1, 1, 0, 1, 1],
    [1, 4200, 26.760368, 0, 0, 1, 1, 0, 0, 1, 1],
    [2, 3000, 4.38538, 1, 1, 0, 0, 0, 1, 0, 1],
    [3, 5000, 27.175564, 0, 0, 0, 0, 1, 0, 0, 1],
    [4, 3400, 16.734577, 0, 1, 1, 0, 0, 1, 1, 1],
    [5, 5900, 3.4382372, 0, 1, 1, 0, 0, 1, 1, 1],
    [6, 3000, -0.18490964, 1, 1, 0, 0, 0, 1, 0, 1],
    [7, 3000, 11.075589, 0, 0, 1, 1, 0, 0, 1, 1],
    [8, 3000, 6.469783, 0, 0, 0, 0, 1, 0, 0, 1],
    [9, 3000, 8.459954, 0, 0, 0, 0, 1, 0, 0, 1],
    [10, 5700, 33.98281, 0, 0, 0, 1, 1, 0, 1, 1],
]
model = LineupGenerator(cc, mc)
model.set_matrix(m)
model.fit()
```

### CLI

`--site` accepts `DraftKings` (`DK`) or `FanDuel` (`FD`), `--league` accepts `NBA`, `NFL`, `MLB`, or `NHL`, and `--backend` accepts `auto` (default), `gars`, `rust`, or `numpy`. All GA parameters have sensible defaults and flags accept both `--kebab-case` and `--snake_case`.

Quickest run (using defaults):
```bash
fantasy-ga --data-path examples/DraftKings/NBA/DKSalariesExample.csv --site dk --league nba
```

With custom parameters and CSV export (also works via `python -m fantasy_ga`):
```bash
fantasy-ga \
  --data-path examples/FanDuel/NBA/FDSalariesExample.csv \
  --export-path examples/FanDuel/NBA/lineups.csv \
  --site fd \
  --league nba \
  --n-pop 1000 \
  --n-gen 16 \
  --n-breed 30 \
  --n-mutate 30 \
  --n-compound 5 \
  --top-n-lineups 3
```

Run `fantasy-ga --help` for all options or `fantasy-ga --version` to check the installed version.

---

## How the Genetic Algorithm Works

`LineupGenerator` models DFS lineup optimization as a constrained combinatorial search over roster slots:

1. **Position Encoding & Representation**: Each player is represented by an ID, salary, projected fantasy points (FPTS), and a binary eligibility vector (or 64-bit bitmask in the Rust backend) across the contest's roster slots (e.g., `PG, SG, SF, PF, C, G, F, UTIL` for DraftKings NBA).
2. **Initial Population (`create_random_lineups`)**: Samples `n_pop` candidate lineups by choosing an eligible player for each roster slot while enforcing unique players within every lineup.
3. **Fitness Evaluation (`calc_scores`)**: Scores each lineup by summing projected FPTS if all players are unique and total salary is within the contest salary cap (e.g., `$50,000` for DraftKings, `$60,000` for FanDuel NBA/NFL, `$35,000` MLB, `$55,000` NHL). Infeasible lineups receive a penalty score of `-1.0`.
4. **Elitist Crossover (`breed`)**: Retains the top `k` elite lineups (`max(2, n_breed // 4)`) to prevent premature convergence, and generates `n_breed` child lineups via uniform slot-by-slot crossover between randomly selected elite parents.
5. **Position-Valid Mutation (`mutate`)**: Appends `n_mutate` mutated lineups by swapping players into compatible roster slots (using shared position eligibility). Half of the mutations perform 1-player swaps for local refinement, and half perform 2-player swaps so the search can trade salary between two positions without violating the cap.
6. **Compound Evolution (`fit`)**: Repeats `n_gen` generations of `breed` → `mutate` → `calc_scores` across `n_compound` rounds, injecting fresh random lineups between rounds to explore new regions of the search space.

---

## Compute Backends

`LineupGenerator` delegates all GA computation to an `EngineBackend` (`fantasy_ga.backends.EngineBackend`):

- `"auto"` (default): Uses `RustBackend` (`fantasy-ga-rs`) if installed, then `GarsBackend` (`gars`), otherwise falls back to `NumPyBackend`.
- `"gars"`: Requires `fantasy-ga[gars]` (`gars>=0.12.0`). Evaluates lineups via standalone `Expr.eval_batch`, injects caller scores directly into `GASession.tell()` during `breed()` without redundant re-evaluation, and compiles salary-cap and team-stacking rules (`genes.sum_lookup`, `genes.group_count_max`, `genes.count_distinct`) into Rust Expression IR.
- `"rust"`: Requires `fantasy-ga[rust]`. Runs the entire `fit()` loop in native Rust using `u64` position bitmasks and zero per-generation Python/FFI overhead.
- `"numpy"`: Requires `fantasy-ga[numpy]`. Uses vectorized NumPy operations.
- Custom: Pass any object implementing `EngineBackend` to `LineupGenerator(cc, mc, backend=...)`.

### Team-Stacking & Diversity Constraints

Configure `max_players_per_team` and `min_teams` on `ContestConfig` (or via `--max-players-per-team` and `--min-teams` on the CLI). Team labels are read automatically from DraftKings (`TeamAbbrev`) and FanDuel (`Team`) CSVs, or passed explicitly via `model.set_matrix(m, teams=[...])`:

```python
cc = ContestConfig(Site.DK, League.NBA, max_players_per_team=2, min_teams=5)
model = LineupGenerator(cc, ModelConfig(), backend="gars")
model.read_csv("examples/DraftKings/NBA/DKSalariesExample.csv")
model.fit()
```

See [scripts/README.md](scripts/README.md) for full details.

### Benchmarks

Measured on Linux `x86_64` (`gars 0.12.0`, `fantasy-ga-rs 0.11.1`, `numpy 2.5.5`, 5 runs each) with `examples/DraftKings/NBA/DKSalariesExample.csv`:

| Workload | `numpy` | `gars` | `rust` | `gars` vs `numpy` | `rust` vs `numpy` |
|---|---:|---:|---:|---:|---:|
| Standard (`n_pop=2000, n_gen=32, n_compound=10`) | 241.6 ms (255.6) | 18.1 ms (255.6) | 14.1 ms (255.6) | ~13.4x | ~17.1x |
| Heavy (`n_pop=5000, n_gen=64, n_compound=15`) | 671.6 ms (255.5) | 54.8 ms (255.7) | 43.0 ms (255.6) | ~12.3x | ~15.6x |

Values in parentheses are best FPTS (`n_breed=100, n_mutate=100` for both workloads).

---

## Development

```bash
uv sync --all-extras
make lint       # ruff check + ruff format --check
make test       # pytest with 100% coverage requirement
make benchmark  # run scripts/benchmark.py
```
