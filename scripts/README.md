# Benchmarks

Run the benchmark script with `uv`:

```bash
uv run python scripts/benchmark.py
```

Compare backends explicitly:

```bash
uv run python scripts/benchmark.py --backend numpy
uv run python scripts/benchmark.py --backend rust
```

## Results

Measured on Apple Silicon (macOS, CPython 3.14.0) using `examples/DraftKings/NBA/DKSalariesExample.csv`:

### Standard workload (`n_pop=2000, n_gen=32, n_breed=100, n_mutate=100, n_compound=10`, 5 runs)

| Backend | Avg | Min | Max | Speedup vs NumPy |
|---|---:|---:|---:|---:|
| `numpy` | 0.3499s | 0.3480s | 0.3537s | 1.0x |
| `rust` | 0.0080s | 0.0078s | 0.0082s | ~44x |

### Heavy workload (`n_pop=5000, n_gen=64, n_breed=200, n_mutate=200, n_compound=15`, 3 runs)

| Backend | Avg | Min | Max | Speedup vs NumPy |
|---|---:|---:|---:|---:|
| `numpy` | 1.2919s | 1.2893s | 1.2948s | 1.0x |
| `rust` | 0.0234s | 0.0227s | 0.0239s | ~55x |
