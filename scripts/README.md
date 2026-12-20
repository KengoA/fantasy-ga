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

### Synthetic 500-player pool (`n_pop=10000, n_gen=100, n_breed=300, n_mutate=300, n_compound=20`, 3 runs)

| Backend | Avg | Min | Max | Best FPTS | Speedup vs NumPy |
|---|---:|---:|---:|---:|---:|
| `numpy` | 6.3471s | 6.3229s | 6.3885s | 326.08 | 1.0x |
| `rust` | 0.0953s | 0.0943s | 0.0959s | 326.21 | ~67x |

### Convergence Over Time

Measured across 15 compound rounds (`n_pop=5000, n_gen=60, n_breed=200, n_mutate=200`) on the synthetic 500-player NBA pool (`rust`: `0.0669s`, `326.46` FPTS vs. `numpy`: `1.9944s`, `325.66` FPTS):

![FPTS Convergence Plot](convergence.png)
