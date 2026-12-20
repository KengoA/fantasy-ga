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

All benchmarks below were measured on `0.8.0+` (Apple Silicon, macOS, CPython 3.14.0) with a warmup run prior to timing:

### Standard workload (`DKSalariesExample.csv`, `n_pop=2000, n_gen=32, n_breed=100, n_mutate=100, n_compound=10`, 5 runs)

| Backend | Avg | Min | Max | Avg Best FPTS | Speedup vs NumPy |
|---|---:|---:|---:|---:|---:|
| `numpy` | 80.2 ms | 79.4 ms | 81.7 ms | 255.08 | 1.0x |
| `rust` | 6.8 ms | 6.7 ms | 7.0 ms | 254.10 | ~11.8x |

### Heavy workload (`DKSalariesExample.csv`, `n_pop=5000, n_gen=64, n_breed=200, n_mutate=200, n_compound=15`, 3 runs)

| Backend | Avg | Min | Max | Avg Best FPTS | Speedup vs NumPy |
|---|---:|---:|---:|---:|---:|
| `numpy` | 275.1 ms | 273.9 ms | 276.1 ms | 255.53 | 1.0x |
| `rust` | 32.8 ms | 32.6 ms | 33.2 ms | 255.40 | ~8.4x |

### Synthetic 500-player pool (`n_pop=10000, n_gen=100, n_breed=300, n_mutate=300, n_compound=20`, 3 runs)

| Backend | Avg | Min | Max | Avg Best FPTS | Speedup vs NumPy |
|---|---:|---:|---:|---:|---:|
| `numpy` | 642.1 ms | 635.8 ms | 649.8 ms | 326.89 | 1.0x |
| `rust` | 94.9 ms | 94.5 ms | 95.1 ms | 325.91 | ~6.8x |

### Convergence Over Time

Measured across `n_compound = [1, 3, 5, 8, 10, 12, 15]` (`n_pop=5000, n_gen=60, n_breed=200, n_mutate=200`, averaged over 100 trials per point) on the synthetic 500-player NBA pool:

![FPTS Convergence Plot](convergence.png)
