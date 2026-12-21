# Benchmarks

Run the benchmark script with `uv`:

```bash
uv run python scripts/benchmark.py
```

Compare backends explicitly:

```bash
uv run python scripts/benchmark.py --backend numpy
uv run python scripts/benchmark.py --backend gars
uv run python scripts/benchmark.py --backend rust
```

## Results

All benchmarks below were measured on Apple Silicon (macOS, CPython 3.14.0):

### Standard workload (`DKSalariesExample.csv`, `n_pop=2000, n_gen=32, n_breed=100, n_mutate=100, n_compound=10`, 5 runs)

| Backend | Avg | Min | Max | Avg Best FPTS | Speedup vs NumPy |
|---|---:|---:|---:|---:|---:|
| `numpy` | 79.83 ms | 79.52 ms | 80.28 ms | 255.28 | 1.0x |
| `gars` (`0.3.0`) | **15.05 ms** | 14.93 ms | 15.25 ms | 255.16 | ~5.3x |
| `rust` | **6.33 ms** | 6.26 ms | 6.45 ms | 255.12 | ~12.6x |

### Heavy workload (`DKSalariesExample.csv`, `n_pop=5000, n_gen=64, n_breed=200, n_mutate=200, n_compound=15`, 3 runs)

| Backend | Avg | Min | Max | Avg Best FPTS | Speedup vs NumPy |
|---|---:|---:|---:|---:|---:|
| `numpy` | 275.23 ms | 274.77 ms | 275.90 ms | 255.53 | 1.0x |
| `gars` (`0.3.0`) | **73.58 ms** | 72.91 ms | 74.67 ms | 255.60 | ~3.7x |
| `rust` | **30.05 ms** | 29.82 ms | 30.29 ms | 255.60 | ~9.2x |

### Synthetic 500-player pool (`n_pop=10000, n_gen=100, n_breed=300, n_mutate=300, n_compound=20`, 3 runs)

| Backend | Avg | Min | Max | Avg Best FPTS | Speedup vs NumPy |
|---|---:|---:|---:|---:|---:|
| `numpy` | 642.1 ms | 635.8 ms | 649.8 ms | 326.89 | 1.0x |
| `rust` | 94.9 ms | 94.5 ms | 95.1 ms | 325.91 | ~6.8x |

### Convergence Over Time

Measured across `n_compound = [1, 3, 5, 8, 10, 12, 15]` (`n_pop=5000, n_gen=60, n_breed=200, n_mutate=200`, averaged over 20 trials per point) on a synthetic 500-player NBA pool:

```bash
uv run --with matplotlib python scripts/benchmark.py --convergence --trials 20
```

![FPTS Convergence Plot](convergence.png)
