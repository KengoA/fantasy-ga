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

All benchmarks below were measured on `0.7.0+` (Apple Silicon, macOS, CPython 3.14.0) with a warmup run prior to timing:

### Standard workload (`DKSalariesExample.csv`, `n_pop=2000, n_gen=32, n_breed=100, n_mutate=100, n_compound=10`, 5 runs)

| Backend | Avg | Min | Max | Avg Best FPTS | Speedup vs NumPy |
|---|---:|---:|---:|---:|---:|
| `numpy` | 0.0802s | 0.0794s | 0.0817s | 255.08 | 1.0x |
| `rust` | 0.0068s | 0.0067s | 0.0070s | 254.10 | ~12x |

### Heavy workload (`DKSalariesExample.csv`, `n_pop=5000, n_gen=64, n_breed=200, n_mutate=200, n_compound=15`, 3 runs)

| Backend | Avg | Min | Max | Avg Best FPTS | Speedup vs NumPy |
|---|---:|---:|---:|---:|---:|
| `numpy` | 0.2751s | 0.2739s | 0.2761s | 255.53 | 1.0x |
| `rust` | 0.0328s | 0.0326s | 0.0332s | 255.40 | ~8.4x |

### Synthetic 500-player pool (`n_pop=10000, n_gen=100, n_breed=300, n_mutate=300, n_compound=20`, 3 runs)

| Backend | Avg | Min | Max | Avg Best FPTS | Speedup vs NumPy |
|---|---:|---:|---:|---:|---:|
| `numpy` | 0.6421s | 0.6358s | 0.6498s | 326.89 | 1.0x |
| `rust` | 0.0949s | 0.0945s | 0.0951s | 325.91 | ~6.8x |

### Convergence Over Time

Measured across `n_compound = [1, 3, 5, 8, 10, 12, 15]` (`n_pop=5000, n_gen=60, n_breed=200, n_mutate=200`, averaged over 100 trials per point) on the synthetic 500-player NBA pool:

![FPTS Convergence Plot](convergence.png)
