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

All benchmarks below were measured on `0.7.0` (Apple Silicon, macOS, CPython 3.14.0) with a warmup run prior to timing:

### Standard workload (`DKSalariesExample.csv`, `n_pop=2000, n_gen=32, n_breed=100, n_mutate=100, n_compound=10`, 5 runs)

| Backend | Avg | Min | Max | Avg Best FPTS | Speedup vs NumPy |
|---|---:|---:|---:|---:|---:|
| `numpy` | 0.3609s | 0.3502s | 0.3898s | 255.04 | 1.0x |
| `rust` | 0.0069s | 0.0067s | 0.0071s | 254.64 | ~52x |

### Heavy workload (`DKSalariesExample.csv`, `n_pop=5000, n_gen=64, n_breed=200, n_mutate=200, n_compound=15`, 3 runs)

| Backend | Avg | Min | Max | Avg Best FPTS | Speedup vs NumPy |
|---|---:|---:|---:|---:|---:|
| `numpy` | 2.0053s | 2.0011s | 2.0125s | 255.00 | 1.0x |
| `rust` | 0.0329s | 0.0326s | 0.0331s | 255.03 | ~61x |

### Synthetic 500-player pool (`n_pop=10000, n_gen=100, n_breed=300, n_mutate=300, n_compound=20`, 3 runs)

| Backend | Avg | Min | Max | Avg Best FPTS | Speedup vs NumPy |
|---|---:|---:|---:|---:|---:|
| `numpy` | 6.4125s | 6.3725s | 6.4512s | 326.04 | 1.0x |
| `rust` | 0.0946s | 0.0942s | 0.0950s | 325.25 | ~68x |

### Convergence Over Time

Measured across `n_compound = [1, 3, 5, 8, 10, 12, 15]` (`n_pop=5000, n_gen=60, n_breed=200, n_mutate=200`, averaged over 5 trials per point) on the synthetic 500-player NBA pool (`rust`: `0.0295s`, `325.55` mean FPTS vs. `numpy`: `1.9263s`, `325.17` mean FPTS at `n_compound=15`):

![FPTS Convergence Plot](convergence.png)
