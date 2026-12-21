"""Benchmark LineupGenerator on a realistic multi-generation workload."""

import argparse
import cProfile
import io
import pstats
import random
import time

from fantasy_ga import ContestConfig, League, LineupGenerator, ModelConfig, Site


def run_benchmark(
    data_path: str,
    runs: int,
    n_pop: int,
    n_gen: int,
    n_breed: int,
    n_mutate: int,
    n_compound: int,
    backend: str,
    profile: bool,
) -> None:
    cc = ContestConfig(Site.DK, League.NBA)
    mc = ModelConfig(
        n_pop=n_pop,
        n_gen=n_gen,
        n_breed=n_breed,
        n_mutate=n_mutate,
        n_compound=n_compound,
    )

    timings: list[float] = []
    best_score = 0.0
    for i in range(runs):
        model = LineupGenerator(cc, mc, backend=backend)
        model.read_csv(data_path)

        pr = cProfile.Profile() if (profile and i == 0) else None
        start = time.perf_counter()
        if pr is not None:
            pr.enable()
        model.fit()
        if pr is not None:
            pr.disable()
        elapsed = time.perf_counter() - start
        timings.append(elapsed)

        _, scores = model.get_top_n_lineups(1)
        best_score = float(scores[0])

        if pr is not None:
            s = io.StringIO()
            pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(12)
            print(s.getvalue())

    avg_ms = (sum(timings) / len(timings)) * 1000
    min_ms = min(timings) * 1000
    max_ms = max(timings) * 1000
    print(
        f"Config: n_pop={n_pop}, n_gen={n_gen}, n_breed={n_breed}, "
        f"n_mutate={n_mutate}, n_compound={n_compound} ({runs} runs)"
    )
    print(
        f"Timing: avg={avg_ms:.2f}ms, min={min_ms:.2f}ms, max={max_ms:.2f}ms "
        f"(best FPTS={best_score:.2f})"
    )


def _synthetic_nba_matrix(n_players: int = 500, seed: int = 42) -> list[list[float]]:
    rng = random.Random(seed)
    roles = ["PG", "SG", "SF", "PF", "C"]
    rows: list[list[float]] = []
    for pid in range(n_players):
        pos = roles[pid % 5]
        sal = rng.randint(35, 118) * 100
        fpts = round(sal / 200.0 + rng.uniform(-5.0, 12.0), 2)
        elig = [
            int(pos == "PG"),
            int(pos == "SG"),
            int(pos == "SF"),
            int(pos == "PF"),
            int(pos == "C"),
            int(pos in ("PG", "SG")),
            int(pos in ("SF", "PF")),
            1,
        ]
        rows.append([float(pid), float(sal), fpts, *elig])
    return rows


def run_convergence(
    trials: int = 20, out_path: str = "scripts/convergence.png"
) -> None:
    import matplotlib.pyplot as plt

    matrix = _synthetic_nba_matrix(500, seed=42)
    cc = ContestConfig(Site.DK, League.NBA)
    rounds = [1, 3, 5, 8, 10, 12, 15]
    backends = ["numpy", "gars", "rust"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    for backend in backends:
        avg_fpts, avg_ms = [], []
        for nc in rounds:
            mc = ModelConfig(
                n_pop=5000, n_gen=60, n_breed=200, n_mutate=200, n_compound=nc
            )
            fpts_list, ms_list = [], []
            for _ in range(trials):
                m = LineupGenerator(cc, mc, backend=backend)
                m.set_matrix(matrix)
                t0 = time.perf_counter()
                m.fit()
                ms_list.append((time.perf_counter() - t0) * 1000)
                fpts_list.append(float(m.get_top_n_lineups(1)[1][0]))
            avg_fpts.append(sum(fpts_list) / len(fpts_list))
            avg_ms.append(sum(ms_list) / len(ms_list))
            print(
                f"{backend:<6} n_compound={nc:<2}: "
                f"fpts={avg_fpts[-1]:.2f}, time={avg_ms[-1]:.1f}ms"
            )
        ax1.plot(rounds, avg_fpts, marker="o", label=backend)
        ax2.plot(avg_ms, avg_fpts, marker="o", label=backend)

    ax1.set_title("FPTS vs Compound Rounds (500-player NBA)")
    ax1.set_xlabel("n_compound")
    ax1.set_ylabel("Avg Best FPTS")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.set_title("FPTS vs Runtime (Pareto Frontier)")
    ax2.set_xlabel("Avg Runtime (ms)")
    ax2.set_ylabel("Avg Best FPTS")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"Saved {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark fantasy-ga LineupGenerator")
    parser.add_argument(
        "--data-path",
        default="examples/DraftKings/NBA/DKSalariesExample.csv",
        help="Path to player pool CSV",
    )
    parser.add_argument("--runs", type=int, default=5, help="Number of timed runs")
    parser.add_argument("--n-pop", type=int, default=2000)
    parser.add_argument("--n-gen", type=int, default=32)
    parser.add_argument("--n-breed", type=int, default=100)
    parser.add_argument("--n-mutate", type=int, default=100)
    parser.add_argument("--n-compound", type=int, default=10)
    parser.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "gars", "rust", "numpy"],
        help="Compute backend",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Print cProfile top functions for the first run",
    )
    parser.add_argument(
        "--convergence",
        action="store_true",
        help="Generate convergence plot comparing numpy, gars, and rust",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=20,
        help="Trials per point when --convergence is set (default: 20)",
    )
    args = parser.parse_args()
    if args.convergence:
        run_convergence(trials=args.trials)
        return
    run_benchmark(
        data_path=args.data_path,
        runs=args.runs,
        n_pop=args.n_pop,
        n_gen=args.n_gen,
        n_breed=args.n_breed,
        n_mutate=args.n_mutate,
        n_compound=args.n_compound,
        backend=args.backend,
        profile=args.profile,
    )


if __name__ == "__main__":
    main()
