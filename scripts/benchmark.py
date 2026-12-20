"""Benchmark LineupGenerator on a realistic multi-generation workload."""

import argparse
import cProfile
import io
import pstats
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
        choices=["auto", "rust", "numpy"],
        help="Compute backend",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Print cProfile top functions for the first run",
    )
    args = parser.parse_args()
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
