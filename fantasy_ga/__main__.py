import argparse

from fantasy_ga import __version__
from fantasy_ga.configs import ContestConfig, League, ModelConfig, Site
from fantasy_ga.lineup_generator import LineupGenerator

SITE_MAP = {
    "dk": Site.DK,
    "draftkings": Site.DK,
    "fd": Site.FD,
    "fanduel": Site.FD,
}

LEAGUE_MAP = {
    "nba": League.NBA,
    "nfl": League.NFL,
    "mlb": League.MLB,
    "nhl": League.NHL,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fantasy-ga",
        description="Optimize daily fantasy sports lineups using a genetic algorithm.",
        epilog=(
            "Examples:\n"
            "  fantasy-ga --data-path examples/DraftKings/NBA/DKSalariesExample.csv --site dk --league nba\n"
            "  fantasy-ga --data-path examples/FanDuel/NFL/FDSalariesExample.csv --site fd --league nfl --export-path lineups.csv"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-V", "--version", action="version", version=f"%(prog)s {__version__}"
    )
    parser.add_argument(
        "--data-path",
        "--data_path",
        dest="data_path",
        required=True,
        help="Path to the player pool CSV exported from DraftKings or FanDuel",
    )
    parser.add_argument(
        "--export-path",
        "--export_path",
        dest="export_path",
        default=None,
        help="Optional output CSV path for the top lineups",
    )
    parser.add_argument(
        "--site",
        required=True,
        help="DFS site: dk/draftkings or fd/fanduel",
    )
    parser.add_argument(
        "--league",
        required=True,
        help="Sports league: nba, nfl, mlb, or nhl",
    )
    parser.add_argument(
        "--top-n-lineups",
        "--top_n_lineups",
        dest="top_n_lineups",
        type=int,
        default=3,
        help="Number of top lineups to export (default: 3)",
    )
    parser.add_argument(
        "--min-diff",
        "--min_diff",
        dest="min_diff",
        type=int,
        default=1,
        help="Minimum differing players between exported lineups (default: 1)",
    )
    parser.add_argument(
        "--n-pop",
        "--n_pop",
        dest="n_pop",
        type=int,
        default=1000,
        help="Initial population size (default: 1000)",
    )
    parser.add_argument(
        "--n-gen",
        "--n_gen",
        dest="n_gen",
        type=int,
        default=16,
        help="Number of evolution generations per compound round (default: 16)",
    )
    parser.add_argument(
        "--n-breed",
        "--n_breed",
        dest="n_breed",
        type=int,
        default=30,
        help="Number of child lineups generated per generation (default: 30)",
    )
    parser.add_argument(
        "--n-mutate",
        "--n_mutate",
        dest="n_mutate",
        type=int,
        default=30,
        help="Number of mutations per generation (default: 30)",
    )
    parser.add_argument(
        "--n-compound",
        "--n_compound",
        dest="n_compound",
        type=int,
        default=5,
        help="Number of compound evolution rounds (default: 5)",
    )
    parser.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "gars", "rust", "numpy"],
        help="Compute backend (default: auto)",
    )
    parser.add_argument(
        "--max-players-per-team",
        "--max_players_per_team",
        dest="max_players_per_team",
        type=int,
        default=None,
        help="Optional maximum players allowed from any single team",
    )
    parser.add_argument(
        "--min-teams",
        "--min_teams",
        dest="min_teams",
        type=int,
        default=None,
        help="Optional minimum distinct teams required in a lineup",
    )
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    site = SITE_MAP.get(args.site.lower())
    if site is None:
        parser.error(
            f"Unsupported site {args.site!r}. Choose from: dk, draftkings, fd, fanduel"
        )

    league = LEAGUE_MAP.get(args.league.lower())
    if league is None:
        parser.error(
            f"Unsupported league {args.league!r}. Choose from: nba, nfl, mlb, nhl"
        )

    cc = ContestConfig(
        site,
        league,
        max_players_per_team=args.max_players_per_team,
        min_teams=args.min_teams,
    )
    mc = ModelConfig(
        n_pop=args.n_pop,
        n_gen=args.n_gen,
        n_breed=args.n_breed,
        n_mutate=args.n_mutate,
        n_compound=args.n_compound,
    )

    model = LineupGenerator(cc, mc, backend=args.backend)
    model.read_csv(args.data_path)
    model.fit()

    if args.export_path:
        model.export_csv(
            args.export_path, top_n=args.top_n_lineups, min_diff=args.min_diff
        )
        print(f"Top {args.top_n_lineups} lineups exported into {args.export_path}")

    lineups, scores = model.get_top_n_lineups(1)
    best_lineup = lineups[0]
    best_score = float(scores[0])
    if best_score < 0:
        print("No valid lineup found within salary cap.")
        return

    slots = [
        f"{pos}: {model.id_to_name[int(pid)]} (${model.id_to_salary[int(pid)]:,})"
        for pos, pid in zip(model._positions, best_lineup)
    ]
    total_salary = sum(model.id_to_salary[int(pid)] for pid in best_lineup)
    print(f"[Best Lineup] (backend={type(model._backend).__name__})")
    for slot in slots:
        print(f"  {slot}")
    print(f"Salary Total: ${total_salary:,} / ${model._salary_cap:,}")
    print(f"Expected FPTS: {best_score:.2f}")


if __name__ == "__main__":
    main()
