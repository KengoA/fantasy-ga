import csv

from fantasy_ga.configs import (
    POSITIONS,
    SALARY_CAPS,
    ContestConfig,
    League,
    ModelConfig,
    Site,
)
from fantasy_ga.lineup_generator import LineupGenerator

FD_HEADER = [
    "Id",
    "Position",
    "First Name",
    "Nickname",
    "Last Name",
    "FPPG",
    "Played",
    "Salary",
    "Game",
    "Team",
    "Opponent",
    "Injury Indicator",
    "Injury Details",
    "Tier",
    "Roster Position",
]


def _fd_row(pid, pos, name, fpts, salary, roster_pos=""):
    first, _, last = name.partition(" ")
    return [
        pid,
        pos,
        first,
        name,
        last,
        str(fpts),
        "10",
        str(salary),
        "AAA@BBB 07:00PM ET",
        "AAA",
        "BBB",
        "",
        "",
        "",
        roster_pos,
    ]


def test_fanduel_configs():
    for league in (League.NBA, League.NFL, League.MLB, League.NHL):
        assert league in POSITIONS[Site.FD]
        assert league in SALARY_CAPS[Site.FD]
        assert len(POSITIONS[Site.FD][league]) == 9


def test_fanduel_nba_read_fit_export(tmp_path):
    csv_path = tmp_path / "fd_nba.csv"
    export_path = tmp_path / "fd_export.csv"

    rows = [
        _fd_row("100-1", "PG", "Player PG1", 40.0, 8000, "PG"),
        _fd_row("100-2", "PG", "Player PG2", 35.0, 6500, "PG"),
        _fd_row("100-3", "PG", "Player PG3", 25.0, 5000, "PG"),
        _fd_row("100-4", "SG", "Player SG1", 38.0, 7500, "SG"),
        _fd_row("100-5", "SG", "Player SG2", 32.0, 6000, "SG"),
        _fd_row("100-6", "SG", "Player SG3", 22.0, 4500, "SG"),
        _fd_row("100-7", "SF", "Player SF1", 36.0, 7000, "SF"),
        _fd_row("100-8", "SF", "Player SF2", 30.0, 5800, "SF"),
        _fd_row("100-9", "SF", "Player SF3", 20.0, 4200, "SF"),
        _fd_row("100-10", "PF", "Player PF1", 37.0, 7200, "PF"),
        _fd_row("100-11", "PF", "Player PF2", 29.0, 5500, "PF"),
        _fd_row("100-12", "PF", "Player PF3", 21.0, 4000, "PF"),
        _fd_row("100-13", "C", "Player C1", 45.0, 8500, "C"),
        _fd_row("100-14", "C", "Player C2", 28.0, 5000, "C"),
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(FD_HEADER)
        writer.writerows(rows)

    cc = ContestConfig(site=Site.FD, league=League.NBA)
    mc = ModelConfig(n_pop=50, n_gen=5, n_breed=5, n_mutate=5, n_compound=2)
    model = LineupGenerator(cc, mc)
    model.read_csv(str(csv_path))
    model.fit()
    model.export_csv(str(export_path), top_n=1)

    lineups, scores = model.get_top_n_lineups(1)
    assert len(lineups[0]) == 9
    assert sum(model.id_to_salary[int(pid)] for pid in lineups[0]) <= 60000
    assert scores[0] > 0

    with open(export_path) as f:
        exported = list(csv.reader(f))
    assert exported[0] == POSITIONS[Site.FD][League.NBA]
    assert all("-" in pid for pid in exported[1])


def test_fanduel_nfl_flex_and_mlb_c1b():
    nfl_model = LineupGenerator(
        ContestConfig(site=Site.FD, league=League.NFL), ModelConfig()
    )
    rb_vec = nfl_model.encode_position(nfl_model._expand_fd_positions("RB"))
    # RB can fill RB (idx 1, 2) and FLEX (idx 7)
    assert rb_vec == [0, 1, 1, 0, 0, 0, 0, 1, 0]

    mlb_model = LineupGenerator(
        ContestConfig(site=Site.FD, league=League.MLB), ModelConfig()
    )
    c_vec = mlb_model.encode_position(mlb_model._expand_fd_positions("C"))
    # C can fill C/1B (idx 1) and UTIL (idx 8)
    assert c_vec == [0, 1, 0, 0, 0, 0, 0, 0, 1]

    nhl_model = LineupGenerator(
        ContestConfig(site=Site.FD, league=League.NHL), ModelConfig()
    )
    c_nhl_vec = nhl_model.encode_position(nhl_model._expand_fd_positions("C"))
    # C can fill C (idx 0, 1) and UTIL (idx 6, 7)
    assert c_nhl_vec == [1, 1, 0, 0, 0, 0, 1, 1, 0]

    nba_model = LineupGenerator(
        ContestConfig(site=Site.FD, league=League.NBA), ModelConfig()
    )
    assert nba_model._expand_fd_positions("PG") == "PG"
