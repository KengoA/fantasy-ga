import os

import numpy as np
import pytest

from fantasy_ga.configs import ContestConfig, League, ModelConfig, Site
from fantasy_ga.lineup_generator import LineupGenerator


@pytest.fixture
def sample_data_path(tmpdir):
    return "examples/DraftKings/NBA/DKSalariesExample.csv"


@pytest.fixture
def export_path(tmpdir):
    return str(tmpdir.join("output.csv"))


def test_lineup_generator(sample_data_path, export_path):
    args = {
        "data_path": sample_data_path,
        "export_path": export_path,
        "site": "DK",
        "league": "NBA",
        "top_n_lineups": "1",
        "n_pop": "100",
        "n_gen": "20",
        "n_breed": "10",
        "n_mutate": "5",
        "n_compound": "5",
    }

    cc = ContestConfig(site=Site.DK, league=League.NBA)
    mc = ModelConfig(
        n_pop=int(args["n_pop"]),
        n_gen=int(args["n_gen"]),
        n_breed=int(args["n_breed"]),
        n_mutate=int(args["n_mutate"]),
        n_compound=int(args["n_compound"]),
    )

    model = LineupGenerator(cc, mc)
    model.read_csv(args["data_path"])
    model.fit()
    model.export_csv(args["export_path"], top_n=int(args["top_n_lineups"]))

    assert os.path.exists(args["data_path"])
    assert os.path.exists(args["export_path"])

    lineups, scores = model.get_top_n_lineups(1)
    assert len(lineups) == 1
    assert scores[0] >= 0


def test_lineup_generator_edge_cases(sample_data_path):
    cc = ContestConfig(site=Site.DK, league=League.NBA)

    # Empty lineups & zero n_pop / n_mutate
    empty_model = LineupGenerator(
        cc, ModelConfig(n_pop=0, n_gen=1, n_breed=0, n_mutate=0, n_compound=1)
    )
    empty_model.m = np.loadtxt("tests/test_data.csv", delimiter=",", skiprows=1)
    empty_model.lineups = empty_model.create_random_lineups()
    assert len(empty_model.lineups) == 0
    empty_model.calc_scores()
    assert len(empty_model.scores) == 0
    empty_model.mutate()

    # Lazy _prepare_matrix in _ids_to_rows and mutate when m is assigned directly
    lazy_model = LineupGenerator(cc, ModelConfig(n_pop=5, n_mutate=2))
    lazy_model.m = np.loadtxt("tests/test_data.csv", delimiter=",", skiprows=1)
    lazy_model.lineups = np.tile(np.arange(8), (2, 1))
    lazy_model.calc_scores()
    assert len(lazy_model.scores) == 2

    lazy_mutate = LineupGenerator(cc, ModelConfig(n_pop=5, n_mutate=2))
    lazy_mutate.m = np.loadtxt("tests/test_data.csv", delimiter=",", skiprows=1)
    lazy_mutate.lineups = np.tile(np.arange(8), (2, 1))
    lazy_mutate.mutate()
    assert len(lazy_mutate.lineups) == 4

    # Unsupported site in read_csv
    bad_model = LineupGenerator(cc, ModelConfig())
    bad_model._cc.site = Site.UNKNOWN
    with pytest.raises(ValueError, match="Unsupported site"):
        bad_model.read_csv(sample_data_path)


def test_get_top_n_lineups_diversity():
    cc = ContestConfig(site=Site.DK, league=League.NBA)
    model = LineupGenerator(cc, ModelConfig())

    # List-backed lineups: exact duplicate, slot permutation, 1-diff, 2-diff
    model.lineups = [
        [1, 2, 3, 4, 5, 6, 7, 8],
        [1, 2, 3, 4, 5, 6, 7, 8],  # exact duplicate
        [2, 1, 3, 4, 5, 6, 7, 8],  # slot permutation of same 8 players
        [1, 2, 3, 4, 5, 6, 7, 9],  # 1 differing player
        [1, 2, 3, 4, 5, 6, 10, 11],  # 2 differing players
    ]
    model.scores = [100.0, 100.0, 99.0, 95.0, 90.0]

    # min_diff=1 skips duplicate and slot permutation
    l1, s1 = model.get_top_n_lineups(3, min_diff=1)
    assert l1 == [
        [1, 2, 3, 4, 5, 6, 7, 8],
        [1, 2, 3, 4, 5, 6, 7, 9],
        [1, 2, 3, 4, 5, 6, 10, 11],
    ]
    assert s1 == [100.0, 95.0, 90.0]

    # min_diff=2 skips 1-diff lineup too
    l2, s2 = model.get_top_n_lineups(3, min_diff=2)
    assert l2 == [
        [1, 2, 3, 4, 5, 6, 7, 8],
        [1, 2, 3, 4, 5, 6, 10, 11],
    ]
    assert s2 == [100.0, 90.0]

    # min_diff=0 preserves duplicates
    l0, s0 = model.get_top_n_lineups(2, min_diff=0)
    assert len(l0) == 2
    assert s0 == [100.0, 100.0]

    # NumPy-backed lineups with min_diff=0 and min_diff=1
    model.lineups = np.array(model.lineups)
    model.scores = np.array(model.scores)
    ln1, sn1 = model.get_top_n_lineups(2, min_diff=1)
    assert len(ln1) == 2
    assert list(sn1) == [100.0, 95.0]
    ln0, sn0 = model.get_top_n_lineups(2, min_diff=0)
    assert list(sn0) == [100.0, 100.0]


def test_lineup_generator_team_encoding_and_validation():
    mat = np.loadtxt("tests/test_data.csv", delimiter=",", skiprows=1)
    n_rows = len(mat)

    # Mismatched teams length in set_matrix
    m_base = LineupGenerator(ContestConfig(Site.DK, League.NBA), ModelConfig())
    with pytest.raises(ValueError, match="teams length"):
        m_base.set_matrix(mat, teams=["DEN"])

    # Missing team data when team constraint is enabled
    m_missing = LineupGenerator(
        ContestConfig(Site.DK, League.NBA, max_players_per_team=3),
        ModelConfig(n_pop=10, n_gen=2),
        backend="gars",
    )
    with pytest.raises(ValueError, match="require player team data"):
        m_missing.set_matrix(mat)

    # Integer and empty-string team labels encode cleanly without grouping blanks together
    mixed_teams: list[str | int] = [
        "" if i < 2 else (100 + (i % 3)) for i in range(n_rows)
    ]
    m_enc = LineupGenerator(
        ContestConfig(Site.DK, League.NBA, max_players_per_team=3, min_teams=3),
        ModelConfig(n_pop=30, n_gen=4, n_breed=8, n_mutate=8, n_compound=2),
        backend="gars",
    )
    m_enc.set_matrix(mat, teams=mixed_teams)
    assert m_enc._team_ids is not None
    assert m_enc._team_ids[0] != m_enc._team_ids[1]
    m_enc.fit()
    top_lu, top_sc = m_enc.get_top_n_lineups(1)
    assert len(top_lu) == 1
    assert top_sc[0] > 0
