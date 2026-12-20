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
