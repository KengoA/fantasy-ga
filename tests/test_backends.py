import sys
import types

import numpy as np
import pytest

from fantasy_ga.backends import EngineBackend, get_backend
from fantasy_ga.backends.gars_backend import GarsBackend
from fantasy_ga.backends.numpy_backend import NumPyBackend
from fantasy_ga.configs import ContestConfig, League, ModelConfig, Site
from fantasy_ga.lineup_generator import LineupGenerator


class DummyBackend:
    def __init__(self):
        self.called = []

    def set_matrix(self, m, pos_start_idx: int, salary_cap: int) -> None:
        self.called.append(("set_matrix", pos_start_idx, salary_cap))

    def create_random_lineups(self, n_pop: int):
        self.called.append(("create_random_lineups", n_pop))
        return np.zeros((n_pop, 8), dtype=int)

    def calc_scores(self, lineups):
        self.called.append(("calc_scores", len(lineups)))
        return np.ones(len(lineups))

    def breed(self, lineups, scores, n_breed: int):
        self.called.append(("breed", n_breed))
        return lineups

    def mutate(self, lineups, n_mutate: int):
        self.called.append(("mutate", n_mutate))
        return lineups

    def fit(self, n_pop: int, n_gen: int, n_breed: int, n_mutate: int, n_compound: int):
        self.called.append(("fit", n_pop, n_gen, n_breed, n_mutate, n_compound))
        return np.zeros((1, 8), dtype=int), np.array([100.0])


def test_get_backend_resolution(monkeypatch):
    assert isinstance(get_backend("gars"), GarsBackend)
    assert isinstance(get_backend("numpy"), NumPyBackend)

    with pytest.raises(ValueError, match="Unknown backend"):
        get_backend("invalid")

    # Simulate missing fantasy_ga_rs and gars modules -> falls back to NumPyBackend
    monkeypatch.setitem(sys.modules, "fantasy_ga_rs", None)
    assert isinstance(get_backend("auto"), GarsBackend)

    monkeypatch.setitem(sys.modules, "gars", None)
    assert isinstance(get_backend("auto"), NumPyBackend)
    with pytest.raises(ImportError, match="fantasy-ga\\[rust\\]"):
        get_backend("rust")
    with pytest.raises(ImportError, match="fantasy-ga\\[gars\\]"):
        get_backend("gars")

    # Simulate installed fantasy_ga_rs module
    fake_rs = types.ModuleType("fantasy_ga_rs")
    fake_rs.RustBackend = DummyBackend
    monkeypatch.setitem(sys.modules, "fantasy_ga_rs", fake_rs)

    assert isinstance(get_backend("rust"), DummyBackend)
    assert isinstance(get_backend("auto"), DummyBackend)


def test_gars_backend_end_to_end_and_without_numpy(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "numpy", None)

    model = LineupGenerator(
        ContestConfig(Site.DK, League.NBA),
        ModelConfig(n_pop=50, n_gen=5, n_breed=10, n_mutate=5, n_compound=2),
        backend="gars",
    )
    assert isinstance(model._backend, GarsBackend)
    model.read_csv("examples/DraftKings/NBA/DKSalariesExample.csv")
    model.lineups = model.create_random_lineups()
    model.calc_scores()
    model.evolve()
    model.fit()
    export_path = tmp_path / "gars_out.csv"
    model.export_csv(str(export_path), top_n=1)
    lineups, scores = model.get_top_n_lineups(1)
    assert len(lineups) == 1
    assert len(lineups[0]) == 8
    assert scores[0] > 0
    assert export_path.exists()

    # Empty & edge cases
    gb = GarsBackend()
    gb.set_matrix([], 3, 50000)
    assert gb.create_random_lineups(5) == []
    assert gb.calc_scores([]) == []
    assert gb.fit(10, 1, 2, 2, 1) == ([], [])
    assert gb.breed([], [], 2) == []
    assert gb.mutate([], 2) == []


def test_rust_backend_end_to_end():
    fantasy_ga_rs = pytest.importorskip("fantasy_ga_rs")
    model = LineupGenerator(
        ContestConfig(Site.DK, League.NBA),
        ModelConfig(n_pop=50, n_gen=5, n_breed=10, n_mutate=5, n_compound=2),
        backend="rust",
    )
    assert isinstance(model._backend, fantasy_ga_rs.RustBackend)
    model.read_csv("examples/DraftKings/NBA/DKSalariesExample.csv")
    model.lineups = model.create_random_lineups()
    model.calc_scores()
    model.evolve()
    model.fit()
    lineups, scores = model.get_top_n_lineups(1)
    assert len(lineups) == 1
    assert len(lineups[0]) == 8
    assert scores[0] > 0


def test_rust_backend_without_numpy(monkeypatch, tmp_path):
    pytest.importorskip("fantasy_ga_rs")
    monkeypatch.setitem(sys.modules, "numpy", None)

    model = LineupGenerator(
        ContestConfig(Site.DK, League.NBA),
        ModelConfig(n_pop=50, n_gen=5, n_breed=10, n_mutate=5, n_compound=2),
        backend="rust",
    )
    model.read_csv("examples/DraftKings/NBA/DKSalariesExample.csv")
    model.fit()
    export_path = tmp_path / "out.csv"
    model.export_csv(str(export_path), top_n=1)
    lineups, scores = model.get_top_n_lineups(1)
    assert len(lineups) == 1
    assert len(lineups[0]) == 8
    assert scores[0] > 0
    assert export_path.exists()


def test_numpy_backend_end_to_end():
    cc = ContestConfig(Site.DK, League.NBA)
    model = LineupGenerator(
        cc,
        ModelConfig(n_pop=50, n_gen=5, n_breed=10, n_mutate=5, n_compound=2),
        backend="numpy",
    )
    model.read_csv("examples/DraftKings/NBA/DKSalariesExample.csv")
    model.fit()
    lineups, scores = model.get_top_n_lineups(1)
    assert len(lineups) == 1
    assert scores[0] > 0

    # Empty, zero, and identical-parents branches on NumPyBackend
    nb = NumPyBackend()
    nb.set_matrix(
        np.loadtxt("tests/test_data.csv", delimiter=",", skiprows=1), 3, 50000
    )
    assert len(nb.create_random_lineups(0)) == 0
    assert len(nb.calc_scores(np.empty((0, 8), dtype=int))) == 0
    assert len(nb.breed(np.empty((0, 8), dtype=int), np.empty(0), 5)) == 0
    sample = nb.create_random_lineups(10)
    assert len(nb.mutate(sample, 0)) == 10
    assert len(nb.mutate(sample, 2)) == 12
    same_parents = np.tile(sample[0], (2, 1))
    assert len(nb.breed(same_parents, np.array([10.0, 10.0]), 5)) == 7
    assert len(nb.breed(same_parents, np.array([10.0, 10.0]), 0)) == 2


def test_custom_backend_swap_and_evolve():
    backend = DummyBackend()
    assert isinstance(backend, EngineBackend)

    model = LineupGenerator(
        ContestConfig(Site.DK, League.NBA),
        ModelConfig(n_pop=2, n_gen=1, n_breed=1, n_mutate=1, n_compound=1),
        backend=backend,
    )
    model.set_matrix(np.zeros((8, 11)))
    model.lineups = model.create_random_lineups()
    model.calc_scores()
    model.evolve()
    model.fit()

    names = [c[0] for c in backend.called]
    assert names == [
        "set_matrix",
        "create_random_lineups",
        "calc_scores",
        "breed",
        "mutate",
        "calc_scores",
        "fit",
    ]
