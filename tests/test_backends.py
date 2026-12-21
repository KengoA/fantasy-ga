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


def test_adversarial_backends_edge_cases_and_gars_compatibility():
    cc = ContestConfig(Site.DK, League.NBA)
    mat = np.loadtxt("tests/test_data.csv", delimiter=",", skiprows=1)

    # 1. GarsBackend handles manual out-of-position/duplicate lineups, standalone breed/mutate,
    #    unknown IDs, mismatched score lengths, ragged matrices, and infeasible pools.
    gb = GarsBackend()
    gb.set_matrix(mat, 3, 50000)

    # Out-of-position manual lineup (player 0 is PF/C, not PG) & duplicate player lineup
    manual = [[0, 1, 2, 3, 4, 5, 6, 7], [2, 2, 4, 1, 0, 6, 7, 3]]
    sc_manual = gb.calc_scores(manual)
    assert sc_manual == [-1.0, -1.0]

    # Standalone mutate and breed on manual lineups without prior create_random_lineups
    mut_manual = gb.mutate(manual, 2)
    assert len(mut_manual) == 4
    assert len(gb.mutate(manual, 0)) == 2
    bred_manual = gb.breed(manual, [10.0, 5.0], 3)
    assert len(bred_manual) == 5
    assert len(gb.breed(manual, [10.0, 5.0], 0)) == 2

    # Valid lineups standalone breed/mutate + mixed valid/invalid calc_scores
    valid_lu = gb.create_random_lineups(6)
    valid_sc = gb.calc_scores(valid_lu)
    mixed_sc = gb.calc_scores([valid_lu[0], manual[0]])
    assert mixed_sc[0] == pytest.approx(valid_sc[0])
    assert mixed_sc[1] == -1.0
    assert len(gb.breed(valid_lu, valid_sc, 4)) == 6
    assert len(gb.mutate(valid_lu, 3)) == 9

    with pytest.raises(ValueError, match="Unknown player ID"):
        gb.calc_scores([[999999, 1, 2, 3, 4, 5, 6, 7]])
    with pytest.raises(ValueError, match="Lineup has length"):
        gb.calc_scores([[1, 2]])
    with pytest.raises(ValueError, match="scores length"):
        gb.breed(valid_lu, [1.0], 2)
    with pytest.raises(ValueError, match="n_breed must be >= 0"):
        gb.breed(valid_lu, valid_sc, -1)
    with pytest.raises(ValueError, match="n_mutate must be >= 0"):
        gb.mutate(valid_lu, -1)
    with pytest.raises(ValueError, match="no position columns"):
        GarsBackend().set_matrix([[1, 3000, 10.0]], 3, 50000)
    with pytest.raises(ValueError, match="has length"):
        GarsBackend().set_matrix([[1, 3000, 10.0, 1], [2, 3000, 10.0]], 3, 50000)

    # Empty slot & infeasible 2-player pool for 3-slot lineup (no infinite loop!)
    gb_empty_slot = GarsBackend()
    gb_empty_slot.set_matrix([[1, 3000, 10.0, 1, 0]], 3, 50000)
    with pytest.raises(ValueError, match="no eligible players"):
        gb_empty_slot.create_random_lineups(2)

    infeasible_pool = [
        [101, 3000.0, 20.0, 1, 1, 1],
        [102, 3000.0, 20.0, 1, 1, 1],
    ]
    for b_name in ("gars", "numpy", "rust"):
        if b_name == "rust":
            pytest.importorskip("fantasy_ga_rs")
        b = get_backend(b_name)
        b.set_matrix(infeasible_pool, 3, 50000)
        with pytest.raises(ValueError, match="unique"):
            b.create_random_lineups(4)

    # 2. NumPyBackend unknown ID, shape validation, empty/malformed matrix, and fallback row fill
    nb_empty = NumPyBackend()
    nb_empty.set_matrix([], 3, 50000)
    assert len(nb_empty.mutate(np.empty((0, 0), dtype=int), 2)) == 0
    assert len(nb_empty.fit(5, 1, 2, 2, 1)[0]) == 0
    with pytest.raises(ValueError, match="2D with position columns"):
        NumPyBackend().set_matrix([[1.0, 3000.0, 10.0]], 3, 50000)

    nb = NumPyBackend()
    nb.set_matrix(mat, 3, 50000)
    assert len(nb.mutate(np.empty((0, 8), dtype=int), 2)) == 0
    assert len(nb.fit(0, 1, 2, 2, 1)[0]) == 0
    with pytest.raises(ValueError, match="Unknown player ID"):
        nb.calc_scores(np.array([[999999, 1, 2, 3, 4, 5, 6, 7]]))
    with pytest.raises(ValueError, match="Unknown player ID"):
        nb.calc_scores(np.array([[-5, 1, 2, 3, 4, 5, 6, 7]]))
    with pytest.raises(ValueError, match="Lineups must have shape"):
        nb.calc_scores(np.array([[1, 2]]))
    with pytest.raises(ValueError, match="scores length"):
        nb.breed(np.tile(np.arange(8), (2, 1)), np.array([1.0]), 2)
    with pytest.raises(ValueError, match="no eligible players"):
        nb_bad = NumPyBackend()
        nb_bad.set_matrix([[1, 3000.0, 10.0, 1, 0]], 3, 50000)
        nb_bad.create_random_lineups(2)

    # Tight 6-slot all-ones 6-player pool exercises NumPyBackend._fill_unique_row_fallback
    tight_pool = [[100 + i, 3000.0, 15.0, 1, 1, 1, 1, 1, 1] for i in range(6)]
    nb_tight = NumPyBackend()
    nb_tight.set_matrix(tight_pool, 3, 50000)
    tight_lu = nb_tight.create_random_lineups(20)
    assert tight_lu.shape == (20, 6)
    assert all(len(set(row)) == 6 for row in tight_lu)

    # 3. LineupGenerator lazy_model / lazy_mutate explicitly with backend="gars"
    lazy_g = LineupGenerator(cc, ModelConfig(n_pop=5, n_mutate=2), backend="gars")
    lazy_g.m = mat
    lazy_g.lineups = np.tile(np.arange(8), (2, 1))
    lazy_g.calc_scores()
    assert len(lazy_g.scores) == 2
    lazy_g.mutate()
    assert len(lazy_g.lineups) == 4
