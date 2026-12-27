import pytest

from fantasy_ga.configs import ContestConfig, League, ModelConfig, Site


# Normal cases for ContestConfig
def test_contest_config_default_values():
    config = ContestConfig()
    assert config.site == Site.DK
    assert config.league == League.NBA


def test_contest_config_custom_values():
    config = ContestConfig(
        site=Site.FD,
        league=League.NFL,
        max_players_per_team=4,
        min_teams=3,
    )
    assert config.site == Site.FD
    assert config.league == League.NFL
    assert config.max_players_per_team == 4
    assert config.min_teams == 3


# Failure cases for ContestConfig
def test_contest_config_invalid_site():
    with pytest.raises(ValueError):
        ContestConfig(site="invalid_site", league=League.NBA)


def test_contest_config_invalid_league():
    with pytest.raises(ValueError):
        ContestConfig(site=Site.DK, league="invalid_league")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_players_per_team": 0},
        {"min_teams": -1},
        {"max_players_per_team": True},
        {"min_teams": "two"},
    ],
)
def test_contest_config_invalid_team_rules(kwargs):
    with pytest.raises(ValueError, match="must be an integer >= 1"):
        ContestConfig(**kwargs)


# Normal cases for ModelConfig
def test_model_config_default_values():
    config = ModelConfig()
    assert config.n_pop == 1000
    assert config.n_breed == 30
    assert config.n_mutate == 30
    assert config.n_gen == 16
    assert config.n_compound == 5


def test_model_config_custom_values():
    config = ModelConfig(n_pop=500, n_breed=20, n_mutate=20, n_gen=8, n_compound=3)
    assert config.n_pop == 500
    assert config.n_breed == 20
    assert config.n_mutate == 20
    assert config.n_gen == 8
    assert config.n_compound == 3


# Failure cases for ModelConfig
def test_model_config_negative_values():
    with pytest.raises(ValueError):
        ModelConfig(n_pop=-1, n_breed=-1, n_mutate=-1, n_gen=-1, n_compound=-1)


def test_model_config_none_values():
    config = ModelConfig(n_pop=None)
    assert config.n_pop is None


def test_model_config_non_integer_values():
    with pytest.raises(ValueError):
        ModelConfig(
            n_pop=1,
            n_breed=[1],
            n_mutate=3,
            n_gen=4,
            n_compound=5,
        )
