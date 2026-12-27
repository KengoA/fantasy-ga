"""
Configurations for Contests and Optimizer Model
"""

from dataclasses import dataclass
from enum import Enum


class League(Enum):
    """
    Enum for different sports leagues. Common across different platforms.

    Values
    - UNKNOWN: Unknown league
    - NBA: National Basketball Association
    - NFL: National Football League
    - MLB: Major League Baseball
    - NHL: National Hockey League
    """

    UNKNOWN = 0
    NBA = 1
    NFL = 2
    MLB = 3
    NHL = 4


class Site(Enum):
    """
    Enum for different fantasy sports platforms.

    Values
    - UNKNOWN: Unknown platform
    - DK: DraftKings
    - FD: FanDuel
    """

    UNKNOWN = 0
    DK = 1
    FD = 2


POSITIONS = {
    # https://www.draftkings.co.uk/help/rules/overview
    Site.DK: {
        League.NBA: ["PG", "SG", "SF", "PF", "C", "G", "F", "UTIL"],
        League.MLB: ["P", "P", "C", "1B", "2B", "3B", "SS", "OF", "OF", "OF"],
        League.NFL: ["QB", "RB", "RB", "WR", "WR", "WR", "TE", "FLEX", "DST"],
        League.NHL: ["C", "C", "W", "W", "W", "D", "D", "G", "UTIL"],
    },
    # https://www.fanduel.com/rules
    Site.FD: {
        League.NBA: ["PG", "PG", "SG", "SG", "SF", "SF", "PF", "PF", "C"],
        League.NFL: ["QB", "RB", "RB", "WR", "WR", "WR", "TE", "FLEX", "D"],
        League.MLB: ["P", "C/1B", "2B", "3B", "SS", "OF", "OF", "OF", "UTIL"],
        League.NHL: ["C", "C", "W", "W", "D", "D", "UTIL", "UTIL", "G"],
    },
}

SALARY_CAPS = {
    # https://www.draftkings.co.uk/help/rules/overview
    Site.DK: {
        League.NBA: 50000,
        League.MLB: 50000,
        League.NFL: 50000,
        League.NHL: 50000,
    },
    Site.FD: {
        League.NBA: 60000,
        League.MLB: 35000,
        League.NFL: 60000,
        League.NHL: 55000,
    },
}


@dataclass
class ContestConfig:
    """
    Config for a contest, specifying the site, league, and optional team rules.

    Attributes:
        site (Site): The site where the contest is hosted (DraftKings or FanDuel).
        league (League): The sports league associated with the contest.
        max_players_per_team (int | None): Maximum players allowed from any single team.
        min_teams (int | None): Minimum distinct teams required in a lineup.
    """

    site: Site = Site.DK
    league: League = League.NBA
    max_players_per_team: int | None = None
    min_teams: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.site, Site):
            raise ValueError(f"Invalid site: {self.site!r}")
        if not isinstance(self.league, League):
            raise ValueError(f"Invalid league: {self.league!r}")
        for name in ("max_players_per_team", "min_teams"):
            val = getattr(self, name)
            if val is None:
                continue
            if not isinstance(val, int) or isinstance(val, bool) or val < 1:
                raise ValueError(f"{name} must be an integer >= 1, got {val!r}")


@dataclass
class ModelConfig:
    """
    Config for the optimizer, specifying parameters for the genetic algorithm.

    Attributes:
        n_pop (Optional[int]): Size of the initial population.
        n_breed (Optional[int]): Number of player pairs to breed in each generation.
        n_mutate (Optional[int]): Number to players to mutate in each generation.
        n_gen (Optional[int]): Number of generations.
        n_compound (Optional[int]): Size of initial populations to compound over.

    Note:
        All parameters are optional and have default values if not specified.
    """

    n_pop: int | None = 1000
    n_breed: int | None = 30
    n_mutate: int | None = 30
    n_gen: int | None = 16
    n_compound: int | None = 5

    def __post_init__(self) -> None:
        for name in ("n_pop", "n_breed", "n_mutate", "n_gen", "n_compound"):
            val = getattr(self, name)
            if val is None:
                continue
            if not isinstance(val, int) or isinstance(val, bool):
                raise ValueError(f"{name} must be an integer, got {val!r}")
            if val < 0:
                raise ValueError(f"{name} must be >= 0, got {val}")
