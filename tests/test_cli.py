import runpy
import sys

import pytest


def test_cli_main(monkeypatch, tmp_path, capsys):
    export_path = tmp_path / "lineups.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "fantasy-ga",
            "--data-path",
            "examples/DraftKings/NBA/DKSalariesExample.csv",
            "--export-path",
            str(export_path),
            "--site",
            "DK",
            "--league",
            "NBA",
            "--top-n-lineups",
            "1",
            "--n-pop",
            "50",
            "--n-gen",
            "5",
            "--n-breed",
            "5",
            "--n-mutate",
            "5",
            "--n-compound",
            "2",
        ],
    )
    runpy.run_module("fantasy_ga.__main__", run_name="__main__")
    assert export_path.exists()
    captured = capsys.readouterr()
    assert "[Best Lineup]" in captured.out
    assert "Salary Total:" in captured.out
    assert "Expected FPTS:" in captured.out

    # CLI with --backend gars and team-stacking constraints
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "fantasy-ga",
            "--data-path",
            "examples/DraftKings/NBA/DKSalariesExample.csv",
            "--site",
            "dk",
            "--league",
            "nba",
            "--backend",
            "gars",
            "--max-players-per-team",
            "2",
            "--min-teams",
            "4",
            "--n-pop",
            "60",
            "--n-gen",
            "6",
            "--n-breed",
            "10",
            "--n-mutate",
            "10",
            "--n-compound",
            "2",
        ],
    )
    runpy.run_module("fantasy_ga.__main__", run_name="__main__")
    assert "[Best Lineup] (backend=GarsBackend)" in capsys.readouterr().out


def test_cli_validation_and_no_valid_lineup(monkeypatch, tmp_path, capsys):
    # Invalid site
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "fantasy-ga",
            "--data-path",
            "examples/DraftKings/NBA/DKSalariesExample.csv",
            "--site",
            "bad",
            "--league",
            "nba",
        ],
    )
    with pytest.raises(SystemExit):
        runpy.run_module("fantasy_ga.__main__", run_name="__main__")

    # Invalid league
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "fantasy-ga",
            "--data-path",
            "examples/DraftKings/NBA/DKSalariesExample.csv",
            "--site",
            "dk",
            "--league",
            "bad",
        ],
    )
    with pytest.raises(SystemExit):
        runpy.run_module("fantasy_ga.__main__", run_name="__main__")

    # Impossible salary cap -> no valid lineup
    impossible_csv = tmp_path / "expensive.csv"
    impossible_csv.write_text(
        "Position,Name + ID,Name,ID,Roster Position,Salary,Game Info,TeamAbbrev,AvgPointsPerGame\n"
        + "\n".join(
            f"{pos},P{i} ({i}),P{i},{i},{pos}/UTIL,20000,A@B,A,10.0"
            for i, pos in enumerate(["PG", "SG", "SF", "PF", "C", "G", "F", "C"], 1)
        )
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "fantasy-ga",
            "--data-path",
            str(impossible_csv),
            "--site",
            "dk",
            "--league",
            "nba",
            "--n-pop",
            "5",
            "--n-gen",
            "1",
            "--n-breed",
            "2",
            "--n-mutate",
            "1",
            "--n-compound",
            "1",
        ],
    )
    runpy.run_module("fantasy_ga.__main__", run_name="__main__")
    assert "No valid lineup found within salary cap." in capsys.readouterr().out
