import runpy
import sys


def test_cli_main(monkeypatch, tmp_path, capsys):
    export_path = tmp_path / "lineups.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "fantasy-ga",
            "--data_path",
            "examples/DraftKings/NBA/DKSalariesExample.csv",
            "--export_path",
            str(export_path),
            "--site",
            "DK",
            "--league",
            "NBA",
            "--top_n_lineups",
            "1",
            "--n_pop",
            "50",
            "--n_gen",
            "5",
            "--n_breed",
            "5",
            "--n_mutate",
            "5",
            "--n_compound",
            "2",
        ],
    )
    runpy.run_module("fantasy_ga.__main__", run_name="__main__")
    assert export_path.exists()
    captured = capsys.readouterr()
    assert "[Best Lineup]" in captured.out
