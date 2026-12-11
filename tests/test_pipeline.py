import json
import os
from vacuum_selection.pipeline import run, quick_config
from vacuum_selection.cli import main


def test_quick_pipeline(tmp_path):
    res = run(quick_config(), str(tmp_path), figure=True, verbose=False)
    assert res["topology"]["lattice_points"] == 347313
    assert res["census"]["n_vacua"] == 8
    assert os.path.exists(tmp_path / "results.json")
    assert os.path.exists(tmp_path / "fig_landscape.pdf")
    assert json.load(open(tmp_path / "results.json"))["benchmark"]["chi2"] < 0.02


def test_cli_enumerate(capsys):
    assert main(["enumerate"]) == 0
    assert "347313" in capsys.readouterr().out
