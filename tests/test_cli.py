import logging
import sys

import pytest

from plastic_water_seg import cli


def test_import_does_not_configure_logging():
    # importing the CLI module must not install handlers on the root logger
    root = logging.getLogger()
    before = list(root.handlers)
    import importlib

    importlib.reload(cli)
    assert root.handlers == before


def test_synthesize_refuses_missing_backgrounds(tmp_path, monkeypatch, capsys):
    missing = tmp_path / "typo_backgrounds"
    monkeypatch.setattr(
        sys,
        "argv",
        ["pws-synthesize", "--backgrounds", str(missing), "--method", "procedural"],
    )
    with pytest.raises(SystemExit) as exc:
        cli.synthesize()
    assert exc.value.code == 2
    assert "--demo-backgrounds" in capsys.readouterr().err
    assert not missing.exists()  # no procedural textures written behind the user's back


def test_synthesize_demo_smoke(tmp_path, monkeypatch):
    out = tmp_path / "ds"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pws-synthesize",
            "--backgrounds",
            str(tmp_path / "bg"),
            "--output",
            str(out),
            "--method",
            "procedural",
            "--demo-backgrounds",
            "--no-sam",
            "--train-count",
            "2",
            "--val-count",
            "1",
            "--image-size",
            "128",
            "128",
            "--min-coverage",
            "0.005",
        ],
    )
    cli.synthesize()
    assert (out / "dataset.yaml").exists()
    assert len(list((out / "images" / "train").glob("*.jpg"))) == 2
