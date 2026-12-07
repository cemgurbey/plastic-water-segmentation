import re
import tomllib
from pathlib import Path

import plastic_water_seg

REPO = Path(__file__).resolve().parents[1]


def _normalize(req: str) -> str:
    return re.sub(r"\s+", "", req.split("#")[0]).lower()


def test_requirements_txt_matches_pyproject():
    project = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]
    expected = {
        _normalize(r)
        for r in project["dependencies"] + project["optional-dependencies"]["notebook"]
    }
    lines = (REPO / "requirements.txt").read_text().splitlines()
    actual = {_normalize(line) for line in lines if _normalize(line)}
    assert actual == expected


def test_version_is_single_sourced():
    project = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]
    assert "version" in project["dynamic"] and "version" not in project
    assert re.fullmatch(r"\d+\.\d+\.\d+", plastic_water_seg.__version__)
