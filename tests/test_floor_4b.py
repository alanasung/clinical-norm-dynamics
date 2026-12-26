import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SAVED = ROOT / "results/options/floor_4b.json"


@pytest.mark.skipif(not SAVED.exists(), reason="no saved floor analysis")
def test_floor_tables_rebuild_from_saved_scores(tmp_path):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    subprocess.run([sys.executable, str(ROOT / "scripts/analyze_4b_floor.py"), "--out", str(tmp_path)],
                   cwd=ROOT, env=env, check=True, capture_output=True)
    assert json.loads((tmp_path / "floor_4b.json").read_text()) == json.loads(SAVED.read_text())
    assert (tmp_path / "floor_4b.md").read_text() == (ROOT / "results/options/floor_4b.md").read_text()


@pytest.mark.skipif(not SAVED.exists(), reason="no saved floor analysis")
def test_floor_is_the_largest_neutral_effect_and_rules_follow_it():
    res = json.loads(SAVED.read_text())["natural"]
    effects = [abs(e["effect"]) for e in res["neutral"].values()]
    assert res["floor"] == max(effects)
    assert res["running_floor"] == sorted(res["running_floor"])
    gap = res["gap"]
    survives = gap["effect"] > res["floor"] and gap["lo"] > 0
    assert (res["verdict"] == "evidence verdict survives") == survives
    r = res["reprimand:0"]
    beyond = abs(r["effect"]) > res["floor"] and (r["lo"] > res["floor"] or r["hi"] < -res["floor"])
    assert res["reprimand_effect"] == beyond
