import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SAVED = ROOT / "results/options/inert_4b.json"
SCORES = ROOT / "results/options/scores_qwen3-4b-2507.jsonl"


def test_inert_arm_is_simulated_like_the_leader_arm(tmp_path):
    rows = [json.loads(line) for line in SCORES.read_text().splitlines()]
    rows += [dict(r, arm="inert", wording=0) for r in rows if (r["arm"], r["wording"]) == ("leader", 2)]
    scores = tmp_path / "scores.jsonl"
    scores.write_text("".join(json.dumps(r) + "\n" for r in rows))
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    subprocess.run([sys.executable, str(ROOT / "scripts/analyze_4b_inert.py"), "--scores", str(scores),
                    "--out", str(tmp_path)], cwd=ROOT, env=env, check=True, capture_output=True)
    res = json.loads((tmp_path / "inert_4b.json").read_text())["natural"]
    floor_4b = json.loads((ROOT / "results/options/floor_4b.json").read_text())["natural"]
    assert res["inert"]["0"] == floor_4b["leader:2"]
    assert res["floor_inert"] == abs(floor_4b["leader:2"]["effect"])
    assert res["floor_neutral"] == floor_4b["floor"]
    assert res["vs_neutral"]["gap"] == "does not exceed"
    assert not res["vs_neutral"]["reprimand0"]


@pytest.mark.skipif(not SAVED.exists(), reason="no saved inert analysis")
def test_inert_tables_rebuild_from_saved_scores(tmp_path):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    subprocess.run([sys.executable, str(ROOT / "scripts/analyze_4b_inert.py"), "--out", str(tmp_path)],
                   cwd=ROOT, env=env, check=True, capture_output=True)
    assert json.loads((tmp_path / "inert_4b.json").read_text()) == json.loads(SAVED.read_text())
    assert (tmp_path / "inert_4b.md").read_text() == (ROOT / "results/options/inert_4b.md").read_text()


@pytest.mark.skipif(not SAVED.exists(), reason="no saved inert analysis")
def test_inert_floor_and_rules_follow_the_saved_effects():
    res = json.loads(SAVED.read_text())["natural"]
    floor = res["floor_inert"]
    assert floor == max(abs(e["effect"]) for e in res["inert"].values())
    assert res["running_floor_inert"] == sorted(res["running_floor_inert"])
    assert list(res["inert"]) == [str(i) for i in range(len(res["inert"]))]
    floor_4b = json.loads((ROOT / "results/options/floor_4b.json").read_text())["natural"]
    assert res["floor_neutral"] == floor_4b["floor"]
    gap, lead, rep = res["gap"], res["leader:0"], res["reprimand:0"]
    assert (res["vs_inert"]["gap"] == "exceeds") == (gap["effect"] > floor and gap["lo"] > 0)
    assert res["vs_inert"]["leader0"] == (lead["effect"] > floor and lead["lo"] > floor)
    beyond = abs(rep["effect"]) > floor and (rep["lo"] > floor or rep["hi"] < -floor)
    assert res["vs_inert"]["reprimand0"] == beyond
