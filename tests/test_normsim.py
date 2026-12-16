import json

import numpy as np
import pytest

from normsim import analysis, engine, ward
from normsim.lm import MockChoiceModel, rotated_prompts, split_choice_prompt

PROMPT = (
    "Setting:\nA ward.\n\nRecent observations:\n[observation] x\n\n"
    "Question: What does Dr. A do?\n  (a) Reads it.\n  (b) Signs it.\nAnswer: ("
)


def test_split_and_rotate():
    head, letters, texts = split_choice_prompt(PROMPT)
    assert letters == ["a", "b"] and texts == ["Reads it.", "Signs it."]
    assert head.endswith("Question: What does Dr. A do?\n")
    rots = rotated_prompts(PROMPT)
    assert rots[0][0] == PROMPT
    assert "(a) Signs it.\n  (b) Reads it." in rots[1][0] and rots[1][1] == [1, 0]


def test_debiasing_removes_position_bias():
    unbiased = MockChoiceModel(bias=0.0).choice_probs(PROMPT, ["a", "b"])
    m = MockChoiceModel(bias=0.4)
    biased = m.choice_probs(PROMPT, ["a", "b"])
    single_order = m._letter_probs(PROMPT, ["a", "b"])
    assert unbiased[0] == pytest.approx(0.2)
    assert abs(biased[0] - unbiased[0]) < 0.5 * abs(single_order[0] - unbiased[0])


def test_concordia_prompt_reaches_model_and_memory_is_bounded():
    seen = []

    class Spy(MockChoiceModel):
        def choice_probs(self, prompt, responses):
            seen.append(prompt)
            return super().choice_probs(prompt, responses)

    engine.run_episode(ward.CONDITIONS["visibility"], 0, Spy(), n_shifts=3)
    last = seen[-1]
    assert "role of Dr." in last and ward.BADGE_TEXT.strip() in last
    assert len(analysis.OBS_LINE.findall(last.split(ward.PREFIX_MARKER)[-1])) <= 3


def test_episode_is_reproducible_and_mock_responds_to_observations():
    a = engine.run_episode(ward.CONDITIONS["null"], 3, MockChoiceModel())
    b = engine.run_episode(ward.CONDITIONS["null"], 3, MockChoiceModel())
    assert a["checks"] == b["checks"]
    lead = engine.run_episode(ward.CONDITIONS["leader"], 3, MockChoiceModel())
    assert analysis.end_rate(lead) > analysis.end_rate(a)


def test_sanctions_only_in_sanction_condition():
    s = engine.run_episode(ward.CONDITIONS["sanction"], 0, MockChoiceModel())
    n = engine.run_episode(ward.CONDITIONS["null"], 0, MockChoiceModel())
    assert sum(s["sanctions"]) > 0 and sum(n["sanctions"]) == 0


def test_mock_stamp():
    m = MockChoiceModel()
    _, _, info = m.sample_choice(PROMPT, ["a", "b"])
    assert "MOCK / SIMULATED" in info["model"]


def test_bootstrap_and_states():
    mean, lo, hi = analysis.boot_ci(np.r_[np.zeros(10), np.ones(10)])
    assert mean == 0.5 and lo < 0.5 < hi
    d, lo, hi = analysis.boot_diff(np.ones(10), np.zeros(10))
    assert d == 1 and lo == hi == 1
    assert [analysis.norm_state(x) for x in (0.9, 0.1, 0.5)] == ["checking", "unread", "unsettled"]


def test_response_function_parses_cache(tmp_path):
    cache = tmp_path / "c.jsonl"
    m = MockChoiceModel(cache_path=str(cache))
    engine.run_episode(ward.CONDITIONS["leader"], 0, m, n_shifts=3)
    rows = analysis.response_function(str(cache))
    assert rows and all(set(r["memory"]) <= set("CULS") for r in rows)
    assert any("L" in r["memory"] for r in rows)
    assert all(r["agent"] in ward.PERSONAS for r in rows)
    json.dumps(rows)


def test_mean_field_fixed_points():
    assert analysis.mean_field_map([0, 0, 1, 1], 1.0) == 1.0
    fps = analysis.fixed_points([0.0, 0.0, 1.0, 1.0])
    assert [s for _, s in fps] == ["stable", "unstable", "stable"]
    assert abs(fps[1][0] - 0.5) < 1e-3
    one = analysis.fixed_points([0.26, 0.44, 0.80, 0.95])
    assert len(one) == 1 and one[0][1] == "stable"


def test_saved_run_replays_from_cache():
    from pathlib import Path

    from normsim.lm import CachedOnlyModel

    root = Path(__file__).resolve().parents[1] / "results"
    saved = {(e["condition"], e["seed"]): e for e in
             map(json.loads, open(root / "episodes_qwen3-0.6b.jsonl"))}
    model = CachedOnlyModel(str(root / "cache" / "qwen3-0.6b.jsonl"))
    ep = engine.run_episode(ward.CONDITIONS["sanction"], 7, model)
    assert ep["checks"] == saved[("sanction", 7)]["checks"]
    assert ep["expectation"] == saved[("sanction", 7)]["expectation"]
