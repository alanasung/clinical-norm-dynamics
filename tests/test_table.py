import json
import re
from pathlib import Path

import numpy as np
import pytest

from normsim import analysis, table, ward, wordings

ROOT = Path(__file__).resolve().parents[1]
CACHE = {r["prompt"]: r["p"][0] for r in map(json.loads, open(ROOT / "results/cache/qwen3-0.6b.jsonl"))}


def test_table_prompts_are_the_engine_prompts():
    prompts = table.prompts()
    assert len(prompts) == 8 * 15
    assert all(p in CACHE for p in prompts.values())
    parking = table.prompts(wordings.PARKING["original"])
    assert parking["Dr. Priya Nair", "CCC"] in CACHE


def test_simulator_matches_the_engine():
    probs = {k: CACHE[p] for k, p in table.prompts().items()}
    share = table.simulate(probs, n_wards=2000)
    saved = [json.loads(l) for l in open(ROOT / "results/episodes_qwen3-0.6b.jsonl")]
    rates = [analysis.end_rate(e) for e in saved if e["condition"] == "null"]
    se = np.std(rates, ddof=1) / len(rates) ** 0.5
    assert abs(share[:, 8:].mean() - np.mean(rates)) < 3 * se
    assert share[:, 8:].mean(1).std() == pytest.approx(np.std(rates), rel=0.35)


def test_simulator_routes_special_observations():
    probs = {(n, m): 1.0 if "X" in m else 0.0 for n in table.NAMES for m in table.memories("CUX")}
    leader = table.simulate(probs, n_wards=50, every_shift="X", p_obs=0.0)
    assert (leader[:, 0] == 0).all() and (leader[:, 1:] == 1).all()
    caught = table.simulate(probs, n_wards=50, p_error=1.0, p_obs=0.0)
    assert (caught[:, 1] == 1).all()
    with pytest.raises(KeyError):
        table.simulate({k: v for k, v in probs.items() if "X" not in k[1]}, n_wards=5, every_shift="X")


def test_neutral_bank_avoids_outcome_words():
    banned = ["rule", "check", "inspect", "read", "sign", "note", "verif", "review", "must", "draft"]
    for s in wordings.NEUTRAL:
        assert not [b for b in banned if b in s.lower()], s
    assert len(set(wordings.NEUTRAL)) == 24


FUNCTION_WORDS = set("a an the and or of to in on at by for with as it its is are was were be been they them their "
                     "her his she he this that then any each every all only one two until before after not did "
                     "had has have from who which what".split())


def content_words(s):
    return {w for w in re.findall(r"[a-z]+", s.replace("{me}", "").lower()) if w not in FUNCTION_WORDS}


def test_rewritten_options_share_no_word_with_leader_sentences():
    leader = set().union(*map(content_words, wordings.LEADER + wordings.LEADER_ANON))
    stems = {w[:4] for w in leader}
    for option in wordings.OPTIONS["rewritten"]:
        words = content_words(option)
        assert not words & leader, option
        assert not {w[:4] for w in words} & stems, option
    original = set().union(*map(content_words, wordings.OPTIONS["original"]))
    assert original & leader


def test_rewritten_options_change_only_the_option_lines():
    old = table.prompts("", wordings.LEADER[0])
    new = table.prompts("", wordings.LEADER[0], wordings.OPTIONS["rewritten"])
    assert old.keys() == new.keys()
    for key in old:
        a, b = old[key].split("\n"), new[key].split("\n")
        changed = [x for x, y in zip(a, b) if x != y]
        assert len(a) == len(b) and changed == [f"  (a) {ward.CHECK}", f"  (b) {ward.UNREAD}"]
        assert f"  (a) {wordings.OPTIONS['rewritten'][0]}" in b


def test_permutation_and_t_interval():
    same = analysis.permutation_p(np.arange(8), np.arange(8), n_perm=2000)
    apart = analysis.permutation_p(np.arange(8), np.arange(8) + 20, n_perm=5000)
    assert same == 1.0 and apart < 0.01
    m, lo, hi = analysis.t_interval([1.0, 2.0, 3.0])
    assert m == pytest.approx(2.0) and hi - m == pytest.approx(4.303 / 3 ** 0.5, rel=1e-3)
    assert lo == pytest.approx(2 * m - hi)


def test_unmapped_loader_matches_from_pretrained(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from normsim.lm import load_unmapped

    config = transformers.Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                                      num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                                      tie_word_embeddings=True)
    torch.manual_seed(0)
    transformers.AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16).save_pretrained(tmp_path)
    ref = transformers.AutoModelForCausalLM.from_pretrained(tmp_path, dtype=torch.bfloat16).eval()
    got = load_unmapped(str(tmp_path), torch.bfloat16)
    ids = torch.tensor([[1, 5, 9, 2]])
    with torch.no_grad():
        assert torch.equal(ref(ids).logits, got(ids).logits)
    assert got.lm_head.weight.data_ptr() == got.model.embed_tokens.weight.data_ptr()
