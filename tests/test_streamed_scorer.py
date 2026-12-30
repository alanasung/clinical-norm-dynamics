import os
import shutil
from pathlib import Path

import pytest

from normsim import table, wordings
from normsim.lm import ANSWER_TAIL, PREFIX_MARKER, rotated_prompts

TOKENIZER = Path(os.environ.get("NORMSIM_TOKENIZER", Path.home() / "models/qwen3-0.6b"))


@pytest.mark.skipif(not (TOKENIZER / "tokenizer.json").exists(), reason="no local Qwen3 tokenizer")
def test_streamed_float32_matches_whole_model(tmp_path):
    torch = pytest.importorskip("torch")
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from normsim.lm import BatchChoiceScorer, StreamedChoiceScorer

    for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        shutil.copy(TOKENIZER / name, tmp_path / name)
    config = Qwen3Config(hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2,
                         head_dim=16, num_hidden_layers=3, vocab_size=151936, tie_word_embeddings=True)
    torch.manual_seed(0)
    Qwen3ForCausalLM(config).to(torch.bfloat16).save_pretrained(tmp_path)
    prompts = table.prompts("", wordings.LEADER_INERT[0], wordings.OPTIONS["rewritten"])
    groups = {}
    for prompt in list(prompts.values())[:30]:
        head = prompt[: prompt.index(PREFIX_MARKER)]
        groups.setdefault(head, []).extend(r[: -len(ANSWER_TAIL)] for r, _ in rotated_prompts(prompt))
    groups = list(groups.values())
    assert len(groups) == 2
    streamed = StreamedChoiceScorer(str(tmp_path), threads=1).score_groups(groups, batch=4)
    whole = BatchChoiceScorer(str(tmp_path), threads=1, dtype="float32")
    assert streamed == [whole.score(g, batch=4) for g in groups]
