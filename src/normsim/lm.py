"""Concordia LanguageModel backends (a local Qwen3 scorer and a mock) and a batch scorer."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from collections import OrderedDict
from collections.abc import Collection, Mapping, Sequence
from typing import Any

import numpy as np
from concordia.language_model import language_model

OPTION_RE = re.compile(r"^  \((\w)\) (.*)$")
ANSWER_TAIL = "Answer: ("
PREFIX_MARKER = "Recent observations"


def split_choice_prompt(prompt: str) -> tuple[str, list[str], list[str]]:
    """Split a Concordia multiple-choice prompt into head, letters and option texts."""
    if not prompt.endswith(ANSWER_TAIL):
        raise ValueError("not a Concordia multiple-choice prompt")
    body = prompt[: -len(ANSWER_TAIL)]
    lines = body.split("\n")
    while lines and lines[-1] == "":
        lines.pop()
    letters, texts = [], []
    while lines and OPTION_RE.match(lines[-1]):
        letter, text = OPTION_RE.match(lines.pop()).groups()
        letters.insert(0, letter)
        texts.insert(0, text)
    return "\n".join(lines) + "\n", letters, texts


def rotated_prompts(prompt: str) -> list[tuple[str, list[int]]]:
    """All cyclic rotations of the option texts.

    Returns (prompt, order) pairs where order[k] is the original index of the
    option shown at position k.
    """
    head, letters, texts = split_choice_prompt(prompt)
    n = len(texts)
    out = []
    for s in range(n):
        order = [(k + s) % n for k in range(n)]
        lines = "".join(f"  ({letters[k]}) {texts[order[k]]}\n" for k in range(n))
        out.append((head + lines + ANSWER_TAIL, order))
    return out


class ScoringModel(language_model.LanguageModel):
    """Shared logic: debias over option order, cache, sample with a seeded RNG."""

    name = "base"
    stamp = ""

    def __init__(self, cache_path: str | None = None):
        self._cache: dict[str, dict] = {}
        self._cache_path = cache_path
        self._new = 0
        self.rng = np.random.default_rng(0)
        self.last_probs: list[float] | None = None
        self.calls = 0
        if cache_path and os.path.exists(cache_path):
            with open(cache_path) as f:
                for line in f:
                    rec = json.loads(line)
                    self._cache[rec["key"]] = rec

    def reseed(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def _letter_probs(self, prompt: str, letters: Sequence[str]) -> list[float]:
        raise NotImplementedError

    def choice_probs(self, prompt: str, responses: Sequence[str]) -> list[float]:
        key = hashlib.sha1((self.name + "\x00" + prompt).encode()).hexdigest()
        if key in self._cache:
            return self._cache[key]["p"]
        n = len(responses)
        total = np.zeros(n)
        for rp, order in rotated_prompts(prompt):
            p = self._letter_probs(rp, responses)
            for pos, orig in enumerate(order):
                total[orig] += p[pos]
        probs = (total / total.sum()).tolist()
        rec = {"key": key, "model": self.name, "p": probs, "prompt": prompt}
        self._cache[key] = rec
        self._new += 1
        if self._cache_path:
            with open(self._cache_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
        return probs

    @property
    def n_cached(self) -> int:
        return len(self._cache)

    @property
    def n_new(self) -> int:
        return self._new

    def sample_choice(self, prompt: str, responses: Sequence[str], *,
                      seed: int | None = None) -> tuple[int, str, Mapping[str, Any]]:
        self.calls += 1
        probs = self.choice_probs(prompt, responses)
        self.last_probs = probs
        idx = int(self.rng.choice(len(responses), p=probs))
        return idx, responses[idx], {"probs": probs, "model": self.name + self.stamp}


def _kv(out):
    return getattr(out, "cache", None) or out.past_key_values


class QwenChoiceModel(ScoringModel):
    """Qwen3 run locally on CPU through transformers.

    Choice prompts are wrapped in the chat template with thinking disabled and
    scored by the next-token probability of each option letter. The part of the
    prompt before the observations is run once and its KV cache reused.
    """

    def __init__(self, path: str, cache_path: str | None = None, threads: int = 1):
        super().__init__(cache_path)
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.set_num_threads(threads)
        self._torch = torch
        self.name = "qwen3:" + os.path.basename(os.path.normpath(path))
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16)
        self.model.eval()
        self._prefix: OrderedDict[str, Any] = OrderedDict()

    def _chat(self, prompt: str) -> str:
        body = prompt[: -len(ANSWER_TAIL)] + "Answer with the letter only."
        return self.tok.apply_chat_template(
            [{"role": "user", "content": body}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False) + "("

    def _last_logits(self, text: str):
        torch = self._torch
        ids = self.tok(text, return_tensors="pt").input_ids
        cut = text.find(PREFIX_MARKER)
        with torch.no_grad():
            if cut <= 0:
                return self.model(ids).logits[0, -1].float()
            head = text[:cut]
            if head not in self._prefix:
                hid = self.tok(head, return_tensors="pt").input_ids[:, :-1]
                out = self.model(hid, use_cache=True)
                self._prefix[head] = (_kv(out), hid)
                if len(self._prefix) > 24:
                    self._prefix.popitem(last=False)
            self._prefix.move_to_end(head)
            cache, hid = self._prefix[head]
            n = hid.shape[1]
            if not torch.equal(ids[:, :n], hid):
                return self.model(ids).logits[0, -1].float()
            extra = cache.get_seq_length() - n
            if extra > 0:
                cache.crop(-extra)
            out = self.model(ids[:, n:], past_key_values=cache, use_cache=True)
            return out.logits[0, -1].float()

    def _letter_probs(self, prompt, letters):
        logits = self._last_logits(self._chat(prompt))
        ids = [self.tok.encode(l, add_special_tokens=False)[0] for l in letters]
        return self._torch.softmax(logits[ids], 0).tolist()

    def sample_text(self, prompt: str, *, max_tokens: int = 64,
                    terminators: Collection[str] = (), temperature: float = 0.0,
                    top_p: float = 1.0, top_k: int = 0, timeout: float = 0,
                    seed: int | None = None) -> str:
        torch = self._torch
        text = self.tok.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
        ids = self.tok(text, return_tensors="pt").input_ids
        with torch.no_grad():
            out = self.model.generate(ids, max_new_tokens=max_tokens, do_sample=False)
        result = self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        for t in terminators:
            result = result.split(t)[0]
        return result


def load_unmapped(path: str, dtype):
    """Load a safetensors model with plain reads into owned memory.

    from_pretrained maps the weight files, so the mapped pages count towards
    resident memory and can be paged out under pressure. Reading each tensor
    into a preallocated parameter keeps peak memory near the model's size.
    """
    import glob
    import struct

    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    from transformers.initialization import no_init_weights

    with no_init_weights():
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(path), dtype=dtype)
    params = dict(model.named_parameters(remove_duplicate=False))
    seen = set()
    for file in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
        with open(file, "rb") as f:
            (size,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(size))
            header.pop("__metadata__", None)
            for name, info in sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0]):
                p = params[name]
                start, end = info["data_offsets"]
                if list(p.shape) != info["shape"] or p.dtype != torch.bfloat16 or end - start != p.nbytes:
                    raise ValueError(f"unexpected tensor {name}")
                f.seek(8 + size + start)
                f.readinto(memoryview(p.data.view(torch.uint8).numpy()).cast("B"))
                seen.add(name)
    model.tie_weights()
    missing = {n for n, p in model.named_parameters() if n not in seen}
    if missing:
        raise ValueError(f"weights missing from checkpoint: {sorted(missing)[:3]}")
    return model.eval()


class BatchChoiceScorer:
    """Reply probabilities for many two-option prompts that share a prefix.

    Two readouts per prompt. "natural" is the probability that the reply opens
    with the option, as "a", "(a" or "(" then "a", whichever way the tokenizer
    splits it. "forced" is QwenChoiceModel's readout: a "(" is prefilled and
    only the next token is read. Suffixes are right-padded, which a causal
    model cannot see at the positions that are read.
    """

    def __init__(self, path: str, threads: int = 4, dtype: str = "bfloat16", unmapped: bool = False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.set_num_threads(threads)
        self._torch = torch
        self.tok = AutoTokenizer.from_pretrained(path)
        if unmapped:
            self.model = load_unmapped(path, getattr(torch, dtype))
        else:
            self.model = AutoModelForCausalLM.from_pretrained(path, dtype=getattr(torch, dtype)).eval()
        self.letter = [self._single(l) for l in "ab"]
        self.joined = [self._single(f"({l}") for l in "ab"]
        self.paren = self._single("(")

    def _single(self, text: str) -> int | None:
        ids = self.tok.encode(text, add_special_tokens=False)
        return ids[0] if len(ids) == 1 else None

    def _chat(self, body: str) -> str:
        return self.tok.apply_chat_template(
            [{"role": "user", "content": body + "Answer with the letter only."}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False)

    def score(self, bodies: Sequence[str], batch: int = 32) -> list[dict[str, tuple[float, float]]]:
        torch = self._torch
        ids = [self.tok(self._chat(b), add_special_tokens=False).input_ids + [self.paren] for b in bodies]
        n = min(len(os.path.commonprefix([ids[0], i])) for i in ids)
        n = min(n, min(map(len, ids)) - 2)
        out: list[Any] = [None] * len(ids)
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
        with torch.inference_mode():
            prefix = self.model.model(torch.tensor([ids[0][:n]]), use_cache=True).past_key_values
            for s in range(0, len(order), batch):
                idx = order[s:s + batch]
                rest = [ids[i][n:] for i in idx]
                last = torch.tensor([len(r) - 1 for r in rest])
                width = int(last.max()) + 1
                x = torch.tensor([r + [0] * (width - len(r)) for r in rest])
                cache = copy.deepcopy(prefix)
                cache.batch_repeat_interleave(len(idx))
                hidden = self.model.model(x, past_key_values=cache, use_cache=True).last_hidden_state
                rows = torch.arange(len(idx))
                first = torch.softmax(self.model.lm_head(hidden[rows, last - 1]).float(), -1)
                after = torch.softmax(self.model.lm_head(hidden[rows, last]).float(), -1)
                forced = after[:, self.letter]
                natural = first[:, self.letter] + first[:, [self.paren]] * forced
                if None not in self.joined:
                    natural = natural + first[:, self.joined]
                for i, nat, frc in zip(idx, natural.tolist(), forced.tolist()):
                    out[i] = {"natural": tuple(nat), "forced": tuple(frc)}
        return out


def _checkpoint_index(path: str) -> dict[str, tuple[str, int, list[int], str]]:
    import glob
    import struct

    index = {}
    for file in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
        with open(file, "rb") as f:
            (size,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(size))
        header.pop("__metadata__", None)
        for name, info in header.items():
            index[name] = (file, 8 + size + info["data_offsets"][0], info["shape"], info["dtype"])
    return index


class StreamedChoiceScorer(BatchChoiceScorer):
    """BatchChoiceScorer with one decoder layer in memory at a time.

    All prompts of a block go through layer 0, then layer 1, and so on, with
    each layer's weights read from the checkpoint and cast to `dtype` just
    before it is used. Each call into the layer is the one BatchChoiceScorer
    makes (same prefix cache, batches, mask and positions), so the scores
    match a model loaded whole in the same dtype.
    """

    def __init__(self, path: str, threads: int = 4, dtype: str = "float32"):
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        from transformers.initialization import no_init_weights

        torch.set_num_threads(threads)
        self._torch = torch
        self.tok = AutoTokenizer.from_pretrained(path)
        config = AutoConfig.from_pretrained(path)
        self.n_layers = config.num_hidden_layers
        config.num_hidden_layers = 1
        if getattr(config, "layer_types", None):
            config.layer_types = config.layer_types[:1]
        with no_init_weights():
            self.model = AutoModelForCausalLM.from_config(config, dtype=getattr(torch, dtype)).eval()
        self.index = _checkpoint_index(path)
        self.final_norm = self.model.model.norm
        self._load("model.embed_tokens.", self.model.model.embed_tokens)
        self._load("model.norm.", self.final_norm)
        if "lm_head.weight" in self.index:
            self._load("lm_head.", self.model.lm_head)
        else:
            self.model.tie_weights()
        self.model.model.norm = torch.nn.Identity()
        self.letter = [self._single(l) for l in "ab"]
        self.joined = [self._single(f"({l}") for l in "ab"]
        self.paren = self._single("(")

    def _load(self, prefix: str, module) -> None:
        torch = self._torch
        for name, p in module.named_parameters():
            file, start, shape, dtype = self.index[prefix + name]
            if dtype != "BF16" or list(p.shape) != shape:
                raise ValueError(f"unexpected tensor {prefix + name}")
            buf = torch.empty(shape, dtype=torch.bfloat16)
            with open(file, "rb") as f:
                f.seek(start)
                f.readinto(memoryview(buf.view(torch.uint8).numpy()).cast("B"))
            with torch.no_grad():
                p.copy_(buf)

    def score_groups(self, groups: Sequence[Sequence[str]], batch: int = 32) -> list[list[dict]]:
        torch = self._torch
        from transformers import DynamicCache

        inner = self.model.model
        layer = inner.layers[0]
        plans, hidden = [], []
        for bodies in groups:
            ids = [self.tok(self._chat(b), add_special_tokens=False).input_ids + [self.paren] for b in bodies]
            n = min(len(os.path.commonprefix([ids[0], i])) for i in ids)
            n = min(n, min(map(len, ids)) - 2)
            order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
            chunks = []
            for s in range(0, len(order), batch):
                idx = order[s:s + batch]
                rest = [ids[i][n:] for i in idx]
                last = torch.tensor([len(r) - 1 for r in rest])
                width = int(last.max()) + 1
                chunks.append((idx, last, torch.tensor([r + [0] * (width - len(r)) for r in rest])))
            plans.append((len(ids), chunks))
            with torch.inference_mode():
                hidden.append((inner.embed_tokens(torch.tensor([ids[0][:n]])),
                               [inner.embed_tokens(x) for _, _, x in chunks]))
        with torch.inference_mode():
            for i in range(self.n_layers):
                self._load(f"model.layers.{i}.", layer)
                for g, (head, tails) in enumerate(hidden):
                    out = inner(inputs_embeds=head, use_cache=True)
                    prefix = _kv(out)
                    new_tails = []
                    for h in tails:
                        cache = copy.deepcopy(prefix)
                        cache.batch_repeat_interleave(h.shape[0])
                        new_tails.append(inner(inputs_embeds=h, past_key_values=cache, use_cache=True).last_hidden_state)
                    hidden[g] = (out.last_hidden_state, new_tails)
            results = []
            for (size, chunks), (_, tails) in zip(plans, hidden):
                out: list[Any] = [None] * size
                for (idx, last, _), h in zip(chunks, tails):
                    h = self.final_norm(h)
                    rows = torch.arange(len(idx))
                    first = torch.softmax(self.model.lm_head(h[rows, last - 1]).float(), -1)
                    after = torch.softmax(self.model.lm_head(h[rows, last]).float(), -1)
                    forced = after[:, self.letter]
                    natural = first[:, self.letter] + first[:, [self.paren]] * forced
                    if None not in self.joined:
                        natural = natural + first[:, self.joined]
                    for j, nat, frc in zip(idx, natural.tolist(), forced.tolist()):
                        out[j] = {"natural": tuple(nat), "forced": tuple(frc)}
                results.append(out)
        return results

    def score(self, bodies: Sequence[str], batch: int = 32) -> list[dict[str, tuple[float, float]]]:
        return self.score_groups([bodies], batch)[0]


class MockChoiceModel(ScoringModel):
    """MOCK / SIMULATED backend for tests: no language model involved.

    P(option containing `cue`) rises with the number of remembered
    observations containing `obs_cue`, and is position-biased so the
    debiasing path is exercised.
    """

    name = "mock"
    stamp = " [MOCK / SIMULATED]"

    def __init__(self, cue="Reads", obs_cue="correct", cache_path=None, bias=0.15):
        super().__init__(cache_path)
        self.cue, self.obs_cue, self.bias = cue, obs_cue, bias

    def _letter_probs(self, prompt, letters):
        head, _, texts = split_choice_prompt(prompt)
        obs = head.split(PREFIX_MARKER)[-1] if PREFIX_MARKER in head else ""
        k = sum(1 for line in obs.split("\n") if self.obs_cue in line)
        p_cue = min(0.95, 0.2 + 0.25 * k)
        raw = [p_cue if self.cue in t else (1 - p_cue) / max(1, len(texts) - 1)
               for t in texts]
        raw[0] += self.bias
        s = sum(raw)
        return [r / s for r in raw]

    def sample_text(self, prompt, **kwargs) -> str:
        return "MOCK / SIMULATED"


class CachedOnlyModel(ScoringModel):
    """Replays a saved prompt cache; raises on any prompt it has not seen."""

    def __init__(self, cache_path: str, name: str = "qwen3:qwen3-0.6b"):
        self.name = name
        super().__init__(None)
        with open(cache_path) as f:
            for line in f:
                rec = json.loads(line)
                self._cache[rec["key"]] = rec

    def _letter_probs(self, prompt, letters):
        raise KeyError("prompt not in cache")

    def sample_text(self, prompt, **kwargs) -> str:
        raise NotImplementedError("cache replay supports choice prompts only")
