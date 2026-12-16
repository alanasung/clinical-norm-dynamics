"""Swap one remembered observation for another, holding agent and the other two fixed.

For every cached full memory (3 observations, base setting text) that contains
exactly one special observation (S = public reprimand, L = leader checking), find
the same agent's prompts with that slot replaced by C (colleague checked) and by U
(colleague signed unread), and report the mean paired difference in P(check).
"""

import json
from collections import defaultdict

import numpy as np

from normsim import analysis

rows = analysis.response_function("results/cache/qwen3-0.6b.jsonl")
table = {(r["agent"], r["memory"]): r["p_check"] for r in rows if r["text"] == "base"}
out = {}
for sym in "SL":
    diffs = defaultdict(list)
    for (agent, mem), p in table.items():
        if len(mem) != 3 or mem.count(sym) != 1 or set(mem) - set("CU" + sym):
            continue
        for repl in "CU":
            other = mem.replace(sym, repl)
            if (agent, other) in table:
                diffs[repl].append(p - table[(agent, other)])
    out[sym] = {f"{sym}_minus_{r}": analysis.boot_ci(v) + (len(v),) for r, v in diffs.items()}
json.dump(out, open("results/substitution_qwen3-0.6b.json", "w"), indent=1)
for sym, d in out.items():
    for k, (m, lo, hi, n) in d.items():
        print(f"{k}: {m:+.2f} [{lo:+.2f}, {hi:+.2f}] over {n} matched prompt pairs")
