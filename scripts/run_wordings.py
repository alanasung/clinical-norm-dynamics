"""Score every wording in normsim.wordings with a local model; resumable."""

import argparse
import json
import os
import time
from collections import defaultdict

from normsim import table, wordings
from normsim.lm import ANSWER_TAIL, PREFIX_MARKER, BatchChoiceScorer, rotated_prompts

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, help="local model directory")
ap.add_argument("--out", default="results/wordings")
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--batch", type=int, default=32)
args = ap.parse_args()

tag = os.path.basename(os.path.normpath(args.model))
os.makedirs(args.out, exist_ok=True)
path = f"{args.out}/scores_{tag}.jsonl"
done = set()
if os.path.exists(path):
    done = {(r["arm"], r["wording"], r["agent"], r["memory"]) for r in map(json.loads, open(path))}

jobs = [("null", 0, "", None)]
jobs += [("neutral", i, s, None) for i, s in enumerate(wordings.NEUTRAL)]
jobs += [("enforcement", i, s, None) for i, s in enumerate(wordings.ENFORCEMENT)]
jobs += [("parking", k, s, None) for k, s in wordings.PARKING.items()]
for arm, bank in [("leader", wordings.LEADER), ("inert", wordings.LEADER_INERT),
                  ("reprimand", wordings.SANCTION)]:
    jobs += [(arm, i, "", s) for i, s in enumerate(bank)]

groups = defaultdict(list)
for arm, wording, text, special in jobs:
    for (agent, mem), prompt in table.prompts(text, special).items():
        if (arm, wording, agent, mem) in done:
            continue
        head = prompt[: prompt.index(PREFIX_MARKER)]
        for flipped, (rotated, _) in enumerate(rotated_prompts(prompt)):
            groups[head].append(((arm, wording, agent, mem), flipped, rotated[: -len(ANSWER_TAIL)]))

scorer = BatchChoiceScorer(args.model, threads=args.threads)
total, n, t0 = sum(map(len, groups.values())), 0, time.time()
with open(path, "a") as f:
    for head, items in groups.items():
        scores = scorer.score(head, [body for _, _, body in items], args.batch)
        got = defaultdict(dict)
        for (key, flipped, _), (pa, pb) in zip(items, scores):
            got[key][flipped] = (pa, pb)
        for key, by_order in got.items():
            (a0, b0), (a1, b1) = by_order[0], by_order[1]
            p = (a0 / (a0 + b0) + b1 / (a1 + b1)) / 2
            rec = dict(zip(("arm", "wording", "agent", "memory"), key))
            f.write(json.dumps(rec | {"p_check": round(p, 5), "letter_mass": round((a0 + b0 + a1 + b1) / 2, 4)}) + "\n")
        f.flush()
        n += len(items)
        print(f"{n}/{total} passes, {time.time() - t0:.0f}s", flush=True)
