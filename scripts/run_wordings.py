"""Score every wording in normsim.wordings with a local model; resumable."""

import argparse
import json
import os
import time
from collections import defaultdict

from normsim import table, ward, wordings
from normsim.lm import ANSWER_TAIL, PREFIX_MARKER, BatchChoiceScorer, rotated_prompts

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, help="local model directory")
ap.add_argument("--out", default="results/wordings")
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--batch", type=int, default=10)
ap.add_argument("--half", action="store_true", help="first half of each bank (the 1.7B models)")
ap.add_argument("--null-only", action="store_true", help="score only the null arm, for the W0 gate")
args = ap.parse_args()

tag = os.path.basename(os.path.normpath(args.model))
os.makedirs(args.out, exist_ok=True)
path = f"{args.out}/scores_{tag}.jsonl"
done = set()
if os.path.exists(path):
    done = {(r["arm"], r["wording"], r["agent"], r["memory"]) for r in map(json.loads, open(path))}


def bank(sentences):
    return list(enumerate(sentences[: len(sentences) // 2] if args.half else sentences))


jobs = [("null", 0, "", None)]
jobs += [("neutral", i, s, None) for i, s in bank(wordings.NEUTRAL)]
jobs += [("enforcement", i, s, None) for i, s in bank(wordings.ENFORCEMENT)]
jobs += [("parking", k, s, None) for k, s in wordings.PARKING.items()]
jobs += [("badge", 0, ward.BADGE_TEXT.strip(), None)]
for arm, sentences in [("leader", wordings.LEADER), ("inert", wordings.LEADER_INERT),
                       ("reprimand", wordings.SANCTION), ("leader_anon", wordings.LEADER_ANON)]:
    jobs += [(arm, i, "", s) for i, s in bank(sentences)]
if args.null_only:
    jobs = jobs[:1]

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
    for items in groups.values():
        scores = scorer.score([body for _, _, body in items], args.batch)
        got = defaultdict(dict)
        for (key, flipped, _), score in zip(items, scores):
            got[key][flipped] = score
        for key, by_order in got.items():
            rec = dict(zip(("arm", "wording", "agent", "memory"), key))
            for readout in ("natural", "forced"):
                (a0, b0), (a1, b1) = by_order[0][readout], by_order[1][readout]
                rec[readout] = round((a0 / (a0 + b0) + b1 / (a1 + b1)) / 2, 5)
                rec[f"{readout}_mass"] = round((a0 + b0 + a1 + b1) / 2, 5)
            f.write(json.dumps(rec) + "\n")
        f.flush()
        n += len(items)
        print(f"{n}/{total} passes, {time.time() - t0:.0f}s", flush=True)
