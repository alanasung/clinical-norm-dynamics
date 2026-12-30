"""Score every wording in normsim.wordings with a local model; resumable."""

import argparse
import json
import os
import time
from collections import defaultdict

from normsim import table, ward, wordings
from normsim.lm import ANSWER_TAIL, PREFIX_MARKER, BatchChoiceScorer, StreamedChoiceScorer, rotated_prompts

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, help="local model directory")
ap.add_argument("--out", default="results/wordings")
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--batch", type=int, default=10)
ap.add_argument("--half", action="store_true", help="first half of each bank (the 1.7B models)")
ap.add_argument("--null-only", action="store_true", help="score only the null arm, for the W0 gate")
ap.add_argument("--only", help="comma-separated arm:index wordings, scored one at a time in this order")
ap.add_argument("--cpu-budget", type=float, help="CPU minutes; with --only, a wording starts only if it should finish in time")
ap.add_argument("--options", default="original", choices=list(wordings.OPTIONS), help="answer option texts")
ap.add_argument("--unmapped", action="store_true", help="read weights into owned memory instead of mapping them")
ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
ap.add_argument("--stream", action="store_true", help="hold one decoder layer at a time, scoring a whole wording per pass over the layers")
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

if args.only:
    by_key = {(arm, str(wording)): (arm, wording, text, special) for arm, wording, text, special in jobs}
    batches = [[by_key[tuple(key.split(":"))]] for key in args.only.split(",")]
else:
    batches = [jobs]


def group(batch):
    groups = defaultdict(list)
    for arm, wording, text, special in batch:
        for (agent, mem), prompt in table.prompts(text, special, wordings.OPTIONS[args.options]).items():
            if (arm, wording, agent, mem) in done:
                continue
            head = prompt[: prompt.index(PREFIX_MARKER)]
            for flipped, (rotated, _) in enumerate(rotated_prompts(prompt)):
                groups[head].append(((arm, wording, agent, mem), flipped, rotated[: -len(ANSWER_TAIL)]))
    return groups


blocks = [group(batch) for batch in batches]


def score_group(items, f, n, scores=None):
    if scores is None:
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
    return n


if args.stream:
    scorer = StreamedChoiceScorer(args.model, threads=args.threads, dtype=args.dtype)
else:
    scorer = BatchChoiceScorer(args.model, threads=args.threads, dtype=args.dtype, unmapped=args.unmapped)
total, n, t0 = sum(len(g) for groups in blocks for g in groups.values()), 0, time.time()
items_by_block = [list(groups.values()) for groups in blocks]
with open(path, "a") as f:
    for block in items_by_block:
        size = sum(map(len, block))
        if args.cpu_budget and n and time.process_time() * (1 + size / n) > args.cpu_budget * 60:
            print(f"stopping before a block of {size} passes: it would exceed the CPU budget", flush=True)
            break
        if args.stream:
            scored = scorer.score_groups([[body for _, _, body in items] for items in block], args.batch)
            for items, scores in zip(block, scored):
                n = score_group(items, f, n, scores)
            continue
        for items in block:
            n = score_group(items, f, n)
