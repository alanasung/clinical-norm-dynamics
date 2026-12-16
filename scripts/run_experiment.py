"""Run all conditions x seeds with Qwen3-0.6B (or the mock) and append episodes to JSONL."""

import argparse
import json
import os
import time

from normsim import engine, ward
from normsim.lm import CachedOnlyModel, MockChoiceModel, QwenChoiceModel

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/tmp/qwen3-0.6b",
                help="local Qwen3 dir, 'mock', or 'cache' to replay results/cache/qwen3-0.6b.jsonl")
ap.add_argument("--seeds", type=int, default=30)
ap.add_argument("--conditions", default=",".join(ward.CONDITIONS))
ap.add_argument("--out", default="results")
args = ap.parse_args()

mock = args.model == "mock"
tag = "mock_SIMULATED" if mock else "qwen3-0.6b"
os.makedirs(f"{args.out}/cache", exist_ok=True)
cache = f"{args.out}/cache/{tag}.jsonl"
if mock:
    model = MockChoiceModel(cache_path=cache)
elif args.model == "cache":
    model = CachedOnlyModel("results/cache/qwen3-0.6b.jsonl")
    tag = "qwen3-0.6b_replay"
else:
    model = QwenChoiceModel(args.model, cache_path=cache)
ep_path = f"{args.out}/episodes_{tag}.jsonl"
done = set()
if os.path.exists(ep_path):
    with open(ep_path) as f:
        done = {(e["condition"], e["seed"]) for e in map(json.loads, f)}

t0 = time.time()
for cond in args.conditions.split(","):
    for seed in range(args.seeds):
        if (cond, seed) in done:
            continue
        ep = engine.run_episode(ward.CONDITIONS[cond], seed, model)
        ep["model"] = model.name + model.stamp
        with open(ep_path, "a") as f:
            f.write(json.dumps(ep) + "\n")
        print(f"{cond} seed={seed} end={sum(map(sum, ep['checks'][8:])) / 32:.2f} "
              f"cached={model.n_cached} new={model.n_new} t={time.time() - t0:.0f}s", flush=True)
