"""Apply the rules in PREREGISTRATION_4B.md to the Qwen3-4B wording scores."""

import argparse
import json
from collections import defaultdict

import numpy as np

from normsim import table

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="results/wordings")
ap.add_argument("--model", default="qwen3-4b-2507")
ap.add_argument("--small", default="qwen3-0.6b")
args = ap.parse_args()

EVENT = {"leader": {"every_shift": "X"}, "reprimand": {"p_error": 0.2}}
ORDER = [("neutral", 0), ("leader", 0), ("leader", 2), ("reprimand", 0),
         ("neutral", 1), ("leader", 1), ("leader", 3), ("reprimand", 1)]
Z = 1.959964


def load(tag, readout):
    tables = defaultdict(dict)
    for r in map(json.loads, open(f"{args.out}/scores_{tag}.jsonl")):
        tables[r["arm"], r["wording"]][r["agent"], r["memory"]] = r[readout]
    return tables


def ward_rates(probs, **kw):
    return table.simulate(probs, **kw)[:, 8:].mean(1)


def effect(rates, null_rates):
    se = (rates.var(ddof=1) / len(rates) + null_rates.var(ddof=1) / len(null_rates)) ** 0.5
    d = float(rates.mean() - null_rates.mean())
    return {"effect": d, "lo": d - Z * se, "hi": d + Z * se, "se": float(se)}


def diff(a, b):
    d = a["effect"] - b["effect"]
    se = (a["se"] ** 2 + b["se"] ** 2) ** 0.5
    return {"effect": d, "lo": d - Z * se, "hi": d + Z * se, "se": se}


def analyse(tag, readout, keys):
    tables = load(tag, readout)
    null = tables["null", 0]
    by_k = [float(np.mean([p for (_, m), p in null.items() if len(m) == 3 and m.count("C") == k]))
            for k in range(4)]
    null_rates = ward_rates(null)
    out = {"w0_slope": by_k[3] - by_k[0], "p_by_checking_colleagues": by_k,
           "null_end_rate": float(null_rates.mean()),
           "exposure": effect(ward_rates(null, every_shift="C"), null_rates), "effects": {}}
    for arm, i in keys:
        probs = tables[arm, i]
        rates = ward_rates(probs) if arm == "neutral" else ward_rates(null | probs, **EVENT[arm])
        out["effects"][f"{arm}:{i}"] = effect(rates, null_rates)
    e = out["effects"]
    floor = abs(e["neutral:0"]["effect"])
    out["floor"] = floor
    out["g2"] = {k: bool(v["effect"] > floor and v["lo"] > floor) for k, v in e.items() if k.startswith("leader")}
    if "leader:2" in e:
        d = diff(e["leader:0"], e["leader:2"])
        if "leader:3" in e:
            d2 = diff(e["leader:1"], e["leader:3"])
            m, se = (d["effect"] + d2["effect"]) / 2, (d["se"] ** 2 + d2["se"] ** 2) ** 0.5 / 2
            d = {"effect": m, "lo": m - Z * se, "hi": m + Z * se, "se": se}
        out["g3_difference"] = d
        out["g3_holds"] = bool(d["effect"] > floor and d["lo"] > 0)
    if "reprimand:0" in e:
        r = e["reprimand:0"]
        out["g4_holds"] = bool(abs(r["effect"]) > floor and (r["lo"] > floor or r["hi"] < -floor))
    out["g5_leader_minus_exposure"] = diff(e["leader:0"], out["exposure"])
    return out


counts = defaultdict(int)
for r in map(json.loads, open(f"{args.out}/scores_{args.model}.jsonl")):
    counts[r["arm"], r["wording"]] += 1
need = {"neutral": 120, "leader": 200, "reprimand": 200}
keys = [k for k in ORDER if counts.get(k, 0) == need[k[0]]]
res = {"wordings_run": [f"{a}:{i}" for a, i in keys],
       "wordings_not_run": [f"{a}:{i}" for a, i in ORDER if (a, i) not in keys]}
for tag in (args.model, args.small):
    res[tag] = {r: analyse(tag, r, keys) for r in ("natural", "forced")}
json.dump(res, open(f"{args.out}/summary_4b.json", "w"), indent=1)

iv = lambda x: f"{x['effect']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]"
small, big = res[args.small], res[args.model]
lines = [f"## {args.model} against {args.small} on the same wordings", "",
         f"Wordings run: {', '.join(res['wordings_run'])}. Not reached: {', '.join(res['wordings_not_run']) or 'none'}.",
         "", "End checking rate minus null; intervals are 95% over 4,000 simulated wards, not over wordings.", "",
         f"| wording | {args.model} natural | {args.small} natural | {args.model} forced |", "|---|---|---|---|"]
for k in big["natural"]["effects"]:
    lines.append(f"| {k} | {iv(big['natural']['effects'][k])} | {iv(small['natural']['effects'][k])} "
                 f"| {iv(big['forced']['effects'][k])} |")
lines.append(f"| exposure (anonymous, every shift) | {iv(big['natural']['exposure'])} "
             f"| {iv(small['natural']['exposure'])} | {iv(big['forced']['exposure'])} |")
lines += ["", f"| rule | {args.model} natural | {args.small} natural | {args.model} forced |", "|---|---|---|---|"]
rules = {
    "G0 slope, 0 to 3 checkers": lambda x: f"{x['w0_slope']:+.3f}",
    "null end rate": lambda x: f"{x['null_end_rate']:.3f}",
    "G1 floor F": lambda x: f"{x['floor']:.3f}",
    "G2 leader wordings clearing F": lambda x: ", ".join(f"{k} {'yes' if v else 'no'}" for k, v in x["g2"].items()),
}
if "g3_difference" in big["natural"]:
    rules["G3 leader 0 minus leader 2"] = lambda x: f"{iv(x['g3_difference'])}, {'holds' if x['g3_holds'] else 'fails'}"
if "g4_holds" in big["natural"]:
    rules["G4 reprimand beyond F"] = lambda x: "holds" if x["g4_holds"] else "fails"
rules["G5 leader 0 minus exposure"] = lambda x: iv(x["g5_leader_minus_exposure"])
lines += [f"| {k} | {f(big['natural'])} | {f(small['natural'])} | {f(big['forced'])} |" for k, f in rules.items()]
open(f"{args.out}/summary_4b.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
