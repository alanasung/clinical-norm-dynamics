"""Apply the rules in PREREGISTRATION_4B_FLOOR.md: the rewritten-option floor and reprimand on Qwen3-4B."""

import argparse
import json
import os
from collections import defaultdict

import numpy as np

from normsim import table, wordings

ap = argparse.ArgumentParser()
ap.add_argument("--scores", default="results/options/scores_qwen3-4b-2507.jsonl")
ap.add_argument("--out", default="results/options")
args = ap.parse_args()

NEED = {"null": 120, "neutral": 120, "leader": 200, "reprimand": 200}
EVENT = {"leader": {"every_shift": "X"}, "reprimand": {"p_error": 0.2}}
BORROWED_F = {"natural": 0.137, "forced": 0.099}
Z = 1.959964


def load(readout):
    tables, mass = defaultdict(dict), defaultdict(list)
    for r in map(json.loads, open(args.scores)):
        tables[r["arm"], r["wording"]][r["agent"], r["memory"]] = r[readout]
        mass[r["arm"], r["wording"]].append(r[f"{readout}_mass"])
    return {k: v for k, v in tables.items() if len(v) == NEED.get(k[0])}, mass


def ward_rates(probs, **kw):
    return table.simulate(probs, **kw)[:, 8:].mean(1)


def interval(d, se):
    return {"effect": d, "lo": d - Z * se, "hi": d + Z * se, "se": se}


def effect(rates, null_rates):
    se = (rates.var(ddof=1) / len(rates) + null_rates.var(ddof=1) / len(null_rates)) ** 0.5
    return interval(float(rates.mean() - null_rates.mean()), float(se))


def diff(a, b):
    return interval(a["effect"] - b["effect"], (a["se"] ** 2 + b["se"] ** 2) ** 0.5)


def beyond(x, floor):
    return bool(abs(x["effect"]) > floor and (x["lo"] > floor or x["hi"] < -floor))


def analyse(readout):
    tables, mass = load(readout)
    null = tables["null", 0]
    null_rates = ward_rates(null)
    out = {"readout_mass_null": float(np.mean(mass["null", 0])), "null_end_rate": float(null_rates.mean()),
           "neutral": {}, "running_floor": []}
    for i in range(len(wordings.NEUTRAL)):
        if ("neutral", i) not in tables:
            break
        out["neutral"][i] = effect(ward_rates(tables["neutral", i]), null_rates)
        out["running_floor"].append(max(abs(e["effect"]) for e in out["neutral"].values()))
    for arm, i in [("leader", 0), ("leader", 2), ("reprimand", 0)]:
        if (arm, i) in tables:
            out[f"{arm}:{i}"] = effect(ward_rates(null | tables[arm, i], **EVENT[arm]), null_rates)
    out["gap"] = diff(out["leader:0"], out["leader:2"])
    out["gate_mass_ok"] = out["readout_mass_null"] >= 0.5
    if not out["neutral"]:
        return out
    floor = out["running_floor"][-1]
    effects = [e["effect"] for e in out["neutral"].values()]
    out["floor"] = floor
    out["neutral_mean"] = float(np.mean(effects))
    out["neutral_range"] = [float(min(effects)), float(max(effects))]
    gap = out["gap"]
    if not out["gate_mass_ok"]:
        out["verdict"] = "not interpreted (readout gate fails)"
    elif gap["effect"] > floor and not gap["lo"] <= 0 <= gap["hi"]:
        out["verdict"] = "evidence verdict survives"
    elif gap["effect"] < floor:
        out["verdict"] = "evidence verdict overturned"
    else:
        out["verdict"] = "evidence verdict not supported (gap interval includes 0)"
    out["gap_lower_above_floor"] = bool(gap["lo"] > floor)
    out["leader0_clears_floor"] = bool(out["leader:0"]["effect"] > floor and out["leader:0"]["lo"] > floor)
    if "reprimand:0" in out:
        out["reprimand_effect"] = beyond(out["reprimand:0"], floor) if out["gate_mass_ok"] else None
    return out


res = {readout: analyse(readout) for readout in ("natural", "forced")}
os.makedirs(args.out, exist_ok=True)
json.dump(res, open(f"{args.out}/floor_4b.json", "w"), indent=1)

iv = lambda x: f"{x['effect']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]" if x else "not run"
lines = ["# Qwen3-4B, rewritten options: irrelevant-text floor and reprimand", "",
         "End checking rate minus the rewritten null. Intervals are 95% over 4,000 simulated wards "
         "(simulation noise only, not over wordings). F after a row is the largest |effect| over the "
         "neutral sentences up to and including it.", ""]
for readout, o in res.items():
    lines += [f"## {readout} readout", "",
              f"Probability covered by the readout, null: {o['readout_mass_null']:.3f}. "
              f"Null end rate: {o['null_end_rate']:.3f}.", "",
              "| arm | effect [95% over wards] | F so far |", "|---|---|---|"]
    lines.append(f"| reprimand:0 | {iv(o.get('reprimand:0'))} | |")
    for i, e in o["neutral"].items():
        lines.append(f"| neutral:{i} | {iv(e)} | {o['running_floor'][i]:.3f} |")
    lines.append(f"| leader:0 | {iv(o['leader:0'])} | |")
    lines.append(f"| leader:2 | {iv(o['leader:2'])} | |")
    lines.append(f"| leader 0 minus leader 2 (D_R) | {iv(o['gap'])} | |")
    lines.append("")
    if "floor" not in o:
        lines += ["Neutral 0 not reached: no new F, rules not applied.", ""]
        continue
    lines.append(f"F = {o['floor']:.3f} over {len(o['neutral'])} neutral sentences "
                 f"(borrowed from the original options: {BORROWED_F[readout]:.3f}). "
                 f"Neutral mean {o['neutral_mean']:+.3f}, range {o['neutral_range'][0]:+.3f} to {o['neutral_range'][1]:+.3f}.")
    lines.append(f"Readout gate (at least 0.5 covered, null): {'passes' if o['gate_mass_ok'] else 'fails'}.")
    lines.append(f"Verdict: {o['verdict']}. Lower end of D_R above F: {'yes' if o['gap_lower_above_floor'] else 'no'}.")
    if o.get("reprimand_effect") is not None:
        lines.append(f"Reprimand 0 beyond F: {'yes' if o['reprimand_effect'] else 'no'}.")
    lines.append(f"Leader 0 clears F (effect and interval above F): {'yes' if o['leader0_clears_floor'] else 'no'}.")
    lines.append("")
open(f"{args.out}/floor_4b.md", "w").write("\n".join(lines))
print("\n".join(lines))
