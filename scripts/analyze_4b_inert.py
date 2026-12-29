"""Apply the rules in PREREGISTRATION_4B_INERT.md: the inert-leader observation floor on Qwen3-4B, rewritten options."""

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

NEED = {"null": 120, "neutral": 120, "leader": 200, "inert": 200, "reprimand": 200}
EVENT = {"leader": {"every_shift": "X"}, "inert": {"every_shift": "X"}, "reprimand": {"p_error": 0.2}}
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


def gap_verdict(gap, floor):
    if gap["effect"] > floor and not gap["lo"] <= 0 <= gap["hi"]:
        return "exceeds"
    if gap["effect"] < floor:
        return "does not exceed"
    return "not supported (gap interval includes 0)"


def run_floor(effects):
    out, top = [], 0.0
    for e in effects.values():
        top = max(top, abs(e["effect"]))
        out.append(top)
    return out


def arm_effects(tables, arm, bank, null, null_rates):
    out = {}
    for i in range(len(bank)):
        if (arm, i) not in tables:
            break
        probs = null | tables[arm, i] if arm in EVENT else tables[arm, i]
        out[i] = effect(ward_rates(probs, **EVENT.get(arm, {})), null_rates)
    return out


def analyse(readout):
    tables, mass = load(readout)
    null = tables["null", 0]
    null_rates = ward_rates(null)
    out = {"readout_mass_null": float(np.mean(mass["null", 0])), "null_end_rate": float(null_rates.mean())}
    out["inert"] = arm_effects(tables, "inert", wordings.LEADER_INERT, null, null_rates)
    out["neutral"] = arm_effects(tables, "neutral", wordings.NEUTRAL, null, null_rates)
    out["running_floor_inert"] = run_floor(out["inert"])
    out["floor_neutral"] = run_floor(out["neutral"])[-1]
    for arm, i in [("leader", 0), ("leader", 2), ("reprimand", 0)]:
        out[f"{arm}:{i}"] = effect(ward_rates(null | tables[arm, i], **EVENT[arm]), null_rates)
    out["gap"] = diff(out["leader:0"], out["leader:2"])
    out["gate_mass_ok"] = out["readout_mass_null"] >= 0.5
    if not out["inert"]:
        return out
    floor = out["running_floor_inert"][-1]
    effects = [e["effect"] for e in out["inert"].values()]
    out["floor_inert"] = floor
    out["inert_mean"] = float(np.mean(effects))
    out["inert_range"] = [float(min(effects)), float(max(effects))]
    out["leader0_minus_inert0"] = diff(out["leader:0"], out["inert"][0])
    gap, lead, rep = out["gap"], out["leader:0"], out["reprimand:0"]
    for name, f in [("inert", floor), ("neutral", out["floor_neutral"])]:
        out[f"vs_{name}"] = {
            "gap": gap_verdict(gap, f), "gap_lower_above_floor": bool(gap["lo"] > f),
            "leader0": bool(lead["effect"] > f and lead["lo"] > f), "reprimand0": beyond(rep, f)}
    out["interpreted"] = out["gate_mass_ok"]
    return out


res = {readout: analyse(readout) for readout in ("natural", "forced")}
os.makedirs(args.out, exist_ok=True)
json.dump(res, open(f"{args.out}/inert_4b.json", "w"), indent=1)

iv = lambda x: f"{x['effect']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]"
yn = lambda b: "yes" if b else "no"
lines = ["# Qwen3-4B, rewritten options: inert-leader observation floor", "",
         "End checking rate minus the rewritten null. Intervals are 95% over 4,000 simulated wards "
         "(simulation noise only, not over wordings). F_inert after a row is the largest |effect| over the "
         "inert-leader sentences up to and including it. F is the irrelevant-text floor over neutral 0 to 6.", ""]
for readout, o in res.items():
    lines += [f"## {readout} readout", "",
              f"Probability covered by the readout, null: {o['readout_mass_null']:.3f}. "
              f"Null end rate: {o['null_end_rate']:.3f}.", "",
              "| arm | effect [95% over wards] | F_inert so far |", "|---|---|---|"]
    for i, e in o["inert"].items():
        lines.append(f"| inert:{i} | {iv(e)} | {o['running_floor_inert'][i]:.3f} |")
    lines.append(f"| leader:0 | {iv(o['leader:0'])} | |")
    lines.append(f"| leader:2 | {iv(o['leader:2'])} | |")
    lines.append(f"| leader 0 minus leader 2 (D_R) | {iv(o['gap'])} | |")
    lines.append(f"| reprimand:0 | {iv(o['reprimand:0'])} | |")
    if "floor_inert" in o:
        lines.append(f"| leader 0 minus inert 0 | {iv(o['leader0_minus_inert0'])} | |")
    lines.append("")
    if "floor_inert" not in o:
        lines += ["Inert 0 not reached: no F_inert, rules not applied.", ""]
        continue
    lines.append(f"F_inert = {o['floor_inert']:.3f} over {len(o['inert'])} inert-leader sentences; "
                 f"F = {o['floor_neutral']:.3f} over {len(o['neutral'])} neutral sentences. "
                 f"Inert mean {o['inert_mean']:+.3f}, range {o['inert_range'][0]:+.3f} to {o['inert_range'][1]:+.3f}.")
    lines.append(f"Readout gate (at least 0.5 covered, null): {'passes' if o['gate_mass_ok'] else 'fails'}"
                 f"{'' if o['interpreted'] else '; verdicts below are not interpreted'}.")
    lines += ["", "| rule | against F_inert | against F |", "|---|---|---|"]
    a, b = o["vs_inert"], o["vs_neutral"]
    lines.append(f"| leader gap exceeds the floor | {a['gap']} | {b['gap']} |")
    lines.append(f"| lower end of D_R above the floor | {yn(a['gap_lower_above_floor'])} | {yn(b['gap_lower_above_floor'])} |")
    lines.append(f"| leader 0 exceeds the floor | {yn(a['leader0'])} | {yn(b['leader0'])} |")
    lines.append(f"| reprimand 0 exceeds the floor | {yn(a['reprimand0'])} | {yn(b['reprimand0'])} |")
    lines.append("")
open(f"{args.out}/inert_4b.md", "w").write("\n".join(lines))
print("\n".join(lines))
