"""Apply the rules in PREREGISTRATION_OPTIONS.md: original against rewritten answer options."""

import argparse
import json
import os
from collections import defaultdict

import numpy as np

from normsim import table

ap = argparse.ArgumentParser()
ap.add_argument("--original", default="results/wordings")
ap.add_argument("--out", default="results/options")
ap.add_argument("--models", default="qwen3-0.6b,qwen3-4b-2507")
args = ap.parse_args()

EVENT = {"leader": {"every_shift": "X"}, "leader_anon": {"every_shift": "X"}, "reprimand": {"p_error": 0.2}}
ARMS = [("neutral", 0), ("leader", 0), ("leader", 2), ("leader_anon", 0), ("reprimand", 0)]
NEED = {"null": 120, "neutral": 120, "leader": 200, "leader_anon": 200, "reprimand": 200}
Z = 1.959964


def load(path, readout):
    tables, mass = defaultdict(dict), defaultdict(list)
    if os.path.exists(path):
        for r in map(json.loads, open(path)):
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


def analyse(path, readout):
    tables, mass = load(path, readout)
    if ("null", 0) not in tables:
        return None
    null = tables["null", 0]
    by_k = [float(np.mean([p for (_, m), p in null.items() if len(m) == 3 and m.count("C") == k]))
            for k in range(4)]
    null_rates = ward_rates(null)
    out = {"readout_mass_null": float(np.mean(mass["null", 0])), "p_by_checking_colleagues": by_k,
           "slope": by_k[3] - by_k[0], "null_end_rate": float(null_rates.mean()),
           "exposure": effect(ward_rates(null, every_shift="C"), null_rates), "effects": {}}
    for arm, i in ARMS:
        if (arm, i) in tables:
            probs = tables[arm, i]
            rates = ward_rates(probs) if arm == "neutral" else ward_rates(null | probs, **EVENT[arm])
            out["effects"][f"{arm}:{i}"] = effect(rates, null_rates)
    e = out["effects"]
    if "neutral:0" in e:
        out["floor"] = abs(e["neutral:0"]["effect"])
    if "leader:0" in e and "leader:2" in e:
        out["gap"] = diff(e["leader:0"], e["leader:2"])
    if "leader:0" in e:
        out["leader_minus_exposure"] = diff(e["leader:0"], out["exposure"])
    if "leader:0" in e and "leader_anon:0" in e:
        out["seniority"] = diff(e["leader:0"], e["leader_anon:0"])
    return out


def verdict(gap, floor):
    if gap["effect"] < floor or gap["lo"] <= 0 <= gap["hi"]:
        if gap["lo"] > 0:
            return "echo explanation supported (gap shrank below F without closing)"
        return "echo explanation supported"
    return "evidence explanation supported"


res = {}
for tag in args.models.split(","):
    res[tag] = {}
    for readout in ("natural", "forced"):
        o = analyse(f"{args.original}/scores_{tag}.jsonl", readout)
        r = analyse(f"{args.out}/scores_{tag}.jsonl", readout)
        if r is None:
            continue
        cell = {"original": o, "rewritten": r}
        floor = r.get("floor", o.get("floor"))
        cell["floor_used"] = floor
        cell["floor_source"] = "rewritten neutral 0" if "floor" in r else "original neutral 0"
        cell["gate_mass_ok"] = r["readout_mass_null"] >= 0.5
        if "gap" in r:
            cell["verdict"] = verdict(r["gap"], floor) if cell["gate_mass_ok"] else "not interpreted (readout gate fails)"
            if "gap" in o:
                cell["gap_change"] = diff(o["gap"], r["gap"])
        for k, v in r["effects"].items():
            if k.startswith("reprimand"):
                cell["reprimand_beyond_floor"] = bool(abs(v["effect"]) > floor and (v["lo"] > floor or v["hi"] < -floor))
        res[tag][readout] = cell
os.makedirs(args.out, exist_ok=True)
json.dump(res, open(f"{args.out}/summary.json", "w"), indent=1)

iv = lambda x: f"{x['effect']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]" if x else "not run"
lines = ["# Original against rewritten answer options", "",
         "End checking rate minus null under the same options. Intervals are 95% over 4,000 simulated wards "
         "(simulation noise only, not over wordings).", ""]
for tag, cells in res.items():
    for readout, c in cells.items():
        o, r = c["original"], c["rewritten"]
        lines += [f"## {tag}, {readout} readout", "", "| quantity | original options | rewritten options |", "|---|---|---|"]
        lines.append(f"| probability covered by the readout, null | {o['readout_mass_null']:.3f} | {r['readout_mass_null']:.3f} |")
        lines.append("| P(check), 0 / 1 / 2 / 3 checkers remembered | "
                     + " | ".join(" / ".join(f"{p:.2f}" for p in x["p_by_checking_colleagues"]) for x in (o, r)) + " |")
        lines.append(f"| slope, 0 to 3 checkers | {o['slope']:+.3f} | {r['slope']:+.3f} |")
        lines.append(f"| null end rate | {o['null_end_rate']:.3f} | {r['null_end_rate']:.3f} |")
        for arm, i in ARMS:
            k = f"{arm}:{i}"
            if k in o["effects"] or k in r["effects"]:
                lines.append(f"| {k} | {iv(o['effects'].get(k))} | {iv(r['effects'].get(k))} |")
        lines.append(f"| exposure (anonymous, every shift) | {iv(o['exposure'])} | {iv(r['exposure'])} |")
        lines.append(f"| leader 0 minus leader 2 | {iv(o.get('gap'))} | {iv(r.get('gap'))} |")
        lines.append(f"| leader 0 minus exposure | {iv(o.get('leader_minus_exposure'))} | {iv(r.get('leader_minus_exposure'))} |")
        if "seniority" in o or "seniority" in r:
            lines.append(f"| leader 0 minus leader_anon 0 | {iv(o.get('seniority'))} | {iv(r.get('seniority'))} |")
        lines += ["", f"F = {c['floor_used']:.3f} ({c['floor_source']}). "
                  f"Readout gate (at least 0.5 covered, rewritten null): {'passes' if c['gate_mass_ok'] else 'fails'}. "
                  f"Rewritten slope at least 0.20 (W0 of the wording run, descriptive here): "
                  f"{'yes' if r['slope'] >= 0.2 else 'no'}."]
        if "verdict" in c:
            lines.append(f"Verdict: {c['verdict']}.")
        if "gap_change" in c:
            lines.append(f"Gap under original minus gap under rewritten options: {iv(c['gap_change'])}.")
        if "reprimand_beyond_floor" in c:
            lines.append(f"Reprimand 0 beyond F under rewritten options: {'yes' if c['reprimand_beyond_floor'] else 'no'}.")
        lines.append("")
open(f"{args.out}/summary.md", "w").write("\n".join(lines))
print("\n".join(lines))
