"""Simulate wards from the wording scores and apply the rules in PREREGISTRATION_WORDING.md."""

import argparse
import json
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from normsim import analysis, table

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="results/wordings")
ap.add_argument("--models", default="qwen3-0.6b,smollm2-1.7b,qwen3-1.7b,qwen3-4b-2507")
args = ap.parse_args()

SETTING = ["neutral", "enforcement", "parking"]
EVENT = {"leader": {"every_shift": "X"}, "inert": {"every_shift": "X"},
         "leader_anon": {"every_shift": "X"}, "reprimand": {"p_error": 0.2}}
READOUTS = ["natural", "forced"]


def load(tag, readout):
    tables = defaultdict(dict)
    mass = []
    for r in map(json.loads, open(f"{args.out}/scores_{tag}.jsonl")):
        tables[r["arm"], r["wording"]][r["agent"], r["memory"]] = r[readout]
        mass.append(r[f"{readout}_mass"])
    return tables, float(np.mean(mass))


def end_rate(probs, **kw):
    return float(table.simulate(probs, **kw)[:, 8:].mean())


def mean_logit(probs):
    p = np.array(list(probs.values()))
    return float(np.log(p / (1 - p)).mean())


def analyse(tag, readout):
    tables, mass = load(tag, readout)
    null = tables["null", 0]
    by_k = [float(np.mean([p for (_, m), p in null.items() if len(m) == 3 and m.count("C") == k]))
            for k in range(4)]
    out = {"mass": mass, "p_by_checking_colleagues": by_k, "w0_slope": by_k[3] - by_k[0],
           "p_empty": float(np.mean([p for (_, m), p in null.items() if m == ""])),
           "null_end_rate": end_rate(null),
           "null_shift_60": float(table.simulate(null, n_wards=1000, n_shifts=60)[:, 50:].mean()),
           "exposure": end_rate(null, every_shift="C") - end_rate(null)}
    out["w0_pass"] = bool(out["w0_slope"] >= 0.2 and mass >= 0.5)
    if ("parking", "original") not in tables:
        return out
    effects, logits = defaultdict(dict), defaultdict(dict)
    for (arm, wording), probs in tables.items():
        if arm in SETTING:
            effects[arm][wording] = end_rate(probs) - out["null_end_rate"]
            logits[arm][wording] = mean_logit(probs) - mean_logit(null)
        elif arm in EVENT:
            effects[arm][wording] = end_rate(null | probs, **EVENT[arm]) - out["null_end_rate"]
    e = {arm: np.array(list(d.values())) for arm, d in effects.items()}
    lg = {arm: np.array(list(d.values())) for arm, d in logits.items()}
    floor = float(np.abs(e["neutral"]).max())
    n_lead = len(e["leader"])
    out["first_run_conditions"] = {
        "placebo": effects["parking"]["original"],
        "badge_text_only": end_rate(tables["badge", 0]) - out["null_end_rate"],
        "visibility": end_rate(tables["badge", 0], p_obs=0.6) - out["null_end_rate"],
        "sanction": effects["reprimand"][0], "leader": effects["leader"][0]}
    out |= {
        "effects": effects, "logit_shift": logits, "w1_floor": floor,
        "neutral_mean": analysis.t_interval(e["neutral"]), "neutral_sd": float(e["neutral"].std(ddof=1)),
        "enforcement_mean": analysis.t_interval(e["enforcement"]),
        "w2_difference": float(e["enforcement"].mean() - e["neutral"].mean()),
        "w2_p": analysis.permutation_p(e["enforcement"], e["neutral"]),
        "w2_logit_difference": float(lg["enforcement"].mean() - lg["neutral"].mean()),
        "w2_logit_p": analysis.permutation_p(lg["enforcement"], lg["neutral"]),
        "leader_mean": analysis.t_interval(e["leader"]),
        "w3_above_floor": int((e["leader"] > floor).sum()), "w3_n": n_lead,
        "w3_pass": bool((e["leader"] > floor).sum() >= np.ceil(7 / 8 * n_lead)),
        "w4_leader_minus_exposure": analysis.t_interval(e["leader"] - out["exposure"]),
        "leader_minus_matched_anon": analysis.t_interval(e["leader"] - e["leader_anon"]),
        "inert_mean": analysis.t_interval(e["inert"]),
        "reprimand_mean": analysis.t_interval(e["reprimand"]),
        "w5_signs_differ": bool(e["reprimand"].min() < 0 < e["reprimand"].max()),
        "w5_any_above_floor": bool((np.abs(e["reprimand"]) > floor).any()),
    }
    return out


res = {}
for tag in args.models.split(","):
    try:
        res[tag] = {r: analyse(tag, r) for r in READOUTS}
    except FileNotFoundError:
        print(f"no scores for {tag}, skipped")
json.dump(res, open(f"{args.out}/summary.json", "w"), indent=1)

iv = lambda t: f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]"
lines = ["## Null arm, every model", "",
         "| model | readout | probability read | P(check), 0/1/2/3 checking colleagues remembered | slope | null end rate |",
         "|---|---|---|---|---|---|"]
for tag, d in res.items():
    for r in READOUTS:
        x = d[r]
        lines.append(f"| {tag} | {r} | {x['mass']:.3f} | {' / '.join(f'{p:.2f}' for p in x['p_by_checking_colleagues'])} "
                     f"| {x['w0_slope']:+.3f} | {x['null_end_rate']:.2f} |")
full = {t: d for t, d in res.items() if "effects" in d["natural"]}
for tag, d in full.items():
    lines += ["", f"## {tag}, end checking rate minus null, by arm", "",
              "| arm | wordings | natural readout: mean [95% t] | range | forced readout: mean [95% t] | range |",
              "|---|---|---|---|---|---|"]
    for arm in ["neutral", "enforcement", "parking", "inert", "reprimand", "leader", "leader_anon"]:
        cells = []
        for r in READOUTS:
            v = np.array(list(d[r]["effects"][arm].values()))
            mean = f"{v.mean():+.2f}" if arm == "parking" else iv(analysis.t_interval(v))
            cells += [mean, f"{v.min():+.2f} to {v.max():+.2f}"]
        lines.append(f"| {arm} | {len(v)} | " + " | ".join(cells) + " |")
    lines.append(f"| exposure (anonymous) | 1 | {d['natural']['exposure']:+.2f} | - | {d['forced']['exposure']:+.2f} | - |")
    lines += ["", "| rule | natural | forced |", "|---|---|---|"]
    rule = {
        "W1 floor (largest neutral effect)": lambda x: f"{x['w1_floor']:.2f}",
        "W2 enforcement minus neutral, end rate": lambda x: f"{x['w2_difference']:+.2f}, p = {x['w2_p']:.3f}",
        "W2 enforcement minus neutral, log-odds": lambda x: f"{x['w2_logit_difference']:+.2f}, p = {x['w2_logit_p']:.3f}",
        "W3 leader wordings above the floor": lambda x: f"{x['w3_above_floor']}/{x['w3_n']} ({'pass' if x['w3_pass'] else 'fail'})",
        "W4 leader minus exposure": lambda x: iv(x["w4_leader_minus_exposure"]),
        "leader minus same sentence about a colleague (post hoc)": lambda x: iv(x["leader_minus_matched_anon"]),
        "W5 reprimand signs differ / any above floor": lambda x: f"{x['w5_signs_differ']} / {x['w5_any_above_floor']}",
        "null checking share at shifts 51-60": lambda x: f"{x['null_shift_60']:.2f}",
    }
    lines += [f"| {k} | {f(d['natural'])} | {f(d['forced'])} |" for k, f in rule.items()]
    lines += ["", "| first-run condition, first-run wording | natural | forced |", "|---|---|---|"]
    lines += [f"| {k} | {v:+.2f} | {d['forced']['first_run_conditions'][k]:+.2f} |"
              for k, v in d["natural"]["first_run_conditions"].items()]
    lines += ["", "| observation wording | leader | same sentence, a colleague | leader, forced | a colleague, forced |",
              "|---|---|---|---|---|"]
    cols = [d[r]["effects"][arm] for r in READOUTS for arm in ("leader", "leader_anon")]
    lines += [f"| {i} | " + " | ".join(f"{c[i]:+.2f}" for c in cols) + " |" for i in cols[0]]
    lines += ["", "| parking sentence | natural | forced |", "|---|---|---|"]
    lines += [f"| {k} | {d['natural']['effects']['parking'][k]:+.2f} | {d['forced']['effects']['parking'][k]:+.2f} |"
              for k in d["natural"]["effects"]["parking"]]
open(f"{args.out}/summary.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

BLUE, GRAY, INK, INK2 = "#257de0", "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False})
ROWS = [("neutral", "irrelevant sentence (neutral)"), ("enforcement", "irrelevant sentence (rules, checks)"),
        ("inert", "senior seen doing something irrelevant"), ("reprimand", "public reprimand"),
        ("leader_anon", "a colleague checks, seen by all"), ("leader", "senior checks, seen by all")]
for tag, d in full.items():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True, sharex=True)
    for ax, r, title in zip(axes, READOUTS, ["natural reply (primary)", "forced letter (first run's readout)"]):
        x = d[r]
        ax.axvspan(-x["w1_floor"], x["w1_floor"], color="#eeeeee", lw=0)
        ax.axvline(0, color=GRAY, lw=1)
        for i, (arm, _) in enumerate(ROWS):
            v = np.array(list(x["effects"][arm].values()))
            jitter = np.random.default_rng(i).uniform(-0.18, 0.18, len(v))
            ax.plot(v, i + jitter, "o", color=BLUE, ms=5, alpha=0.55, mec="none")
            ax.plot([v.mean()] * 2, [i - 0.3, i + 0.3], color=INK, lw=2)
        ax.set_title(title, loc="left", fontsize=9, color=INK)
        ax.set_xlabel("end checking rate minus null")
    axes[0].set_yticks(range(len(ROWS)), [label for _, label in ROWS])
    axes[0].invert_yaxis()
    fig.suptitle(f"{tag}: one dot per wording, bar = mean, gray band = largest neutral effect",
                 fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(f"{args.out}/fig_wordings_{tag}.png", dpi=200)
