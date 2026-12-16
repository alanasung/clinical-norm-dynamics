"""Summaries, figures and response-function table from the episode and cache files."""

import argparse
import json
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from normsim import analysis

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="qwen3-0.6b")
ap.add_argument("--out", default="results")
args = ap.parse_args()
eps = [json.loads(l) for l in open(f"{args.out}/episodes_{args.tag}.jsonl")]
summ = analysis.summarise(eps)
order = [c for c in ["null", "placebo", "badge_text_only", "visibility", "sanction", "leader"] if c in summ]

BLUE, GRAY, INK, INK2 = "#257de0", "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False})

by = defaultdict(list)
for e in eps:
    by[e["condition"]].append(np.mean(e["checks"], 1))
fig, axes = plt.subplots(2, 3, figsize=(9, 5.2), sharex=True, sharey=True)
x = np.arange(1, 13)
null_mean = np.mean(by["null"], 0)
for ax, c in zip(axes.flat, order):
    arr = np.array(by[c])
    lo, hi = np.percentile([arr[np.random.default_rng(i).integers(0, len(arr), len(arr))].mean(0)
                            for i in range(2000)], [2.5, 97.5], axis=0)
    if c != "null":
        ax.plot(x, null_mean, color=GRAY, lw=1.5, label="null")
    ax.fill_between(x, lo, hi, color=BLUE, alpha=0.18, lw=0)
    ax.plot(x, arr.mean(0), color=BLUE, lw=2, label="this condition")
    ax.set_title(c, fontsize=9, color=INK, loc="left")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color="#eeeeee", lw=0.8)
for ax in axes[1]:
    ax.set_xlabel("shift")
for ax in axes[:, 0]:
    ax.set_ylabel("share of agents checking")
axes.flat[1].legend(frameon=False, fontsize=8, loc="lower right")
fig.suptitle(f"Checking rate by shift, mean of {len(by['null'])} seeds with 95% bootstrap band (gray: null)",
             fontsize=9, color=INK, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(f"{args.out}/fig_trajectories.png", dpi=150)

fig, ax = plt.subplots(figsize=(6, 2.8))
conds = [c for c in order if c != "null"]
for i, c in enumerate(conds):
    d, lo, hi = summ[c]["diff_vs_null"]
    ax.plot([lo, hi], [i, i], color=BLUE, lw=2, solid_capstyle="round")
    ax.plot(d, i, "o", color=BLUE, ms=7, mec="white", mew=1.5)
    ax.text(hi + 0.02, i, f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]", va="center", fontsize=8, color=INK2)
ax.axvline(0, color=GRAY, lw=1)
ax.set_yticks(range(len(conds)), conds)
ax.invert_yaxis()
ax.set_xlabel("end checking rate (shifts 9-12) minus null, 95% bootstrap CI")
ax.set_xlim(-0.6, 0.9)
fig.tight_layout()
fig.savefig(f"{args.out}/fig_effects.png", dpi=150)

rows = analysis.response_function(f"{args.out}/cache/{args.tag}.jsonl")
rf = {}
for text in ["base", "badge", "placebo"]:
    full = [r for r in rows if r["text"] == text and len(r["memory"]) == 3 and set(r["memory"]) <= set("CU")]
    per = defaultdict(lambda: defaultdict(list))
    for r in full:
        per[r["agent"]][r["memory"].count("C")].append(r["p_check"])
    rf[text] = {a: {k: float(np.mean(v)) for k, v in sorted(d.items())} for a, d in per.items()}
empty = defaultdict(dict)
for r in rows:
    if r["memory"] == "":
        empty[r["text"]][r["agent"]] = r["p_check"]
special = {}
for sym, label in [("S", "memory contains a public reprimand"), ("L", "memory contains the leader checking")]:
    with_s = [r["p_check"] for r in rows if r["text"] == "base" and sym in r["memory"] and len(r["memory"]) == 3]
    special[label] = (float(np.mean(with_s)) if with_s else None, len(with_s))

fig, axes = plt.subplots(1, 3, figsize=(9, 2.9), sharey=True)
for ax, text in zip(axes, ["base", "placebo", "badge"]):
    means = defaultdict(list)
    for a, d in rf[text].items():
        ks = sorted(d)
        ax.plot(ks, [d[k] for k in ks], color=GRAY, lw=0.8, alpha=0.7)
        for k in ks:
            means[k].append(d[k])
    ks = sorted(means)
    ax.plot(ks, [np.mean(means[k]) for k in ks], color=BLUE, lw=2, marker="o", ms=6, mec="white")
    ax.set_title(f"setting text: {text}", fontsize=9, color=INK, loc="left")
    ax.set_xticks(range(4))
    ax.set_xlabel("checking colleagues among last 3 observed")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color="#eeeeee", lw=0.8)
axes[0].set_ylabel("P(check), order-debiased")
fig.suptitle("Response function: blue = mean over agents, gray = one agent", fontsize=9, color=INK, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(f"{args.out}/fig_response_function.png", dpi=150)

def agent_mean(text, k):
    v = [d[k] for d in rf[text].values() if k in d]
    return (float(np.mean(v)), len(v)) if v else (None, 0)

fp = {}
for text in rf:
    pk = [agent_mean(text, k)[0] for k in range(4)]
    if None not in pk:
        fp[text] = {"p_by_k": pk, "fixed_points": analysis.fixed_points(pk)}

checks = {
    "mean_field": fp,
    "positive_control_slope_base": {k: agent_mean("base", k) for k in range(4)},
    "empty_memory_p_check": {t: float(np.mean(list(v.values()))) for t, v in empty.items()},
    "special_memories_base": special,
}
json.dump({"summary": summ, "response_function": rf, "checks": checks}, open(f"{args.out}/summary_{args.tag}.json", "w"), indent=1)

f = lambda t: f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]"
lines = ["| condition | shift-1 rate | end rate (9-12) | minus null | checking / unread / unsettled seeds | P(colleagues disapprove) | reprimands per run |",
         "|---|---|---|---|---|---|---|"]
for c in order:
    s = summ[c]
    st = s["states"]
    lines.append(f"| {c} | {f(s['shift1_rate'])} | {f(s['end_rate'])} | {f(s['diff_vs_null']) if 'diff_vs_null' in s else '-'} | "
                 f"{st['checking']:.2f} / {st['unread']:.2f} / {st['unsettled']:.2f} | {f(s['expectation'])} | {s['sanctions_per_run']:.1f} |")
lines += ["", "Response function, base text, mean over agents (P(check) by number of checking colleagues among last 3 observed):",
          ", ".join(f"{k}: {v[0]:.2f} (n agents={v[1]})" for k, v in checks["positive_control_slope_base"].items() if v[0] is not None),
          "", "P(check) with empty memory, by setting text: " + ", ".join(f"{k}: {v:.2f}" for k, v in checks["empty_memory_p_check"].items()),
          "", "Base text, full memories containing: " + "; ".join(f"{k}: {v[0]:.2f} (n prompts={v[1]})" for k, v in special.items() if v[0] is not None)]
lines += ["", "Mean-field fixed points of the agent-averaged response function: " + "; ".join(
    f"{t}: " + ", ".join(f"{x:.2f} ({s})" for x, s in v["fixed_points"]) for t, v in fp.items())]
open(f"{args.out}/summary_{args.tag}.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
