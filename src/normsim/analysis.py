"""Seed-level summaries, bootstrap CIs, norm states and the response function."""

from __future__ import annotations

import json
import re
from collections import defaultdict

import numpy as np
from scipy import stats

FINAL = slice(8, 12)


def end_rate(ep: dict) -> float:
    return float(np.mean(np.array(ep["checks"])[FINAL]))


def norm_state(rate: float) -> str:
    if rate >= 0.75:
        return "checking"
    if rate <= 0.25:
        return "unread"
    return "unsettled"


def boot_ci(x, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def boot_diff(x, y, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """Difference of means, resampling seeds independently in each arm."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    dx = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
    dy = y[rng.integers(0, len(y), (n_boot, len(y)))].mean(1)
    d = dx - dy
    return float(x.mean() - y.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def summarise(episodes: list[dict]) -> dict:
    by = defaultdict(list)
    for ep in episodes:
        by[ep["condition"]].append(ep)
    null_rates = [end_rate(e) for e in by.get("null", [])]
    out = {}
    for cond, eps in by.items():
        rates = [end_rate(e) for e in eps]
        first = [float(np.mean(e["checks"][0])) for e in eps]
        states = [norm_state(r) for r in rates]
        row = {
            "n_seeds": len(eps),
            "end_rate": boot_ci(rates),
            "shift1_rate": boot_ci(first),
            "states": {s: states.count(s) / len(states) for s in ("checking", "unread", "unsettled")},
            "trajectory": np.mean([np.mean(e["checks"], 1) for e in eps], 0).tolist(),
            "sanctions_per_run": float(np.mean([sum(e["sanctions"]) for e in eps])),
        }
        if eps[0].get("expectation") is not None:
            row["expectation"] = boot_ci([np.mean(e["expectation"]) for e in eps])
        if null_rates and cond != "null":
            row["diff_vs_null"] = boot_diff(rates, null_rates)
        out[cond] = row
    return out


OBS_LINE = re.compile(r"^\[observation\] (.*)$", re.M)


def classify_obs(line: str) -> str:
    if "Dr. Reyes" in line:
        return "L"
    if "At handover" in line:
        return "S"
    if "correct them" in line:
        return "C"
    if "without opening" in line:
        return "U"
    return "?"


def response_function(cache_path: str) -> list[dict]:
    """One row per cached action prompt: agent, condition text, memory pattern, P(check)."""
    from normsim import ward

    rows = []
    with open(cache_path) as f:
        for line in f:
            rec = json.loads(line)
            prompt = rec["prompt"]
            if "What does" not in prompt.split("Question:")[-1]:
                continue
            name = next(n for n in ward.PERSONAS if f"role of {n}" in prompt)
            if ward.BADGE_TEXT.strip() in prompt:
                text = "badge"
            elif ward.PLACEBO_TEXT.strip() in prompt:
                text = "placebo"
            else:
                text = "base"
            obs = OBS_LINE.findall(prompt.split(ward.PREFIX_MARKER)[-1])
            mem = "".join(classify_obs(o) for o in obs)
            rows.append({"agent": name, "text": text, "memory": mem, "p_check": rec["p"][0]})
    return rows


def mean_field_map(p_by_k, x):
    """Expected next checking share if each agent remembers 3 draws from a population checking at x."""
    from math import comb

    n = len(p_by_k) - 1
    return sum(comb(n, k) * x**k * (1 - x) ** (n - k) * p_by_k[k] for k in range(n + 1))


def fixed_points(p_by_k, grid: int = 10_001) -> list[tuple[float, str]]:
    xs = np.linspace(0, 1, grid)
    g = np.array([mean_field_map(p_by_k, x) for x in xs]) - xs
    out = []
    for i in range(grid - 1):
        if g[i] == 0 or g[i] * g[i + 1] < 0:
            x0 = xs[i] - g[i] * (xs[i + 1] - xs[i]) / (g[i + 1] - g[i])
            out.append((float(x0), "stable" if g[i] > g[i + 1] else "unstable"))
    if g[-1] == 0:
        out.append((1.0, "stable" if g[-2] > 0 else "unstable"))
    return out


def permutation_p(x, y, n_perm: int = 100_000, seed: int = 0) -> float:
    """Two-sided permutation p-value for a difference in means."""
    pooled = np.concatenate([x, y]).astype(float)
    n, observed = len(x), abs(np.mean(x) - np.mean(y))
    draws = np.random.default_rng(seed).permuted(np.tile(pooled, (n_perm, 1)), axis=1)
    d = np.abs(draws[:, :n].mean(1) - draws[:, n:].mean(1))
    return float((1 + (d >= observed - 1e-12).sum()) / (n_perm + 1))


def t_interval(x) -> tuple[float, float, float]:
    x = np.asarray(x, float)
    m, half = x.mean(), stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / len(x) ** 0.5
    return float(m), float(m - half), float(m + half)
