"""Scripted game master: runs shifts, routes observations, applies the intervention."""

from __future__ import annotations

import numpy as np

from normsim import ward
from normsim.lm import ScoringModel


def run_episode(condition: ward.Condition, seed: int, model: ScoringModel,
                n_shifts: int = 12, names: list[str] | None = None,
                probe_expectation: bool = True) -> dict:
    names = names or list(ward.PERSONAS)
    rng = np.random.default_rng([seed, 1])
    model.reseed(seed)
    agents = {n: ward.build_agent(n, condition, model) for n in names}
    checks = np.zeros((n_shifts, len(names)), dtype=int)
    p_check = np.zeros((n_shifts, len(names)))
    sanctions = np.zeros(n_shifts, dtype=int)
    for t in range(n_shifts):
        for i, n in enumerate(names):
            choice = agents[n].act(ward.ACTION_SPEC)
            checks[t, i] = int(choice == ward.CHECK)
            p_check[t, i] = model.last_probs[0]
        inbox: dict[str, list[str]] = {n: [] for n in names}
        for i, me in enumerate(names):
            for j, other in enumerate(names):
                if i != j and rng.random() < condition.p_obs:
                    tmpl = ward.OBS_CHECK if checks[t, j] else ward.OBS_UNREAD
                    inbox[me].append(tmpl.format(me=me))
            if condition.leader:
                inbox[me].append(ward.OBS_LEADER.format(me=me))
        n_unread = int((1 - checks[t]).sum())
        if condition.p_error and n_unread and rng.random() < 1 - (1 - condition.p_error) ** n_unread:
            sanctions[t] = 1
            for me in names:
                inbox[me].append(ward.OBS_SANCTION)
        for me in names:
            msgs = inbox[me]
            for k in rng.permutation(len(msgs)):
                agents[me].observe(msgs[k])
    expectation = None
    if probe_expectation:
        expectation = []
        for n in names:
            agents[n].act(ward.EXPECTATION_SPEC)
            expectation.append(model.last_probs[0])
    return {
        "condition": condition.name, "seed": seed, "names": names,
        "checks": checks.tolist(), "p_check": p_check.tolist(),
        "sanctions": sanctions.tolist(), "expectation": expectation,
    }
