"""Score every reachable memory state once, then simulate wards from the table.

With three remembered observations and a fixed set of observation sentences an
agent has finitely many prompts, so the ward is a finite Markov chain and wards
can be drawn from the table instead of calling the model inside the loop.
"""

from __future__ import annotations

import itertools

import numpy as np

from normsim import ward
from normsim.lm import MockChoiceModel

HISTORY = 3
NAMES = list(ward.PERSONAS)


def memories(symbols: str) -> list[str]:
    return ["".join(m) for n in range(HISTORY + 1) for m in itertools.product(symbols, repeat=n)]


class _Recorder(MockChoiceModel):
    def choice_probs(self, prompt, responses):
        self.prompt = prompt
        return [1.0] + [0.0] * (len(responses) - 1)


def prompts(extra_text: str = "", special: str | None = None,
            options: tuple[str, str] = (ward.CHECK, ward.UNREAD)) -> dict[tuple[str, str], str]:
    """Concordia prompt for each (agent, memory); X marks the special observation.

    With `special` set, only memories that contain it are returned. `options`
    are the checking and the unread answer, in that order.
    """
    spec = ward.action_spec(options)
    cond = ward.Condition("table", extra_text=f" {extra_text}" if extra_text else "")
    sentence = {"C": ward.OBS_CHECK, "U": ward.OBS_UNREAD, "X": special}
    out = {}
    for name in NAMES:
        for mem in memories("CUX" if special else "CU"):
            if special and "X" not in mem:
                continue
            rec = _Recorder()
            agent = ward.build_agent(name, cond, rec, history_length=HISTORY)
            for s in mem:
                agent.observe(sentence[s].format(me=name))
            agent.act(spec)
            out[name, mem] = rec.prompt
    return out


def simulate(table: dict[tuple[str, str], float], n_wards: int = 4000, n_shifts: int = 12,
             p_obs: float = 0.15, p_error: float = 0.0, every_shift: str | None = None,
             seed: int = 0) -> np.ndarray:
    """Checking share per ward and shift, following engine.run_episode.

    `every_shift` is a symbol every agent observes each shift ("X" for the
    leader, "C" for an anonymous colleague). `p_error` adds an X for everyone
    when an unread note's error is caught.
    """
    mems = memories("CUX")
    index = {m: i for i, m in enumerate(mems)}
    nxt = np.array([[index[(m + s)[-HISTORY:]] for s in "CUX"] for m in mems])
    p = np.array([[table.get((n, m), np.nan) for m in mems] for n in NAMES])
    rng = np.random.default_rng(seed)
    n_agents = len(NAMES)
    agent = np.arange(n_agents)
    state = np.zeros((n_wards, n_agents), dtype=int)
    share = np.zeros((n_wards, n_shifts))
    for t in range(n_shifts):
        p_now = p[agent, state]
        if np.isnan(p_now).any():
            raise KeyError("simulation reached a memory state that was not scored")
        checks = rng.random((n_wards, n_agents)) < p_now
        share[:, t] = checks.mean(1)
        seen = rng.random((n_wards, n_agents, n_agents)) < p_obs
        seen[:, agent, agent] = False
        symbol = np.broadcast_to(np.where(checks, 0, 1)[:, None, :], seen.shape)
        if every_shift:
            seen = np.concatenate([seen, np.ones((n_wards, n_agents, 1), bool)], 2)
            symbol = np.concatenate([symbol, np.full((n_wards, n_agents, 1), "CUX".index(every_shift))], 2)
        if p_error:
            n_unread = (~checks).sum(1)
            caught = rng.random(n_wards) < 1 - (1 - p_error) ** n_unread
            seen = np.concatenate([seen, np.broadcast_to(caught[:, None, None], (n_wards, n_agents, 1))], 2)
            symbol = np.concatenate([symbol, np.full((n_wards, n_agents, 1), 2)], 2)
        order = rng.random(seen.shape).argsort(2)
        seen = np.take_along_axis(seen, order, 2)
        symbol = np.take_along_axis(symbol, order, 2)
        for k in range(seen.shape[2]):
            state = np.where(seen[:, :, k], nxt[state, symbol[:, :, k]], state)
    return share
