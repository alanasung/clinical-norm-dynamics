# Pre-registration: do the ward effects survive a change of wording?

Written 2026-12-22, after the first run and before any new model output.

## Why

The first run reported that an irrelevant sentence about parking raised the end checking rate as much as a senior colleague who always checks (+0.17 against +0.18). Two things are wrong with resting that on what was run.

1. It is one sentence. The intervals were computed over seeds, which treats the wording as fixed, so they say nothing about how another irrelevant sentence, or another way of describing the leader, would have behaved.
2. The sentence was not clean. It says parking *rules* changed and permits are now *checked*, and the outcome is whether clinicians check notes in the absence of a rule.

The leader comparison has a third problem: the leader is seen by everyone every shift, while an ordinary colleague is seen with probability 0.15, so "leader against null" mixes who is seen with how often.

## What I had already seen

Everything in the first run. Also, while writing the simulator below, I ran it on the first run's cached probabilities and saw that the null end rate is 0.82, that it is still rising at shift 12 (0.88 by shift 40), and that an anonymous colleague seen checking by everyone every shift gives 0.93. The exposure result for Qwen3-0.6B is therefore a check on new scores, not a prediction.

## Design

Agents, personas, setting, question and options are those of the first run, with prompts built by the same Concordia agents. An agent remembers three observations, so for a fixed set of sentences it has 15 reachable memories without a special observation and 25 more with one. Every (agent, memory) prompt is scored once in both option orders, and wards are then simulated from the table (4,000 wards per cell, 12 shifts, the first run's observation and error rates). Simulation noise is below 0.005, so the unit of analysis is the wording.

Sentence banks are in `src/normsim/wordings.py` and are fixed by the commit that adds this file.

| arm | wordings | how it enters |
|---|---|---|
| neutral placebo | 24 irrelevant sentences with no mention of rules, checking, inspection, reading or notes | setting text |
| enforcement placebo | 12 irrelevant sentences in which some unrelated rule is tightened and something is checked | setting text |
| parking edits | the original sentence, without "rules", without "checked", without both | setting text |
| leader | 8 descriptions of the senior attending reading her drafts before signing | seen by all every shift |
| inert leader | 8 descriptions of the same attending doing something irrelevant | seen by all every shift |
| exposure | the ordinary anonymous "colleague checked" sentence | seen by all every shift |
| reprimand | 8 descriptions of the public reprimand | after a caught error, as before |

Models: Qwen3-0.6B (the first run's model), Qwen3-1.7B, SmolLM2-1.7B-Instruct, and Qwen3-4B if it fits in memory. All that run are reported.

## Measures

- Primary: end checking rate (shifts 9-12) minus null, per wording.
- Secondary: mean change in the log-odds of checking over the 15 ordinary memories, for the setting-text arms only. The end rate has a ceiling and this does not.
- Per model, the share of next-token probability that falls on the two option letters.

## Predictions and rules

- W0 (precondition, per model): agent-averaged P(check) with three checking colleagues in memory exceeds that with three non-checking ones by at least 0.2. If not, the model is reported and not interpreted.
- W1 (wording floor): the floor is the largest absolute effect among the 24 neutral sentences. I predict it is above 0.05, that is, irrelevant text does move the ward.
- W2 (the parking sentence was not neutral): enforcement sentences raise checking more than neutral ones. Difference in means with a two-sided permutation test over sentences (alpha 0.05). The parking edits are descriptive.
- W3 (leader): the leader clears the floor if at least 7 of its 8 wordings have an effect larger than the floor.
- W4 (who or how often): leader minus exposure, mean over 8 wordings with a 95% t interval. If the interval includes 0, the leader effect is exposure and not seniority. Inert leader minus null shows what being given a senior colleague's irrelevant act does.
- W5 (reprimand): the first run's null result is a property of its wording if the 8 effects differ in sign and any exceeds the floor; otherwise it stands.

With one primary measure and up to four models I will not correct across models; a claim is called robust only if it holds in every model that passes W0.
