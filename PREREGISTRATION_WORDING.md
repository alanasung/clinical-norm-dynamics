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

## Amendment 1, 2026-12-22, before the scored run

A speed test on prompts from the first run showed that its readout was measuring the wrong thing. The wrapper prefilled "(" and read the next-token probability of "a" and "b", and those two tokens together held about 0.2% of the probability. Qwen3 writes "(a" as one token, so a bare "(" is a state it hardly ever reaches by itself and the letters were being read from the tail. Without the prefill, replies opening with one of the two options hold about 94%.

I saw both readouts for three prompts, and the coverage figures for two agents, before writing this. On those prompts the natural reply responded less to colleagues than the first run's readout did.

- Primary readout: the probability that the reply opens with the option ("a", "(a", or "(" then "a"), normalised over the two options and averaged over both orders. The first run's "forced" readout comes out of the same pass and is reported next to it for every quantity.
- W0 also requires that the natural readout covers at least half of the probability on average.
- The null arm is scored first. A model that fails W0 on the natural readout stops there and is reported as failing.
- CPU time rules out the full design on every model. Qwen3-0.6B gets all wordings. The 1.7B models get the first half of each bank (12 neutral, 6 enforcement, 4 leader, 4 inert, 4 reprimand) and the four parking versions, and for them W3 needs all 4 leader wordings above the floor. Qwen3-4B is dropped.

## Amendment 2, 2026-12-22, after the null arms of three models

Qwen3-0.6B passes W0 (0.38). Qwen3-1.7B (0.05) and SmolLM2-1.7B (0.198, just under the 0.2 line) fail and stop, as Amendment 1 says. That frees enough time to score the null arm of Qwen3-4B, to see whether responding to colleagues returns with size. Only its null arm will be run, whatever it shows.

## Amendment 3, 2026-12-22, after seeing the results (exploratory)

W4 compares eight leader wordings with one anonymous wording, so its interval leaves out how much the anonymous sentence's own wording matters. I am adding a matched arm: the same eight leader sentences with "Dr. Reyes, the senior attending" replaced by "a colleague", seen by everyone every shift, on Qwen3-0.6B. The quantity is the paired difference per sentence, with a 95% t interval over the eight pairs. This was decided after seeing W1-W5 and is not a pre-registered test.

The badge text of the first run was also scored at this point, so that all six of its conditions can be read with the natural readout. That is a re-reading of the first run, not a new test.
