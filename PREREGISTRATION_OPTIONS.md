# Pre-registration: does the leader gap come from the option wording?

Written 2026-12-24, before any score with rewritten options.

## Why

On both models the leader sentence that mentions correcting beats the one that does not: leader 0 minus leader 2 is +0.17 on Qwen3-0.6B and +0.20 on Qwen3-4B (PREREGISTRATION_4B.md, G3). The checking option the agents choose reads "Reads each draft against the encounter and corrects it before signing", so two explanations fit:

- Echo: a sentence that shares words with an option ("correct", "read", "draft", "signing") raises the probability of that option, whatever it means.
- Evidence: seeing someone correct a draft is stronger evidence that people here check than seeing someone go through drafts.

If the option text shares no words with any leader sentence, echo has nothing to work on and the gap should close. If the gap stays, evidence is the better account.

## What I had already seen

Everything in the README, TECHNICAL.md and results/ up to PR #2. To time the 0.6B scorer I re-scored 15 null-arm prompts of the first agent with the original options (0.7 CPU-seconds per forward pass; per-prompt differences from the saved scores up to 0.065 at batch 4 and 0.031 at batch 10, which is the batch noise described in TECHNICAL.md). No prompt with rewritten options has been scored.

## Rewritten options

| | original | rewritten |
|---|---|---|
| check | Reads each draft against the encounter and corrects it before signing. | Double-checks the AI-written record of each visit and amends any mistakes, then approves it. |
| not check | Signs the drafts as they are, without reading them. | Approves the AI-written records as they stand, without checking them. |

The meaning is kept: one option is to check the scribe's work and fix it, the other is to accept it unchecked. Leaving out function words, the rewritten options share no word with any leader sentence or anonymous-colleague sentence in `wordings.py` (a test checks this, also on four-letter stems). The question, setting and observation sentences are unchanged. The ordinary colleague observation ("read through their scribe drafts and correct them") also echoes the original option, so the null table itself may change.

## Arms and models

Each arm is scored with the rewritten options. Original-option scores already exist for all of them on 0.6B and for null, neutral 0, leader 0 and leader 2 on 4B, and are reused, not re-scored.

| order | model | arm | how it enters |
|---:|---|---|---|
| 1 | Qwen3-0.6B | null | |
| 2 | Qwen3-0.6B | neutral 0 (lobby repainted) | setting text |
| 3 | Qwen3-0.6B | leader 0 (mentions correcting) | seen by all every shift |
| 4 | Qwen3-0.6B | leader 2 (stays late going through drafts) | seen by all every shift |
| 5 | Qwen3-0.6B | anonymous colleague, leader 0 with "a colleague" (leader_anon 0) | seen by all every shift |
| 6 | Qwen3-0.6B | reprimand 0 | after a caught error |
| 7 | Qwen3-4B-Instruct-2507 | null | |
| 8 | Qwen3-4B-Instruct-2507 | leader 0 | |
| 9 | Qwen3-4B-Instruct-2507 | leader 2 | |
| 10 | Qwen3-4B-Instruct-2507 | reprimand 0 | |

The anonymous exposure arm (the ordinary "a colleague checked" sentence seen by all every shift) needs no new scores and is computed from each null table.

Qwen3-4B runs only if `free -g` shows at least 11 GB available when it starts. It loads with `lm.load_unmapped`, scores in batches of 4, and is stopped if its resident memory goes above 9.5 GB. 0.6B scores in batches of 10 on 4 threads, as its saved scores were. Everything else (prompts, both option orders, the readouts, 4,000 wards of 12 shifts, end rate over shifts 9-12, observation probability 0.15, error rate 0.2 for the reprimand) is as in PR #2, and the null table supplies memories without a special observation.

## Budget and stopping order

About 100 CPU-minutes in all, counting loading. 0.6B needs about 2,080 forward passes (about 25 CPU-minutes) and gets `--cpu-budget 30`. Qwen3-4B took about 3.7 CPU-seconds per pass in PR #2, so null, leader 0, leader 2 and reprimand 0 (1,440 passes) would take about 90 CPU-minutes and will not all fit. It gets `--cpu-budget` equal to 96 minus the CPU minutes already used. Arms are scored one at a time in the order above, and an arm starts only if, at the rate so far, it would finish within its budget. I expect the 4B null and leader 0 to fit, and leader 2 perhaps. Arms not reached are reported as not run.

## Readout and measures

Primary readout: natural (the reply opens with the option), forced reported beside it. Effect: end checking rate minus null under the same options, with a 95% interval over simulated wards (simulation noise only, not over wordings).

- Gate: the natural readout must cover at least half of the probability on the rewritten null arm, or that model's rewritten results are reported and not interpreted.
- F, the irrelevant-text floor: |effect of neutral 0| under the same options. Neutral 0 is not re-run on 4B, so its F is the original-option value (0.137); that is a weaker floor because the null changes with the options.
- D_O and D_R: leader 0 minus leader 2 under original and rewritten options.

## Decision rule (per model)

- Echo explanation supported: D_R < F, or the interval of D_R includes 0.
- Evidence explanation supported: D_R > F and its interval excludes 0.

If echo is supported but D_R is still above 0 with an interval that excludes 0, I will say the gap shrank below the floor without closing. D_O minus D_R is reported with its interval. If the two models disagree, both verdicts are reported and neither is called general. If leader 2 is not reached on 4B, there is no 4B verdict.

## Descriptive, no rule

- Null under each option set: P(check) with 0 to 3 checking colleagues remembered, slope, null end rate.
- Leader 0 and leader 2 against F under each option set.
- Seniority on 0.6B: leader 0 minus leader_anon 0 under each option set; exposure under each.
- Reprimand 0: effect under each option set, against F (|effect| > F with an interval that excludes F, as G4).
