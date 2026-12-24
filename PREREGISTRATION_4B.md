# Pre-registration: the wording arms on Qwen3-4B

Written 2026-12-23, before any Qwen3-4B score outside the null arm.

## Why

Every wording result in the README comes from Qwen3-0.6B. Qwen3-4B-Instruct-2507 passed W0 on its null arm (slope +0.27, readout covers 1.00 of the probability; Amendment 2 of PREREGISTRATION_WORDING.md), but its wording arms were not run. The main 0.6B findings this checks are:

1. Any irrelevant sentence raises the end checking rate (+0.03 to +0.08).
2. The leader effect depends on the sentence: the four leader sentences that mention correcting, fixing or editing the draft give +0.07 to +0.20, the four that only mention reading or comparing give -0.06 to +0.03. One explanation is that they echo "corrects" in the option text.
3. The first run's reprimand sentence does little (+0.05).

## What I had already seen

All 0.6B, 1.7B and SmolLM2 results, and the Qwen3-4B null arm: P(check) 0.55 / 0.47 / 0.61 / 0.82 with 0 to 3 checking colleagues remembered, null end rate 0.62, and an anonymous colleague seen by everyone every shift gives +0.12 (computed from the null table, no new scores). To check a new weight loader I re-scored 25 null-arm prompts on Qwen3-4B; they matched the saved scores to 1e-5. Nothing else from Qwen3-4B.

## Budget

On this machine Qwen3-4B (bf16, 2 threads) takes about 1.6 to 2 seconds per forward pass, and a wording needs 240 passes (setting text) or 400 (an observation sentence). The whole bank would take more than ten CPU-hours. The run gets 78 CPU-minutes of scoring, so it covers a handful of wordings, scored one at a time in this fixed order:

| order | arm | wording | why |
|---:|---|---:|---|
| 1 | neutral | 0 | first in the bank |
| 2 | leader | 0 | the first run's sentence; mentions correcting |
| 3 | leader | 2 | first in the bank that mentions none of correcting, fixing or editing |
| 4 | reprimand | 0 | the first run's sentence |
| 5 | neutral | 1 | |
| 6 | leader | 1 | next that mentions correcting |
| 7 | leader | 3 | next that does not |
| 8 | reprimand | 1 | |

A wording starts only if, at the CPU rate so far, it would finish within the budget (`--cpu-budget 78`). I expect the first three or four to fit. Wordings not reached are reported as not run.

## Design

Unchanged from the wording run: same agents, prompts, both option orders, natural readout (forced reported beside it), 4,000 simulated wards of 12 shifts per wording, end rate over shifts 9-12, the 4B null table for memories without a special observation. Scoring is in batches of 10, as for the saved null arm.

## Measures and intervals

Primary: end checking rate minus null, per wording. With one or two wordings per arm there are no intervals over wordings. Each effect gets a 95% interval over simulated wards (normal approximation, null and arm simulated independently). That interval is simulation noise only; it says nothing about other wordings.

## Rules

- G0 (gate): W0 is re-read from the saved null arm. It passed, so the run goes ahead.
- G1 (floor): F = |effect of neutral 0| on 4B. Since F comes from one sentence it is a lower bound on the 24-sentence floor of the wording run, so clearing F is necessary for an intervention effect, not sufficient.
- G2 (leader): a leader wording clears the floor if its effect is above F and its ward interval excludes F.
- G3 (wording dependence of the leader): D = leader 0 minus leader 2. On 0.6B, D = +0.17. The pattern holds on 4B if D > F and its ward interval excludes 0. If leaders 1 and 3 are also run, the same rule is applied to the mean of the two pairs.
- G4 (reprimand): reprimand 0 moves the ward beyond irrelevant text if |effect| > F with an interval that excludes F.
- G5 (seniority, descriptive): leader 0 minus the anonymous-colleague exposure effect (+0.12, already known).

No significance tests across wordings; there are too few. A 0.6B result counts as holding on 4B for these sentences only if the same rule gives the same answer on both models, and the 0.6B values for the same wordings are reported beside the 4B ones.

## Decision rule

- If G3 holds on 4B, the wording dependence is not a small-model quirk, and the next run rewrites the option text without "corrects" to test the echo explanation directly.
- If leader 0 fails G2 on 4B, the first run's leader effect is treated as a property of the small model and the leader arm is not extended.
- If G3 fails but both leader wordings clear the floor, the larger model responds to a checking senior whatever the wording, and the next run is the rest of the leader bank on 4B.
