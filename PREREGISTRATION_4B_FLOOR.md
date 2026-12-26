# Pre-registration: the irrelevant-text floor and the reprimand on Qwen3-4B, rewritten options

Written 2026-12-26, before any Qwen3-4B score with the rewritten options outside null, leader 0 and leader 2.

## Why

With the rewritten options (PREREGISTRATION_OPTIONS.md), leader 0 minus leader 2 on Qwen3-4B is D_R = +0.26 [+0.25, +0.27], and the rule said "evidence explanation supported". That verdict compared D_R with a floor borrowed from the original options (F = 0.137, neutral 0), because neutral 0 was not re-run with the new options. Three things are open:

1. The floor under the rewritten options is unknown. The null moved (0.62 to 0.65) and the slope rose (0.27 to 0.41), so irrelevant text may move this ward by more or less than before.
2. Only one irrelevant sentence has ever been run on 4B, so even the original floor is a lower bound on the spread over the bank.
3. The reprimand has never been run on 4B under either option set.

## What I had already seen

Everything in the README, TECHNICAL.md and results/ up to PR #3, including the 4B rewritten-option scores for null, leader 0 and leader 2. No 4B prompt with the rewritten options has been scored for any neutral or reprimand sentence.

## Arms and order

Qwen3-4B-Instruct-2507, rewritten options only. Arms are scored one at a time in this fixed order, and an arm starts only if, at the CPU rate so far, it would finish within the budget:

| order | arm | passes | how it enters |
|---:|---|---:|---|
| 1 | reprimand 0 (the first run's sentence) | 400 | after a caught error, p_error 0.2 |
| 2 | neutral 0 (lobby repainted) | 240 | setting text |
| 3 | neutral 1 | 240 | setting text |
| 4 | neutral 2 | 240 | setting text |
| ... | neutral 3, 4, ... up to 23, in bank order | 240 each | setting text |

The neutral sentences are the fixed bank in `wordings.NEUTRAL`; none was chosen for this run. The null, leader 0 and leader 2 scores from PR #3 are reused, not re-scored.

## Budget

About 100 CPU-minutes in all, counting loading. At about 3.5 CPU-seconds per 4B forward pass, reprimand 0 and neutral 0 take about 37 CPU-minutes and each further neutral sentence about 14, so I expect reprimand 0 and neutral 0 to 3 or 4 to fit. The scorer gets `--cpu-budget 95` (CPU minutes of the scoring process, loading included), leaving the rest for checks. Arms not reached are reported as not run.

## Settings

As in PR #3: `run_wordings.py --options rewritten --out results/options --unmapped`, 2 threads, `MALLOC_ARENA_MAX=2` and `ONEDNN_PRIMITIVE_CACHE_CAPACITY=16`, batches of 2 (the batch PR #3's rewritten 4B scores used; at most 4), stopped if resident memory goes above 9.5 GB. It starts only if `free -g` shows at least 10 GB available. Prompts, both option orders, the natural readout (primary; forced reported beside it), 4,000 wards of 12 shifts, end rate over shifts 9-12, observation probability 0.15, error rate 0.2 for the reprimand, and the null table for memories without a special observation are all unchanged. Effects are end rate minus the rewritten null, with 95% intervals over simulated wards (simulation noise only).

## Measures

- F, the irrelevant-text floor under the rewritten options: the largest |effect| over the neutral sentences actually run. With one sentence this is the same definition as PR #3; with more, it is the max as in W3 of the wording run.
- D_R: leader 0 minus leader 2 under the rewritten options, +0.260 [+0.254, +0.266], already measured.
- R: the effect of reprimand 0.

## Decision rules (natural readout)

- Evidence verdict from PR #3 survives: D_R > F and its interval excludes 0 (the PR #3 rule with the new F). It is overturned if D_R < F. Whether the lower end of D_R's interval is also above F is reported beside it.
- Reprimand effect: |R| > F and its interval excludes F in the same direction (G4 of PREREGISTRATION_4B.md). Otherwise the reprimand is not distinguished from irrelevant text.
- If neutral 0 is not reached, F cannot be computed and neither rule is applied; the borrowed floor stays the only one.
- The readout gate of PR #3 (at least 0.5 of the probability covered on the rewritten null) already passed (1.000); the forced readout fails it there and is reported, not interpreted.

## Descriptive, no rule

- Each neutral effect, their mean and range, and how F changes as sentences are added in order.
- The new F against the borrowed one (0.137).
- Leader 0 (+0.220) against the new F, as G2 (effect above F with an interval that excludes F).
- R against the original-option reprimand 0 on 0.6B (+0.05); 4B has no original-option reprimand score.
