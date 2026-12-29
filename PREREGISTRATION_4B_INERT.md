# Pre-registration: an observation floor from the inert-leader sentences on Qwen3-4B, rewritten options

Written 2026-12-29, before any inert-leader sentence has been scored on Qwen3-4B under either option set.

## Why

Under the rewritten options the irrelevant-text floor on Qwen3-4B is F = 0.301 over neutral 0 to 6 (PREREGISTRATION_4B_FLOOR.md), above the leader gap (D_R = +0.260), leader 0 (+0.220) and reprimand 0 (+0.183). The neutral sentences are added to the setting text every agent reads each shift, while leader and reprimand enter as observations of a colleague that an agent has to have seen and remembered. A floor of the same kind is the inert-leader arm: the same senior attending, observed in the same way as in the leader arm, doing something with no checking content (eating a sandwich, watering a plant). This run asks whether leader and reprimand stand out against that floor.

## What I had already seen

Everything in the README, TECHNICAL.md and results/ up to PR #4, including the seven rewritten-option neutral effects on 4B. On Qwen3-0.6B with the original options the eight inert-leader sentences lowered checking slightly (mean -0.04, range -0.05 to -0.02, natural readout). No inert-leader prompt has been scored on Qwen3-4B.

## Arms and order

Qwen3-4B-Instruct-2507, rewritten options only. The inert-leader sentences of the fixed bank `wordings.LEADER_INERT` are scored one at a time in bank order, inert 0, inert 1, inert 2, ... up to inert 7, as many as fit in the budget; none is chosen for this run. Each takes 400 forward passes (200 memories, both option orders), and a sentence starts only if, at the CPU rate so far, it would finish within the budget. The null, leader 0, leader 2, reprimand 0 and neutral 0 to 6 scores from PRs #3 and #4 are reused, not re-scored.

## Budget

About 100 CPU-minutes in all. At about 2.7 CPU-seconds per 4B pass (PR #4), each inert sentence takes about 18 CPU-minutes, so I expect inert 0 to 4 to fit. The scorer gets `--cpu-budget 95` (CPU minutes of the scoring process, loading included). Sentences not reached are reported as not run.

## Settings

As in PR #4: `run_wordings.py --options rewritten --out results/options --unmapped --threads 2 --batch 2 --only inert:0,...,inert:7 --cpu-budget 95`, `MALLOC_ARENA_MAX=2` and `ONEDNN_PRIMITIVE_CACHE_CAPACITY=16`, stopped if resident memory goes above 9.5 GB. It starts only if `free -g` shows at least 10 GB available. Prompts, both option orders, the natural readout (primary; forced reported beside it), 4,000 wards of 12 shifts, end rate over shifts 9-12, observation probability 0.15, the same every-shift senior observation as the leader arm (`every_shift="X"`), and the rewritten null table for memories without a special observation are all unchanged. Effects are end rate minus the rewritten null, with 95% intervals over simulated wards (simulation noise only).

## Measures

- F_inert, the observation floor: the largest |effect| over the inert-leader sentences actually run.
- F, the irrelevant-text floor from PR #4 (0.301 natural), reported beside it, not recomputed.
- D_R (leader 0 minus leader 2, +0.260 [+0.254, +0.266]), leader 0 (+0.220) and reprimand 0 (+0.183), all already measured.

## Decision rules (natural readout)

Each uses the same form as in PR #4, with F_inert in place of F:

- The leader gap exceeds the observation floor if D_R > F_inert and its interval excludes 0. It does not if D_R < F_inert. Whether the lower end of D_R's interval is also above F_inert is reported beside it.
- Leader 0 exceeds the observation floor if its effect and the lower end of its interval are both above F_inert.
- Reprimand 0 exceeds the observation floor if |R| > F_inert and its interval excludes F_inert in the same direction.
- Each verdict is reported beside the PR #4 verdict against F (all three "no" there).
- If inert 0 is not reached, F_inert cannot be computed and no rule is applied.
- The readout gate (at least 0.5 of the probability covered on the rewritten null) already passed (1.000); the forced readout fails it and is reported, not interpreted.

## Descriptive, no rule

- Each inert effect, their mean and range, and how F_inert changes as sentences are added in order.
- F_inert against F, and the inert effects against the neutral effects.
- Leader 0 minus inert 0, which differ only in what the attending is seen doing, with its interval.
- The 4B inert effects against the 0.6B original-option inert effects (mean -0.04).
