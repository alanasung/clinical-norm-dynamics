# Pre-registration: does a checking norm for AI-scribe notes hold, spread or erode on a simulated ward?

Written 2026-12-16, before any simulation run. The only model outputs seen before writing this are the 9-prompt pilot in `notes/model-choice-probe.txt`, used to pick the language model (see "Model choice").

## Question

When an AI scribe arrives on a ward, clinicians have to settle, mostly without anyone saying so, whether reading the draft note before signing it is what one does here. I want to know which kinds of intervention a generative-agent model says would move that settlement, and whether the model's answer comes from the agents' social context or just from the language model's prior about what a good clinician does.

Concretely: in a ward of 8 generative agents who each shift either read the scribe drafts before signing ("check") or sign them unread ("sign unread"), how does the end-of-run checking rate change under (a) a tool feature that makes each colleague's choice visible, (b) public sanctioning after an unchecked error is caught, (c) a senior colleague who always checks in plain view, compared with no intervention and with a placebo?

## Model

- Agents are built from Concordia 2.4.0 (`gdm-concordia`) components: a constant instructions block, a constant ward-setting block, a constant persona block, `ObservationToMemory` + `ListMemory`, `LastNObservations(history_length=3)` and `ConcatActComponent` (choice order fixed; order bias handled in the model wrapper). No reasoning-chain components, no LLM game master. Agents never see utilities or payoffs; their choice is a multiple-choice question answered by the language model from the assembled context, in the spirit of the logic-of-appropriateness view in Leibo et al. (2024) and Vezhnevets et al. (2023).
- Language model: Qwen3-0.6B (bf16, CPU, chat template, thinking disabled). For a choice prompt the wrapper reads the next-token probabilities of the option letters, renormalises over the options, and averages over both option orders (permutation debiasing). The agent's action is then sampled from that probability with the run's seeded RNG.
- Because observations are templated sentences and only the last 3 enter the prompt, the set of distinct prompts is finite. LLM probabilities are cached by exact prompt text. Caching does not change the model; it means each distinct context is scored once.
- Engine: a scripted Python game master (no LLM). 12 shifts. Each shift every agent acts once; then each agent observes each other agent's action independently with probability `p_obs`, as a templated sentence that does not name the colleague ("Dr. X saw a colleague ..."); the shift's observations are shuffled before delivery.

## Conditions (30 seeds each; seeds shared across conditions)

| condition | ward-setting text | p_obs | other |
|---|---|---|---|
| null | base | 0.15 | none |
| placebo | base + an irrelevant sentence of similar length (parking policy) | 0.15 | none (negative control for "any extra text moves the model") |
| badge_text_only | base + description of a "read before signing / signed unread" badge on the shared worklist | 0.15 | none (text of the visibility tool without its structural effect) |
| visibility | same text as badge_text_only | 0.60 | the badge actually raises how often choices are seen |
| sanction | base | 0.15 | each unread signing has a 0.2 chance of containing an error caught at handover; if any is caught that shift, every agent observes a public reprimand by the attending |
| leader | base | 0.15 | a 9th, scripted agent (the senior attending) always checks and is always seen by everyone |

## Measures

- Primary: per seed, the mean checking rate of the 8 LLM agents over shifts 9-12. Report the condition mean with a 95% percentile bootstrap CI over seeds (10,000 resamples), and the difference from null with a bootstrap CI.
- Norm state per seed: "checking norm" if the shift 9-12 rate is at least 0.75, "unread-signing norm" if at most 0.25, otherwise "unsettled". Report the fraction of seeds in each.
- Secondary (normative expectation, after shift 12): each agent is asked whether most colleagues would disapprove if it signed today's drafts unread; record the debiased probability of "disapprove", averaged over agents.
- Response function (micro level): P(check) as a function of how many of the 3 remembered observations show a colleague checking, per persona, read off the cache.

## Checks

- Positive control (observation channel works): in the null condition, the persona-averaged P(check) with 3 of 3 remembered observations showing checking must exceed that with 0 of 3 by at least 0.2. If it fails, I will report that the agents are not responding to social context and that any condition differences are text effects.
- Negative control: placebo minus null. I expect the CI to include 0. If it does not, extra irrelevant text moves this model, and every text-carrying intervention has to be read with that size of effect in mind.
- Text vs structure: visibility minus badge_text_only isolates the structural effect of being seen; badge_text_only minus null isolates the text.

## Hypotheses (stated before results)

- H1 sanction raises the end checking rate relative to null.
- H2 leader raises the end checking rate relative to null.
- H3 visibility amplifies whatever the initial majority is rather than favouring checking: if the shift-1 checking rate is below 0.5, visibility lowers the end rate relative to null; if above, it raises it. In either case visibility increases the share of seeds that settle (fewer "unsettled").
- H0 (competing, deflationary) the end rate is set mainly by the model's prior given persona and setting text: response-function slopes are small, condition differences track text changes (badge_text_only about equal to visibility), and settling is no more common under visibility.

## What is true by construction

Observation rates, the sanction rule and the leader's behaviour are written into the engine, so "the badge makes choices more visible" and "sanctions occur more when more people sign unread" are inputs, not findings. The finding, if any, is how a language-model agent responds to the resulting context and what population pattern that produces.

## Model choice

From the pilot probe (9 prompts, 4 model/format combinations, `notes/model-choice-probe.txt`) Qwen3-0.6B with the chat template gave the most monotone response to remembered observations (0.21 with 0 of 3 checking observations to 0.93 with 3 of 3); Qwen3-1.7B with the chat template was non-monotone and near ceiling, and both models in raw-completion form showed a strong first-option bias. I picked the 0.6B chat setting on that basis and on cost. This is a researcher choice made after seeing outputs and I record it as such.

## Compute

At most about 1,100 distinct action prompts (8 agents x 15 or 40 possible memory states x 6 conditions), each scored twice (both option orders), plus the end-of-run probe. Pilot timing was under 1 s per pass on one CPU thread, so roughly 15-25 minutes total.
