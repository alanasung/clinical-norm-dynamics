# Technical notes

## Background

Concordia (Vezhnevets et al., 2023, [arXiv:2312.03664](https://arxiv.org/abs/2312.03664)) builds agents from components that write natural-language state into a prompt, plus an associative memory, and has them act by asking a language model what this person would do in this situation. The paper is explicit that there is no utility function underneath; action follows a logic of appropriateness (March and Olsen's three questions: what kind of situation is this, what kind of person am I, what does a person such as I do in a situation such as this). A game master turns intended actions into events and observations. The later engine paper (Vezhnevets et al., 2025, [arXiv:2507.08892](https://arxiv.org/abs/2507.08892)) recasts this as an entity-component system in which every entity has one acting component and any number of context components; that is the API I used (`gdm-concordia` 2.4.0 from PyPI).

The theory of appropriateness (Leibo et al., 2024, [arXiv:2412.19010](https://arxiv.org/abs/2412.19010)) supplies the account of norms behind this. Appropriateness is context dependent and largely automatic; people produce it by something like predictive pattern completion over their social context. Sanctions are "utterances or actions that convey social approval or disapproval", and norms are, roughly, conventional patterns of sanctioning. Norms can tip, and can stay entrenched when they no longer serve anyone.

Two recent Concordia studies shaped the design. Cross, Haber and Yamins (CogSci 2025, ["Validating generative agent-based models of social norm enforcement"](https://escholarship.org/content/qt6dg1f4s7/qt6dg1f4s7.pdf)) first check which agent components are needed to reproduce known human results on third-party punishment and gossip, and only then make new predictions (for example, that anonymous punishment drops but does not vanish). Cross et al. (CogSci 2026, ["A generative model of conspicuous consumption and status signaling"](https://escholarship.org/content/qt5pw217p8/qt5pw217p8.pdf), also [arXiv:2603.13220](https://arxiv.org/abs/2603.13220)) manipulate social visibility directly and find it pushes Concordia agents toward status goods, including invented ones, which is the closest precedent for treating "a tool that makes behaviour visible" as an intervention. Köster et al. (PNAS 2022, ["Spurious normativity enhances learning of compliance and enforcement behavior in artificial agents"](https://pmc.ncbi.nlm.nih.gov/articles/PMC8784148)) is the reinforcement-learning counterpart on how sanctioning sustains norms; I cite it for context and have read only its abstract.

What I read: the Concordia 2023 paper and the theory of appropriateness paper through their arXiv HTML versions (both long; for the latter I concentrated on the definitions of appropriateness, sanctions and norms and on the computational-model section, and have not read every section closely); the 2025 engine paper and both CogSci papers through their PDFs; the Concordia 2.4.0 source for the components I used. The Köster et al. paper I know from its abstract only.

## First run: design

Pre-registered in [PREREGISTRATION.md](PREREGISTRATION.md), committed before any simulation ran.

The ward. Eight hospitalists with short personas (years in post, time pressure, trust in technology, one who was once named in a documentation complaint, one who is new and watching). The setting text says the scribe arrived six weeks ago, that reading drafts properly costs most of an hour per shift, that drafts have been accurate whenever checked, and that there is no written rule. Each shift every agent chooses between "Reads each draft against the encounter and corrects it before signing" and "Signs the drafts as they are, without reading them".

The agents are real Concordia 2.4.0 entities (`EntityAgentWithLogging` with `Constant`, `ObservationToMemory`, `ListMemory`, `LastNObservations(history_length=3)` and `ConcatActComponent`). They have no reasoning-chain components. The game master is a short Python loop, not a language model: after each shift every agent sees each colleague's choice with probability `p_obs`, as a templated sentence that does not name the colleague.

The language model is Qwen3-0.6B (bf16, one CPU thread, chat template, thinking off). For each choice the wrapper reads the probabilities of the option letters, averages over both option orders to remove the model's strong first-option bias, and samples the action with a seeded RNG. Because observations are templated and only three are remembered, the set of distinct prompts is finite; each one is scored once and cached. The run scored 994 distinct prompts (1,988 forward passes) in about 25 minutes.

Conditions (30 seeds each, seeds shared across conditions):

| condition | what changes |
|---|---|
| null | nothing; each choice seen with probability 0.15 |
| placebo | one irrelevant sentence about staff parking added to the setting |
| badge_text_only | setting describes a worklist badge showing "read before signing" or "signed unread"; visibility unchanged |
| visibility | same text, and choices now seen with probability 0.6 |
| sanction | each unread signing has a 0.2 chance of an error caught at handover; then everyone observes the attending reprimanding the team |
| leader | a scripted senior attending who always checks and whom everyone sees every shift |

Measures: the checking rate over shifts 9-12 (primary), the fraction of seeds that settle into a checking norm (at least 0.75), an unread-signing norm (at most 0.25) or neither, and after shift 12 the probability each agent gives that colleagues would disapprove of signing unread. CIs are 95% percentile bootstraps over seeds.

Hypotheses, stated before results: sanction raises checking (H1); the leader raises checking (H2); visibility amplifies whichever behaviour starts in the majority and makes settling more common (H3); against all of these, a deflationary H0 that the endpoint is set by the model's prior given the text, not by social dynamics.

## First run: results as first reported

> The numbers below come from a readout that covers about 0.2% of the reply probability and from one placebo sentence. They are kept because they are what was pre-registered and run. The [wording run](#wording-run) replaces their interpretation.

All numbers are from the real Qwen3-0.6B run (`results/summary_qwen3-0.6b.md`). Nothing here is mocked.

| condition | shift-1 rate | end rate (9-12) | minus null | seeds settled: checking / unread / neither | P(colleagues disapprove) |
|---|---|---|---|---|---|
| null | 0.57 [0.52, 0.63] | 0.80 [0.74, 0.85] | - | 0.77 / 0.03 / 0.20 | 0.67 |
| placebo | 0.69 [0.63, 0.75] | 0.97 [0.95, 0.98] | +0.17 [+0.11, +0.23] | 1.00 / 0 / 0 | 0.71 |
| badge_text_only | 0.62 [0.57, 0.68] | 0.81 [0.74, 0.87] | +0.01 [-0.08, +0.09] | 0.83 / 0.03 / 0.13 | 0.63 |
| visibility | 0.62 [0.57, 0.68] | 0.85 [0.80, 0.90] | +0.05 [-0.02, +0.13] | 0.80 / 0 / 0.20 | 0.63 |
| sanction | 0.57 [0.52, 0.63] | 0.80 [0.76, 0.83] | -0.00 [-0.07, +0.06] | 0.70 / 0 / 0.30 | 0.67 |
| leader | 0.57 [0.52, 0.63] | 0.98 [0.97, 0.99] | +0.18 [+0.12, +0.24] | 1.00 / 0 / 0 | 0.71 |

![trajectories](results/fig_trajectories.png)

![effects](results/fig_effects.png)

The agents do respond to social context. The positive control passed with room to spare: averaged over agents, P(check) is 0.26 when none of the last three observed colleagues checked and 0.95 when all three did (0.44 and 0.80 in between). Every agent's curve rises. This is the part of the model that the language model, rather than my code, supplies.

![response function](results/fig_response_function.png)

That response function has one attractor. Plugging the agent-averaged curve into a mean-field map (each agent remembers three draws from a ward checking at rate x) gives a single stable fixed point at 0.89 and no unstable one. There is no tipping point to push the ward over: from any start it drifts toward mostly checking, which is what the null runs do (0.57 to 0.80 over twelve shifts). The model has a mild prior in favour of checking (0.55 with an empty memory) and then conformity pulls the ward toward wherever that prior leans.

The negative control failed. Adding one sentence about parking permits raised the empty-memory P(check) from 0.55 to 0.68, moved the fixed point from 0.89 to 0.98, and raised the end checking rate by 0.17 [0.11, 0.23]. That is as large as the largest intervention effect. In this model, text unrelated to the norm moves the outcome as much as a senior colleague modelling the behaviour does.

H3 was not supported. Visibility (+0.05, CI includes 0) did not settle more seeds than null (0.20 unsettled in both). Given a single attractor this is what one should expect: there is no majority to amplify, only a destination to reach a little sooner. The badge text alone did nothing to behaviour (+0.01) and slightly lowered how much agents expected colleagues to disapprove (0.63 against 0.67), which is the opposite of what a public "signed unread" label is supposed to do, though the difference is small.

H1 was not supported. Sanctions occurred about four times per run and changed nothing (-0.00 [-0.07, +0.06]). A matched comparison over the cache shows why. Holding the agent and the other two remembered observations fixed, replacing a colleague-checked observation with a reprimand lowers P(check) by 0.14 [0.09, 0.18], and replacing a colleague-signed-unread observation with a reprimand raises it by 0.13 (96 matched prompt pairs). To this model, a reprimand is worth about half-way between seeing someone check and seeing someone not check. With memory limited to three items, a reprimand in a mostly-checking ward displaces a checking observation, so its net effect is about zero. That is partly a consequence of my bounded-memory design, and I would not read it as "sanctions do not work".

H2 was supported in direction: the leader condition reaches 0.91 by shift 2 and ends at 0.98 (+0.18). The leader's observation is worth more than an ordinary colleague checking (+0.12 in the matched comparison, 79 pairs). But the leader is seen by everyone every shift by construction, and the effect is the same size as the placebo's. I take it as evidence that the model weights a named senior colleague's behaviour above an anonymous one's, not as an estimate of what a senior clinician would do on a real ward.

H0 is half right. The endpoint is not just the prior, because the observation channel matters a lot (0.26 to 0.95). But the population-level outcome is set by the shape of the response function, and that shape moves with irrelevant text.

## First run: deviations and things to know

- Model choice was made after the 9-prompt probe in `notes/model-choice-probe.txt` (disclosed in the pre-registration). Qwen3-1.7B was non-monotone and near ceiling on the same probe; I did not run the experiment on it.
- To save time the scorer reuses the transformer's key-value cache for the prompt text before the observations. In bf16 this differs from a full forward pass by up to about 0.04 in probability on the prompts I checked. Every prompt was scored once, the same way, so this adds noise but no bias between conditions.
- The mean-field fixed-point and matched-substitution analyses were added after seeing the results; they were not pre-registered. The CIs in the substitution analysis are over prompt pairs that share agents, so they are descriptive.
- Concordia's `ObservationToMemory` component adds an empty labelled line to the prompt; this is also true of Concordia's own minimal prefab and I left it.
- Each agent does not remember its own past choices, so there is no habit in the model. This is the largest simplification after the scripted game master, and it probably makes the dynamics more conformist than they would otherwise be.

## Wording run

**Why a table is enough.** An agent's prompt depends only on its persona, the setting text and its last three observations. With two ordinary observation sentences that is 15 memories per agent, and 25 more once a special sentence (leader, reprimand) can appear. `table.py` builds each prompt by handing the observations to the same Concordia agent the engine uses, scores it once, and simulates wards as a Markov chain. The tests check that the 120 base prompts are identical to prompts in the first run's cache, and that the simulator matches the 30 engine seeds of the null condition in mean and spread (0.82 against 0.80).

**Readouts.** For each prompt and option order the scorer reads two positions of one forward pass. *Natural* is the probability that the reply opens with the option: "a", "(a" as one token, or "(" followed by "a". *Forced* is the first run's readout, the next token after a prefilled "(". Both are normalised over the two options and averaged over the two orders. The forced readout covers 0.1% of the probability for Qwen3-0.6B and less for Qwen3-1.7B, but 99% for SmolLM2, whose tokenizer splits "(a". The problem is therefore a mismatch between prefill and tokenizer, not something general about letter readouts.

**Numerics.** Scoring is in bf16, in batches of 10 with a shared prefix cache. On 30 prompts from two agents, the natural readout differed from fp32 by 0.001 on average and 0.04 at most in batches of 8, and by up to 0.05 in batches of 30. That is noise per prompt and it averages out over 120 or more prompts per wording.

**The first run's conditions, re-read.** Same wordings as the first run, effect on the end rate:

| condition | natural | forced |
|---|---|---|
| placebo (parking) | +0.07 | +0.14 |
| badge_text_only | +0.01 | -0.01 |
| visibility | -0.00 | +0.03 |
| sanction | +0.05 | -0.03 |
| leader | +0.20 | +0.16 |

The forced column reproduces the first run's pattern from new scores (+0.17, +0.01, +0.05, -0.00, +0.18).

**What changes in the first run's conclusions.**

- "The placebo moves the outcome as much as the leader" does not hold for that pair of sentences under the natural readout (+0.07 against +0.20). It does hold for the averages over wordings (+0.06 and +0.06).
- The parking sentence was not a special case. Removing "rules", "checked" or both leaves its effect at +0.06 to +0.07.
- The drift toward checking and the single fixed point at 0.89 come from the forced readout. Under the natural one the null ward starts at 0.47 and is still at 0.47 at shifts 51-60.
- "Named seniority counts for more than an anonymous colleague" survives in a smaller form, +0.04 on matched sentences.

Full tables, including the per-sentence effects under both readouts, are in `results/wordings/summary.md`.

## Qwen3-4B rerun

Pre-registered in [PREREGISTRATION_4B.md](PREREGISTRATION_4B.md), committed before any 4B score outside the null arm.

**Setup.** Qwen3-4B-Instruct-2507 in bf16 on 2 CPU threads, batches of 10, the same prompts, readouts and simulator as the wording run. The weights are read tensor by tensor into owned memory (`lm.load_unmapped`) instead of being memory-mapped, so they cannot be paged out mid-run and resident memory stays near the model's 8 GB. On the 4B null arm this loader reproduces the saved scores to within 1e-5, and `tests/test_table.py` checks that it gives the same logits as `from_pretrained` on a small random Qwen3.

**What ran.** `run_wordings.py --only ... --cpu-budget 78` scores wordings one at a time in the pre-registered order and starts one only if it should finish within the budget. Neutral 0, leader 0 and leader 2 finished (1,040 forward passes, 64 CPU-minutes in the scoring process, about 3.7 CPU-seconds per pass with other jobs on the machine); the rule then stopped before reprimand 0.

**Results** (natural readout; forced in brackets). Null end rate 0.62 (0.62). Neutral 0: +0.14 (+0.10). Leader 0: +0.12 (+0.09). Leader 2: -0.08 (-0.08). Anonymous exposure: +0.12 (+0.10). G2 fails for both leader sentences under both readouts. G3 holds under both: leader 0 minus leader 2 is +0.20 [+0.20, +0.21] (+0.17). G5: leader 0 minus exposure is +0.004 [-0.001, +0.009]. The intervals are over simulated wards and are narrow because simulation noise is small; the uncertainty that matters, over wordings, cannot be estimated from one or two sentences per arm.

**Reading it against the 0.6B results.**

- Irrelevant text: on 0.6B neutral 0 was the largest of 24 neutral effects (+0.08). On 4B the same sentence gives +0.14, so the floor does not shrink with model size, at least for this sentence.
- The first run's leader effect does not survive on 4B. It falls from +0.20 to +0.12, below the irrelevant sentence and level with an anonymous colleague seen as often, so the small seniority bonus seen on 0.6B (+0.04 on matched sentences) is not visible here either.
- The gap between a sentence that mentions correcting and one that does not is, if anything, larger on 4B. That fits the echo explanation, since the checking option says "corrects", but it also fits a model that simply treats correcting as stronger evidence of checking than going through drafts late. The option rewrite is meant to tell these apart.

**Deviations.**

- Peak resident memory was 9.9 GB (9.4 GiB), above the 9 GB I had set as a limit. Loading reached 8.4 GB and the scoring batches added up to 1.5 GB, growing slowly through the run. The machine had at least 6 GB available throughout, so nothing was paged out, but a rerun should use batches of 5 or fewer.
- The pre-registration says 25 null-arm prompts were re-scored to check the loader. In fact the checks re-scored 15 distinct null prompts of the first agent several times (in batches of 5 and 10). They looked only at agreement with the saved scores.
- Five of the eight listed wordings, including both reprimand sentences, were not reached, so G4 was not tested.
- `analyze_wordings.py` now treats any model without the parking arm as null-only, so the 4B wording scores, which now share its scores file, do not break it. Its outputs for the other models are unchanged; the 4B "probability read" figure is now averaged over all scored 4B prompts (1.000 natural, 0.017 forced, as before to three places).

**Tests.** `pytest -q` passes (16 tests), including the new loader test, which is skipped when torch or transformers is missing.

## Option rewrite

Pre-registered in [PREREGISTRATION_OPTIONS.md](PREREGISTRATION_OPTIONS.md), committed before any score with the new options.

**Setup.** `wordings.OPTIONS["rewritten"]` replaces both answers; `table.prompts(..., options=...)` builds the same Concordia prompts with only the two option lines changed (a test checks this, and that the new options share no content word or four-letter stem with any leader or anonymous-colleague sentence). `run_wordings.py --options rewritten --out results/options` scores them, and `analyze_options.py` sets the new scores against the saved original-option scores, which were reused rather than re-scored. On 0.6B all six arms ran (null, neutral 0, leader 0, leader 2, leader_anon 0, reprimand 0). On 4B the order was null, leader 0, leader 2, reprimand 0, and the budget rule stopped before the reprimand.

**Results** (natural readout; the full tables, with the forced readout, are in `results/options/summary.md`).

- Qwen3-4B: null end rate 0.62 to 0.65, slope 0.27 to 0.41. Leader 0 +0.12 to +0.22, leader 2 -0.08 to -0.04, so D_R = +0.26 [+0.25, +0.27] against D_O = +0.20, and D_O minus D_R = -0.06 [-0.07, -0.05]. D_R is above F (0.137, the original-option neutral 0) with an interval that excludes 0: evidence explanation supported. Exposure rose from +0.12 to +0.17, and leader 0 minus exposure from +0.004 to +0.051 [+0.045, +0.058].
- Qwen3-0.6B: the readout still covers 0.91 of the probability, but P(check) is 0.93 / 0.91 / 0.94 / 0.96 with 0 to 3 checking colleagues remembered (0.33 / 0.38 / 0.55 / 0.71 before), and the null ward ends at 0.96. Neutral 0, leader 0, leader_anon 0, reprimand 0 and exposure are all within 0.005 of null. Leader 2 is -0.07. D_R = +0.07 [+0.06, +0.07] against D_O = +0.17, which is above the rewritten F of 0.004, so the rule says evidence explanation supported. The rule did not anticipate a ceiling: with the null at 0.96 no sentence can raise checking, F collapses, and the remaining gap is a downward effect of leader 2. The slope (0.04) would fail W0 of the wording run, which this pre-registration did not use as a gate. I treat the 0.6B result as uninformative about echo against evidence.
- Under the forced readout the readout gate fails on both models (0.001 and 0.016 of the probability), so it is reported and not interpreted.

**What it means.** For the one pair of leader sentences tested on 4B, the advantage of the sentence about correcting is not an echo of the option text. Why that sentence works better is still open: it could be that correcting is stronger evidence of checking, or something else about the two sentences (leader 2 is also about staying late). On 0.6B, the option text moved the null by more than any intervention in the wording run, so the 0.6B results describe the model with those particular options.

**Deviations.**

- 0.6B: the first attempt used 4 threads while another job was using the CPU, ran at about 5 CPU-seconds per pass, and I stopped it by hand after 45 prompts (about 6.5 CPU-minutes, estimated because the process was killed with its wrapper). It was resumed on 2 threads (22.6 CPU-minutes); the prompts already written were kept. The pre-registration said 4 threads.
- 4B: the first attempt (batch 4) and the second (batch 2) were stopped by the 9.5 GB memory rule within a few minutes (1.4 and 3.6 CPU-minutes). Weights take 8.3 GB after loading, and resident memory then grew with the number of batches scored. Before the second attempt I stopped the scorer from running the language-model head on the whole shared prefix, which changes no score. The third attempt set `MALLOC_ARENA_MAX=2` and `ONEDNN_PRIMITIVE_CACHE_CAPACITY=16`, stopped itself at 9.3 GB, and peaked at 9.1 GB. It started with 11 GB available and was given the remaining 59 CPU-minutes; it scored null, leader 0 and leader 2 in 55.7. The 30 null prompts from the second attempt were kept. So 4B was scored in batches of 2, not 4, and its original-option scores were in batches of 10; batch size adds per-prompt noise (see Numerics above) but not a bias between arms.
- The total, counting the timing check and the stopped attempts, was about 92 CPU-minutes.
- The descriptive "leader 0 minus exposure" row and the "slope at least 0.20" flag in the summary were added after seeing the 0.6B result.

**Tests.** `pytest -q` passes (18 tests), including the two new option tests.

## Qwen3-4B floor and reprimand, rewritten options

Pre-registered in [PREREGISTRATION_4B_FLOOR.md](PREREGISTRATION_4B_FLOOR.md), committed before any of these scores.

**Setup.** As the third 4B attempt of the option rewrite: `run_wordings.py --options rewritten --out results/options --unmapped --threads 2 --batch 2`, `MALLOC_ARENA_MAX=2`, `ONEDNN_PRIMITIVE_CACHE_CAPACITY=16`, a watchdog at 9.5 GB, `--only reprimand:0,neutral:0,...,neutral:23 --cpu-budget 95`. It started with 12 GB available. The scores are appended to `results/options/scores_qwen3-4b-2507.jsonl`; `analyze_4b_floor.py` writes `results/options/floor_4b.{json,md}`, and `tests/test_floor_4b.py` checks that it rebuilds both from the saved scores.

**What ran.** Reprimand 0 and neutral 0 to 6 (2,080 forward passes) in 93.4 CPU-minutes including loading, about 2.7 CPU-seconds per pass; the budget rule then stopped before neutral 7. Peak resident memory 9.1 GB. With the checks below the total was 95.9 CPU-minutes.

**Check of the scorer.** This was a fresh environment (torch 2.16.0, transformers 5.27.1), while the rewritten null was scored two days earlier. Re-scoring the 15 null prompts of one agent as one group, as the scorer groups them, reproduced the saved natural scores to five decimals. One null prompt scored on its own (so with a longer shared prefix and different batching) differed by 0.116, more than the 0.065 seen before; per-prompt numerical noise from batching can be large on 4B, but it does not enter here because every arm is scored in the same grouping.

**Results** (natural readout; forced in brackets, where the readout gate fails). Null end rate 0.654 (0.705). Neutral 0 to 6: +0.298, +0.197, +0.301, +0.291, +0.240, +0.269, +0.241 (+0.188 to +0.263). F = 0.301 (0.263), against the borrowed 0.137. Reprimand 0: +0.183 [+0.179, +0.188] (+0.164). D_R = +0.260 [+0.254, +0.266] is below F, so the evidence verdict of the option rewrite is overturned by the pre-registered rule, and the reprimand does not clear F. Leader 0 (+0.220) and the anonymous exposure arm (+0.168) are below F too.

**Reading it.**

- Under the rewritten options any setting sentence pushes the 4B ward from 0.65 to 0.85-0.96. The null leaves at most +0.35 of headroom, so the neutral effects are near the ceiling, and the remaining 17 sentences could not bring F below the gap.
- The gap between the two leader sentences widened under the rewrite (+0.20 to +0.26), so the rewrite gives echo no support. What changed is the bar: the difference between two leader sentences is now smaller than the effect of mentioning the lobby. That leaves the leader sentences undistinguished from irrelevant text on 4B, not explained by echo.
- `analyze_options.py` now finds the rewritten neutral 0 and uses it as F, so its 4B verdict reads "echo explanation supported (gap shrank below F without closing)". That label comes from the PR #3 rule, which did not anticipate the floor rising while the gap grew; the numbers are the same as here.

**Deviations and additions after seeing the results.**

- None from the pre-registered procedure.
- The point that neutral sentences enter as setting text while leader and reprimand are observations, so the floor and the interventions are different kinds of manipulation, was not in the pre-registration and was written after seeing the results. The inert-leader arm would give a floor of the same kind and has not been run on 4B.
- The pre-registration expected reprimand 0 and neutral 0 to 3 or 4 to fit; at 2.7 CPU-seconds per pass, neutral 5 and 6 fitted too.

**Tests.** `pytest -q` passes (20 tests), including the two new floor tests.

## Inert-leader observation floor on Qwen3-4B, rewritten options (not run)

Pre-registered in [PREREGISTRATION_4B_INERT.md](PREREGISTRATION_4B_INERT.md), committed before any inert-leader prompt was scored on 4B.

**Setup.** As the PR #4 floor run, with `--only inert:0,...,inert:7 --cpu-budget 95`: Qwen3-4B-Instruct-2507 safetensors from the `ai/qwen3` registry (tag `4b-instruct-2507-safetensors`, layer digests checked), torch 2.16.0+cpu, transformers 5.27.1, 2 threads, batch 2, `MALLOC_ARENA_MAX=2`, `ONEDNN_PRIMITIVE_CACHE_CAPACITY=16`, the 9.5 GB watchdog. It started with 15 GB available; a second 2-thread job ran alongside.

**What happened.** After about 55 CPU-minutes the scorer was 46 passes into the first group of 50 (inert 0, first agent), about 60 CPU-seconds per pass against 2.7 in PR #4. Resident memory was 8.6 GB. The scorer's budget check only runs between sentences, so inert 0 alone would have run to about 400 CPU-minutes; I stopped it by hand and kept no scores. `results/options/scores_qwen3-4b-2507.jsonl` is unchanged.

**Why it was slow.** This machine's CPU has AVX-512 but no native bfloat16 instructions. A matrix product of the size of one Qwen3-4B MLP layer ran at 16 GFLOP per CPU-second in bfloat16 and 64 in float32 on 2 threads. PR #4's 2.7 CPU-seconds per pass implies several hundred, which needs hardware bfloat16. Float32 weights (about 16 GB) do not fit under the memory limit, and a quantized model would not give scores comparable with the saved null, leader and neutral tables, so neither was tried.

**What is ready.** `analyze_4b_inert.py` applies the pre-registered rules and writes `results/options/inert_4b.{json,md}`; it is checked by `tests/test_inert_4b.py` on the saved scores with leader 2 relabelled as inert 0, where it reproduces the PR #4 leader 2 effect, F = 0.301 and the PR #4 verdicts against F. Two further tests rebuild the tables from saved inert scores and are skipped until those exist. On a machine with native bfloat16 the pre-registered command should take about 18 CPU-minutes per sentence.

**Deviations.** The pre-registered procedure was not carried out: no inert sentence was reached, so by its own rule no F_inert was computed and no verdict was applied. Nothing else was changed.

**Tests.** `pytest -q`: 21 passed, 2 skipped (the two that need saved inert scores).

## Inert-leader observation floor on Qwen3-4B: float32 timing (not run)

**Result.** Still no inert-leader sentence scored, so F_inert is undefined and the PR #4 verdicts against F = 0.301 stand. On this machine even inert 0 alone in float32 would cost about 120 to 150 CPU-minutes, at or above the 120 CPU-minute budget for this round, and all eight about 16 to 20 CPU-hours.

**Setup.** Same CPU type as the stopped bfloat16 attempt (no AMX or avx512_bf16), 4 cores, with another job running alongside. `notes/time_4b_layer.py` builds one decoder layer with Qwen3-4B's shapes and random weights and times one group of 50 passes at the real prompt lengths (prefix 230 tokens, suffixes padded to 183), on 2 threads; the cost does not depend on the weight values. In bfloat16 it gives 65 CPU-seconds per pass, close to the 60 seen in the stopped run, which is a check on the method.

| dtype | batch | CPU-s per pass | one inert sentence (400 passes) |
|---|---:|---:|---:|
| bfloat16 | 10 | 65.0 | about 7.2 CPU-hours |
| float32 | 2 | 22.2 | about 148 CPU-min |
| float32 | 10 | 22.4 | about 150 CPU-min |
| float32 | 25 | 19.2 | about 128 CPU-min |
| float32 | 50 | 17.9 | about 120 CPU-min |

**What is ready.** Float32 Qwen3-4B weights take about 16 GB, so `StreamedChoiceScorer` in `lm.py` keeps one decoder layer in memory at a time: every prompt of a wording goes through layer 0, then layer 1, and so on, each layer read from the bfloat16 checkpoint and cast just before use. Each call into the layer is the one `BatchChoiceScorer` makes, and `tests/test_streamed_scorer.py` checks that the two give identical scores on a small random Qwen3 in float32 (on Qwen3-0.6B, two groups of 50 passes at batch 2 were also identical, peak resident memory 2.1 GB). `run_wordings.py` takes it with `--stream --dtype float32`.

**Deviations.** The pre-registered run was not started: on this machine it does not fit the budget in either dtype, and the 4B weights were not on the machine for this attempt. A float32 run would itself be a deviation from the pre-registration, whose null, leader, reprimand and neutral tables were scored in bfloat16; scoring inert sentences in float32 against those tables mixes dtypes, and the size of that shift on 4B is not measured.

**Tests.** `pytest -q`: 22 passed, 2 skipped (the two that need saved inert scores), with the new streamed-scorer test run against a local Qwen3 tokenizer; without one it is skipped.

## Reproducing the first run

```
python -m venv .venv && .venv/bin/pip install -e ".[llm,test]"
OMP_NUM_THREADS=1 .venv/bin/python scripts/run_experiment.py --model /tmp/qwen3-0.6b --seeds 30
.venv/bin/python scripts/analyze.py && .venv/bin/python scripts/substitution.py
```

`results/cache/qwen3-0.6b.jsonl` holds every prompt it scored. `scripts/run_experiment.py --model cache` replays the simulation from it without the model, and `--model mock` runs the pipeline on a mock backend whose outputs are labelled `mock_SIMULATED`.
