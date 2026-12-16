# When an AI scribe arrives on a ward, what decides whether clinicians keep reading its notes?

Ambient AI scribes draft the clinical note; the clinician signs it. Whether a ward ends up reading those drafts before signing, or signing them unread, is unlikely to be settled by a policy document. It will mostly be settled the way ward habits usually are: people watch what colleagues do, notice who gets told off, and work out what is done here. That makes it a question about norms, and a good test case for a broader one: can we build computational models of how norms shift when a new AI technology arrives that are detailed enough to say something useful, and honest about where their answers come from?

This repo is a first attempt with generative agents in the Concordia style. Eight simulated hospitalists, each a Concordia entity driven by a small local language model, decide every shift whether to read the scribe's drafts. They are not given utilities. They see a ward description, a persona, and their last three observations of colleagues, and the language model answers what a person like them would do there. I then intervene on the ward and measure where the population ends up.

The short version of what came out: the agents respond strongly to what they see colleagues do, the ward drifts to a mostly-checking state under every condition, and an irrelevant sentence about parking moved the outcome as much as the best intervention did. That last result is the most useful one here, because it says how much of any effect in a model like this could be prompt sensitivity rather than social dynamics.

## Background

Concordia (Vezhnevets et al., 2023, [arXiv:2312.03664](https://arxiv.org/abs/2312.03664)) builds agents from components that write natural-language state into a prompt, plus an associative memory, and has them act by asking a language model what this person would do in this situation. The paper is explicit that there is no utility function underneath; action follows a logic of appropriateness (March and Olsen's three questions: what kind of situation is this, what kind of person am I, what does a person such as I do in a situation such as this). A game master turns intended actions into events and observations. The later engine paper (Vezhnevets et al., 2025, [arXiv:2507.08892](https://arxiv.org/abs/2507.08892)) recasts this as an entity-component system in which every entity has one acting component and any number of context components; that is the API I used (`gdm-concordia` 2.4.0 from PyPI).

The theory of appropriateness (Leibo et al., 2024, [arXiv:2412.19010](https://arxiv.org/abs/2412.19010)) supplies the account of norms behind this. Appropriateness is context dependent and largely automatic; people produce it by something like predictive pattern completion over their social context. Sanctions are "utterances or actions that convey social approval or disapproval", and norms are, roughly, conventional patterns of sanctioning. Norms can tip, and can stay entrenched when they no longer serve anyone.

Two recent Concordia studies shaped the design. Cross, Haber and Yamins (CogSci 2025, ["Validating generative agent-based models of social norm enforcement"](https://escholarship.org/content/qt6dg1f4s7/qt6dg1f4s7.pdf)) first check which agent components are needed to reproduce known human results on third-party punishment and gossip, and only then make new predictions (for example, that anonymous punishment drops but does not vanish). Cross et al. (CogSci 2026, ["A generative model of conspicuous consumption and status signaling"](https://escholarship.org/content/qt5pw217p8/qt5pw217p8.pdf), also [arXiv:2603.13220](https://arxiv.org/abs/2603.13220)) manipulate social visibility directly and find it pushes Concordia agents toward status goods, including invented ones, which is the closest precedent for treating "a tool that makes behaviour visible" as an intervention. Köster et al. (PNAS 2022, ["Spurious normativity enhances learning of compliance and enforcement behavior in artificial agents"](https://pmc.ncbi.nlm.nih.gov/articles/PMC8784148)) is the reinforcement-learning counterpart on how sanctioning sustains norms; I cite it for context and have read only its abstract.

What I read: the Concordia 2023 paper and the theory of appropriateness paper through their arXiv HTML versions (both long; for the latter I concentrated on the definitions of appropriateness, sanctions and norms and on the computational-model section, and have not read every section closely); the 2025 engine paper and both CogSci papers through their PDFs; the Concordia 2.4.0 source for the components I used. The Köster et al. paper I know from its abstract only.

## Question and design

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

## Results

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

## What this can and cannot tell us about real wards

It cannot tell us what clinicians will do. Nothing here is calibrated against ward data; the personas are a paragraph each; the observation rates, error rate and the leader's visibility are numbers I chose; and the agents are a 0.6B model whose sense of hospital life is thin. The finding that wards drift toward checking is a property of this model's prior given my setting text, and the placebo result shows that prior is fragile.

What it can do is show which questions a model like this can answer and what it takes to trust the answer. Three things seem to carry over to larger models and thicker simulations. First, the micro-level response function (how a single agent's choice depends on what it remembers) can be read off directly and predicts the population outcome well through a mean-field map; that is a cheap, checkable summary that any intervention result should be compared against. Second, interventions delivered as text and interventions delivered as structure need to be separated, and a placebo of similar length is the minimum control; here the structural part of visibility was small and the text part was zero, while an irrelevant text change was large. Third, a sanction is not automatically a strong signal to a language-model agent, and how it competes for limited memory matters.

If I had to say one thing to someone deciding ward policy based on this repo, it would be: nothing yet, except that a simulation claiming a scribe feature will create or destroy a checking norm should be asked for its placebo condition.

## Deviations and things to know

- Model choice was made after the 9-prompt probe in `notes/model-choice-probe.txt` (disclosed in the pre-registration). Qwen3-1.7B was non-monotone and near ceiling on the same probe; I did not run the experiment on it.
- To save time the scorer reuses the transformer's key-value cache for the prompt text before the observations. In bf16 this differs from a full forward pass by up to about 0.04 in probability on the prompts I checked. Every prompt was scored once, the same way, so this adds noise but no bias between conditions.
- The mean-field fixed-point and matched-substitution analyses were added after seeing the results; they were not pre-registered. The CIs in the substitution analysis are over prompt pairs that share agents, so they are descriptive.
- Concordia's `ObservationToMemory` component adds an empty labelled line to the prompt; this is also true of Concordia's own minimal prefab and I left it.
- Each agent does not remember its own past choices, so there is no habit in the model. This is the largest simplification after the scripted game master, and it probably makes the dynamics more conformist than they would otherwise be.

## Reproduce

```
python -m venv .venv && .venv/bin/pip install -e ".[llm,test]"
.venv/bin/python -m pytest -q                                   # 10 tests; all but the replay test use the MOCK / SIMULATED backend
# Qwen3-0.6B safetensors (not in the repo) in /tmp/qwen3-0.6b, e.g. pulled from the ai/qwen3:0.6b-safetensors OCI artifact on Docker Hub
OMP_NUM_THREADS=1 .venv/bin/python scripts/run_experiment.py --model /tmp/qwen3-0.6b --seeds 30
.venv/bin/python scripts/analyze.py && .venv/bin/python scripts/substitution.py
```

`results/cache/qwen3-0.6b.jsonl` holds every scored prompt with its probabilities. `scripts/run_experiment.py --model cache` replays the whole simulation from it without the model and reproduces the saved episodes exactly (one of the tests checks this for a sanction run). `scripts/run_experiment.py --model mock` runs the whole pipeline on the mock backend; its outputs are labelled `mock_SIMULATED`.

## Next steps

See [PROPOSAL.md](PROPOSAL.md): a larger model, habit and logic-of-appropriateness components, paraphrase robustness, a language-model game master that narrates shifts so sanctions are things people say, and a comparison against what is known about clinicians' review of AI-drafted notes.
