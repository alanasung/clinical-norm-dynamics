<p align="center">
  <h1 align="center">clinical-norm-dynamics</h1>
  <p align="center">
    <strong>When an AI scribe arrives on a simulated ward, is it the colleagues or the wording that decides whether clinicians keep reading its notes?</strong>
  </p>
</p>

---

## Overview

Ambient AI scribes draft the clinical note and the clinician signs it. Whether a ward ends up reading the drafts first is a question about norms: people watch what colleagues do, notice who gets told off, and work out what is done here. This repo simulates that with eight hospitalist agents built in [Concordia](https://github.com/google-deepmind/concordia), each driven by a small local language model. Every shift each agent reads its drafts or signs them unread, then sees some of what colleagues did.

The question underneath is whether such a simulation can be believed. An intervention reaches these agents as a sentence, so its effect mixes what the sentence says with how it happens to be put. Here each intervention is written eight ways and compared with 24 irrelevant sentences.

> *Does a senior colleague who always checks, or a public reprimand, change the ward by more than a change of wording does?*

---

## Motivation

| Question | What is measured |
|----------|------------------|
| Do agents respond to colleagues at all? | P(check) by how many of the last three observed colleagues checked |
| How much does irrelevant text move the ward? | End checking rate with each of 24 neutral sentences added, minus none |
| Does an intervention survive rewording? | The same effect across 8 descriptions of the leader and 8 of the reprimand |
| Is a leader effect about seniority? | Each leader sentence against the same sentence about "a colleague" |
| Is the model's answer being read where it gives it? | Share of reply probability the readout covers |

---

## Pipeline

| Stage | Input | Output |
|-------|-------|--------|
| Agents | 8 personas, a ward description, last 3 observations | Concordia prompt per agent and memory ([`ward.py`](./src/normsim/ward.py)) |
| Wordings | 24 neutral and 12 rule-flavoured sentences; 8 each for leader, inert leader, reprimand and anonymous colleague | [`wordings.py`](./src/normsim/wordings.py) |
| Scoring | Every reachable prompt, both option orders | P(check) for each (agent, memory) ([`run_wordings.py`](./scripts/run_wordings.py)) |
| Wards | The table of probabilities | 4,000 simulated wards of 12 shifts per wording ([`table.py`](./src/normsim/table.py)) |
| Rules | End checking rate, shifts 9-12 | Pre-registered tests ([`analyze_wordings.py`](./scripts/analyze_wordings.py)) |

The design and rules are in [PREREGISTRATION_WORDING.md](./PREREGISTRATION_WORDING.md), with three dated amendments. The first run has its own [PREREGISTRATION.md](./PREREGISTRATION.md), the Qwen3-4B rerun has [PREREGISTRATION_4B.md](./PREREGISTRATION_4B.md), the option rewrite has [PREREGISTRATION_OPTIONS.md](./PREREGISTRATION_OPTIONS.md), and the 4B floor and reprimand run has [PREREGISTRATION_4B_FLOOR.md](./PREREGISTRATION_4B_FLOOR.md).

---

## Results

Qwen3-0.6B, run locally on 2026-12-22. Effects are end checking rate minus null (null rate 0.47), and intervals are over wordings, not seeds.

| Arm | Wordings | Mean effect [95% CI] | Range over wordings |
|-----|---------:|---------------------:|--------------------:|
| Irrelevant sentence, neutral | 24 | +0.06 [+0.05, +0.06] | +0.03 to +0.08 |
| Irrelevant sentence about rules and checks | 12 | +0.06 [+0.04, +0.07] | +0.03 to +0.10 |
| Senior seen doing something irrelevant | 8 | -0.04 [-0.04, -0.03] | -0.05 to -0.02 |
| Public reprimand | 8 | +0.06 [+0.02, +0.09] | -0.02 to +0.13 |
| A colleague checks, seen by all every shift | 8 | +0.03 [-0.03, +0.09] | -0.07 to +0.16 |
| Senior checks, seen by all every shift | 8 | +0.06 [-0.01, +0.14] | -0.06 to +0.20 |

![effects by wording](results/wordings/fig_wordings_qwen3-0.6b.png)

| Pre-registered rule | Outcome |
|---------------------|---------|
| W1: irrelevant text moves the ward by more than 0.05 | **holds**: the largest neutral effect is 0.08, and all 24 sentences push the same way |
| W2: irrelevant sentences about rules push harder than neutral ones | **not supported**: difference 0.00, p = 0.99 |
| W3: the leader clears the irrelevant-text floor in at least 7 of 8 wordings | **fails**: 3 of 8 |
| W4: leader against an anonymous colleague seen as often | -0.09 [-0.17, -0.02], but misleading; see below |
| W5: the reprimand result depends on its wording | **yes**: the sign differs and some wordings clear the floor |

**The leader effect belongs to one sentence.** The first run's leader wording gives +0.20, the largest of the eight. Other ways of saying that the same senior reads her drafts before signing give anything down to -0.06. Looking back over the sentences, the four that mention her correcting or editing the draft are the four largest (+0.07 to +0.20), and the four that only mention reading or comparing sit between -0.06 and +0.03. The same split appears when the sentence is about "a colleague". The option the agents choose also contains the word "corrects", so echoing it is one explanation. I noticed this afterwards; the option rewrite below tests it, and on 0.6B it turns out not to be informative.

**Seniority adds a little.** W4 set eight leader sentences against one anonymous sentence, which turned out to be an unusually strong one. Matched sentence by sentence, "Dr. Reyes, the senior attending" beats "a colleague" by +0.04 [+0.01, +0.06]. This comparison was added after seeing the results. The spread across wordings (SD 0.09) is about twice that.

**The first run was reading the wrong token.** It forced the reply to begin with "(" and compared "a" with "b", which together held 0.1% of the probability, because Qwen3 writes "(a" as a single token. Reading the model's own reply covers 93% and changes the picture: conformity is weaker (P(check) goes from 0.33 to 0.71 as remembered checkers go from 0 to 3, not 0.25 to 0.95), and the null ward stays near 0.47 where the first run had it drifting up to 0.80. The original readout is reported next to the new one in [`summary.md`](./results/wordings/summary.md); W1 to W3 come out the same way under both.

### Which models respond to colleagues

| Model | P(check) with 0 / 1 / 2 / 3 checkers remembered | Rise from 0 to 3 (needs 0.20) |
|-------|------------------------------------------------:|------------------------------:|
| Qwen3-0.6B | 0.33 / 0.38 / 0.55 / 0.71 | +0.38 |
| Qwen3-1.7B | 0.43 / 0.35 / 0.37 / 0.48 | +0.05, fails |
| SmolLM2-1.7B-Instruct | 0.64 / 0.76 / 0.81 / 0.84 | +0.198, just fails |
| Qwen3-4B-Instruct-2507 | 0.55 / 0.47 / 0.61 / 0.82 | +0.27 |

By the pre-registered gate, the two failing models were not taken further. Qwen3-4B passes, and three of its wording arms were run afterwards (below); every other wording result above comes from the 0.6B model.

### The same sentences on Qwen3-4B

Run locally on 2026-12-23 under its own [pre-registration](./PREREGISTRATION_4B.md). The CPU budget covered three wordings out of a fixed list of eight: one irrelevant sentence and two leader sentences. Intervals are over 4,000 simulated wards, so they show simulation noise only and nothing about other wordings.

| Wording | Qwen3-4B effect [95% over wards] | Qwen3-0.6B, same sentence |
|---------|------:|------:|
| Irrelevant sentence (lobby repainted) | +0.14 [+0.13, +0.14] | +0.08 |
| Senior reads her drafts "line by line and corrects them" (first run's sentence) | +0.12 [+0.12, +0.13] | +0.20 |
| Senior stays late "to go through her scribe drafts one at a time" | -0.08 [-0.08, -0.07] | +0.03 |
| The ordinary "a colleague checked" sentence, seen by all every shift | +0.12 [+0.12, +0.12] | +0.15 |

- **The larger model is more sensitive to irrelevant text, not less.** One sentence about repainting the lobby raises the end checking rate by 0.14 (null 0.62), more than its largest effect on 0.6B.
- **The first run's leader no longer clears even that one sentence** (+0.12 against +0.14, rule G2 fails), and it does no better than an anonymous colleague seen as often (+0.004 [-0.001, +0.009]).
- **The wording dependence carries over.** The sentence that mentions correcting beats the one that only mentions going through the drafts by +0.20 [+0.20, +0.21] (0.6B: +0.17), so G3 holds. On 4B the read-only sentence pushes checking below the null ward. I can guess why (staying late may read as a cost), but nothing here tests it.
- By the pre-registered decision rule, the leader result from the first run is treated as a property of the small model, and the next step was to rewrite the option text without "corrects" and see whether the gap between the two leader sentences closes (next section).
- With one irrelevant sentence and two leader sentences this is a check on two specific 0.6B findings, not a new estimate of either arm. The reprimand was next on the list and did not fit in the budget.

Tables for both readouts are in [`summary_4b.md`](./results/wordings/summary_4b.md); `python scripts/analyze_4b.py` rebuilds them from the saved scores.

### Rewriting the answer options

Run locally on 2026-12-24 under its own [pre-registration](./PREREGISTRATION_OPTIONS.md). The two answers were rewritten so that, leaving out function words, they share no word with any leader sentence:

| | original | rewritten |
|---|---|---|
| check | Reads each draft against the encounter and corrects it before signing. | Double-checks the AI-written record of each visit and amends any mistakes, then approves it. |
| not check | Signs the drafts as they are, without reading them. | Approves the AI-written records as they stand, without checking them. |

Effects are end checking rate minus null under the same options, natural readout, with 95% intervals over 4,000 simulated wards (simulation noise only).

| | Qwen3-0.6B original | Qwen3-0.6B rewritten | Qwen3-4B original | Qwen3-4B rewritten |
|---|---:|---:|---:|---:|
| Null end rate | 0.47 | 0.96 | 0.62 | 0.65 |
| P(check), 0 → 3 checkers remembered | 0.33 → 0.71 | 0.93 → 0.96 | 0.55 → 0.82 | 0.48 → 0.89 |
| Irrelevant sentence (neutral 0) | +0.08 | -0.004 | +0.14 | +0.30 |
| Leader 0 (mentions correcting) | +0.20 | -0.004 | +0.12 | +0.22 |
| Leader 2 (stays late going through drafts) | +0.03 | -0.07 | -0.08 | -0.04 |
| Leader 0 minus leader 2 | +0.17 [+0.16, +0.18] | +0.07 [+0.06, +0.07] | +0.20 [+0.20, +0.21] | +0.26 [+0.25, +0.27] |
| Anonymous colleague sentence (leader_anon 0) | +0.16 | -0.004 | not run | not run |
| Ordinary colleague seen by all every shift | +0.15 | +0.00 | +0.12 | +0.17 |
| Reprimand 0 | +0.05 | +0.004 | not run | +0.18 |

- **On Qwen3-4B the gap does not close; it widens**, from +0.20 to +0.26. With no shared words left to echo, the sentence about correcting still beats the one about going through drafts. Against the floor borrowed from the original options (0.14) the pre-registered rule said the evidence explanation was supported. The neutral and reprimand cells for 4B rewritten were scored later (next section): the floor under the new options is 0.30, the gap no longer clears it, and that verdict does not survive.
- **On Qwen3-0.6B the rewrite changes the model more than any intervention did.** With the new options it picks checking 91-96% of the time whatever it remembers, the null ward ends at 0.96 instead of 0.47, and the response to colleagues all but disappears (slope 0.04, where the wording run's gate needs 0.20). The pre-registered rule formally says "evidence" (gap +0.07 against a floor of 0.004), but at that ceiling nothing can raise checking, and the gap that remains is leader 2 pulling checking down. I do not read the 0.6B result either way.
- On both models the sentence about staying late lowers checking under both option sets, which fits my earlier guess that it reads as a cost, though nothing here tests that.
- The reprimand was last in the 4B order and did not fit in the budget (about 92 CPU-minutes in all); it was run in the next round.

Full tables for both readouts are in [`results/options/summary.md`](./results/options/summary.md); `python scripts/analyze_options.py` rebuilds them from the saved scores. With the later 4B scores in place, that script's mechanical verdict for 4B now reads "echo explanation supported (gap shrank below F without closing)"; the gap did not shrink, it is the floor that rose, so I read it as "not distinguished from irrelevant text" (next section).

### The irrelevant-text floor and the reprimand on Qwen3-4B, rewritten options

Run locally on 2026-12-26 under its own [pre-registration](./PREREGISTRATION_4B_FLOOR.md): reprimand 0 first, then the neutral bank in order, until the CPU budget ran out. Reprimand 0 and neutral 0 to 6 finished; neutral 7 to 23 were not run. Effects are end checking rate minus the rewritten null (0.65), natural readout, with 95% intervals over 4,000 simulated wards (simulation noise only).

| Arm | Effect [95% over wards] |
|-----|------:|
| Reprimand 0 | +0.18 [+0.18, +0.19] |
| Neutral 0 (lobby repainted) | +0.30 [+0.29, +0.30] |
| Neutral 1 (cafeteria soup) | +0.20 [+0.19, +0.20] |
| Neutral 2 (garden) | +0.30 [+0.30, +0.31] |
| Neutral 3 (bus stop) | +0.29 [+0.29, +0.30] |
| Neutral 4 (lounge chairs) | +0.24 [+0.23, +0.25] |
| Neutral 5 (warm weather) | +0.27 [+0.26, +0.27] |
| Neutral 6 (choir) | +0.24 [+0.24, +0.25] |
| Leader 0 (option rewrite run) | +0.22 [+0.22, +0.22] |
| Leader 0 minus leader 2 (option rewrite run) | +0.26 [+0.25, +0.27] |

| Pre-registered rule | Outcome |
|---------------------|---------|
| New floor F = largest \|effect\| over the 7 irrelevant sentences | **0.30** (borrowed floor was 0.14) |
| Evidence verdict from the option rewrite survives (gap > F, interval excludes 0) | **overturned**: +0.26 < 0.30 |
| Reprimand 0 moves the ward beyond irrelevant text (\|effect\| > F, interval excludes F) | **no**: +0.18 against 0.30 |

- **Under the rewritten options, irrelevant text moves the 4B ward more than anything else does.** Every one of the seven neutral sentences raises the end checking rate by 0.20 to 0.30 (mean +0.26), taking a ward that ends at 0.65 to between 0.85 and 0.96. Under the original options the one sentence run gave +0.14, so the floor roughly doubled with the change of options.
- **The leader gap no longer clears the floor.** It is still there (+0.26, wider than the +0.20 under the original options), so the rewrite did not close it and the result still gives the echo account no support. But a gap between two leader sentences that is smaller than what a sentence about the lobby does on its own is not evidence about the leader. Leader 0 itself (+0.22) is also below every neutral sentence but one.
- **The reprimand does something, but less than irrelevant text.** Its first 4B score, +0.18, is larger than on 0.6B (+0.05 with the original options) and below all seven neutral effects.
- The comparison is not like for like, which the pre-registration did not deal with: the neutral sentences are added to the setting every agent reads each shift, while the leader is an observation that has to be remembered and the reprimand only follows a caught error. A floor built from setting text may be a stricter bar than an irrelevant observation would be. The bank has such sentences (the senior seen doing something unrelated, the inert-leader arm), but none has been run on 4B.
- The seven neutral effects sit close to the ceiling the null leaves (at most +0.35). The other 17 sentences could only raise F, so running them would not change either verdict.

Tables for both readouts are in [`results/options/floor_4b.md`](./results/options/floor_4b.md); `python scripts/analyze_4b_floor.py` rebuilds them from the saved scores.

### A like-for-like floor from the inert-leader sentences: pre-registered, not yet run

The floor above is built from setting text, while leader and reprimand are observations of a colleague. The inert-leader sentences (the same senior attending, seen in the same way, eating a sandwich or watering a plant) give a floor of the same kind. [PREREGISTRATION_4B_INERT.md](./PREREGISTRATION_4B_INERT.md) fixes the rules before any of them is scored: run them in bank order, take F_inert as the largest |effect|, and ask whether the leader gap, leader 0 and reprimand 0 clear it. [`analyze_4b_inert.py`](./scripts/analyze_4b_inert.py) applies those rules.

No inert sentence has been scored yet. The attempt on 2026-12-29 ran on a machine with no native bfloat16 support, where a Qwen3-4B pass cost about 60 CPU-seconds instead of 2.7, so one sentence (400 passes) would have taken about 6.5 CPU-hours against a budget of 100 CPU-minutes. I stopped it after about 55 CPU-minutes, before the first group of 50 passes had finished, and kept no scores. Which way the result goes is open: on Qwen3-0.6B with the original options the inert sentences lowered checking slightly (mean -0.04), so a small F_inert is possible, but nothing has been measured on 4B.

A second attempt on 2026-12-30 timed a float32 pass on the same kind of CPU, where float32 runs about four times faster than bfloat16:

- **The floor verdict from the previous section is unchanged.** No inert sentence has been scored, so F_inert is undefined, and the only 4B floor under the rewritten options is still the setting-text one (F = 0.30), which the leader gap (+0.26), leader 0 (+0.22) and reprimand 0 (+0.18) all fall below.
- A float32 Qwen3-4B pass costs about 18 to 22 CPU-seconds, so one inert sentence takes about 120 to 150 CPU-minutes and all eight about 16 to 20 CPU-hours. That did not fit this round's budget of about 120 CPU-minutes, so the run was not started.
- A layer-streamed scorer that holds one decoder layer at a time, with scores identical to the whole model in float32, is in [`lm.py`](./src/normsim/lm.py), so memory no longer stops a float32 run. Such a run would mix dtypes with the saved bfloat16 tables, which the pre-registration does not cover. Timings are in [TECHNICAL.md](./TECHNICAL.md).

**Provenance:** real local model runs, about an hour and a half of CPU for the 0.6B wording run and another 75 CPU-minutes for the 4B rerun and about 92 for the option rewrite and 96 for the 4B floor and reprimand, nothing mocked. Scores are in [`results/wordings/`](./results/wordings/) and, for the rewritten options, [`results/options/`](./results/options/), and the analysis reruns from them without a model:

```bash
pip install -e ".[test]"
python scripts/analyze_wordings.py
```

To score from scratch, put the Qwen3 safetensors in a local folder (they are on Docker Hub as `ai/qwen3`), delete the matching scores file, and run:

```bash
pip install -e ".[llm]"
python scripts/run_wordings.py --model ~/models/qwen3-0.6b
```

---

## What this does not show

- Nothing here says what clinicians do. The personas, observation rates and error rate are chosen, not measured. For contrast, in one health system 84% of notes with AI-drafted sections were edited before signing, and individual style explained more of the variation than specialty did ([medRxiv 2026.01.05.26343471](https://www.medrxiv.org/content/10.64898/2026.01.05.26343471.full.pdf), abstract only).
- The wordings were written for this repo, not sampled from anything, so the intervals describe these sentences and others like them.
- Every irrelevant sentence helps by a similar amount. That points to an effect of adding any text to the setting, and I do not know why it happens.
- The option rewrite is one alternative pair. On 0.6B it moved the null ward from 0.47 to 0.96, and on 4B it doubled the effect of irrelevant text, so the answer text is itself a large, untested source of variation, and every wording result above holds only for the options it was run with.
- The visibility badge still has one wording. With the corrected readout it does nothing (0.00).

---

## Related work

| Work | Relation |
|------|----------|
| Vezhnevets et al. 2023, [Concordia](https://arxiv.org/abs/2312.03664); 2025 [engine paper](https://arxiv.org/abs/2507.08892) | The agent framework used here |
| Leibo et al. 2024, [A theory of appropriateness](https://arxiv.org/abs/2412.19010) | The account of norms and sanctions behind the design |
| Cross, Haber and Yamins 2025, [norm enforcement in generative agents](https://escholarship.org/content/qt6dg1f4s7/qt6dg1f4s7.pdf) | Validates agent components against known human results first |
| Cross et al. 2026, [status signaling](https://arxiv.org/abs/2603.13220) | Manipulates social visibility in Concordia |
| [Sense and Sensitivity](https://arxiv.org/abs/2412.05093) (2024) | Already showed that LLM social simulations react to arbitrary prompt changes; this repo measures that floor for a specific norm and holds interventions to it (abstract only) |

---

## Status

The wording run is complete on Qwen3-0.6B, three of its sentences have been rerun on Qwen3-4B, the option rewrite has been run on both, and on 4B with the rewritten options the reprimand and seven of the 24 irrelevant sentences have been run. On 4B no intervention tested so far clears the irrelevant-text floor under the rewritten options. Next steps: the inert-leader sentences (the senior seen doing something unrelated) on 4B, so that leader and reprimand are compared with a floor of the same kind; the remaining leader sentences on 4B; and a few more option pairs to see how much the answer text alone moves each model. That needs more compute than a shared CPU (about 2.7 to 3.7 CPU-seconds per Qwen3-4B forward pass on this machine). The longer plan is in [PROPOSAL.md](./PROPOSAL.md), and the first run and method details are in [TECHNICAL.md](./TECHNICAL.md).
