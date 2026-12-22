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

The design and rules are in [PREREGISTRATION_WORDING.md](./PREREGISTRATION_WORDING.md), with three dated amendments. The first run has its own [PREREGISTRATION.md](./PREREGISTRATION.md).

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

**The leader effect belongs to one sentence.** The first run's leader wording gives +0.20, the largest of the eight. Other ways of saying that the same senior reads her drafts before signing give anything down to -0.06. Looking back over the sentences, the four that mention her correcting or editing the draft are the four largest (+0.07 to +0.20), and the four that only mention reading or comparing sit between -0.06 and +0.03. The same split appears when the sentence is about "a colleague". The option the agents choose also contains the word "corrects", so echoing it is one explanation. I noticed this afterwards and have not tested it.

**Seniority adds a little.** W4 set eight leader sentences against one anonymous sentence, which turned out to be an unusually strong one. Matched sentence by sentence, "Dr. Reyes, the senior attending" beats "a colleague" by +0.04 [+0.01, +0.06]. This comparison was added after seeing the results. The spread across wordings (SD 0.09) is about twice that.

**The first run was reading the wrong token.** It forced the reply to begin with "(" and compared "a" with "b", which together held 0.1% of the probability, because Qwen3 writes "(a" as a single token. Reading the model's own reply covers 93% and changes the picture: conformity is weaker (P(check) goes from 0.33 to 0.71 as remembered checkers go from 0 to 3, not 0.25 to 0.95), and the null ward stays near 0.47 where the first run had it drifting up to 0.80. The original readout is reported next to the new one in [`summary.md`](./results/wordings/summary.md); W1 to W3 come out the same way under both.

### Which models respond to colleagues

| Model | P(check) with 0 / 1 / 2 / 3 checkers remembered | Rise from 0 to 3 (needs 0.20) |
|-------|------------------------------------------------:|------------------------------:|
| Qwen3-0.6B | 0.33 / 0.38 / 0.55 / 0.71 | +0.38 |
| Qwen3-1.7B | 0.43 / 0.35 / 0.37 / 0.48 | +0.05, fails |
| SmolLM2-1.7B-Instruct | 0.64 / 0.76 / 0.81 / 0.84 | +0.198, just fails |
| Qwen3-4B-Instruct-2507 | 0.55 / 0.47 / 0.61 / 0.82 | +0.27 |

By the pre-registered gate, the two failing models were not taken further. Only the null arm of the 4B model was run, so every wording result above comes from one 0.6B model.

**Provenance:** real local model runs, about an hour and a half of CPU, nothing mocked. All scores are in [`results/wordings/`](./results/wordings/), and the analysis reruns from them without a model:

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

The wording run is complete on one small model. The obvious next step is the full set of wordings on Qwen3-4B or larger, which passes the gate but needs a GPU to be practical. The longer plan is in [PROPOSAL.md](./PROPOSAL.md), and the first run and method details are in [TECHNICAL.md](./TECHNICAL.md).
