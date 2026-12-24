# Next steps: from a 0.6B pilot to a norm model someone could argue with

The pilot in this repo is a working pipeline (Concordia agents, a scripted ward, a local model, seeds, controls) and one set of results that mostly tells me where the model's answers come from. The plan below is ten weeks of work aimed at the question I actually care about: when an AI tool changes what clinicians can see of each other, does the ward settle on checking the tool's output, and can a generative-agent model give an answer that is more than the language model's prior about good clinicians?

The organising rule, taken from the validation section of Vezhnevets et al. (2023): every result has to beat a deflationary explanation that I state in advance, and each phase ends in a decision about which explanation survived.

## Weeks 1-2: make the agents worth simulating

- Swap Qwen3-0.6B for a model large enough that persona text matters (a Gemma-class model at 9B-27B on a GPU, which is what the recent Concordia papers use). Re-run the 9-prompt probe and the full response-function table on it.
- Add the components the pilot left out: the agent's memory of its own past choices (habit), and the three logic-of-appropriateness questions as `QuestionOfRecentMemories` components so the agent writes down "what kind of situation is this" before choosing. Measure how much each changes the response function.
- Robustness to wording: the wording run did this for the interventions and an irrelevant-text floor on Qwen3-0.6B, and the leader effect did not survive it. Repeat it on the larger model, and add paraphrases of the setting and the options, which still have one wording each. Test whether the leader sentences work by echoing "corrects" from the option.
- Decision point: if the paraphrase spread is as large as the intervention effects, stop adding interventions and work on measurement until it is not.

## Weeks 3-4: thick context instead of templates

- Replace templated observations with a language-model game master that narrates the shift (handover, a patient asking whether the computer wrote their note, a colleague complaining about staying late), so what an agent "sees" is a scene rather than a coded sentence. Sanctions become things people say, which is how Leibo et al. (2024) define them, rather than an event I inject.
- Keep a coded layer underneath (who checked, who saw whom) so outcomes stay measurable.
- Decision point: if thick narration washes out the observation effect seen with templates, that is a finding about the model, and I would write it up as such before going further.

## Weeks 5-6: the experiment I would want to defend

- Pre-register again, with the larger model and the narrated game master. Conditions: null, placebo text, visibility text only, visibility structural, sanction, senior checker, and the combination visibility + sanction (does making behaviour visible make sanctioning cheaper, as norm-enforcement work suggests).
- Initial conditions as a manipulated factor: seed the ward with 2, 4 or 6 habitual non-checkers to look for tipping, since the pilot's visibility result depends on where the ward starts.
- Norm measures that separate behaviour from expectation: behaviour, the agents' predicted disapproval, and whether agents themselves sanction (say something) when they see a colleague sign unread. A norm in the Leibo et al. sense needs the third.
- 50 seeds per cell; report effects with bootstrap CIs and the fraction of runs that settle.

## Weeks 7-8: contact with real wards, however thin

- The model cannot be validated against ward data I do not have, but it can be checked against things that are known. Two targets: published survey and observational work on clinician review of ambient-scribe drafts, and the broader automation-complacency literature. Write down beforehand which qualitative patterns the model should reproduce (for example, review falls off as perceived accuracy rises) and test them.
- A small pen-and-paper elicitation: describe the same ward scenarios to a few clinicians I know and ask what they would do and what they expect others to do. This is not data for inference; it is a check on whether the scenarios read as real.
- Decision point: if the model gets the direction wrong on the known patterns, the intervention results are not worth presenting to anyone deciding ward policy.

## Weeks 9-10: write-up

- A short paper or workshop submission: the model, the pre-registered experiment, what survived the deflationary checks, and an explicit section on what a stakeholder could and could not conclude. Release the code and prompt cache.

## Compute

The pilot used about 25 minutes on one CPU thread. The plan above needs a GPU: roughly 8 agents x 12 shifts x 7 conditions x 3 starting points x 50 seeds, a game-master narration per shift, and an expected cache hit rate far below the pilot's because narrated observations are not templated. Order of magnitude: one to two GPU-days with a 9B model, more with 27B.

## Risks

- The deflationary result holds at every scale: the model's prior about professional conduct decides everything. Then the useful output is the measurement method (response functions, text-vs-structure controls), not a norm prediction.
- Clinical stereotyping: language models may portray clinicians as more diligent or more cynical than they are. Persona ablations and the elicitation in weeks 7-8 are the main guard.
- Over-reading: a simulation of eight agents can show that a mechanism is possible under its assumptions, not that it happens. Every claim in the write-up has to carry its assumptions with it.
