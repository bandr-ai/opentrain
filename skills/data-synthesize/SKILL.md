---
name: data/synthesize
description: Build training data with a teacher model for any task (chat, extraction, reasoning, tool calls, writing, a language, a domain), when public and the person's own data are thin, messy or shaped wrong. Find the current methods for this kind of task, write them as instructions for `data generate`, check small batches, and keep what a measurement says is better. No fixed recipe.
---

# data/synthesize

Synthetic data is how most of a post-training gain is made today, and the methods move fast. This is a way of
working, not a recipe: what to generate is decided for this task, from what you read now and what you measure.

## 1. Know what the student must learn

From the goal and the real inputs (`data sample`, the person's files): what the model receives, what a good
answer looks like, and how it is checked (the grader). Score the base model on a few dozen training rows
(`eval dataset split=train`) and read its failures: they say what the data has to teach, which often is not what
the task's name suggests (a format, a length, a refusal, a domain fact, a step it skips).

## 2. Find the methods for this kind of task

`research search` for how data is built for tasks like this one, recent first, and open what you find (method and
ablations, not the abstract). Families to know, never to apply by rote:

- **Answers from a stronger teacher** on real prompts (distillation). The style matters as much as the teacher:
  answers the student can learn (length, structure, reasoning shown or not) can beat "better" answers it cannot.
- **New prompts from seeds**: personas, topics, documents, the person's real inputs, a taxonomy of the task;
  evolving prompts harder or broader; self-instruct from a few examples.
- **Aimed at failures**: generate where the student fails (the failures from step 1), not uniformly.
- **The student's own answers, filtered** by the grader or a judge (rejection sampling), when it already gets
  some right.
- **Checked data**: a verifier, tests, a judge or a teacher's agreement filters what is kept.
- Whatever the current papers for this task do that none of the above say.

Keep real data in the mix when there is any: pure synthetic data drifts from the real inputs.

## 3. Generate small, look, then scale

`data generate` runs a method: `instruction` is the method in words (who the teacher is, what to vary, what to
avoid, the output form), `seeds` or `source` examples give the spread, `mode answers` re-answers existing prompts
in a style. Start with a batch of 20 to 50, `data show` it, and read it as the student would see it: real inputs?
varied? right answers? not copied from the examples? Fix the instruction and go again. A teacher on
`claude-code/*` costs nothing but the person's plan limits; an API teacher is a priced plan step.

Write evaluation rows from material you will not generate from, before generating (see `data/tasks`), and never
show a teacher a held-out row.

## 4. Compare options when there is time, else pick

When two or three methods or styles are plausible and the time allows, build each into its own dataset
(`into=<name>-<option>`), train a short, cheap run on each with the same settings, and score them on the same
training-split dev rows; keep the winner and say the numbers. When time is short, pick the one the evidence
favours, say why, and move on. Either way, record what you tried in the recipe (`recipe set`), so the next run
starts from it.

## 5. Build the training set

The data recipe filters what goes in (`recipe set` `data.recipe`): dedup, near_dedup:0.9 for generated
rows, decontaminate always, grader or teacher to keep only rows that pass the check. `run dataset` says what
each filter dropped; a filter that drops most rows is a finding about the generator, not the filter.
