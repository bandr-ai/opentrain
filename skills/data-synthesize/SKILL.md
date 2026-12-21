---
name: data/synthesize
description: Creating training data, for any task, when found data is thin, messy or shaped wrong. How the data is made is a choice from evidence (the recipe's data steps), not a fixed pipeline; this says what matters and the ways it can run.
---

# data/synthesize

How to make the data is a choice from evidence, like the method: how people created data for this kind of task
(`research search`, or `recipe design`, which writes it into the recipe's `data_steps` and `options` with
sources) and what you measure here. This skill is what to keep in mind while you build it. No step order is
required.

**What decides the method.** What the student fails at today (score the base on training rows and read the
failures), what the person's real inputs look like, and what the papers for this task measured. A method that
gained on another task is a lead to read, not a default.

**Where it can run.** Whatever the method needs:

- a teacher's calls on prompts or seeds: `data generate` (any `provider/model`; `claude-code/*` is free on the
  person's login), with instructions written from the method you read;
- an open model generating at volume on the person's GPUs: a script with vLLM (or the method's own code) through
  `run command`, its output imported with `data import`;
- the student's own answers kept by the grader (rejection sampling), or a published generation pipeline run as
  its repository says;
- documents or the person's material turned into tasks (`data/tasks`).

**What keeps it honest.** Evaluation rows come from material no generator sees, written before generating.
Real data stays in the mix when there is any. Read what came back before training on it. A filter that drops most
rows is a finding about the generator. When two methods are plausible and there is time, build both and let a
short run on each decide; record what was tried in the recipe (`recipe set`).
