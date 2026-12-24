---
name: data/tasks
description: Turn data the user brings into training data (traces, Q&A, documents, tables, tickets, logs), once they want to train or test on it; when they only want to understand it, data/explain. Decide what tasks it should become (SFT traces, QA, MCQ, extraction, labels, RL tasks) and build them in checked batches.
---

# data/tasks

## 1. What did they bring?

Look first (`data import` a slice, or read the file), then choose:

- **Prompts and answers already** (chat logs, traces, Q&A): import, run data/triage, train on the
  good rows as SFT traces.
- **Prompts without answers**: distil answers from a strong teacher (`data label`, proposed with
  its cost), or, when answers can be checked, keep them as RL prompts (train/env).
- **Raw material** (docs, manuals, policies, tables, tickets, code): not training data yet. Turn it
  into tasks (step 2).

Decide what the model will see at run time. If it gets the source in its prompt (a policy pasted
in, retrieved passages), put it in each row's prompt or the dataset's `system`: the task is applying
it. If it must answer without it, the task is knowing it, and an untrained model will score near
zero: say so when you report baselines, and measure a strong model with the source in its prompt as
the real bar to reach.

## 2. Choose the task format

From what the model must do after training, not from what is easy to generate:

| Format | Grader | Trains well with | When |
|---|---|---|---|
| Open QA | judge + rubric | sft, opd | explanations, replies, summaries |
| Short answer / number | exact, number | sft, rl, rejection | facts, calculations |
| Extraction | json | sft, rl, rejection | fields out of text |
| Label | exact | sft, rl | routing, classification |
| Multiple choice | regex or exact on the letter | sft, rl, rejection | cheap checks; chance is 1 in the number of options, so baseline it |
| Reasoning traces | number / judge | sft, then rl | multi-step problems: a teacher writes the working |

A checkable format unlocks `rl` and `rejection` and cannot be fooled by a fluent wrong answer;
prefer it when the use case allows. Ask one `ask question` if two formats fit equally.

## 3. Evaluation rows first

Set aside part of the source (a section, a time range, some documents) and write the evaluation
rows from it first: `data add ... heldout=1` (all sealed). Then add training rows with
`heldout=0`, so none of them is sealed by chance. Do not write training rows from the eval part. Rows you write after seeing the eval rows are
paraphrases of them, and the overlap check cannot catch a paraphrase.

## 4. The build loop

Keep a tally in `todo` (rows made, kept, dropped by reason, which parts of the source are covered).
Repeat until the set covers the source and the task's variety (a few hundred rows is a good start
for a narrow task; open-ended tasks need fewer, better rows):

1. Take the next chunk of the source.
2. Write a batch of rows from it (`data add heldout=0`; a script that emits JSONL and `data import
   path=` for big, regular conversions). Each prompt must be answerable from what the model will
   see at run time, so put the needed context in the prompt. One right answer, varied wording and
   difficulty, no copies.
3. Check the batch: read it back (`data show`) and for a batch you are unsure of, have a strong
   model you can call answer exactly those rows (`eval dataset model=... split=train ids=[...]`, then
   `evals eval_id=...` for its answers; for example `claude-code/sonnet` when the person has a Claude
   login: no dollars, but it counts against their plan's limits). A failure is a reason to look at the row, not to drop it:
   drop or fix it only when the reference is wrong or the prompt is ambiguous. Hard rows that are
   right are the valuable ones.
4. Update the tally; next chunk.

## 5. Hand over

Report rows by format, what was dropped and why, the grader, and the plan from `recipe defaults`.
