---
name: data/triage
description: Decide how good a dataset or a pile of traces is before training on it, by reading rows in a loop until the picture is stable, then turn the verdict into a plan (train as is, filter, relabel, or keep only the prompts).
---

# data/triage

Traces and imported data are often worse than they look: wrong or truncated answers, near-copies,
off-task chatter, private data. Training on them teaches exactly that. Read before you train.

Keep a running tally in `todo` (rows read; ok, fixable, bad; the bad rows' ids by reason) so the
loop survives a long conversation.

## The loop

Repeat, one batch at a time:

1. **Read a batch** with `data show`, spread across the whole set (shift the offset each batch),
   never only the first rows. About 25 rows shows the patterns; take fewer when rows are long.
2. **Label every row**: `ok`, `fixable` (right idea, bad reference: wrong, incomplete, wrong format)
   or `bad`, with a reason: wrong answer, incomplete, off-task, format, duplicate, trivial, unsafe or
   private data, needs context the prompt does not give.
3. **Update the tally.**
4. **Stop** when another batch would not change your verdict (the shares and the kinds of problems
   have settled), or you have read every row. Small sets: read them all.

When the set is too big to read enough of it, add a scaled check: `eval dataset` a strong model on
`split=train` with a `limit` (it samples across the set; for example `claude-code/sonnet` when the
person has a Claude login: no dollars, but it counts against their plan's limits, so say so) and the
dataset's grader, then `evals eval_id=...` shows each answer next to its score. Rows where it
disagrees with the reference are suspects; decide for a sample of them whether the reference or the
model is wrong. The share of wrong references is a second estimate; report both.

## The verdict

Report in a few lines: rows read, the share that is ok, the main problems with example ids, and a
plan. The kind of problem weighs more than the share: training on wrong answers teaches them, while
formatting problems mostly cost format.

Common pictures:

- **Mostly ok, problems cosmetic:** it can train as is.
- **A minority of wrong or broken rows:** remove the ones you found (`data edit remove_ids`); when
  there are more than you can find, relabelling with a strong teacher (`data label`, proposed with its
  cost) replaces them all.
- **Answers mostly unreliable:** the references teach their errors. The prompts are still worth
  something: new answers from a strong teacher, or, when answers can be checked, `rejection` or `rl`
  on the prompts (see train/env).
- Near-copies across training and held-out rows make the eval lie: remove them first.
- Private data (names, emails, keys) in rows that would be uploaded: tell the user before anything
  leaves the machine.

Never "fix" held-out rows by reading them; only training rows are yours to read.
