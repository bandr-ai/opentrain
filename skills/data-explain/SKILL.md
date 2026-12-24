---
name: data/explain
description: Explain data someone shares, so they understand it. Load it whenever they point at files or a dataset without naming a training job, before opening or charting them - "check this out", "go through these and lmk", "what is this", "help me understand", "what do these fields mean", "what can we do with it", "show me what's in here". Covers any format - logs, tables, chats, preference pairs, RL tasks, traces, token files. Not for judging whether answers are good enough (data/triage) or building training rows (data/tasks).
---

# data/explain

They shared data and want to understand it. The result is a person who could describe the data to someone
else. An audit is not an explanation: counts and defects mean nothing until they know what a row is.

## Find out what it means

- **Look for what already says it**: a README, a data card, the script that wrote the files, a schema,
  column comments, the conversation. The code that made a field defines it better than its name does.
- **Read whole records**, from different parts of each file, and follow one from start to end. When rows
  belong together (a session, an account, a run), read a whole group in order.
- **Treat every meaning as a guess until the rows back it.** A field name suggests a meaning; ask what would
  have to be true in the rows if it were right, and what would be true under the next most likely meaning,
  then count. Useful tests: does it change within a group or only at its end; does it only ever go up; do
  several rows share one timestamp; is it a formula of other fields; which values never occur together; does
  it agree with something you can work out yourself.
- **Two names for what looks like one thing** (two event types, two flags, two amounts) usually differ. Find
  how before describing either.
- **A number with no plain meaning was often computed from other fields.** Look for the rule before
  reporting it raw.
- **Several files**: rebuild one row of the derived file from the source file. That shows how they connect.

Each meaning ends up as one of: documented, backed by the rows (say by what), or a guess. Say which wherever
it matters, in ordinary words ("the rows suggest", "I'm guessing"). Ask about a guess only when the answer
changes what they could do with the data.

## Show it, then say it

Data someone shares gets **one page and a short reply**, without being asked for either. A narrow question
(what one field means, a count) gets its answer and nothing more.

**The page** (`artifact make`, kind `data_explain`, `tab` data; read skill `artifact/design` first), one for the
whole set:

1. **One real record, decoded** (`samples`): the record as it is in the file on the left, the same thing in plain
   words on the right. For training rows use two pairs: what the model sees, and what it must answer. Pick a short
   record, copy it exactly, and leave nothing awkward out of the plain side.
2. **How the pieces connect** (`flow`, with no `state`: these are parts, not steps of work): which file is made
   from which, and what each is for. With one file, how a row is laid out.
3. **A few charts**, each answering a question they would ask about the data itself (who or what is in it,
   what a row asks, how it spreads over time), with a `note` that says what it means for them. Pick each one
   by its question (`artifact/design`, "Pick the picture"), and draw the most important finding as a
   comparison, not only the counts around it.
4. **What the fields mean** (`table`): field, meaning, how you know (documented, backed by the rows, a guess).
5. **What to watch for** (`callout`), only when a problem changes what they can do.

**The reply** is what they read first, and stands on its own. In this order, and short:

1. **What it is**: one or two sentences someone outside the field follows, with what one row stands for.
2. **The same record**, raw beside plain: what goes in, what comes out.
3. **What it is good for**: what a model could learn from it, and what it could not. Name the use, not only the
   method.
4. **Only the problems that matter most**, one line each, and any guess that changes what they could do.

File by file and field by field detail stays on the page. Define a term the first time or use a plainer word.
Say "all" and "every" only when you counted every one; otherwise give the count and what it is out of.
