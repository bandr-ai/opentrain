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

## Explain it

In this order, as short as the data allows:

1. **What it is**: one or two sentences someone outside the field follows, with what one row stands for.
2. **One real example, decoded**: a real record beside the same thing in plain words. For training rows, say
   what the model sees and what it must answer. Leave nothing awkward out of the example.
3. **How the pieces connect**: the files, and the fields that need explaining. Skip the obvious ones.
4. **What a model could learn from it**, and what it could not. Name the use, not only the method.
5. **What to watch for**: only problems that change what they can do, most important first.

Define a term the first time or use a plainer word. If they asked one narrow thing (what a field means),
answer that and stop.

## Pictures

Make a page when they ask to see the data, or when a picture explains something words do not: read skill
`artifact/design` first. It opens with the decoded example (`samples`) or one record's timeline, then how
the files connect (`flow`). A chart earns its place by answering a question they would ask, and its `note`
says what it means for them. One page for the whole set, not one per file, unless they asked for more.

The reply still carries the explanation: a page beside the chat does not replace it.
