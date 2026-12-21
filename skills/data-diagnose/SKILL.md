---
name: data/diagnose
description: Name what goes wrong in the person's coding-agent traces, in their words, and sort what training can fix from what a rule fixes. A looped prompt over the moments the import flagged.
---

# data/diagnose

The import flags moments: the next prompt reads like disagreement (`pushback`: a keyword match,
often just an answer to a question, so read it before counting it), the person stopped the agent
(`interrupted`), a check kept failing (`failing_check`), a file was edited over and over
(`churn`), tool calls errored (`tool_errors`). They are evidence, not verdicts. You turn them into
a few themes the person recognises.

## Loop

1. `traces moments` (limit 40), newest first. For each batch, write down candidate themes: what the agent
   did wrong and in what situation, in the person's vocabulary (their repo's names, their words
   from the correction). "Uses the old auth API instead of `auth/v2`" beats "API misuse".
2. Open a few moments with `traces show trace=… request=…` when the line is ambiguous: read what
   the agent did right before the correction.
3. Next batch (`offset`). Merge, split or drop themes as evidence arrives. A full batch that changes
   nothing is a sign the themes have settled; how far to read is your call.
4. Count each theme: moments you read as real, how many carry an explicit correction, and in how many
   sessions. A one-off is weak evidence; moments about the environment (network down, missing credentials)
   are not something training fixes.
   A keyword "pushback" is often just how the person talks (casual swearing, "nah" to a question):
   judge it against their usual tone and count only real disagreement.
5. Sort each theme. **Trainable**: how the model does the work (scope beyond the request, the
   wrong approach for their stack, long or vague final reports, not running the checks). **A
   rule**: anything a setting or one instruction fixes for good (commit trailers, spending without
   asking, which branch to push to): training a model to remember a rule is slower and less sure
   than the rule; name the rule instead.
6. `traces themes_set`: for each, name, one-sentence description, count (moments you read as real),
   evidence (`trace:request` ids; the sessions count is the distinct traces in it), `trainable` (true/false) and the fix: for a trainable one, what
   data teaches it (the corrected continuation as the target, repair tasks from the failing
   checks, held-out tasks from the same repo); for a rule, the rule.
7. `data card` shows the themes as evidence, with their counts and shares of sessions. Which trainable
   themes go in (`traces themes_choose`) is your call from those counts, said in a line; the person can
   change it. The default goal stays their routine work, cheaper.

## Honesty

Sessions are distinct traces in the evidence; five moments in one session is one session. Say "seen in 7
sessions", not "fails 7 times".
A theme fixed is one whose held-out tasks now pass; say how many there are.
