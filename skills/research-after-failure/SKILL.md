---
name: research/after-failure
description: When a phase ends short of its goal (the trained model does not beat the base, a round adds nothing, a curve stalls): rule out the setup, then research what others did and bring back recipes for the next run, through skill research/recipes.
---

# research/after-failure

Research is for a **real negative result**, not a broken setup, and it is done to change the next run's
recipe.

## 1. Is it a failure worth researching? (no searching yet)
Rule out the setup first. Run `eval doctor`: it reads what the run recorded and names the likely cause
(setup, format, budget, noise, flaky verifier, infrastructure) with its evidence and one next change.
When its findings point at how the agent behaves (loops, endless search, edits that learn nothing),
audit the trajectories with skill train/trajectory-audit before researching. Then check by hand: a key,
the endpoint, out_of_tokens or model_error attempts, no edited files, a grader that passes nothing, sealed
tasks too few (a gap of one or two tasks is noise). Read two or three failed attempts (`tasks attempt`) and
the job's numbers (loss, steps, examples). If it is setup, fix it: when the error is new to you,
`research search` it (GitHub issues, docs) to find the fix; this skill's recipe research is for when the run
worked and the result is still flat or worse.

## 2. Say the failure as a question (one or two lines)
Specific and free of private detail: model size, method, data size and kind, what was measured, what
happened, and what the attempts show. "SFT of a 27B on 400 agent traces from real repos: held-out pass
rate unchanged (6/20 to 6/20); failed attempts stop early without running tests." Never a repo name, file,
or a line of their code or data: queries leave this machine.

## 3. Hand it to the research subagent
Load skill research/recipes and follow it with `trigger` after_failure and `tried` set to what ran and its
numbers. The table lands on the Live tab; the first pick becomes the next run's training step, cited in its
note, with `then` rules for what the source measured. When the person would rather choose, ask once which
row runs next (the rows' short names plus "None of these").
