---
name: research/after-failure
description: When a phase ends short of its goal (the trained model does not beat the base, a round adds nothing, a curve stalls), find out what others did about the same failure and bring back at most three ideas worth a run, each with its evidence and cost. The person picks one.
tools: research, train, coding
---

# research/after-failure

Research is for a **real negative result**, not a broken setup, and it is done to change the next run's
recipe. It ends in one page with at most three ideas; the person picks which one runs. Spend few tokens:
abstracts before papers, outlines before sections, and stop as soon as three good ideas stand.

## 0. Is it a failure worth researching? (no searching yet)
Rule out the setup first. Run `run_doctor`: it reads what the run recorded and names the likely cause
(setup, format, budget, noise, flaky verifier, infrastructure) with its evidence and one next change.
When its findings point at how the agent behaves (loops, endless search, edits that learn nothing),
audit the trajectories with skill train/trajectory-audit before searching. Then check by hand: a key, the endpoint, out_of_tokens or model_error attempts, no edited files, a
grader that passes nothing, sealed tasks too few (a gap of one or two tasks is noise). Read two or three
failed attempts (`attempt_show`) and the job's numbers (loss, steps, examples). If it is setup, fix it;
do not research. Research when the run worked and the result is still flat or worse.

## 1. Say the failure as a question (one or two lines)
Specific and free of private detail: model size, method, data size and kind, what was measured, what
happened, and what the attempts show. "SFT of a 27B on 400 agent traces from real repos: held-out pass
rate unchanged (6/20 → 6/20); failed attempts stop early without running tests." Never a repo name, file,
or a line of their code or data: queries leave this machine.

## 2. Search wide, once
One `research_search` with 3 or 4 queries from different angles: the method ("rejection sampling
fine-tuning coding agents"), the symptom ("agent stops before running tests"), the setting ("small
models SWE tasks post-training"), and a known fix if one comes to mind. `since_year` the last two
years unless the method is older. Read the rows only; most get dropped here.

Keep a paper only if it is about **the same kind of failure, at a similar scale, with a measured
result**. Drop surveys unless nothing else answers, methods that need far more compute than the budget
left (`status`), and benchmark papers without a recipe. Practice rows (GitHub, Hacker News, X, Reddit, the
web) are leads: worth a look only when they point to code, a paper, or numbers.

## 3. Read only what decides it
For the 3 to 5 best rows: `paper_read` (outline), then `sections` for the method and the result that
matters (an ablation, a table). Note the numbers: from what, to what, on what, at what size and cost. A
repo's README (`webfetch`) when the idea is only worth it if the code exists. Stop reading a paper as soon
as you know whether it fits.

## 4. At most three ideas, ranked
Score each on: **evidence** (measured, similar task and size; peer-reviewed or with code counts more),
**fit** (it targets what the attempts showed), **cost** (it fits the budget left; cheaper first), and
**effort** (a recipe change today beats a new system). Merge ideas that are the same change. Fewer than
three is fine; none is a result too ("nothing found that fits; the next thing to try is X, because Y").

## 5. The page, then the person picks
`artifact_make` kind `research_ideas`, tab `live`, linked to the comparison that failed:
- a `text` line with the question from step 1;
- per idea: the change to the recipe in one line, the evidence (paper or repo with its link, the number
  it moved, at what scale), why it fits what the attempts showed, and the cost and time here;
- what was dropped and why, in one line (so they know it was looked at);
- `decision`: question "Which one runs next?", options = the ideas' short names plus "None of these".

Then one line in chat: the top idea and why. When they pick, `recipe_set` the change (say the idea and
how you will know it worked), add the steps to the plan, and run.

## Never
- Research before ruling out the setup, or to explain a gap the sealed tasks call noise.
- Send their code, repo names, task text or data in a query.
- Present a post or a lead as evidence, or promise a gain a paper measured on a different task.
- Read whole papers, or more than five.
