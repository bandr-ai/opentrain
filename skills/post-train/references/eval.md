# Eval: what a sealed score can and cannot say

Read from skill train/post-train before claiming a gain, a loss or a tie. The statistics are the ones
`eval doctor` computes (src/opentrain/recipes/doctor.py: `wilson`, `diff_ci`, `tasks_needed`), so what you
say matches what it finds.

## Sealed split rules

- The sealed set is the newest ~30% of each repo's tested tasks, by when the work happened, never at
  random: the model is scored on work later than anything it trained on.
- Once sealed, always sealed. Only the evaluator reads sealed tasks; you see ids and pass/fail. Never
  open one, paraphrase one, or put one's content or a model's answer to it in data or a page.
- Sealed = real work only: tasks mined from sessions and commits. Generated tasks (`tasks generate`)
  and judged tasks (no tests) are training only.
- Decontamination: trace examples from on or after the sealed cutoff, or from a sealed task's session,
  are left out by `run build`; the decontaminate filter drops near-copies. A surprising win checks
  this first.
- Score base and trained the same way: same tasks, same `where` (pi in each task's container), same
  token, step and time caps, the same thinking setting on both (off by default). A difference in setting
  is a difference in score.
- Environments drift: `tasks lint` (local) or `tasks prove` (containers) before trusting an eval that
  follows a long gap or a dependency change.

## Before trusting a grader

- Try three answers with `data grade`: a correct one, a plausible wrong one and a valid
  alternative. The wrong one must fail and the other two pass.
- The eval covers each behaviour the person asked for, not only the easiest to score.
- Split train and eval by the unit most likely to leak (the script family, the document, the
  conversation), not by row.
- An eval result says how many of its rows overlap this chat's training set (`overlap`); a score on
  overlapping rows is not a score on unseen inputs.

## How wide is a pass rate? (Wilson 95% interval)

A base passing about 30% of the sealed set:

| Sealed tasks | Passed | Interval | Reads as |
| --- | --- | --- | --- |
| 15 | 4 (27%) | 11% to 52% | a rough read only |
| 20 | 6 (30%) | 15% to 52% | still rough |
| 40 | 12 (30%) | 18% to 45% | big changes visible |
| 100 | 30 (30%) | 22% to 40% | a ten-point change starts to show |
| 200 | 60 (30%) | 24% to 37% | solid |

## Is the difference real? (Newcombe interval on base vs trained)

Smallest trained score whose interval on the difference clears zero, from a 30% base:

| Sealed tasks | Base | Trained must reach | Gain needed |
| --- | --- | --- | --- |
| 15 | 4 | 10 | +40 points |
| 20 | 6 | 13 | +35 points |
| 40 | 12 | 21 | +23 points |
| 100 | 30 | 44 | +14 points |

Worked cases: 40 tasks, 10 → 16 passed (+15 points): interval −5 to +34, within noise. 40 tasks,
10 → 20: +4 to +43, real. 100 tasks, 25 → 35: −3 to +22, within noise; 25 → 40: +2 to +27, real.

Tasks needed per side to detect a gain reliably (95% two-sided, 80% power, `tasks_needed`): 25% → 50%:
59; 25% → 40%: 153; 25% → 35%: 330. With tens of sealed tasks only large moves can be shown. Say so
up front, so a modest true gain reported as "within noise" is not a surprise.

## The paired check: fixed vs regressed

Base and trained run the same tasks, so the tasks that changed carry the signal. Count fixed (base
failed, trained passed) and regressed (the reverse); under no real change each is equally likely
(a sign test, two-sided):

| Fixed | Regressed | p | Reads as |
| --- | --- | --- | --- |
| 6 | 0 | 0.03 | real |
| 4 | 0 | 0.13 | suggestive, not shown |
| 5 | 1 | 0.22 | noise |
| 8 | 3 | 0.23 | noise |
| 10 | 4 | 0.18 | noise |
| 12 | 2 | 0.01 | real |

The Newcombe interval ignores the pairing and is conservative; when the two disagree, report both
and lean on the paired count. Always list regressed task ids next to fixed ones.

The gate runs this test itself, one-sided ("better", not "different"): by default a gain counts when
chance gives it at most 1 time in 20 (5 fixed / 0 lost does, 4 / 0 does not), split over the versions
scored on the same sealed rows in this chat (the best of 4 needs 1 in 80; a new chat starts its own count). Pick between versions on training rows
and confirm the one winner on held-out. The person can change the bar on the Trainfile's promote line
(docs/REFERENCE.md, "The gate's bar"); its verdict says the counts and the chance in plain words.

## Repeat noise

An eval is one sample per task; the same version scored twice moves. Our support-ticket run: v1 scored
23/24, then 24/24. When a decision rests on one or two tasks, score again before deciding; a gap that
flips between two scorings of the same version is noise.

## Regressions: understand before the next run

1. `eval compare` (before = base) lists fixed and regressed ids; `eval doctor` reports them with an
   interval (finding: regressed).
2. You cannot read a regressed sealed task. Look instead at training tasks from the same repo and
   family (`tasks list` with `family`), and at what changed in the data between runs (`ship history`;
   the data recipe hash in each run's manifest).
3. Common causes: too many epochs on few tasks (fewer epochs, or a lower rate); training data that
   teaches a habit the sealed tasks punish (read training attempts on the same family); a verifier
   whose pass-to-pass tests stopped running (`tasks lint`).
4. Write the suspected cause into the next run's `recipe set`, so that run tests it.

## Cost and speed per task

Quality alone is half a result. Report per task: dollars (serving), minutes (the eval records time
per task id), and tokens per attempt, for base and trained. A version that passes the same tasks
faster or cheaper is a result; say "same quality within noise, 30% fewer tokens per task" when that
is what the numbers show.

## Several versions

`eval pick name=<dataset> versions=[v2, v3, v5]` scores them on the frozen test's practice slice in one job and
compares each with the best on the same rows. `average=[v2, v3]` also makes a new version whose weights are the mean of
theirs and scores it: no training, and often steadier than one run. Close scores are noise until the interval says
otherwise; the final slice is for the one you choose.

## General-skill check

Narrow training can cost general behaviour: Thinking Machines saw IF-eval fall from 85% to 45% after
training Qwen3-8B on internal documents, and on-policy distillation from the original model bring it
back to 83% [1]. `eval general version=<v>` asks the base and the version the same 300 public questions (MMLU
knowledge, IFEval instruction following) and reports the change per skill with its interval. Run it on what you mean
to ship. A drop there with a gain on the task is a trade, and the person should see both numbers.

## Sources

1. Lu et al., "On-Policy Distillation", Thinking Machines (2025): the personalization experiment.
2. Wilson (1927) score interval; Newcombe (1998), "Interval estimation for the difference between
   independent proportions", method 10. Both as implemented in src/opentrain/recipes/doctor.py.
