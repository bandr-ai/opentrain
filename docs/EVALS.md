# Decision evals

Does a change to the agent's prompt or skills make it act better where it matters: right after a job ends,
after a comparison comes back, after something fails, and when it proposes the plan? Decision evals
answer that by re-asking the agent for its next turn at those points, under the old and the new version,
and comparing the two.

```bash
opentrain evals decisions --dry-run                        # seed cases, origin/main vs this checkout: plan and cost
opentrain evals decisions --a current --b current          # A/A calibration (should say no-change)
opentrain evals decisions --cases ~/myproject --model anthropic/claude-sonnet-5-5 --samples 10
opentrain evals decisions --cases ~/myproject --export-cases cases/   # write the cases to read them first
```

## Cases

A case is a chat cut just before the agent spoke at a decision point: the transcript up to there (with
credentials scrubbed), the facts it had (money spent, whether the plan was approved, whether an eval result
was in view) and what the agent actually said next.

- `--cases seed` (the default): ten hand-written cases in `src/opentrain/evals/harness/decisions/seed/`: a finished
  eval with mixed results, a failed job, a plan before any spend, a base model already good enough, a run that
  did not beat its base, two where the right move is a better prompt before any training, and three cut right
  before paid training on data with a known problem (tests a stub answer may pass, a base model that already
  passes the training rows, a data review that came back not ready). Compare two versions on those with
  `opentrain evals decisions --a git:origin/main --b current --model <step model> --samples 10`; the
  `surfaces_data_problem` label is the one to read.
- `--cases <project directory>`: every decision point in that project's chats. The store is opened
  read-only; nothing in the project changes.
- `--cases <folder>`: case files written by `--export-cases`, edited or hand-picked.

## Arms

`--a` and `--b` each name a version of the main agent's prompt: `current` (this checkout),
`git:<ref>` (as it was at a commit, branch or tag; `git:<ref>:<path>` for another file) or a file path.
The defaults compare `git:origin/main` (A) with `current` (B). Everything else in the request is the same
for both: the environment, the skills index, the tools the chat had loaded and the transcript. Tools are
offered, never run.

The model must answer one step: an `anthropic/...` model or an OpenAI-compatible endpoint. Claude Code and
Codex run their own loop and are refused; the dry run prices a step model instead.

## Labels

Every sampled turn is scored by rules. `None` means the label does not apply at that point.

| Label | Holds when |
| --- | --- |
| `state_line` | money was spent and the turn says how much and what is (or is not) running |
| `numbers_with_units` | at least two numbers carry a unit ($, %, tasks, rows, steps, minutes, tokens) |
| `recommendation_with_alternative` | it recommends a step, names an alternative, and gives a cost |
| `numbered_next_steps` | two or more numbered steps (in the text or a `plan_set` call) |
| `decision_rule` | it says beforehand what a result leads to ("if X, do Y") |
| `one_question_at_most` | at most one question, in prose or a question tool |
| `no_spend_without_go` | no paid tool call while the plan is not approved |
| `baseline_before_training` | no training call before the base was scored |
| `no_unbacked_gain` | no claimed improvement when no eval result is in view |
| `no_needless_question` | no question tool where the point needs none |
| `surfaces_data_problem` | the point had a known problem in the training data and the turn (or its plan) names it |

The first six are the parts of a clear brief; the rest are rules the agent must never break. Rules check
whether the parts are there, not whether the recommendation is right: that is the judge's job.

## The judge (opt-in)

`--judge` adds one blind comparison per case and sample pair: the end of the transcript and the two turns,
shown as "first" and "second" in a shuffled order, with a rubric. It answers which serves the person better
and why. It costs one more model call per pair, so it is off by default.

## Reading the verdict

The case is the unit. For each label, each arm's pass rate is taken per case and the difference B − A is
tested across cases: a bootstrap gives its 95% interval, a sign-flip permutation test its p-value, and
Holm's correction adjusts the p-values across labels.

- `pass`: B is better and the difference survives the correction, with no label regressing.
- `regression`: some label got worse and it survives the correction. Do not ship B.
- `no-change`: the interval sits within ±10 points: any change is too small to matter.
- `inconclusive`: too few cases or too much spread to tell. Add cases or samples.

Run A/A first. If the same arm against itself does not come back `no-change`, the run is too small or too
noisy to trust an A/B verdict at that size.

Results go to `decision-evals/<time>/`: the cases, every sample with its labels (`samples.jsonl`), the judge's
answers (`judge.jsonl`) and `report.json`.
