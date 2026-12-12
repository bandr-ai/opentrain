# OpenTrain issues

Open items only. An item that is fixed is removed from this file. Last pruned 2026-12-05.

Contents: plans and approval (0), coding trace mining (1-2), agent providers (3), live job views
(4-5), chat tabs and artifacts (6-10), training signals (11), look and feel (12-16), Data tab speed
(17), local resources (18).

# Plans and approval

## 0. A new request in the same chat gets no new plan, no way to approve it, and old approval still covers it

Status: confirmed from the hack-hour-test chat on 2026-12-09 (server from the `feat/hack-hour`
worktree). Checked against main at 3705b25: `kernel/plan.py` and `kernel/autonomy.py` are identical on
main, and main's `recipes/backends/__init__.py:check` has the same Tinker-only refusal.
Priority: highest. Remove only once fixed and checked in the app.

Progress 2026-12-09: work plan items 1 and 4 (plus the prompt rule from 3) are made in the
`feat/hack-hour` worktree, uncommitted, by the person's choice (iterate there first, main later).
Patch of just these changes: `reports/plan-approval-and-modal-masking.patch`. Not yet checked in the
app (needs a server restart). Item 2 (Plan tab / Live) and the rest of 3 are not done.

What happened, in one chat (one session). The session event log shows `autonomous: true` from creation
(07:59:38), switched off at 08:31:50, briefly on and off again at 18:19:37–38, and off ever since.

| Time | Request | Plan |
|---|---|---|
| 07:59 | Score the base on the sealed tasks (autonomous on) | First `plan_set` failed (`then` shape), second succeeded and was approved `by: autonomous` in the same second. The agent then installed the Tinker SDK into the server's own venv and started the eval on Tinker. That run "passed 10 of 10" in 45 s before it was cancelled: a separate grading problem. |
| 08:01 | "no Tinker" | Plan revision 2 (Modal), approved again `by: autonomous`. Step s1 kept the cancelled Tinker job's id (`set_plan` carries over any `job_id`, whatever its state), so the Modal run became an "added" step a2. The Live panel still shows "Step 1 of 1, up next, ~75 min" because s1 points at a cancelled job. |
| 08:31 | Person turns autonomous off | Nothing changes on the plan: it stays approved, by autonomous mode. The person never approved anything. |
| 17:39 | Score the base again, 34 medium + 2 hard, pick the GPU on reasoning | No `plan_set`. The eval ran under the 07:59 approval, added to the old plan as "run again after approval". No approval was asked. |
| 18:45 | Person paused it, came back later | |
| 20:47 | Build SFT from all traces, then score the trained model on the same set | No `plan_set`. When asked "give me the plan", the agent wrote the plan as chat text. The Plan tab still shows the 07:59 plan. There is nothing to click to approve. |
| 20:50 | Build finished | Training estimate on Modal refused: data needs Tinker. The agent switched the project's trainer to Tinker (after the person said "no Tinker" at 08:00), priced it, switched back, then told the person training is blocked unless they use Tinker. |

### Causes

0. **Turning autonomous off does not take back what autonomous approved.** `autonomy.set_mode(on=False)`
   only flips the flag. The plan stays `approved_by: autonomous`, and `plan.require()` never looks at who
   approved, so every later paid job in the now-supervised chat ran on an approval the person never gave.
1. **One plan per chat, approved forever.** `kernel/plan.py` keeps one plan record per root session.
   Once `approved` is true it never resets unless the agent calls `plan_set` again. Nothing ties a
   plan to a goal, so a new goal in the same chat inherits the old approval.
2. **New plans are left to the agent's judgment.** The prompt (`kernel/prompt.py`, ARTIFACTS) says
   "`plan set` again only when the plan changes shape (a different recipe, a much bigger spend)".
   The agent read "score the base again" as the same plan, and "SFT then score" as something to price
   after the build, so it never set one. "Give me the plan" got prose instead of the tool.
3. **The gate lets new kinds of paid step through after the first approval.** `plan.require()`: when the
   approved plan has no step of the requested kind and none was dropped, it appends an "added after
   approval" step and returns it. The 07:59 plan had only an `eval` step, so a `train` step now would run
   without asking. The agent's "I won't train until you say go" is only a promise in prose; the code
   would not stop it.
4. **No way to approve a plan written in chat.** Approval is only `plan/approve` on a `plan_set` record
   or a `propose` decision. A plan in a chat message has no button, so the person can only type "go",
   which the code does not record as an approval of anything specific.
5. **The Plan tab only shows the plan record**, so it keeps showing the finished 07:59 plan (with the
   17:39 eval folded in) while the chat works on something else.
6. **Tinker again.** `recipes/backends/__init__.py:check` refuses non-Tinker SFT when any row is a whole
   session (`meta.kind == "session"`) or has masked messages (`train: false`). `data_build` with
   `traces: "all"` always produces such rows, so on Modal SFT from traces is blocked by default. That
   is a gap in the Modal trainer, not a person's choice. On top of that the agent called `trainer_set`
   to Tinker just to get a price: a project setting changed without asking, against "no Tinker".

### Fix

- **Switching autonomous off hands control back.** Any plan approved `by: autonomous` with steps not yet
  run goes back to waiting for the person; finished steps stay as history. Turning it on settles waiting
  plans, as today.
- **A plan revision only keeps a step's job when that job succeeded or is still running.** A cancelled or
  failed job does not stay attached to the step, so the Live panel never shows a dead step as "up next".
- **A plan belongs to a goal, not to a chat.** A new request that costs money or runs long starts a new
  plan revision with `approved: false`. Finished plans stay in the approval history. Code, not prompt:
  when the turn's user message is a new request and the current plan's steps have all ended, the next
  paid `require()` refuses with "set a plan for this request first".
- **After approval, only re-runs join silently.** `require()` may add a step of a kind that is already in
  the approved plan (a rerun after a fix, a smoke run). A kind that was never in the plan (`train` when
  only `eval` was approved) refuses and asks for a new plan, unless the chat is autonomous.
- **Autonomous decides it once.** `autonomous: true`: plans are set and approved by `autonomous`, shown on
  the Plan tab with "approved automatically", never asked. `autonomous: false`: every new plan waits for
  the button. No middle state where the agent decides whether to ask.
- **"Give me the plan" means `plan_set`.** A plan whose costs are not known yet is still a plan: steps with
  "priced after the build" estimates, approval covering the free steps now and the paid steps once
  priced (the page shows which steps wait for a price).
- **The Plan tab follows the current plan**, with older ones collapsed below it.
- **Settings the person ruled out are off limits.** `trainer_set` to a trainer the person refused in this
  chat is refused; pricing another trainer does not need switching the project to it (estimate takes a
  `trainer` argument instead).
- **Modal SFT on whole sessions.** Measured on the 2026-12-09 build: all 255 rows are whole sessions,
  166 carry masked turns, 1,118 of 4,598 assistant turns are `train: false` (requests the filters
  dropped, kept as context). `gpu_train.trace_tokens` puts loss on every assistant turn and ignores
  `train`, and truncates at `max_tokens` instead of windowing, which is why `check` refuses. Honoring
  `train` there is a small change; windowing is the larger one. Either implement loss masking and session windows in the Modal SFT
  path, or have `data_build` produce per-turn rows when the project trainer is not Tinker, and say which
  it did. Until then, the agent must say "Modal can't train this shape yet; I can build per-turn rows"
  instead of "use Tinker".

Acceptance criteria:

- A plan approved in autonomous mode, then autonomous switched off: the next paid job waits for the
  person's click.
- In one non-autonomous chat: plan A approved and finished, then a new paid request. The Plan tab shows a
  new plan B waiting for approval, and no paid job of B starts before the click.
- After plan A (eval only) is approved, a `train` job is refused until a plan containing it is approved.
- In an autonomous chat the same sequence runs without asking, and the Plan tab shows B as approved
  automatically.
- With `trainer modal` and "no Tinker", building SFT from traces and pricing it never mentions Tinker
  as the way forward and never changes the project's trainer.
- Tests in `tests/` cover each of the above.

### Work plan

All on main (branched from 3705b25); none of this is specific to the Hack Hour event. `feat/hack-hour`
then takes main.

1. **PR 1, approval can't be bypassed** (`kernel/plan.py`, `kernel/autonomy.py`, `kernel/prompt.py`)
   - Switching autonomous off reopens plans approved `by: autonomous` that still have unrun steps.
   - `require()`: a step kind that is not in the approved plan is refused unless the chat is autonomous.
   - A plan whose steps have all ended is closed; the next paid job needs a new `plan_set`
     (new revision, `approved: false`, old one kept in the history).
   - `set_plan` carries a step's `job_id` over only when that job succeeded or is running.
   - Steps may be unpriced ("priced after the build"); the prompt says "give me the plan" means `plan_set`.
   - "go" typed while a plan waits approves it, recorded `by: person (in words)`.
2. **PR 2, the Plan tab and Live show the truth** (web app): current plan on top, older plans
   collapsed, cancelled steps shown as cancelled, "approved automatically" when autonomous approved.
3. **PR 3, the person's "no" sticks**: a saved project setting for ruled-out trainers that
   `trainer_set` refuses; `train_estimate` takes `trainer` without switching the project to it; the
   agent's shell refuses `pip install` into OpenTrain's own environment; the Modal refusal names the
   real gap instead of "requires trainer tinker".
4. **PR 4, Modal trains masked whole sessions** (`recipes/backends/gpu_train.py`,
   `recipes/backends/__init__.py`): `trace_tokens` puts no loss on `train: false` turns; then window long
   sessions like Tinker does (until then, report how many examples were cut at `max_tokens`); lift the
   refusal for what Modal now honors. Checked on the 2026-12-09 build (255 pieces, 1,118 masked replies).
5. **Then**: commit the 43 uncommitted files on `feat/hack-hour`, merge main into it, restart the server
   from it, rebuild the SFT set and price it on Modal through a real plan.

Seen in the same chat, tracked separately (not part of this fix): the Tinker eval that "passed 10 of
10" in 45 s; Modal serving starting extra copies and going idle while task containers build.

# Coding trace mining

Audited 2026-12-04. These findings describe this checkout, not a reproduction of the earlier
run's task counts. No mining backend or replacement architecture has been selected.

## 1. Existing attribution evidence is not fully used to reconstruct tasks

Status: confirmed heuristic limitation; raw-source coverage still needs auditing. Priority: high.

Correction to the discussion: these traces do contain request-to-action/edit evidence. It is
incorrect to say they have no attribution. What is not established is complete attribution from
each request to the final committed change, including intervening user edits and other sessions.

`bench/gitstate.py:repo_state` chooses a base by timestamp and a reference as the first subsequent
commit touching any edited file, within the session-end-plus-two-days window. That can select only
part of a job, include unrelated changes, or misrepresent an initially dirty working tree.
`mine.py:compose_instruction` then concatenates all user prompts despite that potentially partial
reference. `docs/FINDINGS.md` already documents the long-session/reference mismatch.

There is also metadata loss: the Codex reader handles session git metadata but retains only its
branch in the normalized trace. Whether Cursor's local stores contain additional checkpoints,
diffs, or committed-code attribution must be inspected; absence from the reader does not prove
absence from the raw source. Cursor CLI protobuf chat stores are explicitly only partially readable
in the current reader.

Acceptance criteria:

- Audit representative raw Claude, Codex and Cursor records for commit IDs, checkpoints, file
  snapshots, edit payloads, tool-result success and turn/parent identifiers; record missing fields.
- Preserve useful source metadata and explicit links before falling back to time/path heuristics.
- Distinguish attempted edits from successful edits and later committed changes.
- Record evidence and uncertainty for each job boundary, starting state and reference selection.
- Handle one job spanning commits and multiple jobs in one session without silently treating
  a whole session's prompts as the specification for its first overlapping commit.
- Detect ambiguous or unrecoverable starting states; do not fabricate a clean baseline.

## 2. Headless trace coverage and exclusions are unclear

Status: persisted-session discovery exists; arbitrary stream-output ingestion is not established.
Priority: medium.

The Claude reader discovers project session JSONL files without an interactive-only filter.
A user's `claude -p` coding run can therefore be discovered when it persists a compatible session
there. Headless is not itself a reason to exclude useful coding work.

Important distinctions in the current implementation:

- `core/tools/coding.py:import_traces` drops `Trace.one_shot` records: at most one user prompt and
  no tool calls. A one-prompt headless coding run with tools is not dropped by this condition.
- OpenTrain identifies its own judge/rewrite/tool runs separately through `own_logs.py`.
- `runtime/headless.py` deliberately passes `--no-session-persistence` for Claude attempts to
  prevent held-out evaluation attempts from appearing in the user's mineable history. Preserve
  this protection; evaluation output must not become training data through generic import.
- A saved `--output-format stream-json` stdout file is not automatically equivalent to a project
  session JSONL file. Discovery and schema support for these exports need explicit verification.

Acceptance criteria:

- Document supported persisted headless sessions versus exported event streams and missing logs.
- Add fixtures for a persisted headless coding session and a standalone stream-json export;
  support the latter explicitly or report its unsupported format.
- Report discovered, readable, imported and mineable records separately, including exclusion reasons.
- Preserve origin and train/evaluation lineage when ingesting generated runs; test contamination
  protections before broadening ingestion.

## Research questions before choosing the replacement

These are design questions, not confirmed implementation bugs or instructions to adopt a tool.

- Preserve natural user wording and the context available at that time. Distinguish language
  messiness from requirements missing because extraction discarded context.
- Separate real-request tasks, consolidated specifications, interactive jobs and change-derived/
  synthetic practice tasks. Evaluate their effect on coding quality and corrective user effort.
- Classify later user turns as requirements, clarification, corrections or implementation hints.
  Do not blindly prepend every future turn or discard every nudge.
- Investigate state-dependent interaction: recorded feedback may be invalid for a different agent's
  trajectory. Ordered multi-step tasks alone do not solve that problem.
- Evaluate generated tests and synthetic tasks rather than rejecting them categorically. Keep
  evidence of real container execution, grader sensitivity and legitimate alternative solutions.
- Compare Mint, existing OpenTrain machinery and Harbor authoring conventions on representative
  coding jobs before choosing an integration. A skill's existence is not evidence of better tasks.

Relevant primary sources from the discussion:

- [CursorBench: request-to-committed-code attribution and natural underspecification](https://cursor.com/blog/cursorbench)
- [SWE-smith: synthetic tasks and instruction-source ablations](https://arxiv.org/html/2504.21798v1)
- [R2E-Gym: execution-assisted back-translation and test generation](https://arxiv.org/html/2504.07164v1)
- [Qwen3-Coder-Next: real PRs, synthetic bugs, environment construction and QA](https://arxiv.org/html/2603.00729v1)
- [SWE-Universe: iterative environment construction and verifier hacking detection](https://arxiv.org/html/2602.02361v1)
- [SWE-Together: tasks reconstructed from interactive coding sessions](https://arxiv.org/html/2606.29957v1)
- [SWE-WhatIf: feedback conditioned on the new agent's trajectory](https://arxiv.org/html/2611.21095v1)
- [OpenAI: specification/test mismatch and insufficient test coverage](https://openai.com/index/separating-signal-from-noise-coding-evaluations/)
- [Harbor create-task skill](https://github.com/harbor-framework/harbor/blob/main/skills/create-task/SKILL.md)
- [Harbor create-adapter skill](https://github.com/harbor-framework/harbor/blob/main/skills/create-adapter/SKILL.md)

Verification: read the discovery, import, session-mining, git-state and headless-runtime code.
Ran read-only discovery for the three sources; this verifies discovery capability, not successful
parsing/import of every record or complete attribution. No raw traces were copied, tasks changed,
models called, or Docker validation performed during this audit.

# Agent providers

## 3. Grok Build is not an agent provider, and Claude Code lists no models from its CLI

Status: confirmed, remainder of an item that is otherwise done. Priority: low.

Agent providers are now one table (`core/providers/agents.py:AGENTS`: `claude-code`, `codex`,
`cursor`), and Codex and Cursor list the models the signed-in CLI reports, falling back to the
static list. Still open: `grok` (Grok Build) is not a provider, and `claude-code` has no
`list_models`, so its list stays `default/opus/sonnet/haiku`.

Acceptance criteria:

- Decide whether Grok Build is added; if so it is one `AgentSpec` entry, no other edits.
- Claude Code lists what the CLI reports if the CLI has a listing, else the static list is
  documented as intentional.

# Live job views

## 4. Job views other than the Harbor attempt card still say little about what a run is doing

Status: partly fixed (commit `6405bbc`); verify the rest. Priority: medium.

Fixed: `LiveRun.tsx` now shows, for a running Harbor sample or eval, a phase in words that changes,
done / passed / failed / working counts, a row per active attempt (container, model, tests lane)
with the tool and target it is on, and a "last change N ago" line. Attempts are reported as they
finish.

Still open:

- The Runs tab and the conversation use `ExperimentCard` (`Experiment.tsx`) for sample and eval
  jobs, not `LiveRun`. Whether they show the same phase, per-attempt activity and quiet-stretch line
  is not verified; the acceptance criterion was that all three places give the same answers.
- Every other run kind (training, command, mining) goes through `OtherRunCard` in `ChatRuns.tsx`,
  which still renders `<Progress value={run.progress} />`. With `progress` null that is the
  sliding indeterminate stripe: it looks like partial progress and is not.
- A running training or command job has no "no new line for N min" signal on the Runs card.

Acceptance criteria:

- No bar that moves with no amount behind it, on any card. When the runner has reported no fraction,
  say so in words.
- The Runs card, the conversation card and the Live card give the same phase, fraction and
  quiet-stretch answers for the same job.
- Opening the full log still shows the raw lines.

## 5. Practice shows a completed check when the smoke check did not pass

Status: confirmed, partly fixed. Priority: high. Seen 2026-12-04.

Fixed: a cancelled job no longer reads as done on the rail (`LoopLive.tsx:LoopRail` maps it to
`cancelled`).

Still open. The base-model smoke run completed its runner, but 0 of 3 attempts passed. All three
transcripts end with a context-window rejection. Nevertheless the job was recorded as
`succeeded`, and the Practice station still shows it as done. That implies the smoke check passed
and the next step can proceed, although the setup is still unverified.

Code path:

- `core/tools/train.py:sample_run` returns the sampling result after `unreached`, which only fails
  the job when every attempt is classified as `model_error` (`train.py:393`). These attempts were
  recorded as `stopped`, so that guard did not catch their context errors.
- `core/jobs.py:start_local` marks a normally returning worker `succeeded`.
- `LoopRail` maps any non-failed, non-cancelled finished job to `done`.
- The saved summary reports zero steps and no edits, while the raw pi transcripts contain executed
  tool calls. Do not infer lack of inference or tool activity from those summary counts.

Acceptance criteria:

- Distinguish runner completion, smoke-check outcome, and task pass rate. A completed runner does
  not by itself mean the smoke check passed.
- Context, serving and setup errors make the practice check fail or block progression, with the
  actual reason visible on the card and in the plan. No success mark.
- Ungraded checks never show as successful.
- An untrained model solving 0 tasks can still be a valid capability measurement when attempts
  execute and grade normally; do not classify every 0% score as a broken harness. Define and show
  the smoke check's explicit acceptance criteria.
- Conversation, Live, Runs and the plan communicate the same outcome, with tests covering completed
  runner plus failed check, cancellation, and valid 0% results.
- Saved attempt summaries preserve actual tool activity and termination errors.

# Chat tabs and artifacts

The chat's panel has five fixed tabs (Live, Plan, Data, Metrics, Runs). What each is for, as
decided in discussion:

- **Live**: whatever is happening right now, understood at a glance.
- **Plan**: the plan (open question below: remove it).
- **Data**: the data, traces and tasks.
- **Metrics**: the graphs and numbers (plain and thin, item 13).
- **Runs**: everything that is being run as of now (today it lists every job ever, item 14).

## 6. Job stubs are still created, and opening a job from the chat does not open it in Runs

Status: mostly fixed 2026-12-05; the rest is open. Priority: medium. Not yet seen in a browser: the
web bundle is rebuilt but the running server needs a restart to pick up the Python side.

Cause, as found: `core/jobs.py:177` and `:237` save a `kind="experiment"` artifact (a one-sentence stub)
for every `sample`, `eval` and `train` job, in `main` since PR #48 (`7e32e55`). `ChatView.tsx` turned
every artifact with no tab into a top-level tab, so N jobs made N tabs (one chat had 5, another 15),
and the five fixed tabs were squeezed ("Plar", "Dat", "Metr").

Fixed:

- `ChatView.tsx` no longer makes a tab of an `experiment` stub; opening one selects Runs (a plan
  selects Plan).
- `.ptabs button.fixed` cannot shrink, so the five tabs are never clipped.
- Pages made before tabs existed (four in the store: `run_plan`, `task_shortlist`, `eval_result`,
  `run_page`) are filed by kind when read (`artifacts.py:filed_tab`); nothing on disk changes. With
  that, no tab-less page remains, so no overflow menu is needed.

Still open:

- `jobs.py` still writes the stubs. They are hidden, not gone, and links to `#/a/experiment-<job>`
  (transcripts, `test_experiments.py`, `test_experiment_browser.py`) still resolve. Stop writing them
  once nothing links to them.
- Opening a job from the chat selects Runs but does not scroll to or expand that job's row.

Acceptance criteria:

- Starting a job creates no artifact. `#/jobs/<id>` and chat links open the job inside Runs, expanded.
- The `experiment` artifacts already in a store stay readable and are never deleted.

## 7. Fold everything into the fixed tabs and stop making artifacts

Status: decision pending, design agreed in outline. Priority: high.

Decision from the discussion (Laxman and Manit): put everything in the tabs and do not keep
creating artifacts. Most post-training work can live in the tabs, so why a full artifact? Open
question to settle first: is there anything that cannot?

Why: today's agent pages cost tokens, drift and go stale.

- In the store, agent pages run from about 1.5 KB to about 20 KB of blocks per version (`run_plan`
  averages 20,694 characters, about 5k tokens at 4 characters per token, an estimate, over 4
  versions). Each is rewritten as the run moves. The agent also loads the 7.5 KB
  `skills/artifact-design/SKILL.md` before its first page each session.
- A page is a snapshot, current only if the agent remembers to update it. The tabs already read
  live from `/metrics`, `/runs`, the plan and job events, with zero tokens.
- Numbers typed by the agent can drift from the truth; numbers read from the store cannot.

What exists today: `data_card`, `eval_comparison`, `canonical_plan` and `experiment` are built by
code (`source` is `opentrain`, `system` or `job:<id>`). Everything else goes through
`artifact_make`: in the store, `run_plan`, `run_page`, `eval_result`, `task_shortlist`,
`coding_run_outline`, `recipe_plan_lanes`, `research_brief`, `research_map`, `run_story`. Whether
each can be built by code is not yet checked; `run_page` (stats, three charts, text) probably can.
`research_brief`, `task_shortlist` and `run_story` probably need judgment.

Design outline (views are functions of state):

- Each tab renders fixed widgets bound to data, not agent-drawn pages. The same block schema and
  renderer can be kept, with code writing the blocks.
- The agent gets two narrow outputs: a short note per tab (a headline and at most one callout) and
  a typed decision (`{question, options, approves}`), not a page of blocks.
- Rules the artifact-design skill states as judgment are mostly code: warn under about 10 tasks,
  regressions first, ungraded counts, cost over estimate, within-noise (`references/eval.md` has
  the interval table).
- Keep a frozen snapshot only for decisions (what the person saw when they chose "Ship it").
- Keep `artifact_make` as a rate-limited fallback, shown in a collapsed Notes fold at the bottom of
  a tab, so a case nobody planned for becomes a note, not a blank.
- Cut `skills/artifact-design` and the "Artifacts lead the work" section of `agents/train.md` to
  match.

Acceptance criteria:

- A table of every artifact kind in use: built by code now, can be built by code, needs judgment.
- The rewrite is tested against fixtures for SFT, RFT, RL, OPD and one unknown method; the unknown
  one still renders something useful.
- `artifact_make` stays until that passes.

## 8. Do we need a Plan tab?

Status: open question; the current plan view is not to be touched yet. Priority: low.

The reasoning from the discussion: no other coding agent shows a plan any more. But OpenTrain acts on
one, and a plan is where spend is approved, so it should not simply go. The idea is to move it to the
bottom of Live, since Live is the thing carrying out the plan, and keep the plan view that is at the top
today exactly as it is for now. Live itself is not to be changed for now; some of what it shows is
unnecessary and can be removed later.

The plan is the approval gate (`plan/approve`, dropping steps, cost). `Live.tsx` already shows the full
`PlanView` for the first approval; after it, the route strip plus a "Plan" expander would carry the rest.

Acceptance criteria:

- Approving a plan, dropping a step, the cost totals and the approval history stay reachable.
- No loss of the "nothing paid runs before approval" behavior.
- Decide, after Live has been looked at on its own, what on Live is unnecessary.

## 9. The same-kind merge depends on the agent spelling the kind identically

Status: confirmed. Priority: medium.

`artifacts.py:save` updates a page in place only when `kind` is the same string. The agent invents
kinds: `run_plan`, `recipe_plan_lanes` and `coding_run_outline` are the same idea under three names,
so they stack as three pages in a tab. Pages that carry a decision never merge.

Acceptance criteria:

- Either a fixed list of kinds per tab, or one page per tab regardless of kind. A new kind is the
  exception, not the default.

## 10. The agent's artifact output is not tied to the five tabs it is told about

Status: confirmed. Priority: low.

`core/tools/artifacts.py` and `agents/train.md` say a chat has four tabs; `ChatView.tsx` has five
(Plan is not in `TABS` in `artifacts.py`). The skill, the tool description and the UI disagree on
how many tabs there are.

Acceptance criteria:

- One source of truth for the tab list, used by the UI, `artifacts.py`, the tool schema and the
  agent prompt.

# Training signals

## 11. Method-specific signals are emitted but never reach the UI

Status: confirmed. Priority: high for OPD and RFT runs.

The code knows four methods (`sft`, `rejection` (RFT), `opd`, `rl`; `frameworks/tinker.py`,
`own.py`, `fireworks.py`) and the backends emit method-specific numbers:

- OPD emits `kl` on every step (`backends/algorithm.py:218`, `backends/modal_backend.py:320`).
- RFT emits per-round `sample_accuracy` and `prompts_solved` (`backends/algorithm.py:134`).
- RL emits `reward`.

But the job poll (`core/jobs.py:281-292`) builds only a `loss` curve and a `reward` curve. `kl`
reaches the job record and stops there; the RFT round history never leaves the backend. A search
of `web/src` finds no use of `kl`, `sample_accuracy`, `prompts_solved` or `method`. So an OPD run
shows a loss curve and nothing for its signature signal, an RFT run shows nothing about its rounds,
and the UI does not know a job's method.

Acceptance criteria:

- The job keeps every reported series as a named curve (`loss`, `reward`, `kl`, per-round
  accuracy), not just two.
- The job stores its `method`; the Runs and Metrics tabs know what to highlight for it.
- One generic chart widget draws whatever series exist; a job with an unknown series still renders.
- Fixtures for SFT, RFT, RL, OPD and an unknown method.

# Look and feel

## 12. The hand-drawn look is hard-coded in two tabs, and the rich Live view only fits one kind of job

Status: confirmed. Priority: medium.

- The sketch look is code, not a skill. It lives in `web/src/sketch.tsx` (rough.js) and is used
  only by `Plan.tsx`, `Live.tsx` and `LiveRun.tsx`. No repo skill mentions it:
  `skills/artifact-design` has no hand-drawn guidance, and the renderer for agent pages
  (`artifact_page.py`) is flat IBM Plex. `~/.claude/skills/excalidraw-diagram` is a separate global
  skill that OpenTrain's agent never sees.
- The attempt grid and the container, model, tests lane in `LiveRun.tsx` only appear for jobs that
  carry `job.experiment`, which only Harbor `sample` and `eval` jobs set. Training jobs fall back to
  a progress bar and a loss or reward curve; OPD shows "Started, no progress reported yet" when the
  framework reports nothing. A finished training job reads "finished · nothing measured".
- `Plan.tsx:groupSteps` folds any later step of the same kind that has no estimate, `then` rules or
  minutes into dots on the first one. A multi-round OPD or RL run that adds `train` steps mid-run
  could hide its stages. Inferred from the code; not run.
- Step kinds `command`, `rewrite` and `sample_frontier` have no colour of their own and fall back to
  the blue "other".

Acceptance criteria:

- Decide where the look lives: in the renderer and the tab widgets (preferred), not in a skill the
  agent must follow.
- A training job of any method shows its progress and its method's signals on Live, with no
  Harbor-only wording.
- A multi-round run keeps its rounds visible on Plan.

## 13. Metrics shows two kinds of picture, though far more is measured

Status: confirmed; design not decided. Priority: high. Deep dive 2026-12-05.

`ChatMetrics.tsx` draws four things: a bar list of each model's score on the sealed tasks, a bar
list plus a table of how each did on the training tasks, a loss and a reward line chart per job, and a
bar list of spend. That is two chart types (`BarList`, `LineChart`) and one table. It is not because
SFT and RFT have nothing else to show. What is already recorded and not drawn:

- Per sealed task, per version: `task_id`, `passed`, `graded`, `seconds`, `tokens` (the score files
  under `heldout/scores`). So a per-task before and after is possible without showing task content.
- Per attempt: tokens out, tool calls, seconds, cost, end reason (`views.py:metrics`). End reasons are
  printed as a sentence in a table cell; they are not a picture.
- Scores come in time order, so a version ladder (base, v1, v2, ...) can be drawn.
- Tries per task, so how often a task is solved in k tries.
- `kl` and the RFT per-round accuracy, once item 11 lets them through.

Charts that answer a question each (the first three matter most for SFT and RFT):

1. Did it work: sealed pass rate by version, with an interval around each point. With 34 tasks the
   interval is wide, and showing that is the honest part (`references/eval.md` has the table).
2. Where did it change: per-task before and after, regressions first, as "Task N" (never content).
3. Why do attempts fail: end reasons per model as one stacked bar (context, timeout, model error,
   wrong answer), replacing the sentence in the table.
4. What a solve costs: tokens, seconds and dollars per solved task (the `Histogram` in `charts.tsx`
   exists and Data already uses it).
5. Training health: loss, reward, `kl`, per-round accuracy, drawn from whatever series the job has
   (item 11), with eval points marked on the curve.
6. Data to score: training examples against sealed score, version by version.
7. Spend as a running total against the plan, not only a bar per job.

Acceptance criteria:

- Metrics is one page of a few of these, ordered by the question they answer, with the sketch look
  and a short plain headline per chart that code writes from the numbers, not the agent.
- Every chart handles small samples and zero results honestly: a 0 of 34 says what it is out of.
- A method's own series appear without a code change per method (SFT, RFT, RL, OPD, unknown).

## 14. Runs is a stack of full cards with no overview

Status: confirmed; design not decided. Priority: high. Deep dive 2026-12-05.

`ChatRuns.tsx` shows a header, the training recipe as a list of text fields (`Recipes.tsx:Fields`,
the agent's choice and, below it, "What was actually used" as a second list), four total tiles, then
every job as a full card, newest first, all open at once. Sampling and eval jobs use
`ExperimentCard`; everything else uses `OtherRunCard`, a `dl` of up to ten text rows plus a log. Seen
as "absolute slop": it is not that it has words, it is that nothing is summarized and every job is
shown in full.

- No overview: a chat with 15 jobs is 15 tall cards. There is no timeline, no way to see what ran
  when, what overlapped, what failed or what cost most.
- The recipe is the pipeline (data, base model, method, trainer, evaluation) written as a list. The
  intended and used values sit in two separate lists even when they match.
- A training card prints "Last step: loss 0.123 · reward 40%" but has no curve; the curve is on Metrics.
- A re-run of a step is a new card, not grouped under the step.
- The tab is meant to be "everything being run as of now" but lists every job ever, so it repeats Live.

Seen on a copy of the real chat (2026-12-05): 11 jobs make a tab 3,595 px tall. The stat tile reads
"0ms on GPUs" (`ChatRuns.tsx` prints `dur(0)`, which gives "0ms", not "0s"). A cancelled eval card
reads "0/37 finished" with no word "cancelled". The recipe lists repeat the same fields twice (base
model, epochs, learning rate, LoRA rank) and show "estimate 0"; the one difference, intended method
`sft_then_rejection` against used `sft` (the stage that ran), is lost in the repetition.

Proposal, three bands, with words kept for the detail:

1. Now: one line per running job, linking to Live.
2. The recipe drawn as a short pipeline of sketch boxes (data, base model, method, trainer, eval).
   Click or hover shows the choice, the agent's reason and what was actually used; only a field where
   intended and used differ is flagged.
3. History as a timeline with one lane per kind (sampling, training, eval, other), a bar per job sized
   by duration, coloured by outcome with its cost, and under it a ledger with one line per job (state,
   title, kind, duration, cost, one headline result). A line opens to the existing details and log.
   Re-runs of a step group under it.

Detail text stays text; it moves behind an expand and a hover. Hover alone is not enough (touch,
keyboard), so each also opens on click.

Acceptance criteria:

- Opening Runs shows, without scrolling, what ran, what is running, what each cost and what failed.
- Every detail the cards show today is still reachable in one click.
- A job opened from the chat (item 6) lands expanded in the ledger.

## 15. Data and Runs are plain next to Plan and Live

Status: confirmed by the discussion. Priority: medium.

Data is decent and Plan and Live are good. The wish is to apply the hand-drawn look to Data "a little
bit at least", and to bring Runs and Metrics up to it (items 13 and 14). Plan and Live use the
sketch components (`sketch.tsx`); Data, Metrics and Runs use the generic card, stat and bar styles
(`ChatData.tsx`, `ChatMetrics.tsx`, `ChatRuns.tsx`, `charts.tsx`).

Acceptance criteria:

- Data's section headers, stat tiles and cards use `SketchBox` and the Plan and Live colour tokens,
  in light and dark, with no layout change to what it shows.
- Data, Metrics and Runs share one set of widgets so the look is changed in one place.

## 16. The job page legend and its red wall of results

Status: confirmed from a screenshot of `score v2 on held-out`, 2026-12-05. Priority: medium.

`Experiment.tsx` renders the job page. On it:

- The "Failed" and "Working" legend swatches are nearly the same salmon colour.
- "3 ungraded" has no swatch, although three cells are yellow.
- The page showed 37 of 37 finished and 0 of 34 graded passed, every cell red, under "Execution
  completed". Whether that is a real result or a broken setup is not said anywhere on the page.
  Related to item 5.

Acceptance criteria:

- Every legend entry has a swatch, and no two states share a near-identical colour in light or dark.
- A run where nothing passed says so and says what to check, instead of only a wall of red; a valid
  0% is not called broken (item 5).

# Data tab speed

## 17. The Data tab took about a second to show, every time

Status: mostly fixed 2026-12-05; the first load after a server start is still slow. Priority: low.
Not yet seen in a browser: needs a server restart and the rebuilt bundle.

Measured before the change, against the running server, one chat: `/api/session/<sid>/data` took 1.04 s,
0.95 s and 0.96 s on three calls and returned 50,674 bytes each time. `/metrics` took 3.6 ms, `/runs`
45 ms and `/plan` 3 ms in the same chat.

Cause, corrected. The first write-up here blamed re-reading the 31.7 MB `traces/examples.jsonl`. Timing
the pieces says otherwise, for `trace_examples` (called by `views.py:data` only to show the kept and
held-back counts):

- `sealed_footprints`: 0.81 s. It runs `git diff` and `git show` for each of the 37 sealed tasks.
- Reading `examples.jsonl`: 0.11 s. Scoring: 0.005 s.

On the client, `ChatView.tsx` mounts one tab body at a time, so leaving Data threw away
`useResource`'s state and the next visit began on "reading the data…". It also refetched every 30 s and
whenever a job finished.

Fixed:

- `coding.py:sealed_footprints` remembers each task's footprint while its repo is where it was (two
  fixed commits never change; a failed git call is not remembered). `trace_examples` now takes about
  0.145 s warm instead of about 1.0 s, with the same result (607 kept, 286 held back). Tests added.
- `useResource` has a `keep` option: it shows the last response for that path at once and refreshes
  behind it. Data, Metrics, Runs and the recipes use it.

Still open:

- The first request after a server start still pays the git calls (about 1 s). Warm them in the
  background at startup, or store the footprint with the sealed task when it is sealed.
- A finished job still triggers a refetch of Data (about 0.15 s, no longer a second). An `ETag` would
  skip the body when nothing changed.

# Local resources

## 18. Docker work ignores the machine it runs on, and cancelled jobs leave containers running

Status: confirmed (observed 2026-12-05). Priority: high.

How many task containers run at once is fixed, whatever the machine has: sealed evals use 6
(`evaluator.py:eval_workers`, `OPENTRAIN_EVAL_WORKERS`), sampling 8 (`sample.py`), proving
4 (`harbor.py:prove`, `core/tools/train.py`). Nothing reads free CPU, memory or disk, or the Docker
VM's limits. On this machine Docker Desktop has 15 CPUs but only 8 GB of the 24 GB, and evals,
sampling and mining can run together, so their containers stack up. An older laptop cannot run
this at all.

Cancelling does not stop the containers. After the "score base on held-out" eval was cancelled,
six `*__env-main-1` task containers were still up 19-33 minutes later and had to be stopped by
hand. `harbor.py` kills Harbor's process group, but Docker Compose containers belong to the
Docker daemon, not to that group.

Acceptance criteria:

- Before a Docker job starts, read the available CPU and memory (host, and the Docker VM on
  macOS/Windows) and the containers already running, and pick a concurrency from them, with
  the per-task memory taken from the task's environment where it is declared.
- One budget shared by every OpenTrain job on the machine (evals, sampling, proving, mining),
  so jobs started together don't each claim the whole machine.
- Show the chosen concurrency and why in the job's log ("2 at a time: 8 GB Docker, 3.1 GB free").
- If the machine cannot run even one task, say so and suggest Modal, instead of failing partway.
- Cancelling or failing a job removes its containers (and networks); a startup sweep removes
  leftovers from a crashed server. Verify with `docker ps` after a cancel.
- An env/config override remains for people who want to set the number themselves.
