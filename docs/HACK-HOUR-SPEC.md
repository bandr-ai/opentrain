# Hack Hour, end to end: spec

Status: proposal, 2026-12-09. Nothing here is merged. Code that already exists is marked **done** with its branch.

## What an attendee leaves with, in 60 minutes, on their own laptop

1. **Their sealed eval:** about 30 verified coding tasks from their own recent commits, about 15% easy, 70% medium
   and 15% hard, each with a check that runs their repo's tests.
2. **A training pool:** every other verified task from their history, for RFT and RL after the hour.
3. **Their model:** Qwen/Qwen3.5-4B after SFT on their own agent sessions, converted to pi's four tools.
4. **The result:** base vs. theirs on the sealed eval, overall and by tier, and the model connected to pi.

## What the evidence says (why this design)

| Finding | Source | Design consequence |
|---|---|---|
| The old runs mostly measured the clock, not the model. 17/27 trials ended at 900 s; with the time it needed, the model passed 6/10. On the L40S rerun (64k context, prefix cache 91% hit, 8 trials per GPU), 0 of the first 14 trials timed out, all finished under 665 s, and passes went from 5 to 7 on the same tasks | runs `ot-ace7d21d` and the rerun, 2026-12-08/09 | Serving setup is part of the pipeline (lane C), and is checked before anything is scored |
| Static features of the answer predict pass/fail (AUC 0.86); the instruction text barely does (0.60). The strongest: how many hunks, how far apart, how much code | arXiv 2608.18280 (45,769 tasks) | Tier from the shape of the reference diff, not from a model run (`data/tier.py`) |
| Telling the agent where to look makes a task easier, but by removing the *finding* part of the work | Multi-SWE, OPRD hints; our reasoning | Hints are fixed per tier, never used to make a task hard or easy |
| Real-work failures were broken instructions: 13–15 tasks named tests only the grader adds, 8 gave paths from the wrong folder, 6 were raw chat fragments. In the rerun, 3 of 7 failures were "my visible tests pass" against hidden tests | trial audit | A deterministic instruction check before any Docker run (`data/instruction_check.py`) |
| A planted-bug task passed with half its fix wrong: no test covered the second change. Planted-bug graders also run whatever tests are in the box | rerun, `genm-4fea071b`; `data/mine.py` `write_task` | Planted bugs keep only changes a test catches; their graders restore the tests |
| 3 of 7 rerun failures: the model narrated ("Let me look at the test again…") and stopped without a tool call; pi `--print` ends on a text-only reply | rerun trajectories | One line in pi's system prompt, measured before and after (lane C) |
| Sessions span messages; one message loses requirements | SessionFarmer, arXiv 2611.02440 | Instructions come from the session messages that led to the commit, when they can be linked |
| Repo2RLEnv's `trajectory_to_env` made 0 tasks from 551 local sessions | pilot, 2026-12-08 | Not used. Tasks are built from git, which we always have |
| Web search: pi has none built in; its author's convention is a bash script (`pi-skills/brave-search`); OpenTrain already has keyless search (`recipes/research.py`: DuckDuckGo or SearXNG) | GitHub, our code | Training traces turn WebSearch into `bash: websearch "…"`; the command itself comes later (lane D) |

## The hour: three lanes after one go-ahead

The old order (mine, then seal, then build SFT data) made SFT wait on mining. The seal is really a cutoff date
per repo, which needs only git and session dates, so it is set first, in seconds, and everything else runs at once.
Sessions before a repo's cutoff are training data; commits after it are sealed tasks. They cannot overlap, however
long mining takes.

```
0:00 Ready          status: a GPU account (proposed, theirs to change), Docker, a repo with tests
0:01 Sessions       traces scan → import → score                                   (~4 min)
0:05 Seal           cutoff per repo from commit + session dates                    (seconds)
0:06 One go-ahead   plan with prices
0:07 ┬─ Lane A  SFT data from sessions before the cutoff → SFT on their GPU account (~25–30 min)
     ├─ Lane B  sealed tasks: commits after the cutoff, newest first, stop at 30
     │          → base score starts as soon as 15 are proved, the rest join before SFT ends
     └─ Lane P  pool tasks: commits before the cutoff, in the background (for RFT, after the hour)
0:40 Score theirs   same sealed tasks, same settings
0:50 Result         base → theirs, by tier; connect pi
```

Sealed tasks never change once the base is scored: tasks proved after that point go to the pool.

## Changes, file by file

### PR 1: tasks (tiers, checks, seal first, the skill)

| File | Change | Why |
|---|---|---|
| `src/opentrain/data/tier.py` (new, **drafted**) | `features()` from `git diff -U0` between base and reference, tests and docs left out: files, hunks, largest gap between hunks, enclosing functions (git hunk headers, any language), and whether a test names one of them. `tier()`: easy = 1 file, ≤2 hunks, 1 function, named by a test; hard = 3+ files, 6+ hunks, a 200+ line gap or 4+ functions; the rest medium. `mix()`: counts per tier, sealed vs pool, against 15/70/15 | Tier from the answer's shape, no model run |
| `src/opentrain/data/instruction_check.py` (new, **drafted**) | `check()` returns the fixed instruction and its problems: a path with exactly one match in the repo is rewritten to the full path; rejected: test names the agent cannot see, paths not in the repo, "PR 41" / "like u said" / "as discussed", cut off mid-sentence, under 3 words | The failures in our runs, caught in milliseconds instead of a Docker build |
| `src/opentrain/data/mine.py` | `mine()`: run `instruction_check.check` before the box is built (`MineError("instruction", …)`), compute the tier into `meta.json`, add the aid for the tier (easy/medium: "Check your work with: `<command>`"; hard: nothing). `write_task()` (planted bugs): copy the test files into `tests/files` so grading restores them | Checks before cost; fixed aids per tier; planted-bug graders cannot be gamed |
| `src/opentrain/data/tasks.py` | `task_toml()`: `difficulty` from the tier instead of `"unknown"` | Harbor and every reader see the tier |
| `src/opentrain/data/history.py` | `mine_history`: `order="newest"` (default for the hour) and `sealed_target` (stop once that many sealed tasks are proved, the rest continue as pool); after `link_session_instruction` swaps in the session messages, check again and drop the task if it now fails | Sealed set ready early; the swapped instruction obeys the same rules |
| `src/opentrain/data/synth.py` | A planted bug keeps only the changes some test catches: undo each change alone, and drop it if the tests still pass | `genm-4fea071b` passed half wrong |
| `src/opentrain/evals/personal.py` | `build`/a new `seal` action: cutoffs from commit dates as well as session dates (`ensure_cutoffs` already takes any dated work); `report()` adds `tiers` (`tier.mix`) | Seal first; the mix is visible wherever the eval is shown |
| `src/opentrain/kernel/tools/coding.py`, `train.py` | `tasks list` shows the tier; `eval compare` and the eval result split pass rates by tier; `personal_eval` gets `action="seal"` | The result says where the model improved |
| `src/opentrain/ot/__init__.py` | Expose the new action (`eval personal` → `seal`) | Every action a skill names must exist (`tests/test_skills.py`) |
| `src/opentrain/kernel/tools/command.py` | A command job that runs `harbor run` gets the trial watcher `evals/harbor.py` already has: one line per finished trial (task, pass/fail, turns, seconds) | The rerun showed "Waiting for the first line…" for 40 minutes |
| `skills/hack-hour/SKILL.md`, `skills/hack-hour/references/tasks.md` | Rewritten (below) | The skill is the pipeline |
| `skills/data-history/SKILL.md` | Mention tiers, the instruction check and `order`/`sealed_target` | Keeps the reusable skill in step |
| `tests/test_tier.py`, `tests/test_instruction_check.py`, additions to `tests/test_short_tasks.py`, `tests/test_medium.py`-style git fixtures | Each rule on a tiny real git repo | Deterministic code, deterministic tests |

### PR 2: SFT data (lane A)

What happens to each kind of step in a Claude Code, Codex or Cursor session when it becomes a pi example:

| Step | Treatment | Status |
|---|---|---|
| Shell, Read, Write, Edit, apply_patch, Grep/Glob | Translated to pi's `bash`, `read`, `write`, `edit` | existing |
| Bookkeeping (TodoWrite, waits, plans) | Left out | existing |
| MCP or other tool whose result nothing later uses | **Cut** (call and result), the rest of the request trains | **done**, `feat/medium-tasks` |
| MCP or other tool whose result is used later | **Drop the request** (2 in 300 sessions) | **done** |
| Subagent (Agent/Task) with its log | **Inlined**: its steps become the model's own, in call order | **done**, `feat/sft-inline-subagents` (+16 examples per 300 sessions; most are long and fall to the length filters) |
| WebSearch / WebFetch | **Translated** to `bash: websearch "q"` / `webfetch URL`, the logged results printed in the command's format | to build |
| A reused MCP result, kept but not trained on | **Masking** (`train: False`), behind a recipe switch, off by default | optional |
| pi-tool practice | Short scripted traces: read a real file, edit with exact text, run tests; plus a failed edit, re-read, retry. 5–10% of rows at most | to build (the edit tool failed 39% of the time in our runs) |

| File | Change |
|---|---|
| `src/opentrain/recipes/data/traces_sft.py` | Merge the cut and the inlining; WebSearch/WebFetch translation; masking switch |
| `src/opentrain/data/traces/readers/claude_code.py`, `data/traces/__init__.py` | Subagent ids (done) |
| `src/opentrain/recipes/data/pi_practice.py` (new) | Scripted pi-tool traces from the person's own repos |
| `src/opentrain/recipes/data/recipe.py` | Practice rows as a source with a share cap; masking switch in the recipe |
| tests | One per treatment above |

Open decision for the person: the `edits_only` filter drops 1,393 of 1,638 skipped requests in 300 sessions
(debugging and reading without an edit). Keeping some would teach the codebase; not in this PR.

### PR 3: serving and the agent box (lane C)

| File | Change |
|---|---|
| `src/opentrain/recipes/backends/modal_backend.py` | `serve_gpu`: L40S first for models ≤4B |
| `src/opentrain/recipes/models.py` | `serve_context` 65,536 for Qwen3.5-4B; Qwen's recommended non-thinking sampling (T 0.7, top_p 0.8, top_k 20) |
| `src/opentrain/recipes/backends/opentrain_modal.py` | `--enable-prefix-caching --enable-prompt-tokens-details`, the sampling override |
| `src/opentrain/evals/harbor.py` | At most 8 trials per GPU; pi's context window from the server |
| `src/opentrain/recipes/scaffolds/pi.json` | One system-prompt line: keep working until the tests pass; do not end a reply without a tool call before the change is made. Same text in training rows and attempts |

The provider is proposed, not fixed: the Trainfile from `opentrain web --hack` names the GPU account set up on
the person's machine (Modal or RunPod), and the plan states it with its price before anything runs. The numbers
above were measured on a Modal L40S.

### Later: web search in the box (lane D)

`websearch` and `webfetch` commands installed in every task image (`data/envs.py`), backed by one SearXNG
server we run, using `recipes/research.py`; off for sealed evals, on for RL. Needs the server first.

## Overlap with open PRs

- **#99 (keep held-out data sealed)** touches `data/mine.py`, `data/tasks.py`, `data/history.py` and dedupes a
  change mined as both a session task and a history task. PR 1 rebases on it once merged.
- **#98 (honest scores)** changes gates and ungraded rows; the by-tier split reads its `graded` counts.
- **#101 (vLLM 0.34.0)** changes the serving image; PR 3's flags are checked against that version.

## How we know it works

1. Unit tests for every rule (tiny git repos).
2. Dry run on our own repos, no GPU: tasks per tier, rejections by reason, minutes per proved task.
3. Rerun the 30 tasks after PR 1, with the new instructions: the 15 hidden-name and 8 wrong-path tasks should be
   fixed or rejected; failures should be the model's.
4. One full rehearsal of the hour on a fresh laptop, by the clock.
