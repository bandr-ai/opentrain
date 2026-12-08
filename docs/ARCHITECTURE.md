# OpenTrain architecture: where it is going

The target shape of OpenTrain's code, the invariants no change may break, and the order the refactor lands
in. Written 2026-12-08 after the OpenTrain-Bench pilot and a review of the harness against current agent
harness practice (Anthropic's tool, skill and context-engineering guidance, OpenAI's harness engineering,
Manus, 12-factor agents, Hugging Face chat-ui, munder-difflin). Each refactor PR updates the status table at
the end.

## What never changes

These are OpenTrain. A refactor that weakens one is wrong, however much code it deletes.

1. **The agent drives, code guarantees.** The agent picks the goal, the data, the recipe, its settings and
   when to stop. Code enforces everything that must be trusted. No rigid pipeline, no prose doing a guarantee's job.
2. **Sealed means sealed.** Held-out rows and tasks are never visible to the agent, its shell, a teacher or a
   candidate model (OS sandbox). Only the evaluator, in its own process, reads them, and it returns
   pass/fail and time per id, never content, a capped number of times per run.
3. **Every verifier is proven** (the reference passes, doing nothing fails) before it counts, and re-checked.
4. **The gate decides, not the agent:** better on the goal, no held-out regression, provenance intact.
5. **The budget is the server's:** reserve before spending, settle to the real bill. No run can raise it.
6. **Nothing leaves the machine without an approval** that says what goes.
7. **The Trainfile is the person's policy.** The engine reads it and never changes it.
8. **One server per person; every front end is a client** (web app, `opentrain run`, `opentrain mcp`,
   scripts). State is event-sourced and hash-chained.
9. **Every run is a data recipe and a training recipe, cheapest rung first:** a better prompt (GEPA)
   before SFT, SFT before distillation or RL, and stopping is a valid recipe. Every recipe's cost and result
   goes in the ledger.
10. **Honest numbers only:** every number comes from a job, an eval or the ledger, with its interval.
11. **Runs on the person's own machine and accounts:** their login as the engine, their Modal, RunPod,
    Tinker, Fireworks or local GPU as the trainer. A light install (one required dependency).

## The three loops, and who drives each

**A. The turn (the kernel).** A wake event (the person writes, a job ends, a question is answered) starts a
turn: the model and tools alternate until the model answers in words. Then the chat is *waiting* (its jobs
run), *awaiting input* (a question is open) or *idle*. The harness does not invent reasons to continue: a
reminder is given at most once, and an answer in words to it ends the turn. Autonomous mode is a policy on
approvals and questions (the agent's recommended choice is taken), not a stream of pushes.

**B. The run (the post-training loop).** Driven by the agent, guarded by code:

```
goal -> eval set sealed -> baseline scored -> cook a recipe -> run it -> score -> gate -> ship
                                                   ^                         |
                                                   +---- research, retry ----+   (or stop: a result too)
```

Code guarantees each arrow: nothing trains before the eval set is sealed, nothing is promoted without the
gate, nothing spends past an approved step and the budget.

**C. The job (the server).** Anything long or paid is a job: the tool returns at once with its id. The job
owns its log (cleaned of terminal decoration), its exit status (`pipefail`; a log that ends in a crash is a
failure even at exit 0), its cost meter and its cap. A failure is matched against the known failures
(`kernel/failures.py`) and the agent gets the cause and the fix with the result.

## The target layout

Fewer, larger modules with one job each. The UI (`server/`, `web/`, the views behind it) stays as it is.

```
opentrain/
  kernel/    the harness, which knows nothing about training
             store (events), loop (turn), engines (API providers, caching, compaction),
             agent_cli (Claude Code / Codex over the MCP bridge), tools (registry, harness tools),
             jobs (+ known failures), ask (questions, proposals, plan, autonomy), policy (permissions,
             sandbox, budget, credentials, integrity), context (prompt, skills, agents), project (config,
             home, Trainfile)
  data/      what training and evals are made of: rows (one store for datasets and coding tasks: a task is a
             row whose check runs the repo's tests), traces (every agent's logs, readers/), mine (sessions,
             commits and generated bugs into verified rows), verify (workspaces, controls), find (Hugging
             Face, Kaggle, GitHub, public agent traces)
  recipes/   how a model gets better: data recipes (rows into a training set: filters, mixes, windows,
             labels) and training recipes (methods sft, rejection, opd, rl; settings), choosing the rung
             (tested defaults, research from papers, the ledger), GEPA, the backends (Modal, RunPod,
             Tinker, Fireworks, River, local) and the outside frameworks (TRL, ART, SkyRL)
  evals/     the only reader of sealed rows: attempts (OpenTrain's own loop, the person's CLI), graders and
             judges, scoring with intervals, the gate and the version registry; harness/ (evals of OpenTrain)
  serve/     serving versions, what runs on which GPU
  ot/        the post-training tools, one file per verb (below)
  server/, web/  the app (unchanged)
```

## The tools the agent sees

One fixed set for every chat, engine and turn (no tool packs: a tool list that changes mid-chat breaks the
prompt cache and hides tools a playbook names). Two kinds:

- **Harness tools:** `shell`, `read`, `write`, `edit`, `web` (search and fetch), `ask` (a question, an
  approval, a key), `plan`, `artifact`, `subagent`.
- **OpenTrain tools: post-training verbs, nothing generic.** `status` (where the run stands), `research`
  (papers and practice for a recipe or an error), `find_data` (the best public datasets and agent traces
  for a use case), `data` (the project's rows, graders, triage), `traces` (the person's agent logs and
  what went wrong), `tasks` (verified coding rows from sessions and commits), `cook` (choose and write the
  data and training recipe: tested defaults, the price of each rung, the research behind it), `run` (run a
  recipe step or the agent's own script as a job), `jobs`, `eval` (score on sealed rows, compare, try a
  prompt), `ship` (the gate, versions, export, serving), `gpus`.

Each verb is defined once and served three ways: as the engine's tool, over MCP (`opentrain mcp`), and as
`ot <verb>` for the agent's shell. Its help carries examples; its errors say how to fix the call.

The system prompt is a map, not a manual (a few thousand tokens): who the agent is, the loop above, the
hard rules, how to ask and how to finish, and the skill index. Everything else is in skills.

## Skills

Agent Skills format: a folder whose `SKILL.md` has `name` (the folder's name) and a `description` that says
what it does and when to load it; a body under about 300 lines; `references/` one level deep; `scripts/`
that are run, not read. Every tool, command and skill a playbook names must exist (`tests/test_skills.py`),
and a file that cannot be read is shown as broken, never skipped in silence.

## The order it lands in

| PR | What | Status |
|---|---|---|
| 1 | Kernel truth (#88): honest job status (pipefail, crash at exit 0), clean logs led by the known fix, FlashInfer and hub kernels off on every GPU image, one reminder at most, a proposal's approval is its step's go-ahead, compaction by tokens on 1M windows, Claude Code cost per turn, cached tokens on API engines, skill front matter read properly and packs that match their playbooks | open |
| 2 | The move: every module into `kernel/ data/ recipes/ evals/ serve/ app/` (62 top-level modules and 10 packages become 6 packages beside `server/` and `web/`); no behaviour change | this PR |
| 3 | The tools: 91 tools into the fixed set above, defined once for engine, MCP and `ot`; the prompt cut to a map; skills rewritten to the verbs | |
| 4 | One rows store for datasets and coding tasks, one scoring path, batched offline eval, the weights' location on every version | |
| 5 | Engines: prompt caching on every API engine, a runaway guard, a per-chat engine spend cap | |
| 6 | Live, not static: serving state and model facts asked of the provider and Hugging Face, tables only a cache | |
