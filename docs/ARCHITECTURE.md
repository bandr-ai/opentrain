# OpenTrain architecture: where it is going

The target shape of OpenTrain's code, the invariants no change may break, and the order the refactor lands
in. Written 2026-12-08 after the OpenTrain-Bench pilot. Each refactor PR updates the status table at the end.

## What never changes

These are OpenTrain. A refactor that weakens one is wrong, however much code it deletes.

1. **The agent drives, code guarantees.** The agent picks the goal, the data, the recipe, its settings and
   when to stop. Code enforces everything that must be trusted. No rigid pipeline, no prose doing a guarantee's job.
2. **Sealed means sealed.** Held-out rows and tasks are never visible to the agent, its shell, a teacher or a
   candidate model (OS sandbox). Only the evaluator, in its own process, reads them, and it returns
   pass/fail and time per id, never content, a capped number of times per run.
3. **Every verifier is proven** (the reference passes, doing nothing fails) before it counts, and re-checked.
4. **The gate decides, not the agent:** better on the goal, no held-out regression, provenance intact.
5. **Spend is the server's to count:** every paid step is counted at its estimate when it starts and settled
   to the real bill. It is shown per chat and never caps the work; only the person stops it.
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
goal -> eval set sealed -> baseline scored -> design a recipe -> run it -> score -> gate -> ship
                                                   ^                         |
                                                   +---- research, retry ----+   (or stop: a result too)
```

Code guarantees each arrow: nothing trains before the eval set is sealed, nothing is promoted without the
gate, nothing spends before the plan is approved.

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
             sandbox, spend, credentials, integrity), context (prompt, skills, agents), project (config,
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
  ot/        the verbs the agent calls (the table in __init__.py) and `ot <verb>` for its shell (cli.py)
  server/, web/  the app (unchanged)
```

## The tools the agent sees

One fixed set for every chat, engine and turn: 24 tools, about 11k tokens (45 KB of names, descriptions and
schemas; it was 91 tools and 14.5k, with
tool packs that changed the list when a skill loaded, broke the prompt cache and hid tools a playbook
named). Two kinds:

- **Harness tools:** `shell`, `read`, `write`, `edit`, `glob`, `grep`, `webfetch`, `todo`, `skill`, `subagent`,
  and three that talk to the person or beside the chat: `ask` (`question`, `approve` with a price, `key`),
  `plan`, `artifact`.
- **OpenTrain verbs: post-training, nothing generic.** `status` (where things stand, the chat's goal),
  `research` (papers, model and dataset cards and the web, for a recipe or an error), `data` (find the best
  public datasets on Hugging Face and Kaggle, import, shape, grade, label, the data card), `traces` (the
  person's agent logs and what went wrong), `tasks` (verified coding tasks), `recipe` (the data and training
  recipes with their price), `run` (a recipe step or the agent's own script as a job), `jobs`, `eval` (score
  on sealed rows, compare, try a prompt, why a run went as it did), `ship` (the gate, versions, export),
  `gpus`.

A verb is a table row in `ot/__init__.py`: each action is one of OpenTrain's typed operations
(`kernel/tools/*`), which keeps its own arguments, validation, permission check and spend record. The loop records
a call under the operation it ran (the app, the plan and the guards read the same records as before) and
keeps the verb call in the model's history. An agent sees only the actions its permissions allow (the
recipe subagent's `recipe` has only `library` and `file`). Everything the model reads (tool results, skills, agent
prompts, job wake-ups) names operations as verbs (`ot.speak`), so there is one vocabulary; results that are
someone else's words (dataset rows, traces, logs, pages: `ot.VERBATIM`) pass through as they are.

Each action is one line in its verb's description: the first sentence of the operation's own description,
whole (`ot.summary`; under 180 characters, never cut mid-sentence), so that sentence is written to stand alone.
The rest of the description (rules, defaults, costs, formats) is one call away: every verb's last action is
`help` (`topic`: one action), and `ot help <verb> [action]` prints the same from the server's own registry.

Each verb is served three ways from the same table: the engine's tool, over MCP (`opentrain mcp`, where
Claude Code sees 15 tools, not 76), and `ot <verb> [action] key=value` for an agent's shell (`ot help`,
`ot help <verb>`; exit 1 when the call refused or failed).

The system prompt should be a map, not a manual: who the agent is, the loop above, the hard rules, how to
ask and how to finish, and the skill index. Today it opens with that map of the tools; cutting the rest of
its 27 KB waits for a harness eval that can show nothing it guards was lost.

It is put together once per chat (`kernel/context.py`) and every step of that chat gets the same bytes, so the
prompt cache holds: a skill, the Trainfile or the config edited mid-chat reaches the next chat. The repository's
own AGENTS.md / CLAUDE.md are not in it (they are for coding in that repo, not for post-training a model on it);
files the person names under `instructions` in opentrain.jsonc are.

## Skills

Agent Skills format: a folder whose `SKILL.md` has `name` (the folder's name) and a `description` that says
what it does and when to load it; a body under about 300 lines; `references/` one level deep; `scripts/`
that are run, not read. Every tool, command and skill a playbook names must exist (`tests/test_skills.py`),
and a file that cannot be read is shown as broken, never skipped in silence.

## The order it lands in

| PR | What | Status |
|---|---|---|
| 1 | Kernel truth (#88): honest job status (pipefail, crash at exit 0), clean logs led by the known fix, FlashInfer and hub kernels off on every GPU image, one reminder at most, a proposal's approval is its step's go-ahead, compaction by tokens on 1M windows, Claude Code cost per turn, cached tokens on API engines, skill front matter read properly and packs that match their playbooks | open |
| 2 | The move: every module into `kernel/ data/ recipes/ evals/ serve/ app/` (62 top-level modules and 10 packages become 6 packages beside `server/` and `web/`); no behaviour change | #89 |
| 3 | The tools: 91 tools into the fixed set above, defined once for engine, MCP and `ot`; skills and prompts in the verbs; tool packs gone | #90 |
| 4 | The built-in path stops being a trap: dead servers end evals at once, no reading OpenTrain's source, no watching running jobs, weights location, Modal state per account, bench bugs | this PR |
| 4 | One rows store for datasets and coding tasks, one scoring path, batched offline eval, the weights' location on every version | |
| 5 | Engines: prompt caching on every API engine, a runaway guard, a per-chat engine spend cap | |
| 6 | Live, not static: serving state and model facts asked of the provider and Hugging Face, tables only a cache | |
