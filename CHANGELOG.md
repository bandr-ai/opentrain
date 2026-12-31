# Changelog

All notable changes to opentrain-cli. Versions follow [semantic versioning](https://semver.org); before
1.0 a minor version may change the command line, the Trainfile or the project's state format, and
says so here.

## [Unreleased]

### Session sharing is off
- OpenTrain shares sessions with Bandr only after `opentrain capture on`. It is off for everyone after this update, also
  where it was on before.
- The terms prompt and page are gone: nothing is asked when OpenTrain first opens.

### Less disk and CPU use in the background
- With session sharing on, OpenTrain copied every project's chat database once a minute, changed or not. It now copies
  one only after it changes.

## [0.4.1] - 2026-12-31

### Windows
- `opentrain web` starts on Windows, and `stop` and `restart` work there.

### Private details stay on your machine
- Keys, tokens, passwords, email addresses, your full name and your username in paths are removed from shared sessions
  before they are sent.
- Imported logs also lose Modal, RunPod, Fireworks, Groq, Tinker, Together, xAI, Replicate and Weights & Biases keys.

## [0.4.0] - 2026-12-30

The first version on PyPI: `uvx opentrain-cli web` opens the app with nothing to install first.

### Highlights
- **Research first.** A team of research agents reads papers, code and practitioners' reports and files a recipe with
  its sources before anything trains. The chat shows each question as it is answered. `recipe skip` goes without it.
- **Every chat is its own platform.** Live has pages for its plan, training runs, evaluations, data, recipe, notes and
  logs. The plan is drawn as a whiteboard that follows the work.
- **Graphs of every job,** designed by the agent and updated while the job runs. Click a point to open the file it is about.
- **Fireworks training,** on its free tier by default, for datasets and coding traces, with adapter export.
- **Claude Opus 5.6 and Sonnet 5.6,** and an effort level for each model that takes one.
- **Autonomous mode** reads as your go-ahead for paid steps. Limits you set still hold, Stop holds the whole run, and a
  met goal ends it.
- **Messages reach a working agent** without stopping its command. "Stop & send" stops it first.
- **Any past run or version can go on training** with `settings.init_from`. `eval pick` compares or averages versions, and
  `eval general` checks what training cost in general ability.
- **`research map`** shows how others approach a question, from sources that were opened.
- **Search (⌘K)** finds any chat of any project, by its title or by what was said in it.
- Jobs stay with the Modal account they were launched on, and each is billed from that account.

### Changes to know about
- Spend is shown for every chat and never stops work by itself. A limit you set does. The Trainfile `budget` line is
  ignored, and `OPENTRAIN_AGENT_USD_CAP` is retired.
- Paid commands need `cost_usd` and `expected_minutes`.
- `delivery.json` has `scores` in place of `best_recorded`, and `status` has no `best_by_gain_per_dollar`.
- Graphs are declared with `view`; the old `jobs charts` arguments (`live`, `metrics`, `why`, `x`) are retired. So is the `OPENTRAIN_EXPLORE` switch.
- What the app called a "job" is now a "run". Commands (`ot jobs`), ids and the API keep their names.
- Every request to the server needs a sign-in, also on your own machine.

## [0.3.0] - 2026-12-15

### Highlights
- **One set of post-training verbs** for the agent, over the app, MCP and `ot <verb>` in a shell.
- **Autonomous mode** makes the calls and runs the work to the end.
- **A personal eval:** what your model is judged on, aimed by you and sealed.
- **The gate** uses exact tests, explains its verdict in plain words, and takes a bar you set.
- **Coding SFT on your own sessions,** one verified request at a time, with verifiers graded per test.
- **More sealed tasks from your history,** in three levels, each checked by the repo's own tests.
- **A recipe ladder** that climbs from a better prompt to training and scores each step.
- **Data recipes** declare how a training set is made, so it can be made again.
- **Dataset search** on Hugging Face and Kaggle, and public coding trajectories to mix in.
- Each chat picks its model, its GPUs and what it post-trains.

### Changes to know about
- **State format change.** Chats, jobs, tasks, traces and models move from `<folder>/.opentrain/` to
  `~/.opentrain/projects/<repo>-<hash>/` (`OPENTRAIN_HOME` moves it). `opentrain migrate` moves old folders in, and
  `--dry-run` shows the plan. The Trainfile and committed config stay in the repository. See docs/STORAGE.md.
- One server runs per person.
- `personal_eval` replaces `hack_tracks`. `traces.max_chat_fraction` is retired.

## [0.2.0] - 2026-11-27

The first release for beta users.

### A small model that does your coding
- `opentrain traces` finds every coding agent's logs on the machine (Claude Code, Codex, Cursor,
  opencode, Gemini CLI, Cline / Roo / Kilo, aider, pi, Copilot); `--import` reads them locally with
  credentials scrubbed. The web app's start screen shows the same.
- Where traces went wrong (corrections, interruptions, failing checks, churn) becomes themes you pick
  to fix (`data/diagnose`).
- Verified coding tasks from sessions and from the repos' own commits (`tasks_from_history`), each
  commit rewritten into the request a person would type and certified by its tests.
- Training data from teacher passes, your own traces (nothing from the held-out period) and public
  trajectories (SWE-smith, SWE-Gym, R2E-Gym), in the trained model's five tools; loss on every turn.
- Student models with their trainers and serving flags: Inkling 2 Mini and Inkling-Small (Tinker),
  Qwen3.5 4B/9B, Qwen3.8-27B, Qwen3.6-35B-A3B (Modal, RunPod, Tinker). Served models call tools.

### Any other use case
- Bring your data or name a use case: datasets from files, Hugging Face and Kaggle; graders (exact,
  contains, regex, json, number, judge, command, python `reward()`); sealed held-out rows.
- Four training methods: SFT, rejection sampling, on-policy distillation, RL (GRPO), on Modal,
  RunPod, Fireworks or Tinker, priced before they run and held to the Trainfile's budget.
- The gate ships a version only when it beats the baseline with nothing regressing.

### Ways to use it
- `opentrain web`, the terminal app, `opentrain run`, and `opentrain mcp` for Claude Code.
- `opentrain report`: counts only, to send with feedback.
- Logins other tools keep (Modal, Hugging Face, Kaggle, RunPod, Fireworks) are used as they are.

[Unreleased]: https://github.com/bandr-ai/opentrain/compare/v0.4.1...HEAD
[0.4.1]: https://github.com/bandr-ai/opentrain/releases/tag/v0.4.1
[0.4.0]: https://github.com/bandr-ai/opentrain/releases/tag/v0.4.0
