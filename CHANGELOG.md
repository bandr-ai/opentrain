# Changelog

All notable changes to opentrain-cli. Versions follow [semantic versioning](https://semver.org); before
1.0 a minor version may change the command line, the Trainfile or the project's state format, and
says so here.

## [Unreleased]

### Step 0 of every recipe: a better prompt before any training
- New recipe method `prompt`: GEPA rewrites the base model's system prompt from its graded answers on
  training rows (its own train/validation split, never the held-out rows; the metric is the dataset's
  grader; the reflection model is your engine model or `settings.reflection_model`). It is first in
  `dataset_recipe`'s plan whenever the base model can be called (`modal/`, `runpod/` or `tinker/<base>`),
  with its budget in metric calls, minibatch and a cost estimate. `pip install 'opentrain-cli[prompt]'`.
- The result is a **prompt version**: the base model plus a system prompt, scored with `dataset_eval` on
  the held-out rows, gated by `dataset_promote` and served by `opentrain serve` with the prompt in front
  of every request. `prompt_version` makes one from a hand-written prompt or a file such as the repo's
  CLAUDE.md: the cheap baseline. Coding versions carry it too (the direct runtime's system prompt, and
  before each task's instruction for pi in containers).
- A trained version must now also beat the best prompt version on its dataset to be promoted.
- **Recipe ledger**: every gate writes one row (dataset or goal, task kind, method, base model, baseline,
  held-out score difference with its paired 95% bootstrap interval, dollars, minutes). `status` shows a
  scoreboard per dataset: the best recipe by gain per dollar and each run's regret, within noise or not.
- Decision evals: a `cheap_recipe_first` label (no paid training proposed before the prompt step is tried
  or ruled out) and two seed cases where the right move is a better prompt first.

### Your data lives in ~/.opentrain, one project per repository
- **State format change.** Chats, jobs, sealed tasks, traces and models move from `<folder>/.opentrain/`
  to `~/.opentrain/projects/<repo>-<hash>/` (`OPENTRAIN_HOME` moves it). Every worktree of a repository
  opens the same project, so a new worktree no longer starts empty. The Trainfile and committed config
  (`.opentrain/agents`, `skills`, `commands`, `opentrain.json`) stay in the repository. See docs/STORAGE.md.
- `opentrain migrate` moves old folders in: this repository's checkout and every worktree, merged into
  one project (chats by id, the event log re-chained and still verifiable, files moved, clashes kept
  both). `--dry-run` shows the plan. Only this command moves data; a server never does it by itself.
- One server per person: the server locks `~/.opentrain/server.lock` while it runs, and a second one
  refuses to start and names the first, instead of both picking up the same running jobs.
- A chat records the folder it was started in, so a worktree's chats can be told apart.
- The sidebar groups chats by project: the one you are in open on top, the others folded with a chat
  count, a worktree's chats tagged with its name, a **+** per project for a new chat there, and
  **Add folder** to open any folder (git or not) by typing its path. The top bar names the project.
- A tab that names no folder opens the project used last, never the home folder the service starts in.

## [0.2.0] - 2026-11-27

The first release on PyPI, for beta users.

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

[Unreleased]: https://github.com/bandr-ai/opentrain/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/bandr-ai/opentrain/releases/tag/v0.2.0
