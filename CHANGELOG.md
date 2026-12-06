# Changelog

All notable changes to opentrain-cli. Versions follow [semantic versioning](https://semver.org); before
1.0 a minor version may change the command line, the Trainfile or the project's state format, and
says so here.

## [Unreleased]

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

### Finding datasets, and public coding trajectories the agent can choose to mix in
- `dataset_search` searches dataset cards, not only names: Hugging Face's full-text search merged with
  its name search, for up to four phrasings at once (`queries`), filtered by `task`, `license`,
  `language`, `size` or `author`. Results are ranked by relevance, then downloads and likes, and say
  the license ("none declared" when there is none), whether the dataset is gated, when it last
  changed and how its card starts. Requests are bounded and time out; one source failing leaves the
  others' results.
- `dataset_peek` shows the license and the start of the card, row counts, whether the rows can be
  searched or filtered, and the common values of small categorical columns. `query` searches inside
  the rows and `where` filters them (`"resolved"=1`), each with a count and a few rows.
- `coding_data_import` reads SWE-rebench leaderboard runs (including real Claude Code, Codex and
  Cursor runs; `scaffold` and `model` narrow them), SWE-rebench OpenHands, Longtail-SWE and
  mini-coder trajectories, next to SWE-smith, SWE-Gym and R2E-Gym. Only solved rows are downloaded.
  Any other Hugging Face trajectory dataset goes through a generic converter (tool-call messages,
  ShareGPT conversations, bash blocks). The import reports how many rows converted and why the
  others did not, and fails rather than import nothing. Called with no dataset, it lists the known
  ones.
- Every public dataset shows its license, the agents and models that produced it, and, for a
  commercial model's outputs, a note that the provider's terms may apply. The note never blocks an
  import. `data_build` reports each source's share and the public sources' licenses, and the data
  card lists them.
- How much public data to use is the agent's decision for each person, set by the recipe's
  `mix.public` weight and checked with a with/without ablation on the sealed personal eval. The
  playbooks no longer wait for the person to agree first.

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
