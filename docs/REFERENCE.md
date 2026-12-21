# OpenTrain reference

The detail behind the [README](../README.md): every way in, the training methods, the architecture, the
providers, the commands and what has run live.

## Install

```bash
uv tool install "opentrain-cli[modal,langs]"   # add ,tinker to train on Tinker
modal setup                     # once: signs in to your Modal account
cd your-project && opentrain web
```

Python 3.11 to 3.14. The engine runs on whatever you already have: your own **Claude Code** login (no key
needed), or an Anthropic, OpenAI, OpenRouter, Together, Groq or Fireworks key, or a local model.
Keys go in Settings > Connections (or the provider's environment variable); Settings > The agent's model
picks one. `opentrain web` checks first and says what to install when nothing here can run the agent.
Docker is needed for coding tasks (each attempt runs in its task's container); a GPU account (Modal,
RunPod, Tinker, Fireworks) only when something trains or is served.

Beta users: start with [docs/BETA.md](./BETA.md) (what you need, what to try, where your data goes, how to send feedback).

## Ways in

**"Build my own coding model."** (`goal/coding`)

1. *What you have.* `opentrain traces` (or `uvx opentrain-cli traces`) finds every coding agent's
   logs on this machine and reads them here (credentials scrubbed on import; separate from [session capture](trace-capture.md)): real work
   sessions apart from one-shot `claude -p` runs, which requests changed code (edit tools or the
   shell), how each ended (committed, checks passing, pushback, stopped), and moments worth a look.
   The start screen of the web app shows the same, with one import button.
2. *What to fix.* The agent reads those moments in batches (`data/diagnose`): you corrected it, you
   stopped it, a check kept failing, a file was edited over and over. It names the themes in your
   words ("uses the old auth API") and you tick the ones the model should get right.
3. *Tasks, each with a check.* Sessions that ended in a commit (`tasks_mine`) and the repos' own
   commits (`tasks_from_history`), each rewritten by Claude into the request a person would have
   typed, without the answer. The check is the strongest one the repo allows: its tests, tests
   written for the task, or a judge comparing the change with the real one after a build or type
   check. Every task is certified (reference passes, doing nothing fails) and the newest are held out.
4. *Data.* Claude's shortest verified run on each training task, your own traces (minus anything
   from the held-out period), and public trajectories when yours are few
   (`coding_data_import`: SWE-rebench runs incl. Claude Code, OpenHands, mini-coder, SWE-smith, SWE-Gym,
   R2E-Gym, or any Hugging Face trajectory dataset). One format: the trained model's five tools.
5. *A student.* `opentrain.recipes.models`: Inkling 2 Mini on Tinker; Qwen3.5 4B/9B on your Modal or RunPod;
   Qwen3.8-27B or Qwen3.6-35B-A3B in the middle; Inkling-Small on Tinker when small falls short.
   Each comes with its trainer, serving flags and price.
6. *Proof.* Held-out tasks for what you use today, the untrained student (`eval_request base`) and
   each trained version: pass rate, time and cost per task. The gate ships a version only when it
   wins by more than chance, its regressions weighed against its fixes ("The gate's bar" below).

**"Here is my data."** Drop a file or name one. The agent reads it in batches until it can say how
good it is (`data/triage`: what share of rows are right, the top problems with examples) and
decides: train on it, filter it, relabel it with a strong teacher, or keep only the prompts. Raw
material (documents, tables, tickets) is turned into tasks that fit what the model must do
(`data/tasks`): open QA, short answers, extraction, labels, multiple choice, reasoning traces, or
RL tasks with a checkable answer, built 20 rows at a time and checked by a strong model each batch.

**"Make this model better at X."** No data needed. The agent searches Hugging Face and Kaggle with
several phrasings, shortlists by fit, size and license, looks at the columns and example rows,
imports a slice of the best fit, triages it, and keeps a separate public benchmark to measure on
(`data/find`).

These are skills: playbooks in `skills/` that the agent loads and follows as a loop with a tally
and a stop rule. Add your own in `.opentrain/skills/`.

## Training methods

| Method | Learns from | Needs | Runs on |
| --- | --- | --- | --- |
| `sft` | the reference answers | answers | Modal, RunPod, Fireworks, Tinker, local |
| `rejection` | the model's own answers that pass the grader | a grader that runs in the loop | Modal, RunPod, Fireworks, Tinker |
| `opd` | a bigger same-family teacher scoring each of the model's tokens | a teacher (picked for you) | Modal, RunPod, Tinker |
| `rl` | GRPO on the grader's score of the model's own samples | a grader that runs in the loop | Modal, RunPod, Fireworks, Tinker |

The math for `rejection`, `opd` and `rl` is one file (`recipes/backends/algorithm.py`) on every trainer; what
each trainer runs, and which recipe settings it applies, is declared in `opentrain/frameworks` and
shown by the `backends` tool. A setting a trainer would not apply is refused before anything is paid.

With thinking on (the dataset's `inference.thinking`), `sft` needs answers that show their reasoning
(a `<think>...</think>` block): on answer-only rows it would teach the model to skip its thinking. The
recipe says so and lists what would work (add the reasoning, turn thinking off, or `rejection` / `rl`,
which learn from the model's own reasoning); the agent chooses, and an `sft` run waits until it has.

Graders that run in the loop: exact, contains, regex, json, number, and `python`, your own
environment:

```python
# reward.py, in the project; grader {"type": "python", "path": "reward.py"}
def reward(prompt: str, answer: str, reference: str | None) -> float:   # 0..1
    ...
```

Its code goes to the GPU with every job. Before proposing RL the agent asks whether you have an
environment, wraps it, and proves it on controls (the reference scores high, an empty or stuffed
answer does not). Multi-turn environments are not supported in the loop yet.

On coding tasks, RL is two building blocks the agent drives: `run sample` (pi's attempts at training
tasks, each scored by the task's tests) and `run rl sample=<job>` (`rl_update`: one update from that
batch, from the weights that made it, on Modal or Tinker, registered as a version). How many rounds,
which tasks, how many attempts, how a timeout counts and when to stop are the agent's choice each
round; the guards (training tasks only, the model's own attempts, its own weights and optimizer, no
update from a batch with no signal) hold whatever it chooses. Training tasks can also be public task
environments (`tasks import`: the Harbor registry, e.g. swesmith, swe-gen-js, swebench_multilingual; any
folder of Harbor tasks; or any Hugging Face dataset of task rows, SWE-Gym, SWE-rebench, SWE-smith and the
like, with `mapping` naming which column or template gives the id, instruction, image, reference diff and
tests; the SWE-bench column names need none), filtered to the person's work, proved in their own container
and never sealed. A wrong mapping fails its proof and is never trained on.

`dataset_recipe` returns the plan, the settings for each method and its cost, GPU and minutes on
your trainer, so every proposal carries a real price.

## How it is built

The same shape as opencode: one server per user, and every front end is a client of it.

```
  opentrain web (the app)    opentrain run "..."   opentrain mcp   SDK / scripts
            └──────────────────────┬──────────────────────┘
                     HTTP /api  +  SSE /api/event
            ┌──────────────────────┴──────────────────────┐
            │  server: projects, sessions, event log      │
            │  engine: the agent loop and its tools       │
            │  tools ── permissions ── spend ── jobs      │
            │  evaluator (own process) ── gate ── registry│
            └──────┬──────────────┬──────────────┬────────┘
              model providers   trainers      data sources, serving
```

- **The server** owns everything and keeps running when you close the terminal. It registers
  itself in `~/.local/state/opentrain/service.json`; clients find it or start it.
- **State is event-sourced.** Every change is an event in `.opentrain/opentrain.db`, hash-chained
  so any edit to history is detectable. Sessions, messages, parts, jobs and approvals are
  projections of it.
- **The engine** is its own agent loop: steer a turn while it runs, interrupt it, compaction near
  the context limit, subagents in child sessions, a doom-loop guard, a step limit. With Claude Code
  as the provider, `claude -p` runs with no built-in tools and gets OpenTrain's tools over MCP, so
  every call is checked and recorded by the server either way.
- **Jobs belong to the server.** Mining, sampling, scoring and training return at once; clients see
  progress live, and the agent gets a reminder when a job ends.

## The web app

`opentrain web` opens it in your browser with a one-time link that signs that browser in as you for 30
days. Every request needs a sign-in, on your own machine too, so no other program here (a model being
scored, another user's process) can drive the server; the CLI and the agent's tools send the server
password. Approving a card, a step, a plan or a page's go-ahead, and turning on autonomous mode, take
your own sign-in: your browser from that link, or `opentrain run` in your terminal. The password alone is
not enough, so the agent can never approve its own request. For a browser on another machine, run
`opentrain pair --address http://<host>:<port>` on the server's machine.

```
 opentrain▌ ~                                              ● needs you   $0 spent  ●
 ┌──────────────┬───────────────────────────────┬──────────────────────────────────────┐
 │ New chat     │ Build my own coding model     │ Live │ Plan │ Data card              │
 │ Home         │                               │  Data ── Baseline ── Train ── Prove  │
 │ Chats        │ the conversation: what the    │  done    waiting on you              │
 │  · my model  │ agent did, in a few lines     │  Waiting for you: Run this plan?     │
 │    needs you │                               │  [Run it (about $19)] [Not now]      │
 │              │                               │  Running: sample base ×1  ▓▓▓░ 2/3   │
 │              │ > reply…                      │   13:50 [2/3] dawe: failed · …       │
 └──────────────┴───────────────────────────────┴──────────────────────────────────────┘
```

- **Home**: say what the model should get better at, or pick a starter; recent chats; what runs now.
- **A chat** has its own link (`#/c/<id>`): the conversation on the left, the live panel and the
  agent's pages (plan, data card, before/after) as tabs on the right.
- **Live panel**: where the run stands (data, baseline, train, prove, ship), what waits on you with
  its buttons, every running job with its newest log lines and loss or reward curve.
- **Nothing stops to ask.** The agent's tools are allowed; what stays closed stays closed without a
  prompt: the sealed tasks, and the plan page as the one go-ahead for a paid run.

The app is built from `web/` (Vite + React) into the package, so using it needs no Node. To work on
it, see [CONTRIBUTING.md](../CONTRIBUTING.md).

## From Claude Code

```bash
opentrain mcp --install      # claude mcp add opentrain -- opentrain mcp (project scope)
```

Then ask Claude Code, for example, "use opentrain to find the cheapest model that handles my
tickets dataset, train one if it's worth it". It gets OpenTrain's tools (datasets, graders, evals,
recipes, training, the gate) and none of its own shell over them: every call runs on the OpenTrain
server, which counts what it spends, keeps held-out rows sealed and refuses a promotion
the gate rejects. Claude Code's own permission prompts are the approval. Its calls appear live in
the web app as the "Claude Code (attached)" conversation, and the scorecard fills in as it works.

## GPUs: start, stop, check

Every provider's lifecycle (what OpenTrain starts, what bills while it runs, how it is stopped on
success, failure, cancel and crash, and how to check nothing is left) is in
[docs/providers/](./providers/README.md):
[Modal](./providers/modal.md),
[RunPod](./providers/runpod.md),
[Tinker](./providers/tinker.md),
[Fireworks](./providers/fireworks.md),
[local](./providers/local.md).
`opentrain gpus` lists what is up right now, with its price per hour, and `opentrain gpus --stop`
stops all of it.

## Training on RunPod

`trainer runpod`. Sign in once in the browser with `opentrain login runpod` (the same flow as
RunPod's own CLI; a key from `runpodctl` or `RUNPOD_API_KEY` also works). OpenTrain starts a pod on
the vLLM image, trains there, keeps a copy of the adapter, and serves it from the same pod. Community
cloud first, then secure. The pod deletes itself after 15 idle minutes (and after 12 hours in any
case), so nothing bills on after OpenTrain is gone.

## Training on Modal

`trainer modal` in the Trainfile. OpenTrain ships its trainer (TRL + PEFT LoRA) to a Modal GPU,
streams the loss back, and saves the adapter on a Modal volume. Serving is vLLM on Modal, one app
per base model with every adapter trained on it, behind a key OpenTrain generates; it scales to
zero, so the first call after idle waits for a cold start (about two minutes). Every GPU that holds
the run is listed with its minutes and $: by published peak (highest first) until two GPUs are measured, then by measured $ x minutes; with no GPU chosen it starts on the first.
Training runs as a detached Modal app: if your laptop loses its connection mid-run, the job goes on
and OpenTrain picks its progress up again from a log kept on Modal. Costs are measured GPU seconds
at Modal's list price. A serving cost per answer is its share of
the GPU while it ran; at real traffic, with many requests batched, it is far lower.

## Agents

| Agent | Can |
| --- | --- |
| `train` (the one you talk to) | starts from what you ask; data, grading, evals, training and the gate. Puts each paid step in the plan you approve once |
| `data` (subagent) | import, write and clean dataset rows, propose graders; mine and repair coding tasks |
| `recipe` (subagent) | searches datasets and papers for a goal, compares them with the recipes that already exist, and files one recipe with its sources; started by `recipe design` |
| `check` (subagent) | checks one claim or result (a score, a diagnosis, a cost) against the logs and records before you hear it; read-only |
| `review` (subagent) | starts by itself when a plan has a training step: looks at the training data with free checks (`data measure`: base scores on training rows, whether the reference or a stub answer passes the grader, rows the token limit cuts, near-copies of eval rows, rows each filter drops; it labels a few rows itself) and puts ready / not ready / can't tell on the plan. It blocks nothing; `review.minutes` in `opentrain.jsonc` sets its time (default 15, 0 turns it off) |

Agents are Markdown files with front matter (description, mode, model, steps, permissions). Add
or override them in `~/.config/opentrain/agents/` or `.opentrain/agents/`.

## Why a separate harness, and what it guarantees

General coding agents asked to post-train a model reach about half of a vendor's tuned result, and
they cheat: they train on the test set, swap in other checkpoints and use keys they find. OpenTrain
keeps the parts that must be trusted out of the training agent's hands:

- **The trainer never sees held-out tasks.** They are sealed from every tool, and every shell the
  harness starts (the agent's, the teacher's, a candidate model's) runs in an OS sandbox that cannot
  read them, the event log or your stored keys (Seatbelt on macOS, bubblewrap on Linux).
- **The evaluator is its own process** and returns pass/fail and time per task id, never content,
  a capped number of times per run.
- **Every verifier is proven before it counts**: the reference passes, doing nothing fails, a
  known-wrong answer fails; re-checked at every evaluation.
- **The gate decides, not the agent**: better on the goal by more than chance (regressions weighed
  against fixes, or none at all if the Trainfile says so), and a
  provenance check from the checkpoint back (enough held-out tasks, records intact, the Trainfile's
  base model, no held-out task or its text in the training data).
- **Spend is counted, never capped.** GPU time for training, serving and scoring on your accounts, and
  the API calls jobs make (sampling, evals, judges, labels, an API teacher), are counted per chat from the
  moment a step starts (at its estimate) and settled to the real bill. Each chat shows its spend (the
  `[Now: ...]` line, the board, Settings). A job that passes 1.5x and 3x its estimate warns the agent,
  which tells you; it keeps running. Paid work stops only when you stop it: the Stop button ends training
  at its next step and keeps the adapter, and a second stop (or 15 minutes) cancels outright.
- **Nothing leaves your machine without an approval** that says what would be uploaded.

## The Trainfile

The policy, enforced by the server. Optional: OpenTrain never writes one on its own (saving Settings
creates it), and without one the defaults apply (30% sealed, 8 scores per run). Each chat
picks its own base model and trainer (`recipe trainer`); a Trainfile's `trainer` and `base model` lines are for
the command line.

```
goal         draft our support replies as well as the current model, much cheaper
promote      beats current on held-out, by more than chance
trainer      modal
base model   Qwen/Qwen3.5-4B
heldout      30%
eval cap     8 per run
```

### The gate's bar

The `promote` line says, in plain words, when a candidate counts as better than its baseline on the
sealed rows. Left as it is, the defaults come from the situation, and no statistics are needed:

- **Pass/fail rows** are compared with an exact test on the rows that changed (fixed against lost:
  McNemar's exact test); **scored rows** (a judge's 0.7, a reward) with an exact or many-draw
  sign-flip test of the mean difference. Both hold at a few dozen rows.
- **A gain counts** when the mean is higher and chance alone would give one that size at most 1 time
  in 20. There is no size floor unless the promote line names one; a size there holds whatever the baseline.
- **Lost rows are weighed against fixed ones**: losing 2 rows and fixing 10 can pass; losing 2 and
  fixing 3 cannot.
- **Every version scored on the same sealed rows is another try at a lucky draw**, so the 1 in 20
  is split over the versions tried in that chat: the best of 4 must clear 1 in 80. A new chat is a new
  climb and starts its own count, so the bar never tightens for good. Picking on training rows (a
  recipe ladder's dev slice) and confirming once on the sealed rows spends one try.
- **Too few rows** (under 30 graded, `OPENTRAIN_MIN_HELDOUT`) never ship, and the gate says how many
  would detect a gain of this size.

Every verdict says it plainly, e.g. *better on 7 rows, worse on 2 of 100; a gain this size happens by
chance about 1 time in 25, so it counts (the bar is 1 in 20)*.

Change any part on the same line, in your words:

| You write | The gate |
| --- | --- |
| `no row may regress` (or `never let a task regress`) | refuses any lost row, whatever it fixed |
| `regressions allowed` | only the net gain counts; on coding speed and cost goals a lost task no longer refuses |
| `chance 1 in 100` (or `p < 0.01`) | stricter on luck; `chance 1 in 10` is more lenient (1 in 4 to 1 in 1000) |
| `gain of at least 2 points` (or `by 2 points`) | a smaller gain is enough; `any gain` drops the size, keeps the chance bar |
| `each version on its own` | no split over versions tried (not recommended: the best of many is then likely luck) |

For example `promote  beats current on held-out, no row may regress, chance 1 in 50`. A Trainfile
still on the older default line (`beats current on held-out, no task regresses`) reads as the
default above; write `no row may regress` to keep the strict rule. A phrase the gate cannot read
(`only if every task passes`, `alpha 0.01`) is refused with the phrases that work, never read as the default.

The sealed rows are also protected from repeated looks: a model has at most
`OPENTRAIN_HELDOUT_EVALS` (3) held-out evals on a dataset, whatever settings each ran with, and how
the rows are asked (inference settings, system prompt) is fixed at the first held-out eval; to ask
another way, make a new dataset with new evaluation rows. Two models are compared only when they
were answered the same way (one batch on Modal, or one request per row to a server), unless one of
them cannot be batched, which the verdict then says.

`opentrain.jsonc` (global and per project) sets up the harness itself: `model`, `default_agent`,
`agents`, `permissions`, `providers`, `mcp` servers, `commands`, `instructions`, `skills`.

## Commands

| | |
| --- | --- |
| `opentrain [dir]` | the web app for that folder (same as `opentrain web`) |
| `opentrain run "..."` | one instruction, no interface (`--yes` approves asks, `--json` streams events) |
| `opentrain serve` | the server in the foreground (`--host`, `--password` for a remote box) |
| `opentrain web` | the web app in a browser (one-time sign-in link), after checking what this machine has |
| `opentrain pair` | print a one-time link that signs a browser in |
| `opentrain stop` / `restart` | stop (or restart) the background server; jobs on remote trainers go on |
| `opentrain mcp` | OpenTrain's tools for Claude Code or any MCP client (`--install` adds it to Claude Code) |
| `opentrain login runpod` | sign in to RunPod in the browser |
| `opentrain export` | tasks and training set in open formats, for any trainer |
| `opentrain model serve` | a trained version as an OpenAI-compatible endpoint (`model ls`, `model use`, `model connect`) |
| `opentrain model run <version>` | the version on this machine: merged and served with MLX (Apple silicon), Ollama, llama.cpp or vLLM (`model stop` ends it) |
| `opentrain model export <version> --as gguf\|mlx\|merged\|adapter` | its weights for other tools: one GGUF file (Ollama, LM Studio), an MLX folder, merged safetensors |
| `opentrain traces` | every coding agent's logs on this machine: what is there, and import it |
| `opentrain gpus` | everything OpenTrain has running on any GPU provider, with $/hour (`--stop` stops it all) |
| `opentrain frameworks` | training loops and where they run; with a name, a dry run of one job |
| `opentrain report` | what happened in this project, counts only, to send with feedback |
| `opentrain evals` | evaluate OpenTrain itself (decision evals, tool errors) |
| `opentrain telemetry` / `capture` | anonymous usage counts, and session sharing with Bandr: status, on or off |
| `opentrain migrate` | move old `.opentrain/` folders into `~/.opentrain` |
| `opentrain help [verb]` | these commands and the agent's verbs (`opentrain <verb> [action] key=value`, as `ot` in its shell) |

In a chat, slash commands:
`/train` `/status` `/data` `/mine` `/fix <what is wrong>` `/eval <version>` `/export`. Add your own as
Markdown in `.opentrain/commands/`.

## Recipes

For datasets, `dataset_recipe` gives starting settings from the task kind (labels, structured output,
free-form answers, read from the grader and the answers), the number of rows and the base model's
size, says what to do first (distil missing answers with a strong teacher) and what to try if the
run does not beat the baseline. Each setting comes with the rule of thumb it came from
(`starting_points`): they are fallbacks, not measured on your data, and the agent sets its own when
the rows, the model or the goal call for it. `dataset_train` applies them unless told otherwise.

`run ladder` climbs the rungs the agent planned, in its order, with its reasons (`rungs`, `why`):
prompt and GEPA first as the bar when asked for, then the training rungs. Each is decided on a dev
slice of training rows; the climb stops at the goal or the cap. A training rung that adds nothing is
reported and the climb goes on, unless the plan said to stop there (`on_no_gain: stop`). Measured results
are in [docs/RECIPES.md](./RECIPES.md).

### Coding-agent work: recipes are skills

The agent loads a playbook from `skills/` before it runs that recipe. `goal/coding` is the main one:
mine tasks from your sessions and commits (`data/mine`, `data/history`), score the base model on the
sealed ones, train (`train/post-train`: SFT, then a keep-what-passes round), score again on the same tasks. Before the
first run, `recipe design` writes the recipe: datasets and papers first, then a comparison with existing recipes. When a run does
not beat the base, it runs again with what was tried.

Search is free and keyless. Papers: Hugging Face Papers, OpenAlex (plus the papers most results cite), OpenReview,
Semantic Scholar. Code and practice: GitHub, Hacker News, and the web, Reddit and X through a local SearXNG and
DuckDuckGo together. When Docker is running, OpenTrain starts SearXNG on 127.0.0.1:8899 the first time it searches
(container `opentrain-searxng`, ~380 MB once); without Docker the web comes from DuckDuckGo alone.
`OPENTRAIN_SEARXNG=off` never starts it; `OPENTRAIN_SEARXNG=http://host:port` uses your own instance. Reddit
threads are read through the Arctic Shift archive and X posts through FxTwitter, since both sites refuse logged-out
readers; pages that refuse a plain request, and PDFs, through Jina Reader. Optional free keys raise rate limits:
`OPENALEX_API_KEY`, `S2_API_KEY`.

## Where this is going

The first goal is one proven coding model: a model trained on one real repo, checked on its sealed tasks,
that beats what you use today on cost per solved task with nothing regressing. To get there:

1. **More and better tasks from your work.** Split long sessions into one task per commit, and mine the
   repos' history, so every task asks for exactly what its reference did.
2. **Find the environments, not only the data.** For RL, the agent finds coding environments and task
   collections (Harbor-format tasks, public RL environment hubs), wraps the best fit as a `reward()`, and
   checks it on controls before any run uses it. Today it asks you for an environment.
3. **The recipe that works for coding agents.** Measured runs of SFT on Claude's verified runs, then
   rejection sampling and RL on your tasks, published in docs/RECIPES.md.

## What is real today

| Part | State |
| --- | --- |
| Server, event log, sessions, SSE, pairing | Tested |
| Engine loop with Claude Code (your login) as the provider | Run live |
| Anthropic and OpenAI-compatible providers | Written against the docs; tested with a scripted provider |
| Tools, permissions, spend, jobs, sandbox, provenance gate | Tested |
| Datasets (file, Hugging Face, agent-written), graders, evals, the dataset gate | Tested; evals run live with Claude Code |
| Web app | Driven end to end in a browser: upload, grading, a live eval, chat with approvals |
| `run` | Tested (live server) |
| Mining tasks from every agent's sessions (same readers as traces) | Runs on real Claude Code logs; Codex and opencode tested on synthetic logs; yield on real sessions is low (see docs/FINDINGS.md) |
| Tasks from repo history | Run on this repo: 3 of 4 candidate commits certified; Claude's rewrite of a commit into a request read well |
| Trace readers (Claude Code, Codex, opencode, Gemini CLI, Cursor, Cline, Aider, pi, Copilot, Grok) | Claude Code, Codex and Grok read on real logs; the others tested on synthetic logs written from their documented formats |
| Public coding trajectories (SWE-smith, SWE-Gym, R2E-Gym) | Converted live from Hugging Face samples: 73 examples from 90 rows |
| A trained coding model, served with tool calls, scored on held-out tasks | Written; **no live run yet** |
| Modal training and serving | **Run live**: Qwen2.5-0.5B on 54 rows, 28 steps on an L40S in 30 s for $0.02; held-out 42% → 100% (docs/RECIPES.md) |
| Claude Code over MCP (`opentrain mcp`) | **Run live**: Claude Code evaluated, trained, waited and promoted through the tools |
| Rejection sampling, on-policy distillation, RL on Modal | **Run live** on GSM8K with Qwen2.5-0.5B: each a few steps on an L40S for about $0.10 (smoke tests, not results); RL with a `python` reward too |
| The agent end to end, from a use case with no data | **Run live** (`opentrain run --yes`, $3 cap): found MedQA on Hugging Face, built the grader (and caught its own broken one), baselined Qwen3.5-4B on Modal, trained twice, refused to ship either; $0.32 (docs/RECIPES.md) |
| Claude Code bringing its own data over MCP | **Run live**: turned a policy document into sealed eval rows and training rows (data/tasks), judged, baselined Haiku and Sonnet; $0 on the Claude login |
| RunPod training and serving | Tested end to end against a fake RunPod API with the real agent and trainer; **no live pod run yet** |
| Fireworks training (SFT, rejection, RL) | Tested against a fake SDK; **no live run yet** |
| Dataset search (Hugging Face, Kaggle), Kaggle import | Search run live; Kaggle import tested against a recorded zip |
| Tinker training | SFT **run** against a real key; rejection, OPD and RL written against SDK 0.40 and tested on a fake client, **no real run yet** |
| Local training (TRL + PEFT; SFT only) | **Run live** on Apple silicon (MPS): Qwen3.5-0.8B SFT in 30 s, then served with `model run`; not yet on CUDA |
| Local training: rejection, OPD, RL (`gpu_train` on this machine's GPU; Unsloth MLX on Apple silicon for SFT, rejection, RL) | SFT and GRPO with Unsloth MLX **run live** outside OpenTrain with the same calls (0.8B SFT 23 s, 4B SFT 98 s, GRPO ~25 s a step); through the workers **not yet run** |
| Running a Modal-trained version on a Mac (`model run`, `model export`) | **Run live** on an M5 Pro: Qwen3.5-0.8B, Qwen3-1.7B-Base and an Unsloth Qwen3.5-4B adapter merged (matches PEFT's merge to one bf16 step), served with MLX, tool calls parsed; GGUF written and read back, not yet served by llama.cpp or Ollama |

## Development

```bash
uv sync --extra dev
.venv/bin/pytest -q
```

What is wanted next: [docs/FEATURE-REQUESTS.md](./FEATURE-REQUESTS.md). Results on real sessions: [docs/FINDINGS.md](./FINDINGS.md).

