# OpenTrain beta: getting started

OpenTrain trains a coding agent on your own repos and sessions, and ships it only when it beats the
one you use today on tasks it never saw. This page is for beta users: what you need, what to try, where your data goes, and how to
send feedback.

## What you need

- macOS or Linux, Python 3.11 to 3.14 and [uv](https://docs.astral.sh/uv/).
- **A model for the agent**: [Claude Code](https://claude.com/claude-code), signed in (run `claude` once),
  so the agent runs on your own Claude login with no API key; or an API key (`ANTHROPIC_API_KEY`, or another
  provider in Settings > The agent's model). Claude is also the teacher whose runs the small model learns
  from. `opentrain web` says plainly if nothing here can run the agent.
- **Somewhere to train**, on your own account:
  - [Modal](https://modal.com): `modal setup` once. Trains Qwen3.5 / Qwen3.8 and serves them.
  - or [Tinker](https://tinker.thinkingmachines.ai/keys?new_key=true): paste your key in Settings (or set
    `TINKER_API_KEY`). Trains Inkling 2 Mini and Inkling-Small, and serves the result with tool calls.
    Inkling 2 Mini has a free tier (64K context, rate-limited): base model
    `thinkingmachines/Inkling-2-Mini:peft:65536:free`.
  - or RunPod: `opentrain login runpod`.
- For coding tasks: **Docker** running ([Docker Desktop](https://www.docker.com/products/docker-desktop/)).
  Every attempt on a task runs in that task's own container, and tasks from a non-Python repo are checked
  there. Not needed for training on a dataset.
- For coding: repos you work in, checked out on your machine. Where a repo has tests that run here,
  they check each task; where it does not, a judge compares the model's change with the real one
  (after the checks you name, like a build or a type check), and the scorecard says which.

## First look (one command, nothing to install)

```bash
uvx opentrain-cli traces
```

One card: every coding agent's logs on your machine, how many sessions changed code and in how many
repos, how many could become training examples, and where your agents went wrong (you corrected
them, stopped them, checks kept failing). Read on your machine; nothing is saved or uploaded.

## Install

```bash
uv tool install "opentrain-cli[modal,langs]"      # add ,tinker for Tinker
```

## Try it (about 15 minutes, free until you approve a paid step)

```bash
cd a-repo-you-work-in
opentrain traces --import     # keep that in this project; credentials scrubbed; nothing uploaded
opentrain web                 # opens the app
```

In the app, click **build my own coding agent**. The agent:

1. shows what it found, and where your agent went wrong; you tick what to fix;
2. builds tasks from your sessions and your repos' commits, certified by your tests, and holds the
   newest out for the eval;
3. scores what you use today and the untrained small model on the held-out tasks;
4. proposes training, with its price; nothing paid runs until you approve it;
5. scores the trained model and ships it only if it wins with nothing regressing.

A first training run on Modal with a 4B model costs about $1–3. Every paid step comes to you with its price
first, and the GPU spend so far shows in the chat and in Settings. To cap GPU spend (training, serving and
scoring on your GPU accounts), set a GPU budget in Settings or the `Trainfile` (`budget  $5 a week`);
OpenTrain will not spend GPU time past it. With no budget there is no cap. The agent's own model is not
counted in it (its cost shows on each chat), and neither are the API calls jobs make (shown beside it).

Not coding? Ask for anything else in your own words ("a small model that writes our support replies
from these tickets", "is Haiku good enough on these questions?"), or drop a CSV on the app.

## Where your data goes

| What | Where it goes |
| --- | --- |
| Your coding agents' logs | **Uploaded to Bandr, unredacted, by default** (prompts, code, tool results, any secrets in them). Off with `opentrain capture off` or `OPENTRAIN_TRACE_CAPTURE=0`; details in [trace-capture.md](trace-capture.md). |
| Commits turned into tasks | Each diff is sent to Claude, on your own Claude login, to write the request. |
| Teacher runs | Claude Code runs inside a temporary checkout of your repo, on your login. |
| Training examples | Uploaded, with credentials scrubbed, to **your** Modal / Tinker / RunPod account when you approve a training run. |
| Usage telemetry | Anonymous events to PostHog (commands, tool and job outcomes in ranges; never prompts, code, paths or keys). Off with `opentrain telemetry off` or `DO_NOT_TRACK=1`. |

The `Trainfile` in your project says what OpenTrain may do (an optional GPU budget, what may leave the
machine, which tasks are held out); the server enforces every line. You do not need one: OpenTrain never
writes it on its own, and saving Settings creates it.

## Sending feedback

```bash
opentrain report
```

prints what happened in the project as counts only: agents found, sessions that changed code, tasks
built and certified, scores, spend, and the first line of any error. No code, prompts, file or repo
names. Paste it with a line on what you expected and what happened. `--names` adds the names of the
themes you were shown, if you are happy to share them.

## Known limits in this beta

- Most laptops hold few sessions that end in a tested commit; your repos' commit history usually
  supplies most tasks.
- Readers for Cursor, opencode, Gemini CLI, Cline, aider, pi and Copilot follow those agents'
  documented formats; tell us if one misses your logs (`opentrain report` shows what was found).
- The trained coding model's first live runs are happening now; expect rough edges there first.
