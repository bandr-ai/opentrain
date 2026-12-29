# Changelog

All notable changes to opentrain-cli. Versions follow [semantic versioning](https://semver.org); before
1.0 a minor version may change the command line, the Trainfile or the project's state format, and
says so here.

## [Unreleased]

### A filed recipe runs itself: one approval, no chatting each step through
- `run recipe` runs the chat's recipe end to end on a dataset as one job: score the base on the held-out rows (or
  reuse the score the gate already reads), train with the recipe's method and settings, score the new version on
  the same rows, say what the gate would decide and make the comparison page. Nothing is promoted: the page's
  "Ship it?" is the person's. One approved training step covers the run.
- Each step is the ordinary job it would be on its own, filed under the run, so the chat is woken once, when the run
  ends or a step fails. A failed step says what finished before it and how to go on.
- The plan's own eval steps are bound to the run's evals, so the plan board shows what the run did.
- A Run file (`recipe_runs/<job>.json`, beside the training ledger, not in it) records the base model, trainer, data recipe hash, method and the settings training
  really used, and each step's job, version and score. `run recipe again=<job>` runs it again with the same settings
  and reuses finished steps (a trained version, a baseline the gate reads); a model or trainer the chat no longer
  trains is refused.
- The app draws the run step by step: a run card in the chat and in Live, and "Running the recipe" above the message
  box while the agent waits.
- After a recipe is filed, the agent is told `run recipe` runs it once the plan's training step is approved.

### OpenTrain's research comes first, and the chat shows it is still running
- Until `recipe design` files a recipe, a plan that trains and every job that trains (paid, or free on this machine
  with a method) are held, with how far the research is and what to do. Scoring the base, sampling it and serving
  are not held. Only the person goes without it: `recipe skip` with what they typed, or an option they picked on
  a card, lifts the hold and stops a design that runs. A model reads the chat to say whether they decided that: "4B"
  picked on a card about the model's size does not. When no model can be asked, OpenTrain asks them on its own card. An outside agent's chat (`opentrain bridge`) is never held.
- While the team reads, the main agent does not read papers and pages itself or write its own research page in Live;
  it is told to say the research is running, give no recommendation of its own and end its turn. The filed recipe is
  reported as OpenTrain's recommendation, never beside the agent's own reading.
- The lead's follow-up rounds run before the recipe is designed, so it is built from every round (before, follow-ups
  ran after training could start on the first round's recipe).
- The design job records its phase, each question, what each researcher last did and how many reads it made. The
  chat shows a running research card (time, questions answered, Stop) instead of a finished step, the message box
  says "Waiting for OpenTrain's research" while the agent waits, and Live lists the questions as they are answered.
- A design cut by a restart tells the chat to start it again, since plans and training still wait for a recipe.
### Fireworks: free training, and coding traces
- GLM 5.3 Flash and Inkling 2 Small train on Fireworks, on its free tier by default ($0, one run per model at a time,
  behind paid work; Fireworks says through January 7). `training_tier=paid` picks the paid one. A free run Fireworks
  refuses fails and says what paid would cost; it is never started again as a paid run.
- Coding traces train there: tool calls, results, masked turns, and long sessions split between turns. They were refused.
  Muse Glimmer still refuses them, since its renderer drops the text beside a tool call.
- A model trained there, and its untrained base, can be scored on coding tasks, on this machine or in Docker. Testing is
  billed also after a free run.
- A trained snapshot is kept as a model in your Fireworks account, and `opentrain model export` downloads its adapter
  through `firectl`, once you have run `firectl signin` and
  Fireworks has opened downloads for your account (support@fireworks.ai).
- The SDK moves from 1.2.39 to 1.2.49. Prompt tokens are priced at the prompt price; they were counted at the higher
  answer price. SFT weighs every trained token the same across a batch, as on Tinker, instead of every example.
- An attempt in a cloud sandbox at a model that answers only on this machine is refused before it starts.

### How a job ended is on its record
- A Modal job that was stopped, or cut off by a time limit, says what it had saved. "Not read", "no files" and "N files as
  read at 18:30" are three answers, and `job_status` reads the folder again while the answer is not known.
- A job that exits 0 has succeeded. An error its log ends in is shown beside that: its plan step and work item stay open
  until the agent settles it (`plan item`), and a ladder's own rung registers no version from it.
- The report of a timed run waits for the jobs it cut off, and names what they saved.
- `job_command until_stopped=true` says a job runs until it is stopped, such as a page: nothing waits for it to finish.
- Percent and time left are kept for each count under its phase's name, with the age of the reading.
- After an extension, the agent is told the run's whole length.

### Spend reads the record
- The final report's spend comes from the spend record, with finished work and estimates apart. It said $0.00 before.
- A Modal or RunPod bill that does not name a job is no longer a bill of $0: the job keeps its own figure.

### Scores are shown, not ranked
- An eval keeps its result when a comparison made from it fails, and pairs that differ on more than 1,030 rows compare.
- The final report, README and work list show every version's scores with their groups, and what the gate put live. None
  names a best version. `delivery.json` has `scores` in place of `best_recorded`, and `status` no longer has
  `best_by_gain_per_dollar`.
- An eval says "no source in common" only when the rows record where they came from. A launch names every source it trains
  on, the person's own agent sessions too.

### Approvals, answers and order
- Approving a plan, or deciding on a page, wakes the agent in the same request, once.
- What the person answers on a question card is on the request record, and the plan and the data review show that record.
  An option they picked is marked as the agent's wording.
- The calls of one reply run in the order written when an earlier one can change something, so a job starts with the file
  just edited. Reads and subagents still run side by side.

### Faster launches, and whole models
- A dataset launch takes its plan step first and reads the training file once for its overlap check.
- `versions register` takes a folder with a whole model, not only an adapter. It exports, converts to MLX and runs.

### A Modal app is billed to the job that started it, and to no other
- An app belongs to a `job_command` when OpenTrain launched it for that job, or when the job's output has the page Modal
  prints for an app it starts. That it appeared while the job ran no longer counts.
- `opentrain gpus` and the `gpus` tool also list a running Modal app with no such link, as "owner not known". It is in no
  job's cost and is stopped only by its id.

### A sidebar that stays put
- Opening a chat of another project no longer loads the app again. The projects keep their order, what you folded stays
  folded, and Back works across projects.
- Every chat of every project says where it stands: needs you, stopped, working, a job with how far it is, a new reply.
  A folded project shows the most pressing of its chats. It is live for all projects, not only the one you are on.
- Search (⌘K or Ctrl K) finds any chat of any project by its title or by what was said in it.
- Models, Datasets, Experiments, Tasks, Recipes, Jobs and Artifacts are one section, Library, that folds away.
- Drag a project, or use its menu, to move or hide it. Two folders with one name say where they are. "not git" is gone.
- Listing all chats of another project ("N more") only reads it. Its running jobs are not marked failed and its MCP
  servers do not start.
- Fixed: a tab opened on a git worktree got no live updates.

### Pick how hard a model thinks, and see how much it holds
- The model picker shows each model's context size (1M, 272k) on its row.
- A model that takes an effort level (Claude, Claude Code, Codex, reasoning models on OpenAI-style APIs) shows an Effort
  column in the same popup: pick the model, then the level, one click each. The button then reads "Claude Sonnet 5.6 ·
  High". A model with no levels closes the popup on the first click, as before. "Default" leaves it to the provider.
- The level is saved on the chat and sent for real: `--effort` to Claude Code, `model_reasoning_effort` to Codex,
  `output_config.effort` to the Anthropic API, `reasoning_effort` to OpenAI-style APIs. A level picked for one model
  is not sent to another that does not take it. Codex's levels and default are read from its own model list.
- A subagent or a data review started from a chat thinks at that chat's level.
- At `xhigh` and `max` on the Anthropic API a reply may use all the model can write (128,000 tokens). Thinking counts
  towards a reply, so the old limit of 32,000 could cut one off before it said anything.
- By keyboard: Enter on the model moves to the levels, up and down choose, Enter picks, left goes back.

### The agent sees what its jobs print, save and report while it can still act on it
- A Modal job's log is followed for as long as the job runs. Before, it was read once, seconds after the start, so
  metrics, progress and errors of a long job never showed until it ended. A stream that drops is opened again, no line
  is read twice, and the last lines (how it ended) are read before the log is closed. The first seconds, which the
  launch shows too, are counted once.
- A Modal call that has not returned reads as running. Modal says so with Python's own `TimeoutError`, which was read as
  "unknown", so only the app list kept a running job from looking lost.
- News of a job (it ended, runs late, costs more, went quiet) comes with the result of the agent's next call instead of
  waiting for its turn to end. Nothing running is cut short. `jobs wait` works inside a turn and returns as soon as
  there is news or you write; a sleeping shell held both back.
- `jobs status` and every such alert say what the job has saved so far: files in its output folder, their size and when
  they last changed (read from the volume for a job on Modal). A paid job with nothing there after 20 minutes is said
  once, to you and the agent; it is never stopped for it. An attached `modal run` says at launch that its app ends, and
  what it has not saved is lost, when this machine's connection drops.
- One plan step can hold several jobs at once: naming a step whose job still runs adds another beside it instead of
  being refused, and their cost counts together against the step. The same call sent twice still starts one job.
  Once together they pass the amount you approved for the step, you and the agent are told. It never asks again and
  never stops a job for it.

### Stop holds an autonomous run, and a met goal ends it
- After Stop, the news of a job that ends still reaches the agent, but nothing new starts (no job, no subagent, no change
  to what is live) until you write or turn the mode on again. Before, autonomous mode went on approving paid jobs.
  A plan set meanwhile waits unapproved and starts no data review, and a ladder waits before its next rung, keeping what
  it has measured. A ladder you approve after the Stop, with the mode off, runs. Stop in a subagent's chat holds the
  whole run, and writing there lifts it.
- Stop is there for as long as a run with a time limit is on, also while it rests between two turns.
- A run with a time limit ends when its goal is met: the agent says so with `plan end` and `goal_met`. What still runs is
  stopped and the final report is written then. Where the record reads the plan's target otherwise, the agent is told,
  and its word stands. A message from you before the end, or a new job the agent starts, keeps the run going.
- When the time is up, a run you had stopped ends without a turn for a report.
- Job news that arrives during a call left running is told once. News an engine died on is told again by itself, also
  in a chat with no time limit.

### Turning autonomous mode on is the go-ahead, and a busy agent hears it
- Turning autonomous mode on now tells the agent it is the person's go-ahead for paid steps, also where they earlier
  asked it to wait for their OK ("no GPU runs without my approval"). Limits they set (a spend cap, how many GPUs at
  once) still hold. Before, the agent kept to the earlier "ask me first" and asked nobody for a go for hours.
- An agent in the middle of a reply when the mode is turned on is now told when that reply ends. Before, only an idle
  agent was told; a busy one never was. Turning the mode off before it reads that drops it.
### A message no longer kills the command the agent is running
- Send leaves a running command running. The agent hears you at once, and gets the command's result when it ends. Every
  message used to kill the command and drop its output. A reply that is only being written is still replaced.
- "Stop & send" (Cmd or Ctrl + Enter), shown while the agent works, stops the command first. Stop works as before.
- Stop and "Stop & send" also end the commands Codex and Cursor run in their own shells. Those used to run on, unseen.
- A file edit that finished as its turn was stopped is recorded as done. It was stored as failed, with the file changed.

### A job stays with the Modal account it was launched on
- Switching profiles (`modal profile activate`) while the server runs no longer loses jobs. The server kept looking in
  the account it started with, so a job that had finished in the new one was marked failed, its files not copied back.
- A job keeps its profile: it is followed, metered, stopped and its files fetched there, also after another switch.
  So is the look at its end that says whether it ran at all: asked in the wrong account it booked a paid job at $0.
- A training run keeps its account too: its worker, its events, a stop, the release of its GPU and the download of its
  adapter. Before, a switch while it trained sent the stop to an account without that app, and the GPU billed on.
- A job is billed from the account it ran in. Another account's bill does not list it, which read as a bill of $0. When
  its profile is gone, it keeps its estimate.
- When a job's profile is no longer on this machine, Modal is not asked about it: another account answers "no such app",
  which read as stopped, and as a released GPU. The job says it could not be asked, and stays listed.
- `opentrain gpus` and the check for leftover GPUs look in every account an app was started in.
- An agent's own `modal` commands stay with the account their job started on, and connecting Modal in Settings moves the
  SDK's calls to that account too, without a restart.

### What really happened, and checks on what really runs
- A container attempt keeps the diff it left, however the files were changed. "Made no edits" is only said when that
  is known: an attempt that edited through the shell was reported as one that changed nothing.
- An attempt whose agent ran out of context and summarised it is trained on as the conversations the model was really
  sent, one per context window, each turn once. It was one long conversation the model never saw. `rl_update
  summarised=skip` leaves such attempts out. One whose record does not say where it was cut trains nothing, and no
  longer stops the update for the rest of its task; attempts with no record of it at all are counted and said.
- Checking tasks is no longer reported as a model's score ("0/40 passed" when doing nothing was meant to fail).
- `sample_run` in a container first runs each task's own controls there, once per task, and sets aside the ones that
  fail, with why. `check_tasks=false` skips it.
- The data review looks at what a step uses: an RL update's own attempts and settings, every round, or the `data` a
  plan step names, instead of everything in the project. A training step is held back once so the verdict can come
  first; the same call again goes ahead. A review is still never a refusal.
- An update about a running job is dropped when the job has ended before the agent reads it.
- For a model it picks itself, the agent searches what is out now and defaults to the newest that fits; the plan shows
  each model's release date (`models` on a step).

### One Live view, no tabs
- The Plan, Data, Metrics and Runs tabs are gone. Live shows what matters now in full (a plan to approve, what runs, or
  the newest of the data explained, a score, a result, a failure) and folds the rest to a line each, open in place.
- The plan is drawn as a whiteboard, boxes and arrows with parallel steps stacked, before and after you approve it. It
  follows the work; a box opens to what the step came to, the full plan is a click away.
- Where a step stands is worked out in one place, from every run it had, and the board, the full plan, the counts and
  the agent all read that. Before, each judged by itself, and a step stopped and run again said failed for good.
- A job is never filed under a guessed step. The agent names it (`item`); when it does not and several fit, the job runs,
  shows as "not on a step yet", and the agent is asked. `plan file` moves a job to its step at any time.
- Everything that runs is on the board: beside the steps when it belongs to none.
- A job that was stopped says stopped, not failed.
- A failed job stays at the top until its step works or the plan drops the step. While the step runs again it steps
  aside, and comes back if that run ends badly too.
- Live stays away until there is something to show, and never moves while you read further down ("Scores are in ↑").
- A page's card in the chat shows it in Live instead of leaving the chat.
- When the agent read `data/explain` and made no page, it is asked once to make one.
- A revised plan keeps the work that runs, without the old price or approvals, and keeps a step's successful run even
  when a later rerun failed.
- Scoring the base never completes the step that scores the trained version. `plan file job=<id> step=none` says a job is
  for no step, and the agent stops being asked.
- A subagent's jobs show in the chat that started it, and a step that failed several times shows its latest failure.

### Research and brainstorming show in Live
- After reading sources or comparing directions, the agent keeps one Live page with what it found, the options side by
  side, what is still open and its sources. Before, it did so only when asked, and Live stayed away.

### Live is right even when the agent writes nothing
- What Live says about the work (what runs, what failed, how each job ended) comes from OpenTrain's own records, in
  an order the app decides. Before, any page saved to Live took the main place: filing the recipe again hid the notes.
- The agent's page says when results came in after it was written.
- Every kind of running job says when it has shown no new progress for five minutes (`active_at` on `/api/job`), and
  when the page is reconnecting. Before, only sampling and scoring jobs did.
- Jobs, plans, questions and who is working are read again every few seconds, not only on an event, so a missed
  event or a failed request no longer leaves Live showing old work.
- A job that failed partway says so next to what it had measured. Jobs a subagent started show in its chat's Live.

### The agent draws the graphs of its jobs
- `run command` takes `view`: the graphs the person watches, designed by the agent. It picks the kind (line,
  area, points, bars, spread, histogram, table), what goes on each axis (any printed field, text too), the colours, what
  lies over what (layers, a second scale, another job's rows), one panel per value, reference lines, and how many graphs.
  OpenTrain chooses none of it. A job with nothing to draw says so and why.
- Everything a job prints on `OPENTRAIN_METRIC` lines is kept, text and file paths too, not only its numbers.
- The agent sees its graphs: once the first rows are in, again after the provider runs the job again, and at the end, with
  a picture and what they show as facts (a field never printed, every value 0, a line whose steps went back).
- A graph that cannot be drawn never stops the job. The job starts and its result says what was not drawn and why.
- After the provider runs a job again, sums, averages and counts take, at each place on x, only the latest start that
  printed anything there. Work done again counts once, and what an earlier start alone printed stays. The graph says how
  many rows it leaves out and how to count them too.
- A graph is drawn once for everyone who looks at it, and again only when a new row has come.
- `jobs charts` shows the agent that picture at any time and redraws the graphs, running or ended, from every row already
  printed. A rerun's graph can take in the failed run's rows. Its old arguments (`live`, `metrics`, `why`, `x`) are gone.
- A line never joins two loops, two starts or two jobs. A loop that counts again (the next model) no longer leaves the job
  at 100%: it shows the count it is on, and no percentage, since nobody said how many counts there are.
- Loss and reward curves keep the whole run. They kept the newest 200 readings, so a long run lost its beginning.
- A finished or failed job keeps its graphs in Live and on its own page.
- A graph can open the files its rows are about (`open`): click a point, a bar or a table row to play the clip, watch the
  video, see the image or read the text, also while the job still runs on Modal. A clip shows its
  loudness, filled in as it plays; clips opened together share one scale of time and loudness, so two models can be
  compared by eye and by ear. Only a file a row names, inside the job's
  own folders, opens. The agent is told when a path it printed cannot be opened.

### Shared data is explained before it is judged
- New skill `data/explain`: "check this out" or "what is this data" gets what the data is, one real row in plain
  words, how the files connect and what a model could learn from it, then its problems, with one page in the Data tab. Field meanings are checked
  against the rows, and the ones that are guesses say so. Before, such a message had no playbook.
- `scripts/data_explain_eval.py` compares two checkouts on datasets whose meaning is known, and checks that the skill
  loads when it should.
### A failed setup is not a result, and says why
- A custom `image` with its own entrypoint (a model server's image) runs the job's command: the entrypoint used to
  swallow Modal's start command, and the job stood at "running" with nothing behind it. An image with only `python3` works.
- A job whose container ends at startup again and again is stopped after three, and fails with what the container said.
- GPU time counts from when the job's container is up, not from the launch: an image build or a queue is not GPU time.
- A script that hits an error, goes on and finishes (it declares more progress, exit 0) succeeded; the errors it passed
  are named in its result. It used to be marked failed.
- An attempt whose box failed before the agent started (a download timeout, a slow build) is set up again, in
  Docker too: once if it took long to fail, up to four times if it failed quickly, as on a patchy connection. An
  attempt the model made is never repeated.
- `opentrain serve` logs a request before it sends the answer, so the log keeps their order and a client that hangs up
  is still in it.
- `tasks rewrite mode=check` reads a commit task's description against its tests and lists what they check that it never
  says; `mode=complete` adds it. Mining says how many tasks nobody has read this way.

### Two recipe rules become options, and a dead job frees the final test
- A dataset's licence no longer rules it out of a recipe: it is stated beside the dataset, which is an option to try.
- Retraining the chosen recipe on the run's own dev rows is an option with its price, not a step every run takes.
- A final test whose scoring job died can be scored again. It was refused for good as "being scored now".

### `research map`: how others do it, from sources that were opened
- An open question ("how are people doing this", "what exists") can start an explorer in the background. It comes back
  as a table: each approach, its model and what that was trained on, how it works, what was measured, and the links it
  opened. An approach with no opened link is refused.
- A `recipe design` in the same chat starts from the map. The `OPENTRAIN_EXPLORE` switch, off by default, is gone.

### Research shows everything it finds, and reads pages whole
- A search listed 10 leads and only counted the rest (often 150 or more). Every other lead now comes in one line under
  `more_leads`, by source, with its stars or likes and its link. The lead of a `recipe design` gets them too.
- `research search` also searches models on the Hugging Face Hub, by what their cards say and by name.
- `webfetch` and `research page` are one reader. `webfetch` used to get "JavaScript is not available" from X; it now
  reads X posts, Reddit threads, repositories and model cards as `research page` does, and takes `find` and `offset`.
- Pages come up to 24,000 characters at a time (was 6,000), and a long one is read on instead of losing its middle.
- An address on this machine or its network is known by where its name leads, is never handed to an outside page
  reader, and a public page cannot redirect a read to it.
- Two threads of one site (`item?id=1` and `item?id=2`) are two links, and a page that answered with a bot check does
  not count as opened, so neither can be cited unread.
- Claude Code and Codex are told to take tool results as long as OpenTrain gives; Codex cut them at 10,000 tokens.

### Data pages draw the finding, and their numbers read right
- Two new page blocks: `split` (one whole in up to six parts, each share on its part) and `matrix` (counts of one
  thing against another, shaded by size, with agreement outlined). Bar charts can grey out what is not the point
  (`highlight`), keep thin bars with a rounded end, and say each bar's value on hover.
- A bar's end shows one number. Its `note` is a line under the name, so a score of 4.47 from 36 rows no longer
  reads "4.4736 rows". A unit that is a word ("rows") is named once on the axis or grid, never glued to each number.
- A `flow` without a `state` draws parts (files and what is made from what) with no "Planned" status.
- `artifact/design` says which picture answers which question, and `data/explain` asks for the finding itself
  drawn as a comparison, on one page of kind `data_explain`.

### Training runs on the built-in trainer by default
- A plan step that trains with a script is planned as a `run dataset` step when the built-in trainer has its method,
  and the agent is told. `script_why` on the step (what the trainer cannot do) keeps the script. Before, a note about
  the built-in trainer was only given for a researched recipe, so agents that wrote their own recipe never saw it.
- `settings.init_from` (a version, such as `v3`) goes on from an earlier version with Unsloth as well as OpenTrain's
  own loop: SFT then RL without a script. A loop that cannot do it refuses, and an adapter that does not fit stops the
  run: neither trains from the base model unsaid. Another method or dataset starts the optimizer fresh.
- What an earlier or averaged version learned from counts when the gate checks held-out rows.
- `eval pick` scores several versions on a frozen test's practice slice in one job, and can average their LoRA
  adapters into a new version (exact, or cut to the rank the server loads, with what that lost).
- `eval general` asks the base model and a version the same 300 public questions (MMLU, IFEval) and reports what
  training cost, per skill. `ship promote` says when it was not checked; it never decides.
- vLLM's DeepGEMM kernels are off in every image: they stop vLLM at start when the package is missing. A Modal client's
  closing "Timed out waiting for final app logs" is no longer read as why a job failed.

### Claude Opus 5.6 and Sonnet 5.6
- Opus and Sonnet can each be picked as 5.6, 5.5 or "latest", on a Claude Code login or an Anthropic API key (a key
  has the versions only). "Latest" is whatever the installed Claude Code runs, and the picker no longer guesses its
  version number.
- With an Anthropic key and no model chosen, chats run on Opus 5.6 (was 5.5). Prompt optimization reflects with it too.
- Opus 5.6 refuses a chat whose earlier turns changed, as they do when a long chat is compacted. On an API key,
  OpenTrain now sends such a request again and lets the API drop the thinking that no longer matches.

### Approvals and sign-in secrets stay with the person
- A chat whose rules allow spending, uploads, promotion or serving can only be started by the person, as an
  autonomous one already could.
- The file tools no longer open saved keys or the sign-in key (the shell already could not).
- A downloaded tar archive cannot write outside its folder.

### The agent sees a sampling or scoring job's attempts while they run
- `jobs status` on a sampling or scoring job gives `attempts`: how many finished and how each ended (passed,
  failed, timed_out, ...), minutes against the attempt limit, tokens in and out per attempt, how long the
  running ones have gone, and `server`: the model server's own load (requests running and waiting, KV cache
  use, output and prompt tokens per second, prefix cache hits), read from vLLM's `/metrics` only while the
  attempts run, so a reading never starts a stopped server.
- The agent is woken once the first wave of attempts has finished (as many as run at once), with those facts.
  Before, nothing reached it until the whole job ended: on 21 Dec a 484-attempt job had 7 of its first 8
  attempts time out, and the agent heard nothing for what would have been hours. `wake_on_attempts` on
  `run sample` and `eval version` (first, a number N, or none) and `jobs watch` on a running job change it.
- No more "do not poll": the rule in the agent's prompt, the "Do not poll" on job starts and the guard that
  ended the agent's turn after six checks of a running job are gone. When to look at a running job is the
  agent's call; a call that returns the same result again and again still ends the turn.

### A job ends as its work did, also across a restart
- A command job keeps its exit code on disk. After a server restart a crashed one is recorded as failed (it was
  recorded as succeeded), and one that finished while the server was down is recorded with how it finished (it was
  recorded as failed).
- A process id that now belongs to another program is not followed, and never stopped, after a restart.
- An error while reading what a job showed no longer leaves it running forever or its chat never told.
- Deleting a chat stops the jobs it left running, which nothing could show or stop afterwards. A training run ends at
  its next step and keeps its adapter.

### Data steps say what they did; judge a model on your own evaluation set
- The default data recipe for a dataset (`clean`) is now exact duplicates, overlap with held-out rows and
  malformed rows out. `near_dedup` is still there to add; it now leaves out the template rows share (an
  instruction or label list) before comparing, so rows that wrap different requests in one instruction are no
  longer near duplicates.
- A data step that takes most of the rows it got, or every row of a label, is named in the recipe's warnings:
  in `recipe defaults` (before anything is paid for), first in `dataset_train` (the first launch on such data
  says them and starts nothing; the same call again trains as asked), in the training set's manifest and on the
  model's page. Nothing is refused for it.
- The held-out overlap check reads each row's text, not its JSON (where escaped line breaks hid a verbatim copy of
  a multi-line prompt), leaves out each side's shared instruction, matches equal prompts of any length, and finds a
  short request's own words inside a training row.
- An eval of a dataset with no held-out rows names the datasets that have them. `dataset_promote on=<dataset>`
  (and the web app's "Judge on") gates on another dataset's held-out rows once none of them appear in what the
  version learned from: its training sets, the jobs it resumed from, and the system prompts of prompt versions.

### Test results an answer cannot write for itself
- Test files and test settings (`conftest.py`, `pytest.ini`, ...) are put back from the files themselves. Before, one
  the answer had committed or ignored in git stayed, and could call every test passed. Mined tasks carry their
  settings into the container and do the same there.
- Those files are compared by the task repo's git settings: a git filter an answer sets neither runs nor hides a change.
- A printed `PASSED` line no longer counts over pytest's own `FAILED`.
- The check for sealed text in training data reads rows as text, so a copied patch is found across its line ends.
- A judged task's checks run in the sandbox, without the person's keys.

### Sign-in on this machine too, and approvals only from the person
- Every API request needs a sign-in now, on localhost too: the browser signs in once with the link
  `opentrain web` prints (30 days); the CLI, `ot` and the agent's engines send the server password as before.
  Before, any process on the machine (a candidate model's shell included) could start a command job and read
  the keys back from its log. `OPENTRAIN_SIGN_IN` is no longer needed.
- Approving a card, a proposed step, the plan or a page's go-ahead, and turning on autonomous mode (or making a
  chat that approves for you), need your own sign-in: the browser from `opentrain web`, or `opentrain run` in
  your terminal. The server password alone is refused, so the agent cannot approve its own requests. For a
  browser on another machine, `opentrain pair --address http://<host>:<port>` on the server's machine prints
  your own link.
- Shells of candidate models, the teacher and grader scripts cannot connect to the server's port or read its
  password file (macOS; on Linux the password file is hidden).
- Job logs hide keys, as tool output already did.
- `opentrain model serve --host <not loopback>` needs `--password`; clients send it as their API key.

### Coding sessions train by default
- SFT on Modal picks OpenTrain's own loop when the rows are whole sessions or have turns marked `train: false`. It
  picked Unsloth, which cannot train them, and the launch was refused.

### No hand-drawn look left
The Excalidraw-style look was taken out of the app on Dec 15, but some of it stayed. Now it is all gone.
- Flow boxes on agent pages (`flow` block) are plain bordered rounded boxes, not a wobbly SVG outline.
- The bundled `excalidraw-diagram` skill is removed, and the prompt, `artifact/design` and `goal/coding` no
  longer send the agent to it. A project can still add its own page skill.
- The Excalidraw pastel colours, the wobbly cost tag, the Kalam font and the "Lettering" choice in Settings
  are gone. The test grid on a running job uses the theme's own colours.

### A spend limit holds for running work
- The limit a person sets stops running jobs of every kind when the chat's work reaches it, on every trainer. Before,
  only Modal training stopped; other work was only kept from starting.
- Training on Modal is asked to stop a little before the limit, so it can finish its step and save its adapter.
- A job followed after a server restart is metered from its own start.
- The file tools cannot write the spend record or the limit (the shell already could not), and a paid launch on any
  line of a multi-line command is seen.

### Spend, not a budget
OpenTrain now estimates each paid step and counts what each chat has spent. It no longer caps spend or
stops work over money.
- The Trainfile `budget` line is retired. An old Trainfile still loads, the line is ignored, and Settings no
  longer shows it. `kernel/budget.py` is now `kernel/spend.py`: the ledger records every reserve, settle and
  charge, and refuses none of them.
- Every chat shows one spend figure: GPU time plus the API calls its jobs make, with running work counted at
  its estimate. The agent's own model is not included. The figure appears on the `[Now: ...]` line, in the
  chat's spend pill, the top bar, `status`, the board and Settings.
- An approved plan never stops over money. If a step costs more than its estimate, or a step planned
  "priced after" gets its first price, the new price is recorded on the plan and the step goes on.
  - A step keeps the estimate the person approved; a higher price goes beside it (`priced_usd`).
  - The plan card shows each step's cost over all its runs (reruns included) against its estimate, with the
    number of runs, marked "over" when it went past.
  - Autonomous and unattended runs work the same way.
  - The plan spend limit, the 1.25x and 1.5x re-asks and the proposal grant slack are gone.
- What the approval covers is unchanged in scope:
  - Paid work the plan does not list asks the person, with its price (autonomous mode answers for them).
  - A proposal approves one job: a relaunch, or a second job under it, asks again. A plan page's go-ahead
    still covers its whole run.
- Overrun alerts never go quiet. A job's cost is reported at 1.5x and 3x its estimate, then at every doubling
  (6x, 12x, ...); a paid command's run time at 1x and 2x its `expected_minutes`, then every doubling. A rerun
  is also measured with its planned step's earlier runs against what the person approved for that step
  (`plan_step_over_*`). Each alert tells the agent to tell the person and not stop the job. A job that has
  ended is not reported as still running.
- Only the person stops paid work.
  - The Stop button asks a training job to end at its next step and keep its adapter, on trainers that can
    (Modal); elsewhere Stop cancels.
  - While it is ending, the button reads "Stopping at next step…" and a second Stop changes nothing.
  - Cancel cancels outright. A stop that has not happened in time (5 minutes; 15 for RL, rejection and
    distillation, whose steps sample rollouts first) becomes a cancel.
  - The agent's `jobs stop` keeps what a training job trained, like Stop; `keep=false` cancels outright and
    leaves no version. The ladder's stops cancel outright.
  - The stop note is written when the job ends, and says the adapter was kept only if it was.
  - The mid-run "over budget" kill is gone.
- Removed:
  - the agent model's own $50 cap (`OPENTRAIN_AGENT_USD_CAP`, `agent_usd_cap`, Claude Code's
    `--max-budget-usd`). The no-progress limit (8 idle turns) stays, in `kernel/idle.py`.
  - the command-job cost ceiling. Paid launches now need `cost_usd` and `expected_minutes` (see the alerts above); the job keeps running past them. `timeout_minutes` is a hard stop only when the person gave a limit (or as a hang guard on unpaid work).
  - GEPA's `max_usd`, the ladder's money cap and the rule that refused an untried rung.
  - the rule that refused dearer methods before cheaper ones were scored ("cheapest first"), and the
    `cheap_recipe_first` decision label.
  - cutting RL steps before launch to fit the money left (`fit_steps`, `steps_for`).
  - stopping evals, sampling and labelling part-way when money ran out.

## [0.3.0] - 2026-12-15

The first release on PyPI. Licensed under Apache-2.0.

### The gate's bar: exact tests, plain words, and a bar the person sets
- The dataset gate weighs fixed rows against regressed ones by a paired test instead of refusing on any single
  lost row, as the coding gate already did. Pass/fail rows use an exact sign test on the rows that changed
  (4 fixed / 0 lost on 30 rows no longer passes: chance gives that 1 time in 16); scored rows a sign-flip
  permutation test. Every verdict says it plainly: "better on 7 rows, worse on 2 of 100; a gain this size
  happens by chance about 1 time in 25, so it counts".
- The chance bar (1 in 20) is split over the versions scored on the same held-out rows, so the best of many is
  not shipped on luck. The prompt bar for training runs is picked on training rows when it can be.
- The Trainfile's `promote` line sets the bar in plain words: `no row may regress`, `chance 1 in 100`,
  `gain of at least 2 points`, `any gain`, `each version on its own` (docs/REFERENCE.md, "The gate's bar").
  The older default line (`..., no task regresses`) reads as the new default; write `no row may regress` to
  keep the strict rule.
- Held-out evals: one budget per model per dataset, whatever settings each ran with; the inference settings and
  system prompt are fixed at the first held-out eval (the agent is told to make a new dataset instead).
- Two evals answered through different paths (one batch on Modal, one request per row) are not compared when
  both could have been batched; otherwise the verdict says the paths differ.
- Recipe ladder: dev slices of 30-100 rows; a rung its dev slice cannot decide is "undecided" (the climb goes
  on), not "no gain"; dev-slice and undecided comparisons never set another project's recipe.

### Coding SFT on your own sessions: one verified request at a time
- `run build` trains the person's traces one request per example, not whole sessions. A request is kept when it
  changed code (an edit or write, or a shell command that writes a file in the repo), its checks passed, it was
  committed or it ended well, the person did not stop it or push back, and it stands alone (a later request that
  answers the agent, points back at the chat or is under 12 words is a follow-up: see below). Chat and
  investigation requests are dropped, not masked. Each kept request ends at its last edit or passing check,
  then `Done.`: the explanation to the person and anything after is cut. `traces.max_chat_fraction` is gone.
- Such a set trains at 32k tokens by default (capped at the model's context). A longer example is windowed;
  a window that stops before the request's real end has no loss on its last turn, so no window teaches stopping.
- Build diagnostics add the share of examples ending in a verified edit (passing check, commit, a teacher's
  verified pass: read from `verified: true`), loss tokens on edits, tool work and talk, sources (session,
  teacher, other) and how many examples are windowed.
- A follow-up request ("ok now do the same for dicts") that changed code and passes the same rule is kept, with
  up to 3 earlier requests of its session as context nobody trains on (each one's prompt, the edits it made and
  its last reply; at most 4000 tokens), then its own work. It counts as verified only on its own checks or
  commit. A follow-up whose earlier request was left out of its session, or is too long, is dropped; one whose
  context touches a sealed task's files is held back. Chat and investigation requests still never come in.
- Every request row gets pi's current system prompt and tools, no reasoning text and runtime-clipped tool
  output. A request over 60 model turns or 32k tokens is left out (not windowed), and so is a repeat (same
  request text, same files edited).
- The person's requests are at most half of the examples and of the loss tokens when there are teacher passes
  (recipe `traces.max_share`, default 0.5; verified ones are kept first). Diagnostics report the mix (examples
  and loss tokens by source), follow-ups and how many requests the cap left out.
- Training (`run train`, smoke runs too) refuses a coding SFT set under 30 examples or under 60% ending in a
  verified edit, before anything is asked or spent; `override_data_check` with a reason trains anyway and
  records the reason.
- Before the sealed eval of a trained version, a canary runs it and the base on five training tasks (never
  sealed) and compares edit rate and tool calls. Less than half of the base's on either: the sealed eval is not
  started and no eval is used. The base's canary is kept. This replaces the five-sealed-task behavior check.
### Verifiers graded per test, environments made once per repo
- Mining records pytest's per-test outcomes: `fail_to_pass` and `pass_to_pass` in `controls.json` (and
  `tests/expected.json` for the container's test.sh). Answers are graded on them when recorded (every
  fail-to-pass test passes, no pass-to-pass test breaks), else by exit code as before.
- A task whose noop only fails to import or collect its tests is marked `weak`: it trains, it is never sealed.
- The reference runs 3 times; disagreement rejects the task as `flaky`.
- A uv project's environment is synced once per repo and lockfile into OpenTrain's cache and cloned into each
  box (a failing sync is tried once); the setup is kept in the task's `meta.json` and the Dockerfile syncs the
  same extras. `environment` rejections end with "To fix:" (the extra declaring a missing module, the compose
  service to start, the failed sync and its error); sqlite path errors are no longer called a missing service.
- `tasks lint` stores the controls of tasks that still hold, so older tasks get the new fields.
### Good tasks and teacher traces
- A task from a commit whose coding session is linked now takes the person's own request from that session as
  its instruction (verbatim, scrubbed), in place of the commit message; the commit message stays when nothing
  links, when every linked request leans on the chat before it ("no so why was it slow?") or fails the
  instruction check. task.toml's `[opentrain]` records `instruction_source` (`session` or `commit`). No model
  rewrites anything.
- `tasks teach`: a teacher model attempts training tasks k times (default 2) in pi, in each task's container as
  the eval runs it, graded by the task's tests, as a job with k/n progress, priced first (`estimate=true`),
  held against the budget and covered by a `teach` plan step. Teacher: Claude through pi on the person's own
  Anthropic key (default; no key says how to add one), `anthropic/<model id>`, or `modal:<Hugging Face id>`
  served on their Modal account. Passing attempts are saved as pi-format attempts that `run build` takes
  (`from_teacher`), each with its task id and verifier result. Each task gets solved k'/k in meta.json.
- Before the eval is picked, `tasks teach` checks the eval candidates (what `tasks pick` would seal, with a
  margin) for solvability only: graded, then deleted, never written as traces. Each task's meta.json gets
  `teacher_solved` (k'/k) and `unsolvable` (every attempt graded, none passed) for the eval pick to read. Works on
  generated tasks (with a start patch) too. Sealed tasks are refused outright.
- `tasks teach` can run Claude Code on the person's Claude subscription: `teacher=claude-code`
  (`claude-code:<model id>`), Harbor's claude-code agent in each task's container on a token from
  `claude setup-token`, stored with `ask key` service `claude_subscription` and passed only to that Harbor run
  (never exported, redacted from logs). Its passes are translated from Claude Code's session log into pi's tools
  and train like other teacher passes; a pass with a step pi cannot express is kept as an attempt but not
  trained, with the reason. No API charge: 3 attempts at a time, and when the plan's usage or rate limit stops an
  attempt no new one starts and the job says "plan limit reached: X of N tasks done" (the rest stay undecided for
  the next run).
- `tasks teach` can run the person's own signed-in Claude Code on this machine, with no token and no question:
  `teacher=claude-local` (`claude-local:<model id>`, default sonnet). Each attempt runs `claude -p` (Read, Edit,
  Write, Bash, Glob and Grep only; no subagents, web or MCP) in a fresh copy of the task's starting state under
  `ot-teacher` in the temp folder, built as the local box builds it, and is graded there by the task's own tests
  (test files restored from the task, fail-to-pass and pass-to-pass when recorded). Passes become pi rows the
  same way as `claude-code`'s; 3 at a time, the same plan-limit stop, no API charge, no Docker needed. Claude
  Code keeps no session of these runs (and any it left for the temp folder is deleted), and `traces import`
  skips sessions whose folder is under `ot-teacher`, so teacher runs never count as the person's own work.
- The default teacher is `auto`: Claude through pi when an Anthropic key is set, else Claude Code when a
  subscription token is stored, else the person's own Claude Code when `claude` is on PATH, else it says what
  to set (the estimate then prices both).
- The teacher's price scales with the tasks' agent cap (a 5 min level 1/2 task is about a third of a 15 min
  mined one), and after a paid run the measured cost per attempt is kept and used by later estimates; the
  estimate says which basis it used.
- `opentrain web` lists a TODO with the install command when the Trainfile trains on Modal and the `modal`
  package is missing from this install.
### Short coding tasks in three levels
- `tasks generate` makes levels 1 and 2 (`levels`, default "1,2") from one environment at HEAD: level 1, generated
  bugs (half show the failure output, a quarter hold two bugs in one file; bugs failing more than 10 tests or only at
  import are dropped); level 2, small real commits (at most 3 non-test Python files and 60 added lines) undone at HEAD, kept when
  the tests pass clean three times and fail on an assertion without the change. Checks run 4 at a time with a 10 min
  cap; agents get 300 s on these tasks. Level, knobs and drop reasons are recorded and reported per level.
- `tasks pick levels="1,2"` seals about 7 level 2 and 8 level 1 tasks of 15, one per function, files spread, and sets
  aside every training task that targets a sealed task's file; later generation leaves those files alone. Tasks whose
  tests fail only at import, or that no teacher solved, are never sealed.
- Fixed: checking bugs could read a stale `.pyc` when a bug of the same size was written and undone within a second,
  so caught bugs were sometimes reported as not caught (and the reverse).

### A chat picks its GPUs, like its model
- `cook trainer serve_gpu=... train_gpu=...` sets this chat's serving and training GPUs; the Trainfile's `serve gpu`
  and `train gpu` are only the defaults for new chats and the command line, and are never rewritten. A deployed
  Modal server moves onto the chat's serving GPU at once; Before and After are scored on it (the evaluator gets
  it with the chat's model). Outside a chat, a server keeps the GPU it is on unless the Trainfile names one.

### Plain messages
- About 100 messages the agent or the person reads were rewritten to say what happened and what to do next:
  refusals, reminders, job notes, tool and argument descriptions, skills, slash commands, CLI and API errors
  and app copy. Gone: incident history, internal names the reader cannot call (`/connect`, `job_start`,
  `data_build`), shouted rules and a scolding prompt heading. Wording only; no behaviour changes.
- A test scans the prompt, skills, slash commands, tool and verb descriptions, message constants and raised
  messages for incident dates, bench and PR references, doubled words, scolding and shouting.
### A dataset's training set is cooked by a declared data recipe
- `run dataset` builds its training set through a data recipe, the same `DataRecipe` coding data uses, now
  with a `dataset` kind. Default (`clean`): exact duplicates, near duplicates (`near_dedup:0.9`, word
  3-gram Jaccard over prompts, pure Python), rows close to a held-out row (`decontaminate`, the 13-gram check
  the training gate runs) and malformed rows (`format`) out. More steps: `min_chars:N`, `grader` (keep rows
  whose answer passes the dataset's grader), `teacher` (keep a teacher's answer only where the grader passes
  it against the row's original reference), `rejection:<eval ids>` (training-row evals as samples: keep the
  passing answers; a verdict graded against an older reference or grader (its spec or its code, such as a reward file edited in
  place; an eval saved before grader fingerprints counts as older) is graded again when the grader is
  local, else the sample is not used), and `mix` with weights across datasets, seeded. Presets `clean`, `graded`,
  `teacher_checked`. Each step reports how many rows it dropped, why, and a few training ids; held-out rows
  only ever appear as counts.
- `cook set` with `data.recipe` declares the data recipe, checked when declared; `run dataset` uses exactly
  that one (`run build` too, when it fits coding data), and `cook recipe` shows it. Before, `cook set` was
  free text nothing read.
- Contamination no longer just refuses training: the decontaminate step removes the overlapping training
  rows. The training gate's check still runs, and when a recipe without that step leaves overlap it refuses
  with a count, no longer listing held-out row ids.
- The data recipe's hash is recorded on the training job, on the version it makes (`recipe_hash`) and in its
  recipe-ledger row, and the scoreboard shows it per run, so data recipes can be compared by score.
- Labelling keeps provenance: a relabelled row keeps `original_reference` and a `labels` history (who: the
  teacher model, the agent or the person; how; when). `data show row_id=` shows it.
- `data search` asks Hugging Face and Kaggle at once and returns one ranked list of candidates with license,
  size, and for the best Hugging Face ones a sample row and its format match (prompt+answer, prompt only,
  preference). The prompt and the `data/find` skill say a search is worth it when a goal's data is thin, not
  only when there is none.
### You can read your own sealed items; the agent still cannot
- The web app opens a sealed coding task in full for the person: what it asks, its repo and commits, its test
  command and verifier, and how the base model and each version did on it, attempt by attempt (Tasks, a model,
  Scored on). A sealed trace example (a sealed task came from that work) opens the same way. Each says
  "Sealed: only you can see this. The agent and training never do."
- Sealed content is served only to a browser signed in by the link `opentrain web` (or `opentrain pair`) opens:
  a one-time link the terminal signs with the cookie key on disk, which sets a second, person-only cookie. The
  server password, a cookie from `/api/pair` and no credentials at all get 403 (`/api/sealed/...`).
- `/api/board/grid?reveal=1` (held-out rows' prompts, references and every model's answers) now needs that
  cookie too. Before, any client with the server password could read it, the agent's tools included.
- The agent's shell sandbox also walls off the cookie key, so it cannot sign itself in as the person.
- The person's sign-in is signed only with the random cookie key on disk. If that file cannot be read or made,
  person links and cookies are refused and sealed items answer 403 saying how to fix the file; the server no
  longer falls back to a key worked out from the password (which the agent holds) for them.
- `opentrain web` on this machine now opens a one-time link instead of the bare address; the address keeps working.
### Training recipes: honest quotes, a memory across projects, any model, weights you can take away
- RL and distillation quotes on Modal are much lower and say why. The Qwen3-4B, 400-row reasoning RL run
  quoted $16-17.50 is now $2.02: about two passes over the prompts (50 steps, was 100), a sampler that slows
  with the square root of model size past 4B (was half speed per 2B), training tokens counted once, the GPU
  Modal tries first priced for its own time (was the dearest GPU's rate on the first GPU's time), and a 10% pad
  (was 30%). RunPod's quote shares the time estimate ($2.32 for the same run).
- The quote shows its breakdown (steps, answers, tokens sampled and trained, minutes, start-up, the dearest GPU)
  in `dataset_recipe`, the launch estimate and the launch result. A passed smoke run of the same method now
  prices the full run from its measured seconds per step for every method, not only SFT.
- An RL or distillation recipe quoted above the budget left gets the most steps that fit, and says so ("steps
  cut from 50 to 34 so the run fits the $1.50 the budget has left"). Steps the agent sets are not cut. The
  steps are fitted with the agent's own settings (samples, prompts per step, teacher, epochs) already in the
  recipe, the same way in `cook recipe` and `dataset_train`; when not even 10 steps fit, `dataset_train`
  refuses with that reason instead of launching a run the budget hold would stop.
- The recipe ledger records the full recipe (method, epochs, rank, learning rate, batch size, max length, seed,
  steps, samples), the trainer, the base model's size and the training data (hash, data recipe hash, rows), and
  keeps a machine-wide copy in the OpenTrain home. `dataset_recipe` starts from past runs of similar work (same
  task kind and method, a model half to twice the size) when one gained for certain with other settings, and
  says "based on N past runs: ...". `ledger.priors(task_kind, model_size, method)` reads them.
- Whole-session SFT works on Modal and RunPod (it was refused at the estimate: "whole-session SFT with masking
  and lossless windows currently requires trainer tinker"). Turns marked `train: false` by the coding data
  filters are context, not targets, and a session longer than max_tokens is split at message boundaries into
  windows, as on Tinker (`recipes/data/windows.py`): each trained turn once, with the system prompt and the
  latest user message, nothing truncated, a turn too long for any window left out and logged. The job log
  says how many windows the sessions became; the estimate counts the windowed tokens. Trainers that cannot
  honour masks (local, Fireworks, the TRL/ART/SkyRL loops) refuse at the estimate and say where they train.
  RL or distillation on agent traces is refused before launch.
- Any Hugging Face model: `trainer_set` reads a base model not in the catalog from the Hub (architecture, size,
  text or vision, context, chat template, thinking), caches it in the OpenTrain home, and refuses an id the Hub
  does not have. Recipes and GPU sizing use that size instead of guessing 8B from a name without one.
- `export` with `version` downloads that version's LoRA adapter from the Modal volume (or a local folder) into
  `<out>/weights/<version>`; `push_to` uploads it to a Hugging Face model repo (private by default) after the
  person's approval. The finished-job message says how.
- `backends` marks TRL, ART, SkyRL and River as untested on a real GPU.
### Dataset evals: one batch on Modal, no hangs, any model
- An open model on Modal (`modal/<id>`, a version trained there or registered from outside) is answered in one
  batch: one Modal function loads vLLM once (the pinned version) and answers every row with `LLM.chat`, with
  the dataset's system prompt, the model's chat template, the thinking switch, `max_tokens`, greedy sampling and
  the adapter as a `LoRARequest`. Only prompts go to Modal; answers are graded here as before and held-out
  answers stay sealed. Its GPU time is held from the budget first and charged at what it ran. `batched=false`
  sends rows to the model's server one request each, as before.
- Other models get more requests at once, by provider (Claude Code 4, APIs 8, Fireworks and Tinker 16, our own
  servers 32) instead of 4 for all; `OPENTRAIN_EVAL_CONCURRENCY` sets it.
- An eval no longer hangs: it has a deadline for the whole job (`OPENTRAIN_EVAL_DEADLINE`), fails with "stopped
  answering at k/n rows" when no row is answered for ten minutes (`OPENTRAIN_EVAL_STALL`), stops at once after
  three requests in a row time out, checks a server we host is up once per eval instead of once per row, and a
  cancel returns at once instead of waiting for rows in flight. A batch that stops is stopped on Modal too.
  Progress is rows done.
- `ship register` makes weights trained outside OpenTrain a version: a Hugging Face model (merged or not) or
  LoRA adapter, or a LoRA adapter on the opentrain Modal volume, with its base model. It checks they are there,
  reads the adapter's base and rank, and records where they came from (`origin`, with the Hub revision). Dataset
  evals and the gate then work on it. A whole model from Hugging Face is also served as a base on Modal; an
  adapter outside `adapters/<name>` on the volume is evaluated but not served yet.
### Task mining shows its work and reports honest numbers
- `tasks_mine` writes each line to the job's log as it happens, one per session it tries, and its progress
  follows the work: sessions judged, then tasks certified. Before, the log stayed empty and the bar jumped
  from a fixed message to done.
- The mining counts describe this run: new tasks (and how many of them were sealed), tasks already in the
  store, rejections and skipped sessions, each with their reasons. The store's totals, by source (session,
  commit, generated) and by repo, are a separate line and a separate `store` field. The result no longer
  has `log`, `train`, `heldout` or `reasons`.
- The personal-eval report gives sealed and training tasks per repo, and says when one repo holds more than
  half the sealed tasks.
- `personal_eval` step focus takes `balance: equal`: no repo then seals more than its equal share of new
  tasks (tasks already sealed stay sealed), and `eval_request` adds `macro_pass_rate`, the mean of the
  per-repo pass rates, beside the pooled one. Every held-out score now carries `pass_rate_by_repo`.
### A job's result is true, and the agent learns why it ended
- `job_command` carries `pipefail` into scripts it runs (`bash run.sh` with `python train.py | tail -5` no longer
  exits 0 on a crash), and a log that ends in a traceback cut short (frames without the "Traceback" header, a
  lone `ValueError: …` last line, the OOM killer's `Killed`) counts as a crash.
- A metered command job (`usd_per_hour` or `cost_command`) is stopped at a ceiling with headroom (half again its
  `cost_usd`, at least $0.50 more, never past the budget left), the agent is warned once at 80% of it with the
  job's progress, and the job fails with "stopped at its cost ceiling ($X of $Y) at <progress>; raise cost_usd…".
  A timeout fails the same way. Both used to end as a bare "cancelled".
- Detached or deployed provider work (`modal deploy`, `modal run --detach`, `sky launch`) no longer ends
  "succeeded, Exit code 0" at its timeout or ceiling: it fails with that reason, and a cancel ends as cancelled
  ("cancelled by the person" or "by the agent (job_stop)"). For Modal, the app's state is read every minute; an
  app that stopped on its own ends the job, saying its outcome was not seen.
- Failure kinds: HTTP status codes count only in an HTTP context ("step 401/500" is not auth), and a known crash,
  out-of-memory or refusal anywhere in the log wins over a later ordinary line. The job-ended message puts the
  cause and fix before the log tail.
- A sampling or eval job where nothing was graded fails ("nothing was graded: none of 3 attempts got a verdict
  (how they ended: …)") instead of succeeding with "0/0 graded". A dataset eval's errored rows count as ungraded.
- Local jobs get the running-job warnings backend jobs had: quiet for 15 minutes, a NaN loss in the log, cost past
  the estimate. The warning carries the log tail.
- `job_command` runs with the known-crash settings (`VLLM_USE_FLASHINFER_SAMPLER=0`, hub kernels off) unless the
  user set them; a Modal app whose image runs vLLM or transformers without them is named at launch with the
  `.env(...)` line to add, and the FlashInfer and hub-kernel fixes give that line too.
- A paid job with no cost signal says its cost is an estimate.
### The recipe ladder runs, not just reads
- `run ladder` climbs a dataset's recipes cheapest first: the base with a hand-written prompt and GEPA (at
  once), then SFT, then OPD, rejection sampling or RL where the recipe has them. Each rung is an ordinary job,
  scored on a dev slice of training rows kept out of every rung's training; the climb stops when a rung meets
  the goal, when the next rung's estimate is more than the cap has left, or when a training rung does not beat
  the best so far beyond noise (paired bootstrap). Only the winner is scored on the held-out rows; the gate
  stays `ship promote`.
- The ladder is one plan step (new kind `ladder`) whose estimate caps every rung, approved once; the step shows
  each rung's result. The chat is woken once per rung with a table (rung, dev score and interval, cost,
  minutes, decision) instead of once per job. Each rung is a row in the recipe ledger (`split: dev`, left out
  of the scoreboard).
- `run dataset` refuses SFT before a scored prompt version on the dataset (where the base model can be called),
  and OPD, rejection sampling or RL before a scored SFT run, unless `skip_reason` says why; the reason is kept
  with the job, the plan step and the ledger row.
### One approval is enough, and every GPU a job starts is seen
- `opentrain run --yes` approves the plan too (as its help said), so the first paid step no longer waits for
  an approval nobody can give. A plan set in such a run is approved at once, recorded as `opentrain run --yes`.
- Every refusal from the plan or a permission names its gate (`plan gate`, `plan scope`, `plan spend limit`,
  `permission gate`) and the one action that clears it. An unattended run without `--yes` is told nobody can
  approve, instead of "wait for the person".
- A job that failed twice the same way, in a chat nobody answers (autonomous mode, `--yes`), may run again
  once its input changes (other arguments, an edited script: command jobs record a fingerprint). Unchanged,
  it is refused; after three such refusals autonomous mode turns off and the agent is told to sum up, instead
  of the chat stalling silently.
- A proposal's approval (its grant) is kept in the project's record, so a server restart no longer forgets it.
- Modal apps a `job_command` starts, whatever their name, are put down to that job (the workspace's app list
  before and while it runs): `opentrain gpus` lists them with their rate, flags them LEFTOVER once their job
  is over (never stopped behind the agent's back), `gpus --stop` stops them, and the billing reconcile
  replaces the job's estimate with what Modal charged for them. An app that outlives its job stays billed
  to the job until it stops: the budget gets each hour as Modal bills it, and the job's cost is final only
  once every app it started has stopped and its last hour is billed.
  The ledger keeps one correction per job, set to the latest bill less the estimate, so a retry or a
  larger bill after a failed job write never charges an earlier correction twice.
- The serving state and the GPU registry are changed under a file lock and replaced atomically, so two
  servers adding adapters to one base no longer drop each other's. The agent's `gpu_stop all=true` stops
  only its own project's GPUs and leaves a server other projects used in the last six hours running unless
  named; `opentrain gpus --stop` says when a server it stops served several projects.
- A base model name longer than 40 characters gets a short hash in its server's app name, so two such
  models no longer share a server. Shorter names keep theirs; a server already deployed under a cut name is
  reported as gone and needs `serving_start` once.
### What the agent reads: shorter, said once, and a way to report OpenTrain's own problems
- Autonomous mode ends a finished run instead of nagging it: once a version shipped through the gate, or the
  approved plan has no steps left, no reminder follows, and a closing offer ("Anything else you want me to
  try?") is not treated as a question. Reminders are capped at six per chat, not six per turn.
- `status report` records a problem with OpenTrain or its environment (a call that fails without saying why, a
  description that does not say what a call needs, a credential that does not work, a result that looks wrong)
  as a `problem` record; `opentrain report` lists them. The prompt tells the agent to report and carry on
  instead of working around OpenTrain.
- The train agent's prompt is about 4.2k tokens instead of 6.4k (5.4k instead of 8.1k with the environment and
  skill list): process scripts, capitalised mistake labels and the mandated research hand-off are gone; the
  boundaries (sealing, budget, approvals, the gate) stay. The sketch style is no longer added to every train
  chat and every resumed Codex/Cursor turn; the prompt points to skill `excalidraw-diagram` instead.
- Calls are named once: text already in verb form is left alone (`tasks repo_env` no longer becomes
  `tasks tasks repo_env`), and argument descriptions name verbs, not internal operations (`goal_set`).
- An argument two actions of a verb share says what it means for each (`status`'s `goal` no longer says "leave
  it out" for `status goal`, which requires it).
- The shell, `glob` and `grep` also refuse OpenTrain's code when it is reached through a relative path, a
  `dist-packages` install, or Python asking where it is (`inspect.getsource`, `opentrain.__file__`,
  `pip show -f`); the refusal names the verb that helps instead.
### The agent's own model costs less and cannot run away
- Anthropic engine: the conversation is cached, not only the system prompt (a rolling cache breakpoint on the
  newest message), so each step reads the history from cache instead of paying for it again.
- The `[Now: ...]` state line is stored on the message that starts its turn and never moved, so a new turn (a
  job waking the agent) no longer rewrites earlier messages and breaks the cache.
- Cache reads and writes are priced per model (Opus 5.5 reads at $0.20/M, Sonnet 5.5 at $0.10/M; Fireworks at
  half the input price), not at a flat tenth of input.
- OpenAI-compatible engines send the chat's id as `user` (and Fireworks' `x-session-affinity` header), so a
  provider that caches prompts keeps a chat on one machine.
- Compaction starts in time: its trigger counts the system prompt and tool definitions, and not thinking
  signatures. A transcript too long for one summary call is summarised in parts instead of losing its middle.
  The summary calls are recorded on the chat's cost, and a failed one is tried once more.
- A chat's spend on its own model has a cap: `OPENTRAIN_AGENT_USD_CAP`, else `agent_usd_cap` in
  `opentrain.jsonc`, else the larger of $50 and the Trainfile budget (`0`/`off`: none). The agent sees its spend
  against the cap in every state line; at the cap the chat stops with a note naming both figures.
- After 8 turns in a row that started without the person (job results, reminders) and started no job, wrote no
  file and changed no plan, the chat waits for the person instead of going on.
- Claude Code turns run with `--max-turns` (the agent's step limit) and, when billed to an API key,
  `--max-budget-usd` (what the cap has left). Codex turns billed to an API key now report their cost.
### Each chat picks what it post-trains; Settings holds only the rules
- The base model and trainer belong to the chat, not the project. `trainer_set` (`cook trainer`) records them on
  the chat and never rewrites the Trainfile; recipe, cost, sampling, training and prompt optimisation refuse
  until the chat has picked. The agent's context no longer calls the base model a rule it cannot change.
- A new `models` line limits which base models a chat may pick (`any` by default).
- A Trainfile is looked for up to the project's git root only, never in the home folder: `~/Trainfile` no
  longer governs every project under it. Settings says so and offers to copy it in. "Edit as text" writes the
  same file the form reads.
- A promote rule that mentions regressing blocks regressions unless it says they are allowed ("never let a task
  regress" used to allow them; "do not allow regressions" and "never allow regressions" now block them too).
- A `models` list that leaves out the command line's default base model is valid without a `base model` line;
  the command line then trains the first listed model.
- Held-out scoring (`eval_request`) runs the chat's own base model and trainer in the evaluator process, not the
  Trainfile's, and refuses until the chat has picked them.
- Settings > This project: budget (amount, period, spent so far), data (ask first / allowed), sealed share
  (with counts) and scoring limit, as real controls. Shorter text across Settings.

### The gate ships gains, not noise
- The dataset gate and the coding gate (goal quality) promote only when the 95% interval of the paired gain
  (bootstrap over the rows, or tasks, both graded) is above 0, on top of the 5-point bar. 3/5 against 2/5
  no longer ships. The fewest rows or sealed tasks a promotion may be decided on (`OPENTRAIN_MIN_HELDOUT`)
  goes from 5 to 30, and a refusal says about how many would detect the gain at hand.
- A held-out eval counts only against one made with the same inference settings (max_tokens, thinking) and
  the same system prompt (now part of the held-out hash); the gate names what differs. The eval that speaks
  for a model is its first full one, not the newest, and a model gets at most 3 held-out evals per dataset as
  it is now (`OPENTRAIN_HELDOUT_EVALS`), counting evals still running; one that fails or is cancelled
  gives its slot back. An eval runs with the inference settings, grader, system prompt and held-out rows
  it was started with; if the grader, system prompt or held-out rows change before it runs, it fails and says
  to start it again. Held-out results are aggregate only: `dataset_eval` no longer returns
  failing held-out ids, `evals eval_id=` shows a held-out eval's summary only, and `dataset_promote` counts
  fixed and regressed rows instead of naming them.
- `dataset_promote` with a baseline weaker than what is live also gates against what is live.
- A command grader that exits 0 without printing a score gives no verdict (the row is ungraded) instead of a
  pass; `"exit_code": true` declares a grader that passes by exit code. `contains` with an option-letter
  reference fails an answer naming other option letters ("A B C D" for "B"). A judge reply with no score is
  ungraded, not a 0, and a judge grader that names no model is pinned to the model of its first held-out eval.
- Setting a grader, and the first held-out eval, try it on a few rows first: a grader that passes an empty
  answer or another row's reference, or fails the row's own reference, is refused (judges are not tried).
- The doctor reads dataset evals too, so its noise and regression rules speak about datasets.

### The held-out seal holds
- A command or python grader scoring held-out rows runs in a tighter sandbox (macOS `sandbox-exec`, Linux
  `bwrap`): no network and no writes outside a scratch folder of its own, so it cannot copy the prompts and
  references it is handed.
- A dataset's grader is fixed once its held-out rows have been scored, sandbox or not: `dataset_edit`
  refuses any grader change after the first held-out eval, and an eval refuses a script grader other than
  the one recorded then (a `meta.json` edited by hand). The person can still change it in the app.
- `dataset_edit remove_ids` removes training rows only; held-out rows are never removed. Once a dataset has
  a held-out eval, the agent's `dataset_add`/`dataset_import` put new rows in training and refuse
  `heldout>0` (a new dataset is the way). Each held-out eval records a hash of the held-out rows, and the
  gate never compares evals made on different rows.
- A training row added again with `heldout=1` (a cutoff that moved, a re-added benchmark) moves to the
  held-out side instead of staying in training.
- Rows are split and de-duplicated by their normalized prompt (lowercase, spacing collapsed), not their id,
  so one prompt under two ids cannot land on both sides. The contamination check also catches short
  held-out prompts that a training prompt equals.
- The same commit is mined once: a session task and a history task with the same project, base and
  reference commit no longer both become tasks (and land on opposite sides of the cutoff).
- The shell also refuses commands that start in, or point into, a sealed path through the project's state
  folder (`cd <state> && cat heldout/...`). Permission rules that matched nothing (`read
  .opentrain/heldout/**`, `heldout.read`, `traces.read`) are gone; the tools' path checks and the sandbox
  are the protection, and tests cover them at the state folder.

### Scores count only what the model did
- The coding gate refuses a candidate that could not be run on held-out tasks the baseline was scored on,
  instead of quietly dropping those tasks from both sides.
- Dataset evals: a row whose completion, server or judge failed is ungraded. It has no score, is left out
  of the mean score and pass rate, and is counted as an error on its own. A cancelled eval is no longer
  saved as a result, and an old cancelled one never speaks for a model at the gate.
- The dataset gate compares only the rows both sides graded, needs enough of them, and promotes only on a
  gain of at least 0.05 in mean score (the coding gate's margin). When it refuses it says why, including
  how many rows errored.
- The `contains` grader refuses a blank reference, and a reference of 3 characters or fewer ("B", "42")
  must stand alone: "Because" no longer passes for "B", nor "4.5" for "4".
- A `command` grader that exits non-zero gives no credit, whatever number it printed last.
- A judged coding task whose judge could not be reached is ungraded ("environment"), not a fail; a check
  that hangs fails the task instead of crashing the attempt.
- A pass with no transcript is never picked as the shortest pass to train on.
- `opentrain evals decisions` leaves samples that errored out of the labels and statistics and says how
  many.
- Promoting a version from the web app now also requires beating the best prompt-only version, the same
  rule the agent's `dataset_promote` applies: both use one function.

### Training and serving paths on one current set of versions
- One vLLM version, `SERVE_VLLM` in `recipes/models.py` (now 0.34.0), drives Modal's serve and loop images,
  the RunPod image tag, the TRL framework image and the `students` tool. The rest are pinned to match it:
  torch 2.14.0, transformers 5.22.2, peft 0.22.0, trl 1.19.0, datasets 5.2.0, accelerate 1.16.0. RunPod pins
  peft and transformers at boot; the TRL image pins datasets.
- A trainer refuses a catalog model it does not tune (the catalog's `trainers`), and Modal and RunPod refuse
  one whose `min_vllm` is above `SERVE_VLLM`, before anything is priced.
- Modal, RunPod and a local server run one `vllm serve` command (`models.serve_command`): the model's own
  tool-call and reasoning parsers, thinking off by default, its context, and LoRA ranks rounded up to a size
  vLLM accepts. The local server no longer uses the hermes parser for every model.
- Modal keeps vLLM's compile cache on a volume (`opentrain-vllm-cache`) for the serve, loop and framework
  functions, so a cold start does not compile again. Every function asks for 2 CPU cores and 16 GiB, what
  the cost estimate prices. A framework job's time limit is the loop's (`OT_LOOP_TIMEOUT_S`), not a fixed
  12 hours.
- TRL SFT trains on agent traces: tool specs, tool calls and tool results go through the model's chat
  template, with the loss on every assistant turn, as OpenTrain's own SFT does. Before, tool calls were
  dropped. A framework without trace support now refuses them before launch.
- RunPod no longer records saves as resumable: they are on the pod, which is deleted when a job fails or is
  cancelled. `extra.resume_from` on RunPod is refused.
- The sampler of OpenTrain's own RL, OPD and rejection loops sizes its context from the job's `max_tokens`
  (it was 4096). Prompts too long to sample are left out, and the log says how many, before the model loads.

### Fixes from the bench rerun and an audit of the package
- `eval`'s tool schema listed `eval personal`'s own sub-steps (show, focus, add, build) as its actions, so a
  model that follows the schema strictly could not make one valid eval call: every open-weight bench run on
  2026-12-08 failed this way. Each verb's schema now lists exactly its own actions; `eval personal` takes
  `step` for its sub-step (it never reached the tool before).
- A verb call with an action the verb does not have (`eval show`, `eval build`) now counts toward stopping a
  turn that repeats it: those calls failed before the loop guard saw them, and open-weight models repeated
  one 448 to 707 times per run until the spend cap. The error names the verb that has that action, or the
  action whose arguments fit, with its arguments.
- `opentrain gpus --stop` (stop everything that bills) works again: the agent's `gpus` verb had taken it.
  Every command a person types stays theirs unless a verb action follows.
- The `monitor` subagent is gone: job warnings now wake the agent and the per-turn line shows running jobs,
  and it let an agent poll jobs past the loop guard. The `data` subagent may now generate, prove and repair
  tasks, as its playbook tells it to.
- The `skill` tool no longer claims that loading a skill brings tools (the tool list is fixed).
- `docs/REFERENCE.md` lists the agents and slash commands that exist.

### The budget tells the truth
- Spend that happened is always recorded, even past the budget: an eval stopped by the budget charges the
  rows it ran, a teacher labelling rows charges what it cost, and the server's eval route no longer drops a
  charge the ledger refused. Evals and labelling reserve each row before it runs and settle it after.
- Dataset costs (evals, grading, tries, labelling, prompt optimization) count against the chat's run, so a
  per-run budget sees them. Every "budget left" figure (the chat's state line, status, the board, training
  estimates, research briefs) comes from one helper and is the chat's own.
- A restart no longer leaves budget held: reservations a local job made (serving, sampling attempts) are
  settled at what they held, and a command that never started gives its reservation back.
- `serving_start` needs an approved plan step of the new kind `serve` and holds its first start from the
  budget. `job_command` refuses a command that starts billed provider work (`modal run` or `deploy`,
  `runpodctl create`, `sky launch`, ...) without `cost_usd` and `timeout_minutes` (or `usd_per_hour`).
- An approved plan covers what it listed: a job of a kind the plan never had is refused (revise the plan and
  ask again), as is any job once the plan has spent more than 1.5x its estimate. A proposal's approval covers
  the kind of job it named (`kind`), or the first kind it is used for, not every kind for two hours.
- When the provider's bill replaces a job's estimate, the budget ledger is corrected by the difference.
- Removed the budget hook on the agent's turn that nothing registered, and a proposals method nothing called.

### Fixes from bench task 07
- The agent's shell refuses `modal run` (without `--detach`), `vllm serve`, `torchrun`, `accelerate launch`
  and the like, and points to `run command`: the shell's timeout killed a `modal run`, which cancelled the
  remote GPU job and set off a chain of misdiagnoses.
- A warning on a running job (no progress for 15 minutes, a NaN or rising loss, cost past its estimate,
  saves that stopped) now wakes the agent once, with a pointer to the log. Before, only the UI saw it.
- Keys and tokens are hidden from what `shell` and `read` return, including the values of the server's own
  secret environment variables: an agent printed a serving key and Modal credentials into its chat.
- An attempt that left no record of what it did (no diff, no messages) no longer counts as "made no edits";
  the summary says how many left no record, and no longer tells an eval-only run to build data.

### The train agent's prompt is built per chat
- The prompt lives in `kernel/prompt.py` as named sections (identity, never, tools, what they want, decide,
  steps, result, coding, failures, recipes, artifacts, rules, how you talk), not as one 379-line file.
- Each chat gets only what applies to it: the coding section when the chat or the project is about coding,
  GPU-account and Modal notes when Modal or RunPod is set up, Claude Code notes when it is installed. About
  5.5k tokens instead of 7k, the same every turn so the prompt cache holds.
- The guarantees (sealed rows, no spending before the go-ahead, the gate, measured numbers only) open the
  prompt as named rules and are restated where they can be broken; `tests/test_prompt.py` checks every
  assembly carries them.
- A `train.md` with a body in your own or the project's agents folder still replaces the whole prompt.
  `opentrain evals decisions --a git:<ref> --b current` compares the prompt at any commit with this one.
- New rules for code the agent writes itself (`run command` scripts): check the library's current API before
  writing imports and trainer arguments, save weights where they outlive the job, never compile
  flash-attention, no placeholders, fail-fast checks, and an out-of-memory ladder that never shrinks the task.
- Data is checked against the person's real inputs, not only the method's format.
- The `[Now: ...]` line on each turn names its jobs by id, and the agent is told to trust it instead of calling
  `status`; the prompt states how the budget holds and settles, so a refusal is never a surprise.

### The built-in path stops being a trap
- **A dead model server ends the eval at once.** A server whose engine crashed while starting made every
  request wait out its own 25-minute cold start, four rows at a time (4 of 95 rows in 35 minutes on
  2026-12-08). vLLM's engine crashes now count as a startup crash, the first failure to start stops the
  eval with the server's last lines, and other requests to that server fail at once for ten minutes.
- **The agent works through the verbs, not OpenTrain's source.** Both open-weight engines on the bench
  spent about half their shell and read calls reading OpenTrain's code (9.4M tokens in one run). `shell`,
  `read`, `grep` and `glob` refuse OpenTrain's package, docs and tests (not its skills, and not when the
  project is OpenTrain itself) and say where the help is.
- **No watching a running job.** Checking a job that is still running gets one reminder at the third check
  and ends the turn at the sixth; the job wakes the agent when it ends.
- **A finished training run says where its weights are**: version, trainer, checkpoint, and how to score,
  ship or export it.
- **Modal servers are remembered per account and environment**, so a run can no longer reach a server in
  another environment or account. Servers deployed before this are deployed again on first use.
- **Bench bugs.** `data card` works for a dataset (it failed with "no traces imported yet" in every API-engine
  run); a dataset of dates gets an `exact` grader suggested, not `number`; `inference.max_tokens` out of range
  is refused instead of silently changed (16 was stored as 64).

### Fourteen post-training verbs instead of 91 tools
- **One fixed tool list.** The agent sees 24 tools from its first turn: the harness tools and 14 verbs
  (`status`, `research`, `data`, `traces`, `tasks`, `cook`, `run`, `jobs`, `eval`, `ship`, `gpus`, `ask`,
  `plan`, `artifact`), each with an `action`. About 8k tokens instead of 14.5k. Loading a skill no longer
  changes the list, so the prompt cache holds and a playbook never names a tool the agent cannot see. Each
  action runs the same operation as before, with its checks and budget, and is recorded under its old
  name, so the app and older chats read the same.
- **Same verbs everywhere.** Claude Code over `opentrain mcp` gets the verbs too, and an agent with only a
  shell runs `ot data search query=...`; `ot help <verb>` lists the actions and their arguments.
- **One vocabulary.** Skills, agent prompts, tool results and job wake-ups say `cook recipe`, not
  `dataset_recipe`. A call that mixes up actions is refused with the arguments the action takes.

### Jobs tell the truth, the harness stops pushing, skills load what they name
- **A crash is a failure.** Commands run with `pipefail`, so `train.py | tee log` no longer turns a crash
  into exit 0, and a job whose log ends in a traceback or an engine crash fails even when its process
  exited 0. On 2026-12-08 three bench runs reported a vLLM crash as `succeeded`.
- **Logs you can read.** Colour codes, redrawn progress bars and Rich's boxes are stripped from job logs;
  `job_logs` leads with the crash and its known fix when the log holds one.
- **Known crashes off at the source.** Every Modal and RunPod image sets `VLLM_USE_FLASHINFER_SAMPLER=0`,
  `USE_HUB_KERNELS=0` and `HF_HUB_DISABLE_KERNELS=1`; both crashes are known failures with their fix for
  custom scripts.
- **One reminder, not six.** When the agent answers a reminder ("the plan has steps left", "autonomous mode
  is on") in words only, it is not reminded again that turn. In autonomous mode it is still pushed on while
  it keeps asking a question nobody will answer.
- **One approval per step.** Approving a proposed paid step is its go-ahead: the job runs and joins the
  plan, marked "approved through a proposal", instead of being refused because the plan page was unapproved.
- **Engine cost and context.** Claude Code as the engine records what each turn added, not the resumed
  session's running total (a chat was counted about 3x). API engines price cached prompt tokens as cache
  reads. Compaction starts at 150k tokens at the latest, so a 1M-window engine no longer re-sends 100k+
  tokens on every call.
- **Skills.** Front matter in the Agent Skills format loads (folded descriptions, lists); a skill file that
  cannot be read is listed as broken instead of vanishing; a skill is found by its folder name too; and
  goal/coding, train/post-train, train/trajectory-audit and excalidraw-diagram bring the tool packs their
  playbooks call (a test now checks every skill).
- `docs/ARCHITECTURE.md`: the invariants, the three loops and the target layout the next refactor PRs follow.

### Autonomous mode: OpenTrain makes the calls and runs the work to the end
- **A switch in the chat bar**, beside the model, per chat (a new chat starts the way the last one was set).
  With it on, OpenTrain approves its own plan the moment it is set, approves its proposed steps, chooses a
  page's go-ahead, allows what a permission rule would ask about, and takes its recommended answer to its
  own questions. When it stops with approved steps left, ends by asking you something, or a job fails, it
  is told to decide and carry on (once; again only while it keeps asking, at most 6 times a turn). Turning it on mid-chat settles whatever is already
  waiting on you and sets the agent going again.
- **What it never changes:** the Trainfile budget is still enforced by the ledger, a `deny` rule still
  denies, and every call made for you is recorded as such (the plan shows "approved automatically").
- `opentrain run --autonomous` does the same from the command line, the plan's approval included (`--yes`
  approves steps and asks but leaves the plan waiting). `POST /api/session/{sid}/autonomous {on}` toggles it.

### Your personal eval: what your model is judged on, aimed by you, sealed once
- **One seal for every track.** Each repo has one cutoff date; its work from then on is test in every track
  (sealed tasks, the session tracks) and is never trained on in any form. Before, the task store, the
  session tracks and datasets each split on their own, so a session could be test in one track and trained
  on through another. The cutoff is set once, may move earlier while nothing has been trained, and never
  after. Training data built from your sessions now leaves out each repo's whole sealed period.
- **What you care about.** `personal_eval` (replaces `hack_tracks`) shows, aims and builds your eval: focus
  (what you care about in your words, the repos and folders that count, your rules for how work is done),
  your own items (each sealed, judged against its reference and your rules), and a report per track
  (tasks, files, command, custom): sealed items, the interval a score carries, the latest score of each
  model, and which tracks are trustworthy. `status` and every mining result show it.
- The session tracks are built under the seal and your focus, as `personal-files` and `personal-command`.
- **Kaggle**: search takes file type and license filters and keeps Kaggle's relevance order across several
  queries; `dataset_peek kaggle=` shows license, size, description, tags and files without a key;
  `coding_data_import kaggle=` imports agent trajectories from a Kaggle file through the generic converter.
- Cleanups: one rule decides what is never trained on (`HeldBack`), shared JSON/JSONL helpers, one cache
  for built environments (venvs and node_modules), repo settings read once per change.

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
### More sealed tasks from your history, and every rejection says why
- A test run that could not start is no longer counted as "the reference fails": `python -m pytest` with
  no pytest (`No module named pytest`), uv's `Failed to spawn`, npm's missing script, unrecognised
  pytest arguments and missing pytest plugins are environment failures. A patch that does not apply has
  its own reason.
- Every rejection keeps the command that ran and the end of its output, in the mining result (grouped by
  repo and reason) and in `mining/rejections.jsonl` in the project's state.
- Commits use the test runner your own sessions used in that repo or folder (`uv run pytest`,
  `pnpm vitest run`), learned from your agents' logs. A Python project with no venv of its own gets one
  built once from its declared dependencies (cached), instead of the machine's bare `python3`.
- New `repo_env` tool: a repo's test runners and its open environment rejections with their output; the
  agent can set the runner or a whole test command after fixing the repo's environment.
- Mining reaches older history: commits already made into tasks, or rejected for a reason no
  environment fix can change, no longer use up the per-repo `limit` (now 200). Short tasks may change up
  to 150 lines in 5 files. More test file names are recognised (`tests.py`, `*_test.rs`, `*.test.mjs`,
  `*Tests.swift`, `*Spec.scala`, ...).
- `status` and every mining result report the personal eval's health: sealed tasks per repo and source,
  the 95% interval a score on them carries, and how far it is from the 50 a trustworthy result needs.
- `tasks_prove` no longer fails without Docker: `where=auto` (the default) proves in a fresh local box when
  Docker is missing. `tasks_generate` on a repo with no commits says so instead of crashing.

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

[Unreleased]: https://github.com/bandr-ai/opentrain/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/bandr-ai/opentrain/releases/tag/v0.3.0
[0.2.0]: https://github.com/bandr-ai/opentrain/releases/tag/v0.2.0
