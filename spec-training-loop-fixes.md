# Spec: make "train a model on my coding sessions" work end to end

Written 2026-12-05 from the post-mortem of run `20261205-051753-93d4d7` (v1, v2 on
`thinkingmachines/Inkling-2-Mini`, Tinker). Every finding was checked against files in
`~/.opentrain/projects/opentrain-4d52ac27/` or the code; anything marked *(to verify)* was not.

## Status

| Item | State |
|---|---|
| Codex reader, session replay, masking, windowing, session-aware filters | Implemented; real Inkling renderer masking and full local data render verified. |
| Data cleaning, public opt-in, token weighting, diagnostics, validation loss | Implemented. Chat caps are optional via `recipe.traces.max_chat_fraction`. |
| Behavior probe, partial credit, endings, protocol/task fingerprints, checkpoint context | Implemented. A candidate needs fresh base behavior records. |
| Private sealed records, frozen lockfile installs, container recertification, Docker cleanup, data rule | Implemented; remote evaluation has not been retried. |
| Task interface hints and conservative commit-to-session instruction links | Implemented for newly mined tasks; existing tasks have not been rewritten. |
| Workshop overlap | Recipe now freezes the sealed split first, then overlaps SFT with container proving/base scoring. No new scheduler was introduced. |
| Checkpoint behavior scoring, repeated evals/confidence promotion, self-generated reasoning | Follow-up work; no remote experiments authorized until the user gives a fresh go-ahead. |

### Implementation audit (2026-12-05)

- Local-only replay of 457 previously imported logs: 717 supported session parts from 246 sessions.
- After request decisions and filters: 631 rows from 163 sessions, 657 exact-rendered windows,
  6,900,514 input tokens, 2,403,257 supervised tokens, maximum input length 65,471.
- No invented endings, rendering failures, or silent truncation. The median filtered row is still
  **3 assistant turns** (p90 19). The earlier "median tens of turns" acceptance criterion is **not met**:
  unsupported-tool cuts and sealed-task exclusions divide many sessions. Do not claim this alone is a
  sufficient training set or a proven cure for the regression.
- The exact free-tier model used in the experiment really is priced at $0 for training, prefill and
  sampling. Source checked 2026-12-05: https://tinker-docs.thinkingmachines.ai/tinker/models.json.
  The old claim in 7.2 that $0 must be broken was incorrect; paid models retain their explicit prices.
- The user has explicitly said **do not retry until they allow it**. No new training or evaluation
  job has been launched. Local tests and data rendering do not measure model quality.


## The constraint that shapes everything

The workshop runs **live on every attendee's laptop, in about 60 minutes**, from each person's own
sessions and repos. Nothing is prepared the day before. So every step is deterministic and fast by
default, model calls appear only where they pay off, and slow steps (task mining, base scoring) run
**in parallel with training**, not before it.

## What went wrong, in one paragraph

The fine-tuned models learned to **stop working**. v1 makes a median of 10 tool calls per attempt
(base 75.5), and 56 of 228 attempts end with the word "done". v2 spends a median of 7 s per held-out
task (base 319 s). The training data taught this:
- Codex turns collapsed into "fire every command at once, then say done".
- Sessions cut into one example per user message, with no earlier context.
- Most examples are not coding.
- 75% of v2 was public data whose examples end with "Now let's submit:" and no action.
- Each example counted equally in the loss, however short.

These data defects are concrete candidates for the regression. Hyperparameters and LoRA have not been
ruled out by a controlled ablation. The task and evaluation defects also limit causal conclusions.

---

## Main issues, highest impact first

### 1. Training examples must replay the real work, whole

**Problem.** An example today is one user message plus the agent's work until the next message
([traces/sft.py](src/opentrain/recipes/data/traces_sft.py) `requests()` and `examples()`, "one example per request").
- Median length is 4 assistant turns. 140 of 458 examples start with a fragment like "yup do it".
- When a request has no closing message, the builder invents one: `finish({"summary": "done"})`,
  which becomes `done` in pi format.
- Anything over 16,384 tokens is silently truncated in training (about 45 v1 examples).

**1.1 Codex reader: one step per model call — DONE (uncommitted).**
- *Bug:* `readers/codex.py` started a new agent step only when a user message arrived, so a whole
  turn (up to 40 calls and every message the agent wrote) became one step. The closing message was
  merged into the first one, and the builder fell back to "done".
- *Fix:* after a tool result comes back, the model's next message or call opens a new step. Calls
  made together before any result arrives stay in one step (genuinely parallel).
- *Proof:* new test `test_codex_each_model_call_is_its_own_step` fails on the old reader and passes
  on the new one. On all 122 real Codex examples:

  | | Before | After |
  |---|---|---|
  | Median turns | 2 | 4 |
  | Calls in one turn (median / max) | 3 / 40 | 1 / 7 |
  | Ending in "done" | 120 | 38 |

- *What's left:* 38 examples, all requests that **you interrupted mid-work** or where the session
  ended. Of all Codex requests: 112 interrupted, 25 ended on a system message, 13 at session end.
  Cursor has 19 "done" endings from the same cause; it does not have the merging bug. Claude Code
  was already correct. These are fixed by 1.2.

**1.2 Whole-session examples.**
- One example per session: the system prompt, then every request in order.
  - Your message.
  - The agent's steps: an assistant message with its tool calls, followed by the tool results.
  - The agent's real closing message, **only if it wrote one**.
- Never invent a closing message. When you interrupted, your next message simply follows the last
  tool result, which is what really happened.
- A text-only step in the middle of a request is folded into the next assistant message's content.
  Today these are dropped, apart from the last one.
- Your monitoring requests ("keep checking every 1 min"), objections and corrections stay in, in
  context, so the model learns monitoring and recovery.
- The per-request `repair()` examples are no longer needed: the session already contains the mistake,
  your correction and the fix.
- New function `session_examples(trace, scaffold)` in `traces/sft.py`. Each row is:
  ```
  {"messages": [...], "tools": [...], "scaffold": "pi",
   "meta": {"kind": "session", "trace": id, "agent": "codex", "repo": ..., "edits": bool,
            "requests": [{"request": i, "key": "<trace>:<i>", "start": msg_idx, "end": msg_idx, "at": ...}]}}
  ```
- `import_traces` ([core/tools/coding.py](src/opentrain/kernel/tools/coding.py)) also writes
  `traces/sessions.jsonl`. `examples.jsonl` stays per request, because quality scoring (`rescore`,
  `trace_scores`), the Data tab and your in/out overrides all work per request.

**1.3 Each request is still judged on its own, through per-message masking.**
- Each request gets a decision. `session_training_examples(state, …)` in `coding.py` takes the
  per-request decisions from `trace_examples(review=…)` and applies them to each session:

  | Request | What happens in the session |
  |---|---|
  | Kept (score ≥ floor, or you chose "in") | Trained |
  | Low score, you chose "out", or outside a chosen theme | Stays as **context**: `"train": false` on its assistant messages |
  | Tied to a sealed task (same session, or edits a sealed task's files after its work began) | **Cut**: the session splits there and the request's messages are removed (no leakage) |
  | Uses a tool the student will not have (web search, subagent, MCP) | Cut: the session splits there |
  | No per-request record because it changed no code (chat, monitoring) | Trained |

- A session part with no trained assistant message is dropped.
- `t_data_build` ([service.py](src/opentrain/recipes/service.py)) uses session examples by default. When
  `sessions.jsonl` does not exist yet, it says so ("re-import traces") and falls back to requests.
- **Verified on the real Inkling2 renderer:**
  - `MessageList.from_openai_chat_dicts` accepts an extra `train` key on a message dict.
  - Each tml message carries `message_metadata.product_metadata.turn_id`, the index of the OpenAI
    message it came from. **With a `tools` list, a tool declaration takes turn 0, so OpenAI index `i`
    maps to `turn_id i + 1`.** One assistant message becomes several tml messages (text,
    InvokeTool, ModelEndSampling) that share the same turn_id.
  - Setting `TrainingMetadata(weight=0.0, is_synthetic=False)` on those messages removes exactly
    their tokens from the loss: 20 weighted tokens dropped to 10 with one answer masked, and to no
    example at all with both masked.

**1.4 Long sessions: consecutive windows, never truncation.**
- Splitting happens in the trainer, which knows `spec.max_tokens` and the exact token count. New
  module `data/windows.py`, `split_windows(row, max_tokens, count)`.
- **Units:** a user message, or an assistant message together with its tool results. Never split
  inside a unit.
- **Packing:** pack units greedily, using a character estimate with a margin (`CHARS_PER_TOKEN`,
  90% of budget). Verify each finished window with an exact render, and halve it if it is over.
- **Window k > 1** starts with the system prompt plus a copy of the latest real user message before it
  (as context, never trained). No invented text.
- A single unit too big for any window (a giant tool output) becomes its own window. Log it.
- Drop any window with no trained assistant message. Every window keeps the `train` flags of the
  messages inside it.
- **Window size:** default is `spec.max_tokens`. Inkling-2-Mini's context is 65,536
  (`:peft:65536`). Raising Tinker's training length toward the context makes windows close to whole
  sessions. *(To verify: Tinker cost and step time at 65k-token sequences with batch 8.)*
- **Where it applies:**
  - `_tml_datums`: masks through turn_id, with exact counts.
  - `_cookbook_datums`: `TrainOnWhat.CUSTOMIZED`, with a `trainable` flag on every message.
  - `_hf_datums`: masks spans of assistant messages marked `train: false`.
  - *(To verify)* Modal (`gpu_train.py`) and Fireworks ignore `train`. They must either honour it or
    refuse session data with a clear message.

**1.5 Recipe filters become session-aware** ([data_recipe.py](src/opentrain/recipes/data/recipe.py)).
They currently judge whole examples, so `max_turns:80` would delete almost every session. For rows
with `meta.kind == "session"`:
- `max_turns` and `max_chars` don't apply; windowing handles length.
- `drop_tool_loops` sets `train: false` on the third and later repeats of an identical call with an
  identical result, instead of dropping the session.
- `edits_only` keeps a session if any request edits a file.
- `decontaminate` checks **every** one of your messages against sealed instructions, not just the first.
- `dedup` is unchanged.
- *(To verify)* that `convert()` in `data/sft.py` passes the `train` keys and `meta` through.

**Acceptance for issue 1.**
- On your real sessions, rebuilt data has no example ending with an invented "done".
- No window is truncated.
- The median example has tens of assistant turns.
- Masked requests carry zero loss weight.
- A sealed request never appears in any row.

### 2. Train only on the right data, and show it

**2.1 Clean the text.**
- Strip harness boilerplate from your messages (`<runtime_info>`, `<pull_request_linking>`,
  `<system-reminder>`): 13 examples have it.
- Drop Gemini-style reasoning summaries from Cursor (`**Bold Title**\n\nI'm focused on…`): 8 examples.
- Mask a request whose tool results are all empty or "(no output)", instead of training on silence:
  18 examples; 5% of all tool results are empty.

**2.2 Endings never announce without acting.**
- 82 of 129 SWE-smith examples end with "Now let's submit:" and no tool call.
- In `traces/public.py`: restore the final action when the source has it. Otherwise drop that last
  turn, so the example ends on the last real action.

**2.3 Public data only with your yes.**
- v2's recipe mixed public data 3:1 over your sessions (`mix: {traces: 1, public: 3}`), and nothing
  showed it.
- `data_build` must list every non-session source by name and share, and the plan must ask before
  including it. The default is your sessions only.

**2.4 Weight by tokens.**
- Inkling datums use `reduction="mean"` ([tinker_worker.py:180](src/opentrain/recipes/backends/tinker_worker.py)),
  so a 2-turn example teaches as much as a 40-turn one.
- Switch to per-token (`sum` normalised by batch tokens), or cap per-example weight. Record the choice
  in the manifest.

**2.5 Tag what each session is.** Classify each request as `fix` (an edit followed by a passing
command), `monitor`, `investigate` or `chat`. Show the mix before training and allow a cap on `chat`.

**2.6 Fix the metadata.**
- The manifest records an attempt with 17 tool calls as `tool_calls: 0`.
- 117 traces were exact duplicates. Find out why *(to verify: worktrees or re-imports)* and dedupe at
  import.

### 3. See behaviour before trusting a score

**3.1 Data check before training**, shown in the plan and the app:
- examples and windows;
- turns per example (median, p90);
- endings (closing message / interrupted / session end);
- share ending in "done";
- trained vs masked tokens;
- mix by source and by tag;
- 3 rendered examples for a person to read.

Refuse to train if more than 5% of examples end in an invented "done".

**3.2 Validation loss.**
- Hold out 5% of sessions. Report the per-token validation loss every N steps beside the training loss.
- Report a smoothed training loss, never the last partial batch (the "final loss 1.45" problem).
- The rising-loss warning uses the smoothed curve (today it fired on noise: "2.786 → 3.645").

**3.3 Behaviour check before scoring.**
- Run 5 held-out tasks with the new model and compare with base:
  - median tool calls;
  - median seconds;
  - share of attempts ending in "done";
  - share of attempts that edit a file.
- If any of these collapse (below 50% of base), stop and say so before the full eval.
- Also run it on the step-50 and step-100 checkpoints, which are saved today but never evaluated.

**3.4 Keep a record of sealed attempts.** For each sealed attempt, keep turns, tool calls, how it
ended, seconds and failing test names. The full transcript stays local and private. Today v2's
behaviour cannot be inspected at all.

### 4. A score that can tell models apart

**4.1 Partial credit.** Score the share of hidden tests that pass (from pytest's summary) next to
pass/fail. "24 passed, 1 failed" carries signal that pass/fail throws away, at no extra runtime.

**4.2 How each attempt ended:** finished on its own, cut off at the time limit, never started.
Report it beside the score. 14 of 26 base runs were cut off at 900 s.

**4.3 One denominator.** Compare only tasks both models attempted, on the same run definition.
Today: base 23 graded, v2 26, page /29, and the base score came from a different run than the one
on disk.

**4.4 Context window for fine-tuned models.** [harbor.py:283](src/opentrain/evals/harbor.py) reads
`:peft:NNN` from the model id, and `tinker://…` checkpoints have none. Fix: when the model is a
registry version, take the base model id from `models/registry.json` and pass its context window.

**4.5 Interface hints in tasks.**
- About 8–10 of 29 hidden tests call new functions the instruction never names (`behaviour_metrics`,
  `run_swarm`, `zero_lora_b`, `_issue_rows`, `relative_command`, `sanitize`…).
- Deterministically list the new public names the tests import that do not exist at the base commit,
  with their signatures. Append "The tests will call: …". Never include a body.
- Drop a task that still needs unguessable details.
- Instant, no model call.

**4.6 Tasks that build where they run.**
- 3 tasks fail `uv sync` at eval time although they were certified before.
- Certify in the exact image the eval uses, keep the lockfile with `--frozen`, and re-certify before
  scoring.
- Mining rejected 49 of 149 commits because the reference fails its own tests, and 11 more for
  environment errors. Improve environment rebuilding and report the reasons.

**4.7 Docker hygiene.** Remove job networks after each job, and cap concurrency by free address
pools. 97 base trials crashed with "all predefined address pools have been fully subnetted".

**4.8 Repeats and promotion (when time allows).**
- Run each task 3–4 times and report a confidence range.
- Replace "no task regresses", which can't be met under one-attempt noise, with a confidence-based rule.

### 5. Tasks in your own words

**5.1 Link commits to sessions.**
- Today every held-out instruction is a commit message (median 156 characters), wrongly labelled
  "first prompt" in `meta.json`.
- Match a commit's changed lines to edits made in **any** session (Claude Code, Codex, Cursor),
  allowing several sessions over several days per commit or PR.
- The instruction becomes your prompts before the work began, in your words. The commit message is
  only the fallback.
- Record which source was used. This uses the same `sessions.jsonl` as issue 1.
- Overlaps issues.md #1–#3.

**5.2 Rewrite (optional).**
- The `tasks_rewrite` step exists but defaults off and never ran.
- For tone, use the base model already on Tinker (the data already goes there for training), or a
  local model when one exists. Interface hints (4.5) come first, because they are deterministic.

**5.3 Metadata.** Fix the `instruction_source` label. 120 training tasks have no source recorded.

**Sessions vs tasks.** Sessions are not turned into tasks. Sessions are for training. Tasks come from
commits and are for scoring. They meet only in 5.1, where sessions supply the wording of a commit's
task, and in decontamination, where a sealed task's session is never trained on.

### 6. Fit in a live hour

Training needs no tasks, so it starts first.

| Minute | Track 1: training | Track 2: tasks and base score |
|---|---|---|
| 0–3 | Read sessions; build whole-session data | Pick commits; link to sessions |
| 3–5 | Data check (3.1) | Build environments in parallel |
| 5–25 | Train (1 epoch, token-weighted, windows ≤ context) | Certify, add interface hints, score base on ≤ 15 fair tasks, 1 try, 600 s limit |
| 25–30 | Behaviour check (3.3) | — |
| 30–45 | Score the trained model on the same tasks | — |
| 45–60 | Compare pass rate + partial credit, with an honest noise note | — |

- Time every stage and show it live. Today the loop took about 2 hours, and v1's 252 rollouts took
  40 minutes for 2 passes.
- Dropped from the workshop: thinking, rejection sampling, RL, repeats, model-written rewrites.
- Expected result: a direction (works longer, edits more, partial credit up), not a proven win.

### 7. Guardrails that hold

**7.1 The Trainfile data rule fails closed.**
- [trainfile.py:143](src/opentrain/kernel/trainfile.py) recognises only "local" or "until I approve", so
  "NOPE NOT ON MY WATCH…" was read as uploads allowed.
- Anything not clearly "may leave" means "stays local". Show how the rule was understood.

**7.2 Real cost — corrected after verification.** The exact `:peft:65536:free` model is published at
$0, so a zero estimate is valid for that tier. Paid models use explicit per-model prices. Do not
substitute the paid model's price for the free tier. Storage or other provider charges still require
separate billing evidence.

### 8. A model that reasons, without copying anyone's thinking

- Run the base model on training tasks **with thinking on**, and keep its passing attempts *with its
  own reasoning*.
- Train on those (rejection sampling on its own successes). Your Codex, Cursor and Claude traces stay
  thinking-free.
- Note: v1's 2 of 252 pass rate means the student cannot produce enough of these; base passed 9 of 46
  on training tasks.
- *(To verify first)* The code says Tinker refuses the `thinking` option
  ([tinker_worker.py:48](src/opentrain/recipes/backends/tinker_worker.py)). Check Inkling-2 serving with
  thinking, and whether `tml-renderers` trains thinking tokens; otherwise pick a model family that
  supports both.

---

## Order of work

| Step | Issues | Workshop needs it |
|---|---|---|
| 1 | 1.1 Codex reader (done, to commit) | Yes |
| 2 | 1.2–1.5 Whole sessions, masking, windows, session-aware filters | Yes |
| 3 | 2.1–2.4 Cleaning, endings, public data only with a yes, token weighting | Yes |
| 4 | 3.1–3.3 Data check, validation loss, behaviour check | Yes |
| 5 | 4.1–4.5 Partial credit, endings, one denominator, context window, interface hints | Yes |
| 6 | 3.4, 4.6, 4.7, 7.1 Sealed records, rebuild check, Docker, Trainfile | Yes |
| 7 | 6 Parallel tracks and stage timings | Yes |
| 8 | 5.1–5.3 Commit-to-session linking, rewrite, metadata | After |
| 9 | 8 Self-generated reasoning | After |
| 10 | 4.8, 2.5, 2.6, 7.2 Repeats, tagging, duplicates, cost | After |

**How to test the hypothesis.** Rebuild data from your sessions only (no public data), train, and run
the behaviour check against base. If median tool calls and edit share stay near base or rise, and
partial credit holds or moves up, the data fixes are supported by the result. This is not a causal proof; compare matched settings and
repeat before claiming a durable gain.

---

## Full issue index (evidence)

**A. Building examples**
- A1. Codex turn collapse. 76 of 78 Codex examples ended "done" (→ 1.1).
- A2. One example per user message; median 4 turns (→ 1.2).
- A3. Edit-to-edit work and A4 monitoring lose meaning without context (→ 1.2).
- A5. 86% of traces change no file (→ 2.5).
- A6. Gemini summaries: 8 examples (→ 2.1).
- A7. Boilerplate: 13 examples (→ 2.1).
- A8. Empty tool results: 18 examples (→ 2.1).
- A9. 117 duplicates (→ 2.6).
- A10. About 45 examples truncated at 16k (→ 1.4).
- A11. Wrong `tool_calls: 0` (→ 2.6).

**B. Recipe**
- B1. Public 3:1, not shown (→ 2.3).
- B2. SWE-smith "submit:" endings, 82 of 129 (→ 2.2).
- B3. Mean loss per example (→ 2.4).
- B4. Rejection sampling yielded 1 example (→ 8).
- B5. v2 changed data and lineage at once (→ run one change at a time).

**C. Training**
- C1. No validation loss (→ 3.2).
- C2. Misleading final loss (→ 3.2).
- C3. Noisy loss warning (→ 3.2).
- C4. Checkpoints not evaluated (→ 3.3).
- C5. $0 cost (→ 7.2).
- C6. No reasoning path (→ 8).

**D. Tasks**
- D1. Commit-message instructions (→ 5.1).
- D2. Unguessable names, about 9 of 29 (→ 4.5).
- D3. Commits not linked to sessions (→ 5.1).
- D4. Rewrite off (→ 5.2).
- D5. 3 tasks don't build (→ 4.6).
- D6. 49 of 149 commits rejected: the reference fails its tests (→ 4.6).
- D7. Small, test-heavy skew.
- D8. 120 tasks with no source recorded (→ 5.3).
- D9. Miner bypasses the Codex and Cursor readers (issues.md #1).

**E. Evaluation**
- E1. One attempt; base twice shared only 2 passes (→ 4.1, 4.8).
- E2. About 15 of 29 tasks informative (→ 4.5, 4.6).
- E3. No partial credit (→ 4.1).
- E4. 14 of 26 cut at 900 s (→ 4.2).
- E5. Denominators differ, and E6 the base came from another run (→ 4.3).
- E7. No sealed transcripts (→ 3.4).
- E8. No context window for `tinker://` (→ 4.4).
- E9. Docker address pools exhausted (→ 4.7).
- E10. No behaviour check (→ 3.3).
- E11. v1 never scored (→ 3.3).
- E12. Promote rule unmeetable (→ 4.8).

**F. Policy**
- F1. Trainfile rule read as "allowed" (→ 7.1).

**G. Time**
- G1. About 2 hours end to end, and G2 40 minutes of rollouts for 2 passes (→ 6).
