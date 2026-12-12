# OpenTrain trace review — 11 December 2026

## Branch verification follow-up

Fetched `origin/feat/sft-signal-combined` after the user clarified the target. Its remote head and the existing `sft-combined` worktree both resolve to `b67bce3f1066aa76a488eb98c0e0e63a3012e1a8`; that worktree is clean. The source findings below were already read from this checkout, but historical trace behavior must be kept separate from present branch defects.

Latest changes explicitly fix older concerns: `6a6def7` prevents cold-window splitting of request rows, rejects failed shell edits as changes and invalidates earlier commit/check evidence after another edit; `c511ece` provides earlier requests as untrained follow-up context; `c0e26f9` preserves request kind through heldout splitting, defaults to one attempt and prevents stopped evals being read as scores; `d7c53cb` routes subscription teachers through Claude Code; `5c2bf5d` normalizes scratch paths; `b67bce3` adjusts home start cards. Do not describe those old defects as still unfixed on this head.

Current branch confirmation: `work_outcome` still returns changed_code=true/checks=passed, and `verified` returns true, for a successful edit, its successful inverse, then a passing reproduction test. This reproduces the label weakness independently of the stored draft. The frontier-reference and flag-trusting diagnostic functions are also still present. Historical model collapse, provider corrections and causal path-masking claims remain historical evidence, not proof that this head reproduces them.

Focused validation on this exact checkout: **181 passed, 2 skipped** across `test_sft_signal`, `test_sft_episodes`, `test_session_mix`, `test_trace_cut`, `test_eval_signal` and `test_teacher`. No real tokenizer/trainer batch, GPU run or serving ablation was performed.

Read-only investigation of local records. No jobs launched, stopped or changed; no training or paid calls. This report is the only addition.

Scope: inspected the structure and metadata of 490 imported session rows and 276 recorded moments in `~/.opentrain/projects/opentrain-4d52ac27/traces`, selected underlying conversations, the latest native OpenTrain session and job records, every row of draft `data/drafts/20261211-113948-c87247/train.jsonl`, and the openings of all five December 11 candidate trajectories. This is a broad triage with selected deep dives, not an exhaustive semantic review of every message. Imported sessions span other repositories; membership in this store does not mean every conversation concerns OpenTrain. Moment labels are heuristic leads, not confirmed failures.

The current native session explicitly read skills from `/Users/manit_bohra/.t3/worktrees/opentrain/sft-combined`; source citations below refer to that checkout. Older run artifacts do not validate this newer implementation.

## 1. “Frontier reference” is not a measured task success rate — confirmed

The latest import result tells the agent: “1038 of 1123 requests ended well (92%). That is the frontier reference; do not rerun Claude or Codex to get one.”

`src/opentrain/kernel/tools/coding.py:922` constructs that statement from heuristic outcome counts. `src/opentrain/data/traces/signals.py:135` defines ended_well as changed code, no detected pushback/interruption, and no detected failed check. A passing check is not required. Outcomes also depend on recognizing the next user message as a correction.

This is useful history metadata, but it cannot establish what a frontier model would score on the student's sealed tasks. The tasks, environment, assistance, attempt count and success criterion differ. It can make ordinary filtering sound like proof of correctness and can distort the target the training agent believes it must beat.

Action: call it a historical outcome heuristic. Keep it separate from executable task scores; remove the instruction that treats it as a substitute baseline.

## 2. An actual “verified” training example fixes code and then undoes the fix — confirmed

Latest draft, physical JSONL line 3, key `d2139247-af2c-4735-ba18-31628ee8826e:3`, FAA-GRPO request:

- Assistant message index 11 edits `faa_grpo/grpo.py` to change the probability ratio calculation.
- Index 14 says it must reproduce the issue before changing anything and applies the inverse edit.
- Index 15 reports the replacement succeeded.
- Index 16 explicitly says “Original code restored.” Later commands reproduce defects against a baseline copy.
- The final reply says “Nothing is changed right now.”

Both the forward and inverse edits are supervised assistant turns. Yet the row says `changed_code: true`, `checks: passed`, `ended_well: true`, `tier: verified`, `verified: true`.

The conversation can be a legitimate diagnostic task. The defect is classifying it as a verified completed code change. A successful reproduction script can confirm a bug; it does not verify that a fix remains in the repository. `work_outcome` at `recipes/data/traces_sft.py:1514` records edit occurrence and later command success, not final net change or satisfaction of the requested objective.

Action: separate successful diagnosis from completed implementation. Track reverts and final patch state, and require checks appropriate to the final change before labeling an example a verified edit.

## 3. The “all verified” diagnostic trusts labels rather than validating the trajectory — confirmed

The latest build tool output reports `verified_edits: 4`, `verified_edit_share: 1.0`. That includes the reverted example above.

`recipes/data/diagnostics.py:30` checks whether the row counts as edited, then accepts a row/meta verified flag or source `attempts`. It does not independently establish that a successful edit remains or that an applicable test passed after it. `traces_sft.verified` also accepts a commit as verification; committing is not a correctness check.

Action: distinguish “source claims verified” from “independently checked final edit.” Show the evidence behind each label. Do not use this share as a training readiness certificate.

## 4. The agent describes the mixed draft as “sessions-only” and makes an untested cleanliness claim — confirmed

In native session `ses_000Xi59uwYAybB0KQ1LCEaaMF9`, the assistant calls its build “sessions-only,” although the tool explicitly reports sources `attempts: 2`, `traces: 2`. It then describes teacher-generated work as “the cleanest signal” that avoids the previous run's bash-write habit.

Physical draft lines 1 and 2 are task attempts, and they contain shell/Python file-writing commands. Line 3 contains the edit/revert sequence. The build is a mixed draft; its content does not support treating the teacher lane as automatically clean. This does not prove shell writes are harmful—shell writes are often valid coding behavior.

Action: report actual composition and inspect supervised actions, rather than equating provenance or a tool name with useful learning signal. Compare edit success, recovery, verification and termination behavior.

## 5. Candidate behavior fails before a disputed verifier could explain the result — directly observed

Raw source: `~/.opentrain/projects/hack-hour-run-884f61a2/heldout/.harbor-60ad77c6/ot-fe325dab/trials/*/agent/trajectory.json`.

- `bandits-commita1-41cdd1__JNFZ37h`, step 2: opens an unrelated `data/shot365247_20261126-1613-0979df-25b8/raw/record.json`; step 3 continues searching for that absent directory and treats `modal volume snapshot_records` as file names passed to cat.
- `bandits-commita1-29cb5f__Lm2eLHb`, step 2: searches `src/opentrain/core/zenith_zoo/...` while the actual repo listing at step 3 shows a `bandits/` package.
- `bandits-commit33-c0af52__qYLAJMt`, step 3: executes `wd via .hypothesis_scripts say`, which fails with command not found.
- `bandits-commitb5-f75037__MKfWCCj`, step 3: submits repeated prose beginning “Metagrader finished validating…” as a bash command.
- `bandits-commit5b-c7549d__3nCf8Fj`, step 2: recursive telemetry search pulls third-party `.venv` matches into context.

These directly show irrelevant paths, invalid commands, prose/tool confusion and poor search scope. They do not identify whether the root cause is optimization, training distribution, tokenization or serving. The prior failure review documents further historical evidence and limitations.

Action: test adapter-disabled/enabled behavior on the same serving stack using a small development canary. Record valid tool calls, useful edits, final claims and recovery. No new experiment was run here.

## 6. A historical diagnosis overstates what path statistics prove — confirmed reasoning gap

Imported trace `bbbab56e-2f74-4995-8ca7-f290a1fa397a`, request 176, says file paths absent from earlier example context are “the exact failure in every trajectory,” then proposes masking every call naming a previously unseen path.

That message establishes an association, not a controlled causal result. A first read can legitimately name a path from the user prompt, repository conventions or an omitted earlier read. Masking all such calls may remove useful supervision while retaining bad edits on previously seen paths. The latest request-based path has changed since the historical cold-window pipeline, so old statistics cannot simply be applied to it.

Action: audit individual guessed paths and preserve provenance within each example. Treat path masking as an ablation to evaluate, not an established universal repair.

## 7. Resource and runtime expectations repeatedly needed correction — historical interaction evidence

The same imported trace contains user corrections about using Modal rather than Tinker (request 37), obtaining the requested H100 (around request 66), and an unexpectedly longer runtime (request 70). Later the user explicitly requests stopping everything.

These are concrete expectation and instruction-following failures in historical interactions. They are not proof that resources remain running now. The transcript alone cannot establish today's billing or whether each earlier shutdown succeeded.

Action: carry provider/GPU/budget constraints into structured job configuration; expose estimate assumptions and update them from measured throughput. After a stop request, report confirmed resource state from the provider rather than a narrative assurance.

## 8. Task-generation rejections need environment-level diagnosis — current warning signal

At the read snapshot, the five native generation jobs are recorded as running. Several drop reasons say “tests fail on clean code (or are flaky),” and other drops mention collection/import failure or environment timeout. The reason combines several causes that need different fixes. No individual rejection log was replayed in this review, so a specific dependency or test defect is unconfirmed.

Action: group failures by clean environment and exact signature before generating more variants in that environment. Retain reference stderr, dependency state and command exit status. A larger generated pool cannot repair a broken reference setup.

## What I checked and did not flag

Every tool-call argument string in the four-row draft parses as JSON. Multiline edit text decodes to real newlines; display escaping is not evidence of corrupt arguments.

Physical line 4 has `meta.split: heldout` despite residing in a file named train.jsonl. That alone is not leakage: `recipes/backends/gpu_train.py:339` explicitly separates heldout rows before training, and the Modal runner calls it. This review did not inspect a real final trainer batch, so it does not certify the complete path.

The current `work_outcome` resets committed/check state after later edits; the older report's stale-commit finding should not be blindly repeated for that function. The separate historical outcome heuristic remains weaker.

## Recommended discussion order

First agree on what “successful example” means: diagnosis, implementation and monitoring need different evidence. Fix the misleading reference and verification claims, then inspect a few complete supervised examples and an actual tokenizer/trainer batch. Use a controlled serving canary to isolate the candidate's tool behavior before another training run. Task validity and generation environments also need work, but they cannot explain away prose submitted as shell commands.

Historical context: `reports/run-failure-review-2026-12-11.md` and `reports/qwen-sft-task-audit-2026-12-10.md`. Their branch-specific findings are not automatically current findings.
