# Live experiments and trustworthy outcomes

Status: implementation reference. The user approved building this flow after reviewing the specification. Chat polish and sound work is included; a further chat readability pass (spacing, hierarchy and thinking/tool icons) is deferred at the user’s request.

## 1. Product objective

A person should understand an experiment by looking at its artifacts, without asking the agent for status or interpreting terminal logs. Chat is for intent, explanation, and steering. Artifacts carry current evidence, progress, results, and decisions automatically.

Keep the existing Live, Data, Metrics, and Runs tabs. Use the existing artifact system for Plan and detailed experiment views. Do not introduce a competing dashboard or require the agent to periodically write status prose.

The first visible plan belongs in Live because that is where the user first evaluates and approves the work. After approval, the full plan is accessible as a Plan artifact; Live becomes the execution view and retains a small contextual link to it. This is a change in presentation of the same canonical plan, never a copied document that can diverge.

## 2. Evidence from the current implementation

- `web/src/pages/ChatView.tsx` defines the existing four fixed tabs and dynamically generated artifact tabs. Live is already the default panel.
- `web/src/pages/Live.tsx` currently renders usage, a loop rail, recent agent actions, the full PlanView, recipe information, decisions, job cards, and scores. Live updates, but its hierarchy competes with the current experiment.
- `web/src/pages/Plan.tsx` has an approval flow with optional dropped steps. Preserve these capabilities.
- `src/opentrain/kernel/plan.py::show` derives step state from job execution state. Execution success is not itself evidence of experiment success.
- `src/opentrain/evals/harbor.py::run` currently calls `subprocess.run(capture_output=True, ...)`, then reads trials after the process returns. Intermediate stdout/stderr are not forwarded to the OpenTrain job log. A Full log link cannot display events that were never collected.
- `src/opentrain/evals/sample.py` saves Harbor attempts after that call returns. The other sampling path emits per-completed-attempt text, so different execution paths have different visibility.
- `web/src/pages/LoopLive.tsx` infers phases from log regular expressions. The launch announcement containing `attempts (` matches the work phase before individual trial activity is known.
- `ChatRuns.tsx` emphasizes configuration and time; `Jobs.tsx` renders arbitrary result JSON; `ChatMetrics.tsx` primarily refreshes aggregates on terminal job events or a timer.

These findings explain the observed opacity. They do not establish that a specific reported pass was calculated incorrectly; reproducing that claim requires the original run and verifier evidence. The implementation must audit that path rather than assume every green tick comes from one bug.

## 3. Information architecture and ownership

| Surface | Main question | Contents |
| --- | --- | --- |
| Live | What is happening and do I need to act? | Initial plan approval, then active experiments, current attempts, partial results, freshness, blockers, recent outcomes |
| Plan artifact | What did I approve, and how does execution relate to it? | Canonical plan, approved revision, dependencies, estimates, linked jobs, changes, approval history |
| Runs | What ran and what did it produce? | Experiment history, configuration, outcomes, duration, cost, output links, retries |
| Metrics | Did the model improve? | Comparable evaluation results, uncertainty/coverage, training curves, comparison limits |
| Data | What will the model learn from? | Sources, filtering, usable examples, exclusions, splits, provenance |
| Experiment detail artifact | What happened inside this experiment? | Same underlying experiment as Live, all attempts, timeline, result evidence, settings, diagnostic logs |
| Chat | What do I want to do next? | Intent, decisions, explanations, compact progress links; no duplicate dashboard |

An experiment owns one stable identity. Job IDs, attempt IDs, plan-step IDs, dataset versions, and model outputs link to it. A retry is a new execution linked to its predecessor, not an overwrite of historical evidence.

## 4. Lifecycle: exactly what appears when

### A. New chat, no plan yet

Live shows the goal, what is being prepared, and genuine prerequisites already known. A compact empty state explains that the proposed plan will appear here. Do not display an empty full-length plan card, an unstarted pipeline, or invented progress.

If inspection is happening, show a small observed activity summary. The agent's thinking state is distinct from an experiment running in the background.

### B. Plan ready, awaiting first approval

The proposed plan is the primary Live content. Show:

1. Goal and how success will be measured.
2. Ordered steps, meaningful dependencies, selected models/data, expected outputs.
3. Cost estimate with confidence/source and unpriced components, time estimate only if justified.
4. Included/dropped steps and consequences of dropping dependent steps.
5. Clear Approve & start and Request changes actions.

No execution animation before work actually starts. Approval records the exact revision and included steps. Existing permissions and spending policy remain authoritative; layout changes do not broaden authorization.

### C. Approved, waiting for execution

Live transitions in place to execution mode, without navigating away from the user. Show "Approved · waiting to start" until a real job is created. Make launch errors visible with retry/recovery guidance.

Expose a single Plan artifact backed by the same plan record. Live replaces the full plan with a compact context row: current step(s), completed step count, and View plan. Count skipped steps separately; parallel steps must not be misrepresented as one sequential step.

Do not automatically open the Plan artifact on approval, reload, or background updates. Opening View plan must work directly and after reload.

### D. Execution in progress

Live prioritizes, in order:

1. Blocking decisions or execution failures that need action.
2. Active experiment summary with purpose, trustworthy counts, cost, and freshness.
3. Attempt rows/current training or data work, with partial results.
4. Small plan context link.
5. Recent outcomes and a compact activity history.

Keep completed setup details collapsed. Multiple experiments get distinct compact sections; never mix counts, costs, or task results across jobs. The most relevant active experiment gets visual priority; switching focus must not cancel other work.

### E. Plan changes during execution

Keep active experiment visibility. Put a focused "Plan change needs approval" banner in Live, linking to a revision diff in Plan. Show cost/scope changes and what can continue under existing approval. Do not reset every experiment into a giant initial plan screen.

Old approved work and prior revisions remain inspectable. The execution references the revision actually approved. Do not infer fresh approval from previously approved steps or a page relocation.

### F. Finished, cancelled, interrupted, or failed

Live displays the latest meaningful outcome, resulting artifacts, and unresolved problems. A completed process is described as completed execution, not a successful model. No endless spinner or vague "done" state.

A cancellation preserves partial results, marks unfinished attempts cancelled or unknown as evidence warrants, and states whether external work has actually stopped. A chat interruption does not automatically mean background jobs were cancelled.

Runs retains the complete history; reopening the chat reconstructs Live from canonical state, not from chat prose.

## 5. Active experiment layout

Use the available panel width; numbers and task states should dominate over implementation identifiers.

### Header

Human-readable purpose, execution status, and short model/version label. Example purpose: "Collect passing solutions for training." Full model/provider identifiers are available in Settings/details.

### Summary numbers

For sampling/evaluation: completed / planned, active, queued, passed, failed verification, and ungraded. For training: measured step / total, latest loss, output/checkpoint state. For data: processed / total when known, retained, excluded, and exclusion reasons.

Always distinguish attempts from tasks: multiple attempts on a task are not multiple independent tasks. Show both where relevant.

### Active work

A compact table/list: Task or safe label; Attempt; Stage; Time in stage; Latest observed activity; Outcome. On narrow panels, stack row details rather than hide result/freshness behind horizontal scrolling.

Each training attempt expands to evidence: recent safe actions, changed files when recorded, verifier summary, outcome reason, and links to full diagnostic details. Keep routine actions short. Do not render raw reasoning or every token as a scrolling feed.

### Footer

Last observed progress, telemetry connection state, cost provenance, and contextual controls. View details expands into the same experiment artifact. Cancel applies to the named experiment with an accurate scope; retry creates a linked execution and respects existing approval/spending policy.

No ETA before sufficient measured progress. Any ETA is labeled approximate and must account for setup time, parallel work, and variable task duration. Initial implementation can omit ETA entirely.

## 6. Status and outcome semantics

Store and render separate dimensions:

- Execution: queued, running, cancelling, completed, failed, cancelled, unknown.
- Attempt stage: queued, preparing, solving, verifying, finished, unknown.
- Attempt outcome: passed, failed, ungraded, cancelled, pending.
- Telemetry: connected, reconnecting/disconnected; last observation time; last meaningful progress time.
- Experiment interpretation: explicit measured summary; no generic success boolean.

A process exit code of zero means the runner completed. It cannot prove that tests passed. A green pass mark is permitted only for verifier-backed passed outcomes. Completed setup steps may use a neutral completion marker labeled "Completed"; never let it imply all model attempts passed.

Rules:

1. Preserve graded failures, ungraded infrastructure failures, and missing results separately.
2. Pass rate = verified passes / graded attempts, with numerator and denominator visible. If none graded, show "Not measured", not 0% or 100%.
3. Coverage = completed expected attempts / planned attempts. Partial coverage remains prominent next to any partial score.
4. Task solve rate is a different metric from attempt pass rate; label its denominator.
5. A positive reward with an infrastructure/verifier inconsistency is not silently a pass. Validate the grading contract and show conflict/unknown until reconciled.
6. Missing result/reward is never a pass. Out-of-range/invalid rewards must not silently pass.
7. Completed attempts with no usable trajectory may pass verification but contribute no trainable example; show both facts.
8. Training completion means an output was produced. Improvement is not claimed until comparable held-out evaluation supports it.
9. A verifier failure due to broken infrastructure is not evidence the model failed the task.
10. If evidence changes or late results arrive, update the artifact with a visible correction/event; never silently erase conflicting history.

Example result language (illustrative, not a claim about an existing run): "Execution completed · 0/3 graded attempts passed · no usable passing examples." All infrastructure failures: "Execution completed · 0 graded · 3 ungraded · model quality not measured."

The agent-facing tool results must use the same structured summary as the UI so the agent cannot receive "success" where the artifact shows model failures.

## 7. Freshness and liveness

Track separately: process heartbeat, telemetry connection, last state transition, last meaningful activity, last result, and when the client received the snapshot.

A process heartbeat proves liveness only. Repeated heartbeat/timer ticks do not reset "last progress". No activity must not be described as definitely stuck.

Display known waiting causes (GPU allocation, environment preparation, API backoff) only when the producer reports them. Otherwise show "No recent progress reported" with the last observed stage and timestamp.

Initial product thresholds: show activity age continuously; after 60 seconds without meaningful progress add a quiet "No recent progress reported" label, with known waiting reason retained. Treat this as a visibility threshold, not a failure detector. Tune per stage using real data later.

On connection loss, retain the last snapshot and label it stale. Do not change running to failed, queued, or completed without evidence. On reconnect fetch a full snapshot before applying newer deltas. No fake "live" animation when disconnected.

## 8. Telemetry implementation contract

### Producer

Replace the black-box Harbor invocation with controlled incremental observation while preserving timeout, cancellation, concurrency, partial results, and redaction behavior. Avoid rewriting Harbor itself if its pinned version already supplies reliable lifecycle files/events.

Before implementation, inspect the pinned Harbor version's documented/local output structure and available hooks. Select the most reliable source: supported events first, validated trial artifacts second. Log parsing is a fallback observation labeled as such, not authoritative grading.

- Drain stdout and stderr continuously so neither pipe blocks. Forward safe diagnostic lines promptly; do not wait for process exit.
- Observe actual per-trial lifecycle and result updates. Initialize expected attempts explicitly, then map Harbor trial identities to task/attempt identities; do not invent indices from unstable directory order.
- Read files atomically/defensively: partial JSON is "not ready", not a failed attempt. Deduplicate updates by trial identity/revision.
- Obtain passed/failed from finalized verifier evidence, not log keywords or successful subprocess exit.
- Publish partial completed results while other attempts run.
- Bound file scans, queues, and retained diagnostic buffers. Polling a local subprocess's outputs is internal telemetry collection; it must not require an agent to ask for status.
- Cancel/reap the subprocess and relevant child processes accurately, preserve completed trials on timeout, and reconcile final state once.
- Never stream API keys, environment secrets, or unrestricted held-out task content to a client.

### Canonical data

Proposed versioned experiment snapshot fields: experiment ID, session ID, plan/step/revision IDs, kind, expected attempt count, execution state, structured phase, stage timestamps, latest activity timestamp, heartbeat timestamp, aggregate counters, cost provenance, output artifact IDs, and revision/sequence.

Attempt records: stable ID, experiment ID, safe task identity, attempt index, stage, stage-start time, last-activity time, terminal outcome, graded flag, reward if allowed, reason category, verifier evidence reference, and safe detail links. Do not store full trajectories in every job update.

Events carry experiment ID, sequence/revision, timestamp, and changed fields. Snapshot endpoints return authoritative current state. Reuse the existing job event transport and store where practical; avoid a parallel unrelated event bus.

Persist meaningful transitions and terminal results. High-frequency activity may be coalesced. Reconnection/restart must not lose completed outcomes or double-count attempts.

### Held-out protection

Evaluation progress is safe labels, stage/counts, timing, and allowed aggregates only. Do not expose sealed prompts, solutions, patches, verifier internals, trajectories, or task identity through logs, attempt detail endpoints, artifact links, or agent tools. Apply redaction at serialization/API boundaries, not only by hiding a UI column. A history/detail view must not bypass the same rule.

## 9. Runs, Metrics, Data, and chat integration

Runs becomes a compact list/table with purpose, model/version, execution state, measured outcome, coverage, duration, cost quality, and output links. Running rows use the same canonical snapshot as Live. Selecting a row opens experiment detail with attempt/result sections first, configuration next, logs last. Historical JSON can remain a developer disclosure, not the primary result view.

Metrics receives incremental aggregate updates or targeted invalidation as completed attempts arrive, with a clearly labeled provisional state. Final comparisons require compatible tasks/splits/settings; small or incomplete samples must not imply proven improvement. Preserve held-out boundaries.

Data receives updated retained/excluded/example-ready counts from the actual dataset-building stage. Do not equate passing attempts with dataset examples before eligibility/filtering is complete.

Chat uses a compact experiment reference: current counts or final measured outcome and View live/results. Full progress remains in the artifact. Diagnostic logs are accessible but never the only path to understanding results.

## 10. Cost semantics

Separate provider-billed cost, estimated accrued cost, planned estimate, confirmed free components, and unavailable/unrecorded cost. Include coverage of the number: model calls, compute, environment, or total known components.

A numeric zero with no source is not evidence of free execution. Do not add unknown cost into a total and label that total complete. Show "Known spend" plus unknown components where applicable. Avoid saying GPU cost is zero when the model provider is free but environment costs are unknown.

## 11. Rendering, accessibility, and interaction

- Reuse the existing typography/theme; compact sections, restrained colors, clear hierarchy.
- One timer per meaningful scope; total duration and stage age must be explicitly labeled if both shown.
- Show evidence updates without stealing focus, auto-switching tabs, or jumping scroll position.
- Keyboard-accessible attempt disclosures and controls; status labels must not depend on color.
- Screen readers receive milestone summaries, not an announcement every second or every token.
- Reduced motion disables activity animation. Stable row identity prevents rows changing underneath clicks.
- Copy/export captures the measured snapshot and provenance, not misleading decorative status.
- Large runs virtualize/page attempt history; active and problematic attempts remain easy to find. Never send thousands of trajectories just to render counters.

## 12. Delivery sequence and gates

### Phase 0: audit outcome correctness

Trace Harbor reward parsing, graded classification, sample/eval aggregation, tool summaries, job state, plan state, and UI icons using saved fixture runs. Reproduce all-failed and all-ungraded cases. Document any actual scoring defect found; fix correctness before visual changes. Include legacy stored records with missing/ambiguous data.

Gate: no surface or tool output implies all passed from execution success alone.

### Phase 1: incremental telemetry

Add structured trial observation, streaming safe diagnostics, durable snapshots and incremental updates. Preserve current APIs while introducing optional versioned telemetry. Validate cancellation, partial files, timeout, restart, and held-out serialization.

Gate: a deterministic fake Harbor process produces observable stage changes and partial results before it exits; full logs receive safe output while running; final counts match finalized evidence.

### Phase 2: shared experiment presentation

Create one shared summary/detail data adapter; replace duplicated inferred status in Live, Runs, chat references, and job details. Legacy jobs show "Detailed progress unavailable for this run" with real known facts; never fabricate attempt rows/stages.

Gate: identical run IDs show identical counts/outcomes everywhere. A screenshot-like three-task run has useful updates without user prompts.

### Phase 3: Plan lifecycle and Live hierarchy

Show first approval in Live, then full Plan in its own artifact with compact Live context. Keep canonical plan ownership and approval APIs; link executions to approved revisions. Handle reapproval and parallel steps.

Gate: approval/reload/back navigation/revision requests preserve the expected screen and approval state; moving the plan never authorizes work.

### Phase 4: aggregate and historical views

Connect Metrics/Data updates; replace raw-JSON-first job results; add typed output links, retries, cost quality, and historical detail. Correct rail cancellation representation and legacy unknowns.

Gate: no manual chat prompt, page refresh, or log interpretation is needed to discover a newly completed attempt or final experiment outcome.

## 13. Required acceptance scenarios

1. Three attempts running concurrently show actual stages and results independently before the parent exits.
2. All three fail verification: execution may complete, but all views explicitly show 0/3 passed; no green experiment-success badge.
3. All three fail setup/API access: 0 graded, three ungraded, no model pass rate; reason category and corrective evidence visible.
4. One pass, one graded failure, one infrastructure error: 1/2 graded passed, 2/3 graded coverage separately distinguished from execution completion; dataset eligibility not presumed.
5. Timeout after one completed attempt preserves it; unfinished/missing attempts are not silently graded failures or passes.
6. Duplicate/out-of-order events and final reconciliation never increment counts twice or revive a terminal attempt.
7. Partial/truncated result files do not cause false failure or accidental pass.
8. Quiet but alive process shows last activity age; disconnected client shows stale snapshot; neither claims a known failure.
9. Final result after reconnect/restart produces matching counts across Live, Runs, Metrics, details, and agent tool summaries.
10. User approves initial plan in Live, sees waiting-to-start then execution, and can reopen the canonical Plan artifact. Revision approval is shown without hiding running work.
11. Cancel stops the stated scope or honestly reports pending cancellation; chat redirect leaves independent jobs running unless separately cancelled.
12. Sealed evaluation contents remain unavailable through UI, logs, exports, endpoints, and tools.
13. Unrecorded cost is labeled unknown; confirmed zero and estimated zero are distinguishable.
14. Sampling produced passing attempts but filtering retained none: show both outcomes and actual exclusion reasons.
15. Training produced an adapter but eval regressed: show output completion and measured regression, never an overall green success claim.
16. Existing records without telemetry remain readable and explicitly limited.

## 14. Implementation decisions to resolve from evidence

These require code/fixture investigation, not user permission for routine choices:

- Which lifecycle outputs the pinned Harbor version exposes reliably during execution, including hosted environments.
- Whether the current artifact renderer can mount a canonical Plan/Experiment view by reference; extend that mechanism if needed rather than duplicate records.
- Which verifier inconsistencies actually occur in saved runs and how strict reward validation affects existing data.
- Which cost components each backend can measure and how to label uncovered components.
- Appropriate event coalescing limits and large-run pagination based on representative workloads.

## 15. Implementation and testing notes

The implementation uses the pinned Harbor public lifecycle hooks through `harbor_bridge.py`, a signed content-free event channel, the existing job store/SSE transport, and a shared experiment component. Local sampling also emits stages. Evaluation reduces snapshots to safe labels before forwarding them. Stage changes are mirrored into the job log; process output is drained continuously and redacted for nonsealed runs.

Plan and experiment artifacts are canonical references rendered in the app, rather than copied status prose. Plan approvals retain revision history and executions record the revision they used. Legacy runs explicitly lack detailed progress. Training retains existing backend progress/curves; no setup stage or improvement is inferred from its logs.

A retry control requests a new execution through the agent and existing plan/budget checks; it does not blindly relaunch a paid job. This is labeled as a request, not as an already-started retry. Detailed training task evidence is accessible through the existing task inspector; sealed content remains unavailable. Per-token agent activity is not collected: latest observed stages and their age are shown honestly.

Run `pytest -q` and the web lint/build checks. The optional real-browser fixture is `OT_BROWSER_TESTS=1 pytest -q tests/test_experiment_browser.py` (requires installed Chrome and web dependencies). It uses a temporary server and scripted fixtures, with no paid model calls, to exercise approval, live partial results, Plan artifact access, Runs consistency, reload and experiment details.

Old already-running Harbor invocations cannot acquire lifecycle hooks retroactively. Start a new experiment after restarting the server to test full attempt telemetry. Real cloud allocation/provider runs and speaker playback require user testing; local validation does not claim those were exercised.
