# OpenTrain run RCA — 12 December 2026

## Verdict and scope

Training execution succeeded; the experiment did not establish useful model improvement. The immediate blocker is malformed/repetitive candidate tool behavior. Its technical cause remains unisolated. The established process root cause is allowing a run to advance without durable evidence that its task environments, final dataset, serving configuration and baseline were ready.

This investigation is read-only except for this report. No inference, training, provider operations or source changes were performed. Evidence includes saved event audits, teacher verifier/trajectory audit, selected raw job logs, exact frozen training artifact and source inspection. It is not a semantic review of every message. Sealed prompts/solutions were not opened.

Historical source boundary: recorded execution used the sft-combined worktree, initially b67bce3. The worktree is now e5f3e86. Historical source claims below use git show b67bce3 where checked; present source is not proof of historical execution. The December 11 recipe was also changed during the session. Working-directory main is a different revision (6f17346).

## Confirmed failure chain

1. Generation screened candidates, but qualification did not establish parity with the teacher's packaged Docker verifier. Thirty teacher attempts consumed about 47 minutes. Eight got reward zero; the audit found missing-data-dependent verifier failures in all eight. Six repaired their target behavior and then failed an unrelated seed assertion. Two target repairs still require unavailable data. They cannot be silently upgraded to passes.
2. The intended teacher examples were excluded by the text-overlap decontamination rule. The agent first gave an unsupported date-cutoff explanation, then removed the recipe step and rebuilt. Remaining guards do not prove task-specific textual isolation. Contamination is unresolved, not established.
3. Training began with provenance unresolved and without a completed base score. It saved an adapter after approximately six minutes of GPU execution. Baseline execution failed after a server restart; candidate evaluation then encountered an intentionally stopped server.
4. Once serving responded, a behavior canary rejected v5 and prevented sealed scoring. Three shared usable tasks showed candidate edit_share=0 and base=1. These are behavior metrics, not verifier success rates.
5. The canary did not retain its trajectories, requiring another diagnostic job. That job showed malformed/repetitive commands and was cancelled with 14 failed, seven ungraded and seven cancelled; no passes recorded. This is not a completed held-out score.
6. No controlled, saved base/adapter comparison isolated the cause before session deletion at 22:27 IST.

## Additional issues and their causal significance

### A. Task validity is not portable between environments — confirmed incident

All eight audited failed teacher bundles lacked tests/expected.json. Their whole-file verifier therefore used exit status, allowing unrelated missing-data failures to turn otherwise repaired target behavior into reward zero. Local controls did not establish container parity.

Impact: wasted teacher work, unreliable pass/fail labels, biased selection of examples, and misleading task-difficulty claims. The same confound must not automatically be assigned to candidate failures: their verifier details require separate inspection.

Repair: certify each exact packaged task in the execution image with known-fix and no-fix controls. Include fixtures/data, expected target tests and regression tests. A known-fix failure invalidates the task; it is not a model failure. Requalify after changes to executable artifacts or dependencies.

### B. “Verified” is an evidence label, not a correctness certificate — confirmed weakness

At b67bce3, traces_sft.verified accepts checks=passed OR committed=true. A commit does not establish correctness. The earlier trajectory audit found an edit followed by its inverse, a successful bug reproduction, and a final statement that nothing remained changed, labeled as a verified code change.

Impact: diagnostic/reproduction conversations can be confused with completed implementations; a high verified-edit percentage can overstate training readiness. This is not proof that this particular trajectory caused v5's malformed commands.

Repair: distinguish diagnosis, implementation and observation; record final net patch, relevant tests after the final patch, task objective and supporting tool results. Preserve a commit as provenance, separately from verification.

### C. Frozen artifact reveals concentration and weak validation — directly measured

Artifact: ~/.opentrain/projects/opentrain-4d52ac27/data/runs/20261211-113948-c87247-c3a90ac78075/train.jsonl

SHA256: c3a90ac7807579d6ad33d30661a21473bc1b0acbeed3c59c150ca39b6ebb3d8d

33 rows; trainer reports 32 training / one validation. Ten rows have trace metadata (nine train, one heldout); 23 rows have no top-level meta. Across all 33 rows: 175 unmasked assistant messages, 185 masked. Unmasked tool calls: bash 139, read 9, edit 4. Masked calls: bash 173, edit 2, write 1. All serialized tool argument strings parse as JSON. All rows have the same system-message hash.

These counts are before tokenization, across both splits. They are not token-weighted and not evidence of what the final trainer batch supervised. Bash calls can make valid edits. Counts alone do not establish harmful style or distribution mismatch. Missing row metadata makes source reconciliation harder; it does not prove the 23 rows were incorrectly selected.

One validation row and falling imitation loss cannot certify coding recovery. A small number of long episodes can dominate token loss even if row counts look balanced. Eight optimizer steps do not independently prove either adequate training or overtraining.

Repair: immutable per-row lineage, split reason, original attempt ID, verifier evidence, conversion version, original and retained token counts. Inspect rendered token labels and the actual collated trainer batch, not only JSONL. Report supervised tokens per source/action and verify final edits/checks survive truncation.

### D. Training/serving equivalence is unproved — high-priority hypothesis

The raw trainer log explicitly adjusts EOS to 248046 after tokenizer/config differences. This can be routine and is not evidence of a bug. But equivalent tokenizer/template/special-token/stop configuration at inference was not established in this investigation. The teacher runs Claude Code; traces are translated into pi tools. Source-agent success does not verify that the translated sequence is valid supervision for the student.

Malformed commands can arise from learned behavior, token-boundary supervision, termination problems, parser translation, or serving differences. The available evidence does not rank these conclusively. Matching a base model name is insufficient to prove matching resolved weights and tokenizer revisions.

Repair: save resolved model/tokenizer revisions, template hash, tool schema, thinking mode, special IDs, stop conditions, parser, serving versions and adapter identity. Round-trip representative converted trajectories. Compare adapter disabled/enabled under the same endpoint and deterministic settings; save raw outputs before parser handling as well as parsed calls.

### E. Cache identity is weaker than experiment identity — confirmed historical source risk

At b67bce3 Task.digest explicitly excludes timeout, fail_to_pass and pass_to_pass. It hashes dataclass fields, not the bytes of all hidden test/environment files. Proof caching keyed by task digest can therefore outlive executable changes without representing an equivalent experiment.

The inspected canary implementation reuses base results by task digest rather than a full model/runtime fingerprint. These are reproducibility risks, not demonstrated causes of this incident.

Repair: distinct content-addressed identities for task package, environment, grading protocol and model runtime. Invalidate controls and baseline reuse on relevant changes; never silently compare incompatible protocols.

### F. Canary design loses diagnosis and overstates its conclusion — confirmed

The inspected behavior sampler runs no verifier and retains aggregate scores rather than attempt trajectories. Edit detection uses patch presence or explicit edit/write calls, not just tool names. It does not independently certify a successful modification. An attempted edit call can count even when the edit fails; absent patch capture can miss shell edits.

The error advises fixing data and training again. That is generic policy text, not a causal result. Equal median tool counts cannot prove early stopping, and later trajectories included counts other than 60. The check is useful for protecting sealed evaluation, but insufficient for explaining collapse.

Repair: save development canary transcripts, raw responses, parser failures, tool exit status, final patch, termination reason, durations and verifier result. State measured facts in the error and keep causal hypotheses separate. Run the canary immediately after adapter creation, before scheduling full evaluation.

### G. Run state, telemetry and accounting made diagnosis harder — confirmed

Stale teacher progress showed 0/30 despite completed attempts. A notification used the final batch's 1/3 result alongside the full 22/30. Evaluation had little live attempt telemetry; cost estimates were treated as evidence of healthy progress. Cancellation-related ungraded attempts were described as timeouts. Some status replies announced running work that had already failed. Version registration initially used the wrong base metadata.

Impact: false stall diagnoses, repeated manual status queries, speculative ETAs and extra diagnostic launches. Accounting estimates do not establish GPU allocation or evaluator health. Provider reconciliation can also change earlier displayed amounts; training metadata and kernel event accounting need not show the same final value.

Repair: derive overall progress from persistent attempt transitions; include all queued tasks once, with stable IDs across batches. Show setup/model/test phases, last successful response, completed attempts and heartbeat separately. Use typed terminal outcomes: task fail, environment invalid, transport fail, behavior rejection, cancelled, ungraded. Keep estimate/reservation/provider settlement distinct.

## Causal hypotheses and decisive checks

1. Serving/template/tool parser mismatch: compare adapter off/on on one fixed runtime, inspect raw and parsed responses. If both fail similarly, investigate runtime/base capability before blaming SFT.
2. Bad supervised boundaries or truncation: inspect real rendered/tokenized examples and collator output. Check masked context, JSON/tool delimiters, EOS, successful edit/check retention. A clean JSON file does not settle this.
3. Adapter-specific learned degradation: if the base works and the adapter fails under identical settings, localize to adapter loading or learned changes. Verify adapter configuration/loading before attributing it to the dataset.
4. Data quality/concentration: after runtime/batch checks, vary only data composition on development tasks. Preserve valid bash editing; do not mask every unseen path or remove all shell writes based on association.
5. Optimization instability: inspect finite weights, update magnitude, gradient norms and checkpoint behavior. Only then run a smaller learning-rate/shorter-training ablation if needed. No evidence currently proves the chosen learning rate caused collapse.

## Recommended execution order

First, qualify a small development task set in the exact image. Second, run a saved matched base/adapter tool-use probe on that set without sealed evaluation. Third, inspect actual training labels and converted traces. Resolve serving or supervision defects before retraining. Then freeze a corrected dataset and protocol, run the base benchmark before training, train once, run the saved candidate canary immediately, and open sealed evaluation only if all gates pass.

All early checks should be reusable with complete fingerprints. Sealed task controls can execute through an isolated service without exposing their contents to the training agent. The final report must retain separate outcomes for training completion, serving readiness, behavior, task correctness and promotion.

## Evidence references

- reports/run-shadow-2026-12-11.md: event chronology and final diagnostic evidence.
- reports/teacher-failed-trajectories-2026-12-11.md: eight teacher verifier failures and raw recorded outputs.
- reports/trace-review-2026-12-11.md: verification-label and source/provenance audit.
- Frozen artifact above and jobs/modal-20261211125328-352571.json/.log: exact data identity, training settings and completion.
- b67bce3: src/opentrain/data/tasks.py Task.digest; recipes/data/traces_sft.py verified.
- Inspected current service.py/sample.py/behavior.py: evaluation sequencing, canary retention and metrics. Current source must not be assumed identical to every historical execution path.

## Follow-up: teacher/harness attribution and data design

Further investigation matched the full ordered sequence of bash commands in each of the 23 frozen attempt-derived rows against saved attempt messages. All 23 have a unique exact sequence match: 19 teacher:claude-code, one base:Qwen/Qwen3.5-4B, two base:thinkingmachines/Inkling-2-Mini:peft:65536:free, and one opentrain/v3. This is strong command-sequence attribution, not a byte-for-byte match of every message. It resolves the earlier 23-row source ambiguity: they are not 23 new Claude teacher passes. The difference between 21 newly saved teacher traces and 19 included teacher rows still needs per-task exclusion accounting. Teacher=0 in source_groups is misleading as provenance: actual saved teacher attempts are represented.

The raw job begins “teacher claude-code: 30 training tasks × 1 in docker.” A saved passing attempt opentrain-gen-41c9db02 has model=teacher:claude-code, settings.agent=claude-code, settings.scaffold=pi, verifier reward=1.0. Its translated actions are five bash calls, including grep/sed reads and shell/Python modification. This demonstrates that scaffold=pi describes the saved interface and does not establish execution by the pi agent. Original tools/results are translated afterward. A different frozen row uses actual read/edit calls with pi's path/edits[{oldText,newText}] schema; these are not raw Claude Code tool names being handed directly to Qwen.

Preferred prospective recipe: recreate target tasks from real user requests; certify exact task environments; freeze train/development/sealed families; run Claude as model inside the same pinned pi agent/tools used for Qwen; save complete observations, actions, patches, test results and termination; select correct, reproducible and comprehensible episodes with sufficient context; verify the actual Qwen-rendered token labels; train; validate base and adapter in the pinned runtime. Use selected converted historical trajectories as a separate, replay-validated source rather than assuming equivalence from tool names.

Do not promise transfer of hidden reasoning. SFT supervises visible conditional actions and any recorded explanations. Strategies must appear as grounded sequences (reproduce, localize, inspect, edit, test, recover) over varied task instances. Teacher corrections on student-visited development states can address failures absent from clean teacher rollouts, but require isolated state snapshots and executed verified continuations. Never teach a teacher's proposed continuation as successful without running it. Never use sealed attempts as training corrections.
