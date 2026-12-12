# Run failure review — 11 December 2026

Verdict: several real pipeline fixes exist, but recovery of coding behavior is unproved. Do not call this fully fixed yet.

Scope: local stored jobs and raw Harbor/pi transcripts in hack-hour-test-9312aa97, hackker-hour-2c41a3ad and hack-hour-run-884f61a2; source at feat/sft-signal 9d7a1b3, origin/feat/trace-cut 21e6fa1 and origin/feat/verifier-envs eb28a4a. These are separate branches based on main, not one combined implementation. Local main is 6f17346. Remote-tracking refs were inspected without fetching. The user has not yet identified a specific intended branch. No training, paid inference, deployment or source fixes were performed.

## What happened

- The December 9 project has six Modal attempts: one CUDA OOM, four cancellations, one completed training job. The OOM log reports 78.81 GiB in use on a 79.19 GiB GPU. A 676,412-token tokenizer warning also appears, but that warning alone does not prove that an equally long tensor reached the model.
- The December 10 9B job completed training. Its candidate eval has zero passes among three graded attempts and two model errors. The base has three passes among 29 graded tasks. These unequal sets do not establish a general regression size.
- The December 11 4B job completed 172 steps and saved an adapter after about 59 minutes. Its candidate has zero passes among five graded attempts. The base has two passes among 23 graded tasks, with six additional ungraded model errors. Those six pi session errors say `408 Missing request, possibly due to expiry or cancellation`. The available message does not establish which backend component expired the requests.
- The latest candidate's raw transcripts show actual behavioral corruption, beyond disputed task specifications: malformed shell commands, invalid JSON tool arguments, unrelated final text, and a 900-second loop containing 285 bash calls. Only one of the four non-timeout candidate transcripts was marked as editing by the stored summary. This is a failed model behavior check, not just an infrastructure incident.

Latest candidate evidence: `hack-hour-run-884f61a2/heldout/.harbor-60ad77c6/ot-fe325dab/trials/`, under `/Users/manit_bohra/.opentrain/projects/`. Base transcripts are in `.harbor-92f42166/ot-793c9bf6/trials/`.

## Changes that are present

On sft-signal, assistant `train: false` masks are respected; message-boundary windows replace the old blanket prefix behavior; CPU preparation moves tokenization off the paid GPU; held-out loss is wired into training; graded-only denominators and baseline-failing-test partial credit improve score reporting. Request episodes, shell-tool translation and output/prose trimming address plausible distribution problems.

On trace-cut, a training-task canary can stop sealed evaluation when candidate edit/tool behavior collapses. Request examples are cut before long closing explanations. On verifier-envs, fail-to-pass/pass-to-pass grading, repeated reference checks and reusable repo environments improve task controls.

These are meaningful source changes. None of the stored completed jobs examined validates the full new combination. A falling training loss or passing unit tests cannot establish restored coding ability or isolate the historical root cause.

## Remaining findings

1. **trace-cut can teach success after an unsuccessful or unverified edit.** `traces_sft.left_out` accepts `ended_well` without a passing check or commit. `signals.outcomes` defines that flag as changed code with no recorded failed checks; it does not require a successful edit. `last_work` accepts edit calls without checking their tool result, and `cut_to_work` appends `Done.`. Reproduced with a failed edit result and the corresponding changed-code/ended-well metadata: the example is accepted and ends in `Done.`. This conflicts with the branch's stated verified-work guarantee. Require successful edits and checks after the final edit, or explicitly separate unverified data; do not manufacture success from a failed tool call.

2. **sft-signal quality labels remain heuristic.** `work_outcome` counts a failed shell edit carried as `edit` as changed code. Reproduced directly. It also retains `committed=True` after later edits: edit → commit → edit → failing pytest returns committed true and checks failed. The usual ended-well filter can reject the explicit failed-check case, but the verified tier alone is not a reliable certificate for final code. Missing exit codes are treated as success in check/commit classification.

3. **Cache identity does not freeze executable behavior.** Task.digest excludes timeout and does not hash hidden test/environment file bytes. On verifier-envs it also excludes fail-to-pass/pass-to-pass fields. sft-signal evaluation protocol fingerprints omit runtime/template/sampling details. Its windows cache hashes source, model name and rows but not a resolved tokenizer revision or package versions. A same-name upstream revision or changed task artifact can therefore reuse identity without equivalent behavior. This is a source-level risk, not a demonstrated cause of the saved regression.

4. **Windowing still loses earlier evidence.** New windows carry system/latest user context but can omit earlier reads and edits required to explain later actions. Faster window construction preserves that semantic limitation. Token retention does not imply sufficient task context.

5. **The canary is a guard, not a repair.** trace-cut skips it when no training tasks exist, compares coarse edit/tool-call behavior, and reuses base results using task identity rather than a complete runtime fingerprint. It can catch this kind of collapse but cannot certify correctness, task alignment, or serving equivalence.

## Validation

- sft-signal: 125 passed, 4 skipped across test_sft_signal, test_sft_episodes, test_eval_signal, test_chatml_spans and test_session_training.
- trace-cut: 22 passed in test_trace_cut; the failed-edit acceptance reproduction above still succeeds.
- verifier-envs: 19 passed with the repository virtualenv on PATH. The initial run had two environment-related failures because subprocess Python could not import pytest; those cleared with the corrected PATH.
- No real Qwen tokenizer/trainer-batch validation: transformers is absent from the inspected virtualenv. No GPU or new serving ablation was run.

## Evidence needed to close this

First tighten the acceptance/ending rules and freeze the intended combined branch. Inspect actual Qwen-tokenized labels and the trainer batch, including masked calls and final edit/check retention. Then use the same serving setup with adapter disabled and enabled on a development canary, recording resolved weights/tokenizer/template/runtime and tool parse failures. Only after that passes, train/evaluate the repaired pipeline on paired task IDs with repeated attempts and verified executable task contents. Keep the already inspected tasks as development evidence rather than treating them as untouched validation.
