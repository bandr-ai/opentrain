> **Branch correction (10 December):** The initial audit below inspected local `main` at `3705b25`. It does not describe current `feat/hack-hour` at `b2912b1`. A follow-up inspected that branch in its existing worktree `/Users/manit_bohra/.t3/worktrees/opentrain/hack-hour`.
>
> On `feat/hack-hour`, assistant masking is fixed: the same local stub now returns no training examples for a masked-only row. Modal passes a skip accumulator into message-boundary windowing; the blanket prefix-truncation finding is therefore superseded for this path. ChatML spans avoid repeated per-turn prefix examples where applicable. Focused checks: 56 passed, 2 skipped across chatml spans, GPU configuration, task instructions, session training and task tiers. No real Qwen tokenizer/GPU job was run in this follow-up.
>
> Task creation also adds GitHub/PR context, linked session requests, broader Python interfaces and exact asserted strings. Remaining limitations: the instruction check still accepts “Make automated eval labels reliably structured” with no problems (it is a syntactic/context heuristic, not a semantic completeness check); required text is capped at 12 entries and remains heuristic; eval_pick indexes assistant tool-call arguments, not tool results or ordinary message text, so unlinked exposure can escape detection; existing heldout tasks are counted but not revalidated against the training index. Windowing retains system/latest user context but can omit earlier reads and edits needed to explain later actions. Task/protocol content fingerprint limitations remain. These are source-level gaps, not demonstrated causes of the historical Qwen result. Existing run artifacts do not become evidence for the new pipeline merely because this branch contains fixes.

# Qwen SFT and task creation audit — 10 December 2026

## Assessment

The task pipeline has real validity gaps, and the training path has a reproduced masking defect. The available Qwen evaluation suggests degraded agent behavior, but does not isolate whether the cause is training data, optimization, tokenization, or serving. Replacing task generation alone would not resolve this diagnosis.

This was a local, read-only inspection of source, frozen data, job metadata and stored evaluations, plus a small tokenizer stub reproduction. No training, model calls, Docker runs or new evaluations were launched. This report is the only repository addition. Historical Inkling results are kept separate from Qwen results. The exact source bytes shipped to the completed GPU job were not recovered; current source findings do not by themselves prove historical execution.

## What the Qwen records actually establish

State: `/Users/manit_bohra/.opentrain/projects/hack-hour-test-9312aa97`.

- Registry contains one completed Qwen/Qwen3.5-4B SFT version, v1. Six Modal job records include failed/cancelled attempts; these are not six trained models.
- Completed job `modal-20261209202605-133b85`: one epoch, learning rate 1e-4, LoRA rank 32, batch size 8, maximum sequence length 16,384, 299 steps, final reported training loss 1.35265. That loss alone is not evidence of improved coding.
- Stored base evaluation: 6/33 graded passes, two ungraded attempts.
- Stored candidate evaluation: 0/5 passes. All five also have baseline records with matching stored task/protocol digests. On that paired subset, baseline passes 1/5.
- Four of those five baseline attempts record edits; only one candidate attempt records edits. One candidate attempt times out after three recorded tool calls. Tool counts do not determine usefulness.
- This is an incomplete, one-attempt comparison. It supports investigation of a behavior regression, not a precise general regression estimate. Comparing 18% on 33 tasks directly to 0% on five obscures the unequal task sets.

Sources: `heldout/scores/base_Qwen_Qwen3.5-4B.json`, `heldout/scores/opentrain_v1.json`, `jobs/modal-20261209202605-133b85.json`, `models/registry.json` under that state directory.

## Finding 1: assistant loss masks are ignored in the current Modal path

Frozen train.jsonl contains 255 session rows from 123 sessions, with 4,598 assistant messages. Of those, 1,118 are marked `train: false`; the manifest reports 3,480 intended trained messages.

`gpu_train.trace_tokens` iterates over every assistant message and adds its character span to the loss, without consulting `train`. `opentrain_modal.py` calls this function for message-format rows.

Reproduction: a minimal tokenizer stub with one user message and one assistant message marked `train: false` still produces 12 supervised character tokens. Expected: no supervised tokens from that assistant. This reproduces mask omission independently of model weights. It does not validate the real Qwen template or downstream TRL collator.

Consequence: the actual supervised distribution can differ from the curated distribution. Rejected or deliberately masked behavior can enter the objective. Fix this before interpreting another SFT experiment. Verify labels through the actual Qwen tokenizer and through the final trainer batch, since checking JSON flags is insufficient.

Locations: `src/opentrain/recipes/backends/gpu_train.py:84`, `src/opentrain/recipes/backends/opentrain_modal.py:241`.

## Finding 2: long sessions are sliced at the prefix, without session windows

`trace_tokens.encode` returns `ids[:max_tokens]` and `labels[:max_tokens]`. There is no window construction in this path. A stable-template session becomes one prefix; a rewriting template can become multiple turn prefixes. Rows whose answers are entirely beyond the cap raise, but a row with some early answers survives while later work disappears.

This can remove final fixes and verification while retaining setup and investigation. The affected fraction of this frozen Qwen dataset was not measured with the real tokenizer, so do not claim a truncation rate. Measure retained supervised tokens and retained completion/verification turns before deciding whether this explains the observed behavior.

## Finding 3: existing eval tasks frequently use commit messages as specifications

All 36 task folders inspected in the Qwen heldout store identify commit sources. The current history miner offers a rewrite, but these stored instructions still include raw commit titles and detailed implementation-oriented commit bodies.

Examples:

- `bandits-commit5b-131b42`: instruction is only “Make automated eval labels reliably structured”. Hidden tests demand specific helper functions, a JSON parsing convention, `auto-label-v3:` rationale prefixes, failure handling, and particular prompt phrases. The instruction does not state those details.
- `bandits-commit9b-cba29e`: “Distinguish model judgments from human labels”. Hidden assertions require exact evidence fields and values such as `model_label`, `moderate`, and `MODEL_JUDGMENT`. A reasonable implementation needs a specified contract or sufficient existing public context to derive these.
- `bandits-commit33-c0af52`: “store: serialize the corpus once on write”. This names an implementation target rather than a complete observable acceptance contract.

These are concrete specification gaps requiring review, not proof that every hidden assertion is unfair: existing repository conventions can supply some requirements. No independent solution was executed to test that possibility.

Reference passes / no-op fails / one partial patch fails proves the verifier distinguishes those particular patches. It does not prove that a competent solver can infer every required detail, or that alternative correct implementations pass.

## Finding 4: rewriting and interface hints do not establish prompt/test alignment

`history.rewrite` sees the answer diff and asks a model to conceal implementation details; it uses only the first 20,000 characters. There is no executable acceptance check that every hidden requirement appears in the resulting specification, or that answer leakage was removed. `strip_leaks` strips hashes/links, not semantic solution hints.

`required_interfaces` handles a narrow Python case: absolute from-imports and new top-level definitions. Existing functions with changed signatures, dynamic access, fields, CLI contracts, relative imports and non-Python interfaces can escape it. A signature also does not specify required behavior or exact string conventions.

Use rewriting as a draft, then audit the specification against changed assertions. Do not treat generated prose or appended signatures as a validity certificate.

## Finding 5: session-to-change attribution remains heuristic

`bench/gitstate.py` chooses a base by timestamp and the first subsequent commit touching any edited file as reference. This can miss the rest of a multi-commit job, include unrelated edits, or lose a dirty starting state. `compose_instruction` now keeps prompts before the first file change, which reduces answer leakage but can omit legitimate later requirements.

This is a separate risk from the Qwen heldout set, which consists of commit tasks. Keep provenance classes separate: authentic request with reconstructed state, commit-derived task, and synthetic practice task. Do not claim commit-derived tasks measure faithful completion of original user requests.

## Finding 6: evaluation fingerprints leave important variation untracked

Task.digest hashes task fields, but not the bytes of hidden tests, verifier scripts, environment files or shipped solution patch. Protocol fingerprints cover location/timeouts/scaffold/thinking, but omit several runtime details such as sampling parameters and package/template versions. Matching digests in the stored Qwen pair are useful evidence of comparability, but cannot establish identical executable artifacts or serving behavior.

Hash executable task contents and record model revision, adapter identity, tokenizer/template, runtime version, effective system prompt, sampling settings and context/output limits. Test candidate serving with the adapter disabled and enabled on the same endpoint before attributing no-edit failures to SFT.

## What to do next

1. Fix and verify masking, then add real-tokenizer windowing with a retained-token report. Inspect actual trainer batches, not only exported rows.
2. Classify the existing five candidate trajectories: tool-call parse/execution failures, unsupported tool arguments, read-only wandering, premature final answer, or timeout waiting on inference. The saved aggregate records cannot distinguish these causes.
3. Create a small development suite with explicit behavioral contracts. For each hidden changed assertion, identify its requirement in the prompt or public repository context. Reject unexplained implementation/string constraints. Require reference/no-op controls, several behavioral mutants, and an independently implemented valid solution.
4. Separate target behavior tests from broad regression tests. Report both; passing a large inherited suite can inflate partial credit even when the requested feature is absent.
5. Freeze a fresh untouched holdout after developing this process. Tasks opened in this audit should be marked audited/development for future pipeline tuning; their old scores remain historical evidence. No store membership was changed here.
6. Run a controlled development ablation only after the local training path is correct: same model, serving stack and task IDs; vary one factor at a time. Compare repaired training path, curated successful coding data, and a smaller update. Use repeated paired attempts and confidence intervals; keep optimizer and data explanations as hypotheses until then.

My priority is training correctness first, task validity second, then controlled experiments. The task creation pipeline currently lacks evidence that its prompts and tests agree. That limits the score's meaning, but does not explain away the candidate's lack of editing.
