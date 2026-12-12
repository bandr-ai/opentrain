# Research-backed iterative data recipe for OpenTrain

Research date: 12 December 2026. This is a proposed design, not a tested recipe or promise of monotonic improvement. No jobs were launched.

## Local evidence corrected

Exact ordered bash-command matching uniquely attributes the frozen 23 attempt-derived rows to 19 teacher:claude-code attempts, one Qwen base attempt, two Inkling base attempts and one opentrain/v3 attempt. Ten additional rows came from imported history. This establishes command-sequence provenance, not byte identity of complete messages. Two of the 21 newly saved teacher traces are not accounted for in the included 19; their individual exclusion reasons still need reconciliation.

The completed 30-task teacher job actually used Claude Code in Docker. Its saved pi scaffold is a translated target representation, not proof of execution by pi. One inspected passing attempt uses bash throughout, including reads and a shell/Python modification. The pi schema in the final artifact includes read, bash, edit(path, edits[{oldText,newText}]) and write. It is not simply unconverted Claude Code tool names.

## Recommended learning system

1. Freeze a pi execution contract: agent version, tools and outputs, prompt, runtime, model template/parser, context and termination rules. Teacher and student use the same environment/tool behavior; each model retains its own appropriate provider serialization/template.
2. Extract real task intentions from history, not just long transcripts. Preserve pre-change repository state, actual acceptance criteria and relevant context. Keep diagnosis and implementation tasks distinct.
3. Partition task families before generation into training, development and sealed audit. Group related requests/patches/test targets to reduce near-duplicate leakage. Development findings may inform training; final audit tasks may not.
4. Certify each exact Docker task: correct reference passes, unchanged buggy version fails for intended reasons, fixtures exist, unrelated failures absent. Hash executable artifacts. Repeat controls for suspect flakes.
5. Collect clean expert demonstrations by running Claude as the model inside pi. Keep concise evidence-driven actions, successful final patches and appropriate tests. Valid shell edits are acceptable; avoid unjustified universal bans. Preserve original errors where they are needed to understand a successful recovery.
6. Collect student rollouts on training tasks. Separate malformed calls, localization failures, incorrect fixes, loops, termination problems and infrastructure incidents.
7. For useful failure states, snapshot the actual filesystem and conversation, then switch to the expert in pi. Execute and verify the continuation. In SFT retain the student prefix as context but mask its bad actions; supervise the verified expert suffix. Switch before context is irrecoverably saturated. This is a proposed application of on-policy expert corrections, not an implementation already present in OpenTrain.
8. Maintain a replay pool of older verified demonstrations and regression skills. Mix it with new recoveries and newly verified student successes. Set sampling by unique task family, supervised tokens and measured weakness, not just row count. Determine weights by development ablations rather than an invented universal percentage.
9. Audit the actual tokenized/collated batch: assistant calls and valid termination are targets, observations are context, masked prefixes remain masked, exact arguments survive escaping, required context remains, and no final successful edit/check disappears. Save a rendered/decodeable example per source and action class.
10. Train a candidate. Immediately run saved base/candidate tool behavior and correctness probes. Compare candidate with both original base and current incumbent under fixed budgets. Promote only on sufficient evidence; otherwise retain incumbent. Record source lineage, checkpoints and reasons.

## Why these ingredients

SWE-Gym supplies executable tasks, runtimes and tests for agent training; SWE-smith documents generating expert trajectories, evaluating them, selecting resolved trajectories and formatting for SFT. These are foundations, not substitutes for valid environments.

DAgger explains why sequential imitation must consider the states induced by the learned policy. On-policy expert corrections applies this to SWE: student prefix, expert continuation, rejection filtering and SFT. This is especially relevant to the malformed/repetitive OpenTrain candidate: it needs verified recovery examples from its own development mistakes, not only flawless expert runs.

STaR demonstrates iterative generate/filter/train in reasoning tasks. For coding, use executed patch/tests rather than a model's claimed success as the filter. A passing suite remains limited evidence when task coverage is weak.

SERA offers a scaling idea when testable task creation is expensive: teacher changes code, synthesizes a task, another rollout reconstructs the change, and patch overlap supplies soft selection. Patch similarity is not semantic correctness; preserve that label and use executable checks where possible. Avoid turning synthetic boilerplate into the whole task distribution.

TRL documents agent distillation on student-generated episodes and masking tool observations. Its distribution-matching trainer requires teacher distribution access; this is not a drop-in Claude Code subscription-to-Qwen workflow. Black-box expert continuations plus SFT are a separate feasible approach. Inspect/pin installed versions; the cited main documentation is development documentation.

## Repetition without self-reinforcing errors

Each round should add verified information about a measured weakness, preserve older capabilities and use independent evaluation. Do not recursively accept outputs because the current model or teacher says they are good. Keep environment-invalid outcomes out of model failure denominators. Retain attempted and rejected data with reasons for diagnosis, separately from supervised positives. Use held-back tests and protect verifier files from edits. Measure tool validity, actual task correctness, recovery, loops, terminal behavior and cost per solved task. Set stop rules for absent gains, repeated regressions or poor task yield. No method guarantees unlimited or monotonic improvement.

## Primary sources

- On-policy expert corrections (ICML 2026): https://proceedings.mlr.press/v306/lauffer26a.html
- DAgger (2011): https://proceedings.mlr.press/v15/ross11a.html
- SWE-Gym: https://arxiv.org/abs/2412.21139
- SWE-smith training guide: https://swesmith.com/guides/train_swe_agent/
- SERA paper: https://arxiv.org/abs/2601.20789
- SERA generation details: https://docs.allenai.org/training_data/sera-data
- STaR: https://arxiv.org/abs/2203.14465
- Hugging Face agent-training curriculum: https://huggingface.co/blog/huggingface/train-agents
- TRL distillation trainer (main/development): https://huggingface.co/docs/trl/main/en/distillation_trainer
