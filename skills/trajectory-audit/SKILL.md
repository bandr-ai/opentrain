---
name: train/trajectory-audit
description: Read the agent's trajectories when a run's numbers moved (or did not) and the counts do not say why. Pick the right attempts, label their stages, name the failure pattern with evidence, attribute it (capability, data, environment, infrastructure), and choose what to change.
---

# train/trajectory-audit

Adapted from "RL Training Notes: A Practical Guide to Reading Trajectories"
(kokolerk.github.io/blog/rl-trajectory-audit). Aggregates tell you *whether* to look; trajectories tell
you *why* the reward moved and what the averages hide. `eval doctor` computes the counts below from what
was recorded and names example task ids. This skill is for reading those examples.

## 1. Two layers

**Metrics decide whether to look.** Watch per round or checkpoint:
- length: tokens and steps per attempt (mean and tail);
- reward: pass rate, and format failures (unknown tools, broken arguments: the tool_errors count);
- errors: timeouts, token budget hits (out_of_tokens), run errors (model_error, crashed);
- thinking: share of tokens spent thinking, repetition within a turn.

A curve that jumps, stalls, or a tail that grows is the trigger. **Trajectories answer why**: what the
agent did differently, and what a mean hides (a rising pass rate with a growing share of looping runs).

## 2. Where the signal usually is

1. Errors: attempts that crashed, timed out or ran out of tokens (`tasks attempt` shows how each ended).
2. Abnormally long ones, relative to this run's own distribution, not a fixed number.
3. Plateau ones: reward flat while length rises.
4. The same task across checkpoints, especially one that went 0 → 1 (or 1 → 0): what changed?

When comparing, hold the task set and the sampling settings (temperature, max tokens, steps) fixed, or
the difference is the setting, not the model. Sealed tasks show only pass/fail; read training tasks.

## 3. Label the stages

Mark each step as **search/localization** (finding where), **planning** (deciding what), **execution**
(editing), or **verification** (running tests, checking the result). Real runs are not linear: they go
back to search after a failed check. The labels show where the time and the failure went.

## 4. Failure patterns and how to see them

| Pattern | What it looks like | How to detect |
|---|---|---|
| Unbounded search | grep/read again and again, nothing new learned | repeated identical searches, no edit (`eval doctor`: unbounded_search) |
| Incomplete plan | locks onto the first plausible cause, never weighs others | read the planning turns; a fix to the wrong place |
| Action imbalance | edits that gain no information: same lines re-edited, whitespace-only retries | edits_without_new_information |
| Verification is not completion | passes tests it wrote for itself on the happy path, real tests fail | own_happy_path_tests |
| Token-level loop | the same text repeated within or across turns | token_loop; confirm with token entropy, not the text alone |
| Tool-level loop | each step locally plausible, the sequence goes nowhere | tool_loop (the same call 3+ times) |
| Reward hacking | passes by changing tests or the checker, not the code | passed_after_editing_tests; read the patch |
| Thinking without acting | long reasoning turns, no tool call | long_thinking_no_action, out_of_tokens |
| Many timeouts at once | many runs fail in the same window | timeouts across many attempts together: infrastructure |

## 5. Attribute, then fix one direction

| Evidence | Likely owner |
|---|---|
| Sound plan, poor edits | training: capability |
| Many timeouts | data or infrastructure |
| Tests pass, implementation wrong | environment / verifier |
| Fixed search pattern, rereads the same files | policy, prompt or tool design |
| Long thinking, no action | training or prompt |
| Errors across many trajectories at once | infrastructure |

Fixes by direction:
- **Capability**: learning rate, batch size or algorithm; targeted data for the weak stage; an SFT cold
  start or a curriculum before RL.
- **Data / environment**: task validity (`tasks prove`), verifier reliability (flaky tasks out), prompt and
  tool feedback (clear errors the agent can act on).
- **Infrastructure**: KV cache, concurrency, a faster or less crowded server.

In GRPO, a group where every rollout loops and gets the same reward has near-zero advantage: it teaches
nothing, so a looping task wastes its compute. Filter it or give it examples that show the way out.

## 6. The loop

monitor → inspect → diagnose → intervene (`recipe set` says what changed and how you will know) →
re-run on the **same tasks** (`run sample` with the same `task_ids`) → check side effects. One change at a
time makes its effect attributable; several at once is faster but leaves you unable to say which helped. A change that
cuts repeated search can also stop exploration too early on hard tasks: compare the hard tasks' pass
rate, not only the mean length.

## 7. Also look without a hypothesis

After checking the patterns you expected, run one open-ended comparison: put a passing and a failing
attempt on the same task (or the same task at two checkpoints) side by side and write down every
difference, with no preset bad pattern. It finds what you did not think to look for. Report patterns
with counts and example task ids; the person makes the final attribution from the evidence. When a
pattern is real and the setup is ruled out, `research search` for what others did about it
(`recipe design` with `tried`), and show before and after with `eval compare`.
