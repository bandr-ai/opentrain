---
name: train/post-train
description: The method for any post-training run, coding agents first. Own the loop, measure before training, try the open choices when there is time, read every run. Which method when (SFT on good traces with a public warm start, keep-what-passes, on-policy distillation, multi-turn GRPO), roughly how many verified tasks each needs, and how to tell a real gain, a weak run and a broken one apart. Load before planning, launching or judging any training run.
---

# train/post-train

Structure after the tinker-cookbook research skill (github.com/thinking-machines-lab/tinker-cookbook,
skills/research). This is the method; the playbooks (`goal/coding`, `goal/efficient`, `data/tasks`) are
the steps. Four reference files sit beside this file, in `references/` next to the SKILL.md path the
skill result printed. `read` the one the moment needs; each cites its sources:

| File | Read it when |
| --- | --- |
| `references/recipes.md` | choosing or changing settings: LoRA rank, learning rate by model size, epochs, batch, max tokens; what our own runs measured |
| `references/students.md` | picking the student: sizes, where each trains, context, price |
| `references/eval.md` | before claiming anything: sealed split rules, intervals at a given N, regressions, a general-skill check |
| `references/debug.md` | a run ended short: broken vs weak, mapped to `eval doctor` findings and their fixes |

## Mindset

- **Own the loop.** Data, recipe, launch, watching, scoring, the next change: all yours. Never assume a
  run worked because it ended, or a setting is right because it is the default.
- **Eval first.** Before any training spend, know the sealed set that measures the goal and how many
  tasks it holds. Under ~15 sealed tasks no gain can be told from luck; mine more first.
- **Baseline before training.** Score the untrained student on the sealed set. If it is already good
  enough, say so and stop. A gain is only ever measured against this number, on the same tasks.
- **Smoke before scale.** Three tasks, one attempt each, cents: the model serves, the box builds, the
  tests grade, the attempts edit files. Most failed runs fail here, cheaply.
- **Know what each run tests.** Before it starts, write what should move and how you will know (`recipe set`).
  A run that changes one thing says what that thing did; when time allows, run the candidates for an open
  choice side by side (each its own run, same eval, same dev rows) rather than one after another. A run that
  changes several things at once can still be the right bet when time is short: say that it cannot tell which
  change helped.
- **Watch every run.** After launch: did it start, are the first steps sane (loss falling, not NaN, the
  example count and settings you meant)? After it ends: `eval doctor`, then read two or three attempts
  (`tasks attempt`). Numbers say whether to look; trajectories say why (skill train/trajectory-audit).
- **Skeptical both ways.** A jump of a few tasks is usually noise; so is a drop. A surprising win gets
  the same scrutiny as a loss: contamination, a verifier that passes too much, a changed eval setting.
  A null result stated plainly is a result.

## The training ladder (coding agents)

Climb only as far as the result needs. Each rung needs more verified tasks, more compute, and a
student that already does something right. Numbers are the papers' own, on SWE-bench Verified.

| Rung | Learns from | Needs | Evidence |
| --- | --- | --- | --- |
| 0. A better prompt, no training | the base model's graded answers (GEPA on training rows), or a hand-written prompt such as the repo's CLAUDE.md (`run prompt`) | a callable base model; tens of rows or tasks | Often closes much of the gap for cents; training is gated against it, so it must beat the prompt, not just the bare base |
| 1. SFT on good traces + public warm start | passing trajectories: the person's sessions that ended well, attempts that passed, public agent trajectories | hundreds of passing trajectories | SWE-Gym: 491 trajectories took Qwen2.5-Coder-32B from 7.0% to 20.6% (7B: 1.8% to 10.6%). R2E-Gym: 3,321 trajectories, 32B to 34.4%. SWE-smith: 5,016 trajectories from 128 repos, 32B to 40.2% |
| 2. Keep-what-passes (rejection sampling, RFT) | the trained model's own passes on training tasks | training tasks it passes sometimes (not never, not always) | Golubev et al.: 10 attempts per task on 7,249 tasks, 6,548 passes kept; Qwen2.5-72B from 11% to 20%. SWE-Gym: on-policy passes added to 491 off-policy ones *hurt* (15.3% to 8.7% on Lite); iterating gave +0 to +3 points |
| 3. On-policy distillation | a bigger same-family teacher grading each token of the student's own attempts | a teacher with the student's tokenizer; prompts, not verifiers | Thinking Machines (2025): 70% AIME'24 from a 60% SFT start at 9 to 30x less compute than more SFT; also restored instruction following lost to narrow training (IF-eval 45% to 83%). Not yet measured on multi-turn coding agents |
| 4. Multi-turn GRPO | reward = the task's tests, on whole agent episodes in containers | thousands of container-proven tasks; a policy that passes some; days of GPUs | DeepSWE: 4.5k R2E-Gym tasks, Qwen3-32B from 23% to 42.2%, 64 H100s for 6 days. Golubev et al.: after RFT, DAPO on 7,249 then 2,028 tasks, 65k then 131k context: 20% to 39% |

What this means here:
- **Rung 0 comes before any paid run**: score the base with a good prompt first; skip it only with a reason.
- **On a dataset, plan the climb, then `run ladder` runs it**: pick the rungs that suit this data, base model
  and goal and say why (`rungs`, `why`). A few hundred rows with good answers: prompt, GEPA, SFT. A python
  grader and answers without reasoning on a thinking model: prompt, then rl or rejection, not SFT. Each rung
  is decided on a dev slice of training rows (size it with `dev_rows`: under 30 rows most comparisons come
  back undecided); the climb stops at the goal (one plan step of kind ladder, its estimate the sum of its
  rungs), and at a training rung that adds nothing unless you pass `on_no_gain: continue` (SFT that adds
  nothing does not always mean RL will not). Only the winner is scored on held-out rows. Money never picks
  the method: the recipe's method, chosen on the evidence, is where the climb starts.
- **`recipe design`, when the choice is open, sets the climb.** Its method is where the climb starts, its
  settings that rung's starting points, its `options` the candidates worth piloting, its sources part of your
  `why`.
- **How it runs here is training's question.** The recipe is designed from the evidence, whatever OpenTrain runs
  today; `recipe fit` reads it against the chat's model and trainer: its `constraints` (each way the run would
  differ: the model, the method, a setting) and its `options` (every action, with the constraints it solves).
  Neither is ranked: pick the options the run depends on, several together if needed, in your order, and tell
  the person in a line what you chose. The model is on another trainer (River's FP8 build, Tinker):
  switch with `recipe trainer`. A setting applies under another framework: train with it (`extra.framework`).
  Nothing here runs the model or a setting the run depends on: `recipe framework` researches a way and files it,
  then train with it. The routes are facts; which one, and whether a smoke run comes first (cheap when nothing
  here has run that model or framework), is your call. A setting the run does not depend on can be left out:
  say so.
- **Models.** Any Hugging Face model can be the base: `recipe models` searches the Hub, originals from the labs
  by default (a lab's Base and Instruct releases). Community fine-tunes only when the evidence favours one.
- **The recipe's numbers are starting points.** `recipe defaults` gives each with the rule of thumb behind it
  (its starting points); change them when the data says so, and say why.
- **Rung 1 is the default first run.** `run build` takes the person's sessions and verified passes.
  A public share (`data public_traces`, weighted by the recipe's mix.public) is your decision per person: more when their own
  good examples are few or the personal eval gap is large, settled by an ablation on the sealed personal eval. Review source
  shares and data diagnostics before `run train`; the data card names each source, share and provider terms. Public
  data fills volume; the person's own data carries their repos and style. The R2E-Gym curve: a 14B student plateaued near 800 trajectories, 32B kept improving to 3,200.
- **Rung 2 is the default second run**, and the cheapest rung that learns from the student itself:
  `run sample` with `teacher` = the SFT version, n 4 on training tasks; `run build` keeps the shortest
  pass per task; `run train`. Call it "a reinforcement round (keep what passes)", not GRPO. SWE-Gym's
  negative result is why it is a separate, scored run and never assumed to help.
- **Rung 4 is blocks you drive, not a loop that runs for you.** `run sample` makes a batch of the
  model's own attempts (its result names the tasks that came out both passing and failing); `run rl
  sample=<that job>` makes one update from that batch, starting from the weights that made it, and
  registers a version. You decide each round from what the last one showed (`references/recipes.md`,
  "Driving RL rounds"). Rung 3 on a coding agent is still an external harness (rLLM, SkyRL) through
  `run command` as a `command` plan step; `run dataset` runs `opd` and `rl` on single-turn data.
- **Rough task counts** (starting point, sweep it: no paper measured this split on personal repos):
  under ~100 verified training tasks, stay on rung 1 and mine or generate more; ~100 to 1,000, rungs
  1 and 2; thousands of container-proven tasks with mid pass rates before rung 4 is worth its cost.
- **A small-model alternative**: SWE-Protégé (Kon et al., 2026) trains a 7B to call a strong expert
  only when stuck (about 4 calls, ~11% of tokens per task): 42.4% Verified from Qwen2.5-Coder-7B.
  An idea for `recipe design` after a weak run, not a tool here.

## Data that teaches

- **The format it runs in.** Every example in pi's exact request format (`run build` does it). A
  student trained in another tool format emits calls the scaffold rejects (`eval doctor`:
  format_mismatch). Golubev et al. masked turns that caused format errors so the loss saw valid
  actions only.
- **Generated tasks are real training volume.** SWE-smith's procedurally injected bugs trained about
  as well as mirrored real PRs (8.6% vs 9.2% in a 1,000-instance ablation, inside the error bars);
  R2E-Gym's synthetic problem statements matched real issues (27.8% vs 28.0%). So `tasks generate`
  feeds training freely; the tier eval stays real work (the coding model in an hour seals levels 1 and 2).
- **Diversity over depth.** SWE-smith: performance rose roughly with the log of the number of repos at
  fixed trajectory count. Spread tasks across every repo the person has; cap any one task's share.
- **Keep the reasoning text.** R2E-Gym: training with the agent's thoughts gave 34.4% vs 30.4% without.
  Keep assistant text between tool calls in the examples.
- **Loops: drop them from SFT, not from RL.** Passing trajectories that loop teach looping
  (`drop_tool_loops` is a default filter). In RL the opposite holds: Golubev et al. dropped
  over-long failures and the agent looped more, having never been penalised for it.
- **Difficulty is not the lever.** SWE-smith found no clear link between task difficulty and gain. What
  matters for rungs 2 and 4 is pass rate: a task passed 0 of n or n of n times gives no signal.
- **Decontaminate.** Nothing from a sealed task, its session or its repo state after the cutoff in
  training (`decontaminate` is a default filter). A suspicious win checks this first.

## Settings at a glance

Starting points; `references/recipes.md` has where each comes from and how to move it.
LoRA on all linear layers, rank 32; learning rate about 1e-4 at batch 8 for 4B to 27B students (the
Tinker-calibrated rate scaled to our batch); 2 epochs (1 above a few thousand examples, never more
than 3 on agent traces); max 16,384 tokens per example, raised toward the student's context when
traces are long.

## Reading results

- **Pass rate is k of N with an interval.** At 40 sealed tasks, 10 → 16 passed (+15 points) is inside
  noise (difference interval −5 to +34 points); at 100 tasks, 25 → 40 is not (+2 to +27). Say "base
  25% → yours 40% on 100 sealed tasks, a real gain" or "within noise at this N". `references/eval.md`
  has the table and the paired check (fixed vs regressed tasks).
- **Cost and speed per task** next to quality: dollars per task, minutes per task, tokens per
  attempt, against the base and the person's history reference ("how your agent did on this work,
  from your history": a reference, never a measured score).
- **Regressions next to fixes**, always: tasks the base passed and the trained version lost.
- **Loss is not the result.** Training loss falls on almost any data; only the sealed score counts.

## When a run ends short

`eval doctor` first; it names the most likely cause with evidence and one next change. Broken (setup,
format, budget (tokens, turns or steps), infrastructure, flaky verifier) means fix and re-run the same step; spend nothing new.
Weak (noise, overfit, data) means change what the evidence points at. `references/debug.md` maps every finding to what
it looks like and the fix. Only a weak run that is not noise goes back to `recipe design` with `tried`, which reads what others did.

## Never

- Train on, read or paraphrase sealed tasks; claim a gain the sealed set did not show.
- Compare runs scored with different settings (max tokens, steps, thinking, scaffold, task set).
- Call keep-what-passes "RL" or "GRPO", or promise a paper's gain on the person's repos.
- Climb a rung before the one below has been scored.
