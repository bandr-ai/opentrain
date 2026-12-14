# Hack Hour RL: what runs, and what we measured (12 Dec 2026)

## The recipe

1. **Gym.** `tasks generate` makes level 1 (one exact bug in a function the tests cover) and level 2 (a small
   real commit undone) tasks from the person's repo in Python, TypeScript/JavaScript, Go, Rust or Java. A task is
   kept only when the repo's tests pass on clean code three times and fail with the change. Other languages are
   checked inside the task's own Docker image (`data/lang/`). No usable repo: `opentrain-workshop-sample DIR
   --language python|typescript|go|rust|java`.
2. **Split.** `tasks pick` seals the evaluation; training tasks sharing a file with it are set aside.
3. **RL** (`run rl`, `recipes/backends/modal_rl.py`): round 1 tries up to 16 training tasks 4 times with base;
   later rounds try 8 of the tasks round 1 found both passed and failed, with the newest adapter. Reward 1 pass /
   0 fail (timeouts are fails, sandbox errors are left out), weight = reward less the task's mean, one LoRA update
   (rank 32) per round on an H100. Attempts run in Modal sandboxes (`where="modal"`), 16 at a time.
4. **Compare.** Base and the trained version are scored on the sealed tasks **at the same time**.

## Install

`uv tool install "opentrain-cli[modal,langs]"`; Docker only to make tasks from a non-Python repo.

## Languages, end to end on the bundled samples

| Language | Tasks made (level 1 + 2) | Time | Harbor proof (reference 1, nothing 0) |
|---|---|---|---|
| Python (real repo) | 80 + 1 | 5 min | 2/2 on Modal |
| TypeScript (vitest) | 20 + 12 | 228 s | 4/4 on Modal |
| Go | 20 + 8 | 65 s | 4/4 on Modal |
| Rust | 20 + 1 | 29 s | 4/4 on Docker |
| Java (Maven) | 20 + 5 | 200 s | 4/4 on Docker |

## The RL experiment (a real Python repo, 81 tasks: 57 train, 24 sealed, file-disjoint)

- **Base calibration** (57 tasks × 4, one L40S shared by about 48 attempts): 59% pass; 49 of 50 eval failures
  were the 300 s cap. **On an H100 at 32 at once the same kind of tasks passed 81-93%.** Difficulty depends on
  the server, so calibrate on the server the rounds use (round 1 does).
- Round 1 (16 harder tasks × 4, H100): 62% of graded; 7 of 16 mixed; 19 weighted transcripts.
- Modal sandboxes lost 11 of 64 attempts to `ConflictError` / slow starts: now retried once.

Sealed evaluation, 24 tasks × 4 attempts, base and trained scored side by side:

| Model | Pass rate | 4/4 tasks | Finished without a fix | Timeouts |
|---|---|---|---|---|
| Base | 81.1% (77/95) | 15 | 5 | 13 |
| Round 1, learning rate 1e-4 | 70.5% (67/95) | 11 | 13 | 15 |
| Base (second run, beside the 2e-5 model) | 86.2% (81/94) | 17 | 4 | 9 |
| Round 1, learning rate 2e-5 | 81.9% (77/94) | 17 | 6 | 11 |

Both learning rates made the model slightly worse (2e-5: per task 1 better, 6 worse, 17 the same), each time
with more attempts that stop without a fix. A likely cause: a timed-out attempt is cut at its last model turn
and weighted down, so turns that were right but slow are pushed down and the model learns to quit early. Next
experiment: leave timed-out attempts out of the weights (or keep only positive weights) and compare again.

## Honest status

- The pipeline runs end to end in every language, and the RL update is real and on-policy.
- **We have not shown a gain from RL on sealed tasks.** Base is already at 81% on a fast server, so there is
  little room, and a higher learning rate hurt. Present the hour as "build your gym, benchmark, run real RL, and
  measure it honestly", not as "accuracy goes up".
- Training a round took 4 to 17 minutes on Modal (17 when the GPU had to start), so plan 2 rounds in the hour.
