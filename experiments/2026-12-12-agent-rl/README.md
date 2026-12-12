# Agent RL on Modal, 2026-12-12

Qwen/Qwen3.5-4B, pi in each task's container (Harbor sandboxes on Modal), tests as reward.

- Tasks: 54 hard generated tasks from one repo (two bugs per task, failing test names only):
  38 train (`hard_train.txt`), 16 held out (`hard_eval.txt`). Made by `hard_tasks.py`.
- RL: `python -m opentrain.recipes.backends.modal_rl --steps 5 --per-step 16 --k 4 --where modal --learning-rate 3e-5`
  (GRPO: reward minus the task's mean, one step on Modal per round, each attempt weighted once).
- Recipe A: SFT on the base's own passes (`recipe_a.py`), 13 examples.
- Scores on the 16 held-out tasks, 4 tries each (`score.py`):

| run | base | recipe A | RL round 1 |
|---|---|---|---|
| separate times (load differed) | 23% | 17% | 62.5% |
| side by side, same load | 34% | - | 36% |

Lesson: over half the attempts hit the 300 s agent timeout, and how many depends on the model server's load.
Score models side by side with nothing else running.
