"""Agent RL on coding tasks: one recipe, whichever trainer runs it (Modal: ``modal_rl``; Tinker: ``harbor_rl``).

Each round:

1. The current model (the base in round 1, then the last round's adapter) is served by the trainer, and pi
   works ``tasks_per_round`` training tasks ``attempts`` times each in each task's own container
   (``sample_harbor``). The task's tests score each attempt: 1 passed, 0 not. Nothing grades itself. With
   ``calibrate``, round 1 tries the whole pool (up to ``calibrate_cap``) and later rounds draw only from the
   tasks whose attempts came out both passing and failing: the ones that teach.
2. Advantage = reward minus the task's mean (Dr. GRPO, no std division, ``harbor_rl.advantages``). Attempts
   that errored or went ungraded are left out; one that ran out of time counts as a fail or is left out, as
   ``timeouts`` says, per run or per task. A task whose attempts all agree carries no signal and is skipped.
3. A few small updates (``updates_per_round``, one per task by default, a task's attempts together:
   ``algorithm.round_updates``), at a learning rate that warms up over ``warmup_rounds``
   (``algorithm.round_lrs``), token mean over each update. The trainer keeps the adapter and its optimizer
   state from round to round, so every round samples from the newest weights.

The log's pass rate counts a timeout as a fail, as evals count it. Tasks are training tasks only
(``sample_harbor`` refuses sealed ids).
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from opentrain.recipes.defaults import AGENT_RL

DEFAULTS: dict[str, Any] = {
    "rounds": AGENT_RL["steps"], "tasks_per_round": AGENT_RL["per_step"], "attempts": AGENT_RL["k"],
    "learning_rate": AGENT_RL["learning_rate"], "lora_rank": AGENT_RL["lora_rank"],
    "max_new_tokens": AGENT_RL["max_new_tokens"], "updates_per_round": None, "warmup_rounds": None,
    "timeouts": None, "efficiency": 0.0, "calibrate": False, "calibrate_cap": 16, "where": "docker",
    "workers": 4, "seed": 0}
"""One set of names on every trainer. ``learning_rate`` here is the default for a model up to 10B
(``defaults.rl_learning_rate``); the trainer's entry point picks by model size unless one is given."""

ALIASES = {"steps": "rounds", "per_step": "tasks_per_round", "prompts_per_step": "tasks_per_round",
           "k": "attempts", "samples": "attempts"}
"""The names each trainer used before the two shared this recipe: still read, for saved jobs and old scripts."""


def settings(opts: dict[str, Any] | None) -> dict[str, Any]:
    """The run's settings: the defaults under what was given (old names read as their new ones; None means unset)."""
    given: dict[str, Any] = {}
    for k, v in (opts or {}).items():
        if v is not None:
            given[ALIASES.get(k, k)] = v
    s = {**DEFAULTS, **given}
    if int(s["attempts"]) < 2 or min(int(s["rounds"]), int(s["tasks_per_round"]), int(s["workers"])) < 1:
        raise ValueError("need at least two attempts per task and positive rounds, tasks and workers")
    if not 0 <= float(s["efficiency"]) < 1:
        raise ValueError("efficiency must be in [0, 1)")
    return s


class Trainer(Protocol):
    """What the recipe needs from whichever trainer runs it (``state``: the project's state folder)."""

    state: Path

    def endpoint(self, round_index: int) -> tuple[Any, str]:
        """The current model served for pi: (an OpenAI-compatible endpoint, a label for the log)."""

    def update(self, round_index: int, scored: list[tuple[Any, float]], lrs: list[float]) -> dict[str, Any]:
        """Train one round's updates; ``{"trained": label, "loss", "cost_usd"}``, ``{}`` when nothing was
        trainable, or ``{"error": ...}``."""


def run(trainer: Trainer, tasks: list[str], get: Callable[[str], Any], s: dict[str, Any], *, base_model: str,
        log: Callable[[str], None] = print, cancelled: Callable[[], bool] | None = None,
        after_round: Callable[[int, dict[str, Any], list[Any]], None] | None = None) -> dict[str, Any]:
    """The rounds over training tasks ``tasks`` (ids; ``get`` reads one when a round takes it).
    ``after_round(round, record, attempts)``: the trainer's own bookkeeping (usage, progress)."""
    from opentrain.evals.sample import sample_harbor
    from opentrain.recipes.backends.algorithm import round_lrs, round_updates
    from opentrain.recipes.backends.harbor_rl import advantages, graded, masked_note, task_reward, timed_out

    rng = random.Random(int(s.get("seed") or 0))
    pool = list(tasks)
    rounds, efficiency = int(s["rounds"]), float(s["efficiency"])
    history: list[dict[str, Any]] = []
    queue: list[str] = []
    passed_all = scored_all = timeouts_all = trained = 0
    t0 = time.time()
    log(f"agent RL: {base_model}, {len(pool)} tasks, {rounds} rounds of {s['tasks_per_round']} tasks x "
        f"{s['attempts']} attempts by pi in {s['where']}, learning rate {s['learning_rate']}, timeouts "
        f"{s['timeouts'] or 'fail'}")
    for r in range(rounds):
        if cancelled and cancelled():
            log(f"cancelled before round {r + 1}")
            return {"steps": history, "trained": trained, "cancelled": True, "seconds": round(time.time() - t0)}
        if s.get("calibrate") and r == 0:
            batch = rng.sample(pool, min(len(pool), int(s["calibrate_cap"])))
        else:
            if not queue:
                queue = rng.sample(pool, len(pool))
            batch, queue = queue[:int(s["tasks_per_round"])], queue[int(s["tasks_per_round"]):]
        ep, label = trainer.endpoint(r)
        atts = sample_harbor([get(i) for i in batch], ep, int(s["attempts"]), trainer.state,
                             where=str(s["where"]), name=f"rl-step{r}:{label}", concurrent=int(s["workers"]),
                             base_model=base_model)
        scored, counts = advantages(atts, efficiency=efficiency, timeouts=s.get("timeouts"))
        if s.get("calibrate") and r == 0:
            mixed = sorted({a.task_id for a, _ in scored})
            log(f"calibration: {len(mixed)} of {len(batch)} tasks came out both passing and failing; "
                "later rounds draw from those")
            if mixed:
                pool, queue = mixed, []
        weights = {id(a): adv for a, adv in scored}
        learning: list[float] = []
        for a in atts:
            if not graded(a, s.get("timeouts")) or (efficiency and a.passed and not a.tokens_out):
                why = "ran out of time, left out (timeouts=skip)" if timed_out(a) \
                    else (getattr(a, "end_reason", None) or "missing count or verdict")
                log(f"{a.task_id} masked ({why})")
                continue
            value = task_reward(bool(a.passed), a.tokens_out or 0, efficiency)
            learning.append(value)
            log(f"{a.task_id} {'PASS' if a.passed else 'FAIL'}  {a.tokens_out} output tokens  reward {value:.4f}  "
                f"advantage {weights.get(id(a), 0.0):+.4f}")
        outcomes = [1.0 if a.passed else 0.0 for a in atts if graded(a) or timed_out(a)]  # as evals count them
        rate = sum(outcomes) / max(1, len(outcomes))
        passed_all, scored_all = passed_all + int(sum(outcomes)), scored_all + len(outcomes)
        timeouts_all += counts["timed_out"]
        rec: dict[str, Any] = {"step": r + 1, "efficiency": efficiency, "adapter": label, "pass_rate": round(rate, 4),
                               "reward": round(sum(learning) / len(learning), 4) if learning else None,
                               "graded": len(outcomes) - counts["timed_out"], "scored": len(outcomes),
                               "attempts": len(atts), **counts}
        log(f"round {r + 1}: {label} passed {sum(outcomes):.0f}/{len(outcomes)} ({rate:.0%}; ran out of time counts "
            f"as a fail, as evals count it); {counts['flat_tasks']} of {counts['tasks']} tasks without signal, "
            f"{masked_note(counts)}")
        if scored:
            updates = len(round_updates([a.task_id for a, _ in scored], s.get("updates_per_round")))
            lrs = round_lrs(r, rounds, updates, float(s["learning_rate"]), s.get("warmup_rounds"))
            log(f"round {r + 1}: {updates} update{'s' if updates > 1 else ''} at learning rate "
                + ", ".join(f"{v:.2g}" for v in lrs))
            out = trainer.update(r, scored, lrs)
            rec.update(out)
            if out.get("error"):
                log(f"round {r + 1}: training failed: {out['error']}")
                history.append(rec)
                if after_round:
                    after_round(r, rec, atts)
                break
            if out.get("trained"):
                trained += 1
                log(f"round {r + 1}: trained {out['trained']} (loss {out.get('loss')}, ${out.get('cost_usd')})")
        history.append(rec)
        if after_round:
            after_round(r, rec, atts)
    return {"steps": history, "trained": trained, "pass_rate": round(passed_all / max(1, scored_all), 4),
            "timed_out": timeouts_all, "seconds": round(time.time() - t0)}

