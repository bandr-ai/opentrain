"""Agent RL on Modal: GRPO over pi's own attempts at Harbor tasks, the model served and trained on the person's
Modal account.

Each step:

1. The current model (the base at step 0, then the last step's adapter) is served on Modal and pi works
   ``per_step`` training tasks ``k`` times each in each task's own container (``sample_harbor``). The task's
   tests score each attempt: 1 passed, 0 not. Nothing grades itself.
2. Advantage = reward minus the task's mean (Dr. GRPO, no std division). Attempts that errored, went ungraded
   or ran out of time are masked (and counted in the log); a task whose graded attempts all passed or all failed carries no signal and is skipped
   (``harbor_rl.advantages``, the same as RL on Tinker).
3. One optimizer step on Modal (OpenTrain's own loop, ``gpu_train``): every model turn of every attempt,
   rendered in pi's format, weighted by its advantage (each transcript's token mean, then the mean over
   transcripts), starting from the last step's adapter and its optimizer state (``gpu_train.run`` saves both
   at the end of each round and the next round's ``init_from`` restores them, so Adam's moments carry on). The new adapter
   is what step ``n + 1`` samples from, so every update is on-policy.

Tasks are training tasks only (``sample_harbor`` refuses sealed ids). The final adapter is registered as a
version, so ``eval_request`` scores it against the base like any other.

    python -m opentrain.recipes.backends.modal_rl --state <project state> --steps 5 --per-step 8 --k 4 \
        --tasks t1,t2,...   # default: every training task
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from opentrain.recipes.defaults import AGENT_RL

DEFAULTS = {**{k: AGENT_RL[k] for k in ("steps", "per_step", "k", "learning_rate", "lora_rank")}, "where": "docker",
            "workers": 4, "max_tokens": 16384}
"""The rounds, tasks, attempts, learning rate and rank are agent RL's (``defaults.AGENT_RL``, as on Tinker);
a model over 10B halves the learning rate (``defaults.rl_learning_rate``) unless one is given."""


def rows_for(scored: list[tuple[Any, float]]) -> list[dict[str, Any]]:
    """One training row per attempt with signal: its pi transcript, pi's tools and its advantage."""
    from opentrain.recipes.backends.harbor_rl import transcript
    from opentrain.recipes.scaffolds import get

    tools = get("pi").tools
    out = []
    incomplete = set()
    for att, adv in scored:
        msgs = transcript(att)
        if msgs and any(m.get("role") == "assistant" for m in msgs):
            out.append({"messages": msgs, "tools": tools, "advantage": round(float(adv), 6), "group": att.task_id})
        else:
            incomplete.add(att.task_id)
    if incomplete:
        raise ValueError("missing transcript in a mixed group, refusing a biased update")
    return out


def _wait(backend: Any, job_id: str, log: Callable[[str], None], poll: float = 10.0) -> dict[str, Any]:
    while True:
        job = backend.store.load(job_id)
        if job["state"] in ("succeeded", "failed", "cancelled"):
            return job
        time.sleep(poll)


def run(state: Path, base_model: str, *, tasks: list[str] | None = None, log: Callable[[str], None] = print,
        cancelled: Callable[[], bool] | None = None, **opts: Any) -> dict[str, Any]:
    """Rounds of on-policy agent RL: sample ``per_step`` tasks ``k`` times with the newest adapter, weight each
    attempt by its reward less its task's mean, a few small updates (``updates_per_round``, one per task by
    default) at a learning rate that warms up over the first round (``warmup_rounds``), repeat. ``calibrate``: the first round tries every
    task in the pool (up to ``calibrate_cap``) and later rounds draw only from the tasks whose attempts came out
    both passing and failing there, where the update has something to learn (a task always or never solved
    teaches nothing). ``cancelled`` is checked before each round."""
    from opentrain.data.tasks import Store
    from opentrain.evals.sample import sample_harbor
    from opentrain.kernel.plugs import TrainSpec
    from opentrain.recipes.backends import modal_backend
    from opentrain.recipes.backends.harbor_rl import advantages, graded, masked_note, task_reward, timed_out
    from opentrain.recipes.defaults import rl_learning_rate
    from opentrain.recipes.models import size_b

    s = {**DEFAULTS, "learning_rate": rl_learning_rate(size_b(base_model)),
         **{k: v for k, v in opts.items() if v is not None}}
    efficiency = float(s.get("efficiency", 0.0))
    if not 0 <= efficiency < 1:
        raise ValueError("efficiency must be in [0, 1)")
    store = Store(state)
    pool_ids = list(store.ids() if tasks is None else tasks)
    if len(set(pool_ids)) != len(pool_ids) or any(t not in store for t in pool_ids):
        raise ValueError("expected distinct training task IDs")
    if s["k"] < 2 or min(s["steps"], s["per_step"], s["workers"]) < 1:
        raise ValueError("need at least two attempts and positive steps, tasks and workers")
    if not pool_ids:
        raise RuntimeError("no training tasks to run")
    backend = modal_backend.ModalBackend(state)
    gpu = modal_backend.serve_gpu(base_model, s.get("serve_gpu"))  # None: placed by model size
    rng = random.Random(int(s.get("seed", 0)))
    adapter: str | None = None
    history: list[dict[str, Any]] = []
    queue: list[str] = []
    t0 = time.time()
    log(f"agent RL on Modal: {base_model}, {len(pool_ids)} tasks, {s['steps']} steps of {s['per_step']} tasks x "
        f"{s['k']} attempts by pi in {s['where']}, learning rate {s['learning_rate']}")
    calibrate = bool(s.get("calibrate"))
    for step in range(int(s["steps"])):
        if cancelled and cancelled():
            log(f"cancelled before step {step + 1}")
            break
        if calibrate and step == 0:
            batch = rng.sample(pool_ids, min(len(pool_ids), int(s.get("calibrate_cap", 16))))
        else:
            if not queue:
                queue = rng.sample(pool_ids, len(pool_ids))
            batch, queue = queue[:int(s["per_step"])], queue[int(s["per_step"]):]
        ep = modal_backend.endpoint(base_model, adapter=adapter, rank=int(s["lora_rank"]), gpu=gpu)
        modal_backend.wait_ready(ep)
        atts = sample_harbor([store.get(i) for i in batch], ep, int(s["k"]), state, where=str(s["where"]),
                             name=f"rl-step{step}" + (f":{adapter}" if adapter else ":base"),
                             concurrent=int(s["workers"]), base_model=base_model)
        scored, counts = advantages(atts, efficiency=efficiency, timeouts=s.get("timeouts"))
        weights = {id(a): adv for a, adv in scored}
        if calibrate and step == 0:
            mixed = sorted({a.task_id for a, _ in scored})
            log(f"calibration: {len(mixed)} of {len(batch)} tasks came out both passing and failing; "
                "later rounds draw from those")
            if mixed:
                pool_ids, queue = mixed, []
        learning_rewards = []
        for a in atts:
            if not graded(a, s.get("timeouts")) or (efficiency and a.passed and not a.tokens_out):
                why = "ran out of time, left out (timeouts=skip)" if timed_out(a) \
                    else (getattr(a, "end_reason", None) or "missing count or verdict")
                log(f"{a.task_id} masked ({why})")
                continue
            value = task_reward(bool(a.passed), a.tokens_out or 0, efficiency)
            learning_rewards.append(value)
            log(f"{a.task_id} {'PASS' if a.passed else 'FAIL'}  {a.tokens_out} output tokens  "
                f"reward {value:.4f}  advantage {weights.get(id(a), 0.0):+.4f}")
        rewards = [1.0 if a.passed else 0.0 for a in atts if graded(a) or timed_out(a)]  # as evals count them
        reward = sum(rewards) / max(1, len(rewards))
        rec = {"step": step + 1, "efficiency": efficiency, "adapter": adapter or "base", "pass_rate": round(reward, 4),
               "reward": round(sum(learning_rewards) / len(learning_rewards), 4) if learning_rewards else None,
               "graded": len(rewards) - counts["timed_out"], "scored": len(rewards),
               "attempts": len(atts), **counts}
        rows = rows_for(scored)
        log(f"step {step + 1}: {adapter or 'base'} passed {sum(rewards):.0f}/{len(rewards)} "
            f"({reward:.0%}; ran out of time counts as a fail, as evals count it); {counts['flat_tasks']} of "
            f"{counts['tasks']} tasks without signal, "
            f"{masked_note(counts)}; {len(rows)} transcripts to train")
        if rows:
            data = state / "tmp" / "modal_rl" / f"step{step + 1}.jsonl"
            data.parent.mkdir(parents=True, exist_ok=True)
            data.write_text("".join(json.dumps(r) + "\n" for r in rows))
            from opentrain.recipes.backends.algorithm import round_lrs, round_updates

            updates = len(round_updates([r["group"] for r in rows], s.get("updates_per_round")))
            lrs = round_lrs(step, int(s["steps"]), updates, float(s["learning_rate"]), s.get("warmup_rounds"))
            log(f"step {step + 1}: {updates} update{'s' if updates > 1 else ''} at learning rate "
                + ", ".join(f"{v:.2g}" for v in lrs))
            spec = TrainSpec(base_model=base_model, data=data, method="sft", lora_rank=int(s["lora_rank"]),
                             epochs=1, learning_rate=float(s["learning_rate"]), batch_size=len(rows),
                             max_tokens=int(s["max_tokens"]), name=f"rl-step{step + 1}",
                             extra={"own_loop": True, "lrs": lrs, **({"init_from": adapter} if adapter else {}),
                                    **({"gpu": s["train_gpu"]} if s.get("train_gpu") else {})})
            jid = backend.launch(spec)
            log(f"training {jid}")
            job = _wait(backend, jid, log)
            if job["state"] != "succeeded":
                rec["error"] = job.get("error") or job.get("detail")
                history.append(rec)
                log(f"step {step + 1}: training failed: {rec['error']}")
                break
            adapter = jid
            rec.update(trained=jid, loss=job.get("loss"), cost_usd=job.get("cost_usd"))
            log(f"step {step + 1}: trained {jid} (loss {job.get('loss')}, ${job.get('cost_usd')})")
        history.append(rec)
    out = {"adapter": adapter, "steps": history, "seconds": round(time.time() - t0)}
    if adapter:
        from opentrain.evals.registry import Registry

        v = Registry(state).add(run_id=None, base_model=base_model, backend="modal", checkpoint=f"modal://{adapter}",
                                serving={"lora_rank": int(s["lora_rank"])},
                                origin={"kind": "agent_rl", "steps": history})
        out["version"] = v.version
        log(f"registered {v.version} ({adapter}): score it with eval_request")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--state", required=True)
    ap.add_argument("--base-model", required=True, help="the Hugging Face id of the model to train")
    ap.add_argument("--tasks", default="")
    for k in ("steps", "per_step", "k", "workers", "lora_rank"):
        ap.add_argument(f"--{k.replace('_', '-')}", type=int)
    ap.add_argument("--learning-rate", type=float)
    ap.add_argument("--efficiency", type=float, default=0.0, help="maximum discount for long passes, e.g. 0.2")
    ap.add_argument("--train-gpu", help="Modal GPU for the update only, e.g. H100")
    ap.add_argument("--where")
    a = ap.parse_args(argv)
    out = run(Path(a.state), a.base_model, tasks=[t for t in a.tasks.split(",") if t] or None,
              log=lambda line: print(time.strftime("%H:%M:%S"), line, flush=True),
              steps=a.steps, per_step=a.per_step, k=a.k, workers=a.workers, lora_rank=a.lora_rank,
              learning_rate=a.learning_rate, where=a.where, train_gpu=a.train_gpu, efficiency=a.efficiency)
    print(json.dumps(out, indent=1, default=str))
    return 0 if out["adapter"] and not any("error" in step for step in out["steps"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
