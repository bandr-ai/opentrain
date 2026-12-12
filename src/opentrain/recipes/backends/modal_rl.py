"""Agent RL on Modal: GRPO over pi's own attempts at Harbor tasks, the model served and trained on the person's
Modal account.

Each step:

1. The current model (the base at step 0, then the last step's adapter) is served on Modal and pi works
   ``per_step`` training tasks ``k`` times each in each task's own container (``sample_harbor``). The task's
   tests score each attempt: 1 passed, 0 not. Nothing grades itself.
2. Advantage = reward minus the task's mean (Dr. GRPO, no std division). Attempts that errored or went ungraded
   are masked; a task whose graded attempts all passed or all failed carries no signal and is skipped
   (``harbor_rl.advantages``, the same as RL on Tinker).
3. One optimizer step on Modal (OpenTrain's own loop, ``gpu_train``): every model turn of every attempt,
   rendered in pi's format, weighted by its advantage, starting from the last step's adapter. The new adapter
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
from pathlib import Path
from typing import Any, Callable

DEFAULTS = {"steps": 5, "per_step": 8, "k": 4, "learning_rate": 3e-5, "lora_rank": 32, "where": "docker",
            "workers": 8, "max_tokens": 8192}


def rows_for(scored: list[tuple[Any, float]]) -> list[dict[str, Any]]:
    """One training row per attempt with signal: its pi transcript, pi's tools and its advantage."""
    from opentrain.recipes.backends.harbor_rl import transcript
    from opentrain.recipes.scaffolds import get

    tools = get("pi").tools
    out = []
    for att, adv in scored:
        msgs = transcript(att)
        if msgs and any(m.get("role") == "assistant" for m in msgs):
            out.append({"messages": msgs, "tools": tools, "advantage": round(float(adv), 6)})
    return out


def _wait(backend: Any, job_id: str, log: Callable[[str], None], poll: float = 10.0) -> dict[str, Any]:
    while True:
        job = backend.store.load(job_id)
        if job["state"] in ("succeeded", "failed", "cancelled"):
            return job
        time.sleep(poll)


def run(state: Path, base_model: str, *, tasks: list[str] | None = None, log: Callable[[str], None] = print,
        **opts: Any) -> dict[str, Any]:
    from opentrain.data.tasks import Store
    from opentrain.evals.sample import sample_harbor
    from opentrain.kernel.plugs import TrainSpec
    from opentrain.recipes.backends import modal_backend
    from opentrain.recipes.backends.harbor_rl import advantages, graded, reward as reward_of

    s = {**DEFAULTS, **{k: v for k, v in opts.items() if v is not None}}
    store = Store(state)
    pool_ids = [t for t in (tasks or store.ids()) if t in store]
    if not pool_ids:
        raise RuntimeError("no training tasks to run")
    backend = modal_backend.ModalBackend(state)
    gpu = modal_backend.serve_gpu(base_model, None)
    rng = random.Random(int(s.get("seed", 0)))
    adapter: str | None = s.get("start_adapter") or None  # go on from an earlier run's adapter
    history: list[dict[str, Any]] = []
    queue: list[str] = []
    t0 = time.time()
    log(f"agent RL on Modal: {base_model}, {len(pool_ids)} tasks, {s['steps']} steps of {s['per_step']} tasks x "
        f"{s['k']} attempts by pi in {s['where']}, learning rate {s['learning_rate']}")
    for step in range(int(s["steps"])):
        if len(queue) < int(s["per_step"]):
            queue += rng.sample(pool_ids, len(pool_ids))
        batch, queue = queue[:int(s["per_step"])], queue[int(s["per_step"]):]
        try:
            ep = modal_backend.endpoint(base_model, adapter=adapter, rank=int(s["lora_rank"]), gpu=gpu)
        except modal_backend.ServerStopped:  # this run was asked for: start the server it samples from
            log(f"starting the {base_model} server on Modal")
            modal_backend.serving_start(base_model, gpu)
            ep = modal_backend.endpoint(base_model, adapter=adapter, rank=int(s["lora_rank"]), gpu=gpu)
        for attempt in (1, 2):
            modal_backend.wait_ready(ep)
            atts = sample_harbor([store.get(i) for i in batch], ep, int(s["k"]), state, where=str(s["where"]),
                                 name=f"rl-step{step}" + (f":{adapter}" if adapter else ":base"),
                                 concurrent=int(s["workers"]), base_model=base_model)
            if atts and all(a.end_reason == "model_error" for a in atts) and attempt == 1:
                # every call failed: the server went away under the step (redeployed, stopped): ask for it again
                log(f"step {step + 1}: every attempt failed to reach the model ({(atts[0].error or '')[:120]}); "
                    "asking for the server again and retrying the step")
                ep = modal_backend.endpoint(base_model, adapter=adapter, rank=int(s["lora_rank"]), gpu=gpu)
                continue
            break
        scored, counts = advantages(atts)
        rewards = [reward_of(a) for a in atts if graded(a)]
        reward = sum(rewards) / max(1, len(rewards))
        rec = {"step": step + 1, "adapter": adapter or "base", "reward": round(reward, 4), "graded": len(rewards),
               "attempts": len(atts), **counts}
        rows = rows_for(scored)
        log(f"step {step + 1}: {adapter or 'base'} passed {sum(rewards):.0f}/{len(rewards)} graded "
            f"({reward:.0%}); {counts['flat_tasks']} of {counts['tasks']} tasks without signal, "
            f"{counts['masked']} masked; {len(rows)} transcripts to train")
        if rows:
            data = state / "tmp" / "modal_rl" / f"step{step + 1}.jsonl"
            data.parent.mkdir(parents=True, exist_ok=True)
            data.write_text("".join(json.dumps(r) + "\n" for r in rows))
            spec = TrainSpec(base_model=base_model, data=data, method="sft", lora_rank=int(s["lora_rank"]),
                             epochs=1, learning_rate=float(s["learning_rate"]), batch_size=len(rows),
                             max_tokens=int(s["max_tokens"]), name=f"rl-step{step + 1}",
                             extra={"own_loop": True, **({"init_from": adapter} if adapter else {})})
            jid = backend.launch(spec)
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
    ap.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--tasks", default="")
    for k in ("steps", "per_step", "k", "workers", "lora_rank"):
        ap.add_argument(f"--{k.replace('_', '-')}", type=int)
    ap.add_argument("--learning-rate", type=float)
    ap.add_argument("--where")
    ap.add_argument("--start-adapter", help="an adapter (a Modal training job id) to go on from")
    a = ap.parse_args(argv)
    out = run(Path(a.state), a.base_model, tasks=[t for t in a.tasks.split(",") if t] or None,
              log=lambda line: print(time.strftime("%H:%M:%S"), line, flush=True),
              steps=a.steps, per_step=a.per_step, k=a.k, workers=a.workers, lora_rank=a.lora_rank,
              learning_rate=a.learning_rate, where=a.where, start_adapter=a.start_adapter)
    print(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
