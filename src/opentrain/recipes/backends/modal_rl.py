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
from collections.abc import Callable
from pathlib import Path
from typing import Any

DEFAULTS = {"steps": 1, "per_step": 4, "k": 4, "learning_rate": 3e-5, "lora_rank": 32, "where": "docker",
            "workers": 4, "max_tokens": 16384}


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
            out.append({"messages": msgs, "tools": tools, "advantage": round(float(adv), 6)})
        else:
            incomplete.add(att.task_id)
    if incomplete:
        raise ValueError("missing transcript in a mixed group, refusing a biased update")
    return out


def _wait(backend: Any, job_id: str, log: Callable[[str], None], poll: float = 10.0,
          cancelled: Callable[[], bool] | None = None) -> dict[str, Any]:
    """Until the training job ends. A cancel of the run cancels the job (its worker stops its Modal app) and
    waits for it to settle, so the run never returns with a GPU still training behind it."""
    asked = False
    while True:
        job = backend.store.load(job_id)
        if job["state"] in ("succeeded", "failed", "cancelled"):
            return job
        if cancelled and cancelled() and not asked:
            log(f"cancelled: cancelling training job {job_id}")
            backend.cancel(job_id)
            asked = True
        time.sleep(poll)


def _flat_split(atts: list[Any], graded: Callable[[Any], bool]) -> dict[str, int]:
    """Tasks whose graded attempts all passed, and all failed: groups with no signal for a group-relative update."""
    by: dict[str, set[bool]] = {}
    for a in atts:
        if graded(a):
            by.setdefault(a.task_id, set()).add(bool(a.passed))
    return {"flat_all_passed": sum(1 for v in by.values() if v == {True}),
            "flat_all_failed": sum(1 for v in by.values() if v == {False})}


def release_summary(trained: list[dict[str, Any]], serving: dict[str, Any] | None) -> dict[str, Any]:
    """The run's ``release`` record: each training job's own record (``gpus.release_record``, written by its
    worker) and what happened to the serving app. Failed if any failed, pending if any is still pending."""
    from opentrain.serve.gpus import release_record

    recs = [(f"job {j.get('job_id')}", j.get("release") or {}) for j in trained]
    if serving:
        recs.append(("server", serving))
    states = [r.get("state") for _, r in recs]
    for want in ("failed", "pending"):
        if want in states:
            break
    else:
        want = "released" if "released" in states else "not_needed"
    if any(s is None for s in states) and want in ("released", "not_needed"):
        want = "pending"  # a training job that recorded nothing: its release is not known yet
    evidence = "; ".join(f"{who}: {r.get('state') or 'not recorded'}" + (f" ({r['evidence']})" if r.get("evidence")
                                                                         else "") for who, r in recs)
    at = max((r.get("at") or 0 for _, r in recs), default=0) or None
    return release_record(want, evidence or "no GPU was held", at if want in ("released", "failed") else None)


def run(state: Path, base_model: str, *, tasks: list[str] | None = None, log: Callable[[str], None] = print,
        cancelled: Callable[[], bool] | None = None, note: Callable[..., None] | None = None,
        **opts: Any) -> dict[str, Any]:
    """Rounds of on-policy agent RL: sample ``per_step`` tasks ``k`` times with the newest adapter, weight each
    attempt by its reward less its task's mean, one update, repeat. ``calibrate``: the first round tries every
    task in the pool (up to ``calibrate_cap``) and later rounds draw only from the tasks whose attempts came out
    both passing and failing there, where the update has something to learn (a task always or never solved
    teaches nothing). ``cancelled`` is checked before each round and while an update trains (the update is
    cancelled). ``note(**fields)`` puts facts on the caller's job record as they happen: ``rl_steps`` after each
    round (flat groups included), ``release`` at the end. On an error or a cancel the training job in flight is
    cancelled and a Modal server this run deployed itself, which nothing else holds, is stopped."""
    from opentrain.data.tasks import Store
    from opentrain.evals.sample import sample_harbor
    from opentrain.kernel.plugs import TrainSpec
    from opentrain.recipes.backends import modal_backend
    from opentrain.recipes.backends.harbor_rl import advantages, graded, task_reward

    s = {**DEFAULTS, **{k: v for k, v in opts.items() if v is not None}}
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
    deployed_before = bool((modal_backend._deployments().get(base_model) or {}).get("url"))
    trained: list[str] = []  # every training job launched
    inflight: list[str] = []  # launched and not yet seen ending
    finished = False
    try:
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
            scored, counts = advantages(atts, efficiency=efficiency)
            weights = {id(a): adv for a, adv in scored}
            if calibrate and step == 0:
                mixed = sorted({a.task_id for a, _ in scored})
                log(f"calibration: {len(mixed)} of {len(batch)} tasks came out both passing and failing; "
                    "later rounds draw from those")
                if mixed:
                    pool_ids, queue = mixed, []
            learning_rewards = []
            for a in atts:
                if not graded(a) or (efficiency and a.passed and not a.tokens_out):
                    log(f"{a.task_id} masked ({a.end_reason or 'missing count or verdict'})")
                    continue
                value = task_reward(a.passed, a.tokens_out or 0, efficiency)
                learning_rewards.append(value)
                log(f"{a.task_id} {'PASS' if a.passed else 'FAIL'}  {a.tokens_out} output tokens  "
                    f"reward {value:.4f}  advantage {weights.get(id(a), 0.0):+.4f}")
            rewards = [1.0 if a.passed else 0.0 for a in atts if graded(a)]
            reward = sum(rewards) / max(1, len(rewards))
            rec = {"step": step + 1, "efficiency": efficiency, "adapter": adapter or "base", "pass_rate": round(reward, 4),
                   "reward": round(sum(learning_rewards) / len(learning_rewards), 4) if learning_rewards else None,
                   "graded": len(rewards),
                   "attempts": len(atts), **counts, **_flat_split(atts, graded)}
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
                                 extra={"own_loop": True, **({"init_from": adapter} if adapter else {}),
                                        **({"gpu": s["train_gpu"]} if s.get("train_gpu") else {})})
                jid = backend.launch(spec)
                trained.append(jid)
                inflight.append(jid)
                log(f"training {jid}")
                job = _wait(backend, jid, log, cancelled=cancelled)
                inflight.remove(jid)
                if job["state"] != "succeeded":
                    rec["error"] = job.get("error") or job.get("detail")
                    history.append(rec)
                    if note:
                        note(rl_steps=history)
                    log(f"step {step + 1}: training failed: {rec['error']}")
                    break
                adapter = jid
                rec.update(trained=jid, loss=job.get("loss"), cost_usd=job.get("cost_usd"))
                log(f"step {step + 1}: trained {jid} (loss {job.get('loss')}, ${job.get('cost_usd')})")
            history.append(rec)
            if note:
                note(rl_steps=history)
        finished = not (cancelled and cancelled())
    finally:
        for jid in inflight:  # the run ended mid-update (an error, a stop): never leave a GPU training behind it
            log(f"stopping training job {jid}: the run ended before it did")
            try:
                backend.cancel(jid)
            except Exception as exc:  # noqa: BLE001 - say so; the job's own release record has the rest
                log(f"could not cancel training job {jid}: {exc}")
        # a server this run deployed is left to scale to zero after a finished run (the new version is scored on it
        # next); after an error or a cancel nothing here will use it, so it is stopped unless something holds it
        serving = None if finished or deployed_before else modal_backend.release_unused_server(base_model, log)
        jobs = []
        for jid in trained:
            try:
                jobs.append(backend.store.load(jid))
            except (KeyError, OSError, ValueError):
                jobs.append({"job_id": jid})
        rel = release_summary(jobs, serving)
        if note:
            note(release=rel, rl_steps=history)
    out = {"adapter": adapter, "steps": history, "seconds": round(time.time() - t0), "release": rel}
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
