"""Agent RL on Modal: the coding-task RL recipe (``agent_rl``) with the model served and trained on the person's
Modal account.

Each round the current model (the base, then the last round's adapter) is served on Modal for pi; the round's
updates run as one job of OpenTrain's own loop (``gpu_train``), several small updates at the rates the run's
schedule gives them, starting from the last round's adapter and its optimizer state (``gpu_train.run`` saves
both at the end of each round and the next round's ``init_from`` restores them). The final adapter is
registered as a version, so ``eval_request`` scores it against the base like any other.

    python -m opentrain.recipes.backends.modal_rl --state <project state> --rounds 5 --tasks-per-round 8 \
        --attempts 4 --tasks t1,t2,...   # default: every training task
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from opentrain.recipes.backends.agent_rl import DEFAULTS as RECIPE

DEFAULTS = {**RECIPE, "max_tokens": 16384}
"""The recipe's settings (``agent_rl.DEFAULTS``) and the longest window a transcript trains in on Modal."""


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


class ModalTrainer:
    """The model served on Modal for pi, each round's updates one GPU job that carries the adapter on."""

    def __init__(self, state: Path, base_model: str, s: dict[str, Any], log: Callable[[str], None]):
        from opentrain.recipes.backends import modal_backend

        self.state, self.base_model, self.s, self.log = state, base_model, s, log
        self.backend = modal_backend.ModalBackend(state)
        self.gpu = modal_backend.serve_gpu(base_model, s.get("serve_gpu"))  # None: placed by model size
        self.adapter: str | None = None

    def endpoint(self, round_index: int) -> tuple[Any, str]:
        from opentrain.recipes.backends import modal_backend

        ep = modal_backend.endpoint(self.base_model, adapter=self.adapter, rank=int(self.s["lora_rank"]), gpu=self.gpu)
        modal_backend.wait_ready(ep)
        return ep, self.adapter or "base"

    def update(self, round_index: int, scored: list[tuple[Any, float]], lrs: list[float]) -> dict[str, Any]:
        from opentrain.kernel.plugs import TrainSpec

        rows = rows_for(scored)
        if not rows:
            return {}
        data = self.state / "tmp" / "modal_rl" / f"step{round_index + 1}.jsonl"
        data.parent.mkdir(parents=True, exist_ok=True)
        data.write_text("".join(json.dumps(r) + "\n" for r in rows))
        s = self.s
        spec = TrainSpec(base_model=self.base_model, data=data, method="sft", lora_rank=int(s["lora_rank"]), epochs=1,
                         learning_rate=float(s["learning_rate"]), batch_size=len(rows), max_tokens=int(s["max_tokens"]),
                         name=f"rl-step{round_index + 1}",
                         extra={"own_loop": True, "lrs": lrs, **({"init_from": self.adapter} if self.adapter else {}),
                                **({"gpu": s["train_gpu"]} if s.get("train_gpu") else {})})
        jid = self.backend.launch(spec)
        self.log(f"training {jid}")
        job = _wait(self.backend, jid, self.log)
        if job["state"] != "succeeded":
            return {"error": job.get("error") or job.get("detail")}
        self.adapter = jid
        return {"trained": jid, "loss": job.get("loss"), "cost_usd": job.get("cost_usd")}


def run(state: Path, base_model: str, *, tasks: list[str] | None = None, log: Callable[[str], None] = print,
        cancelled: Callable[[], bool] | None = None, **opts: Any) -> dict[str, Any]:
    """The coding-task RL recipe on Modal (``agent_rl.run``); registers the last adapter as a version."""
    from opentrain.data.tasks import Store
    from opentrain.recipes.backends import agent_rl
    from opentrain.recipes.defaults import rl_learning_rate
    from opentrain.recipes.models import size_b

    given = {k: v for k, v in opts.items() if v is not None}
    given.setdefault("learning_rate", rl_learning_rate(size_b(base_model)))  # by model size unless set
    s = {**DEFAULTS, **agent_rl.settings(given)}
    store = Store(state)
    ids = list(store.ids() if tasks is None else tasks)
    if len(set(ids)) != len(ids) or any(t not in store for t in ids):
        raise ValueError("expected distinct training task IDs")
    if not ids:
        raise RuntimeError("no training tasks to run")
    trainer = ModalTrainer(state, base_model, s, log)
    out = agent_rl.run(trainer, ids, store.get, s, base_model=base_model, log=log, cancelled=cancelled)
    out["adapter"] = trainer.adapter
    if trainer.adapter:
        from opentrain.evals.registry import Registry

        v = Registry(state).add(run_id=None, base_model=base_model, backend="modal",
                                checkpoint=f"modal://{trainer.adapter}", serving={"lora_rank": int(s["lora_rank"])},
                                origin={"kind": "agent_rl", "steps": out["steps"]})
        out["version"] = v.version
        log(f"registered {v.version} ({trainer.adapter}): score it with eval_request")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--state", required=True)
    ap.add_argument("--base-model", required=True, help="the Hugging Face id of the model to train")
    ap.add_argument("--tasks", default="")
    for k in ("rounds", "tasks_per_round", "attempts", "workers", "lora_rank", "updates_per_round"):
        ap.add_argument(f"--{k.replace('_', '-')}", type=int)
    ap.add_argument("--learning-rate", type=float)
    ap.add_argument("--warmup-rounds", type=float)
    ap.add_argument("--timeouts", choices=("fail", "skip"))
    ap.add_argument("--efficiency", type=float, default=0.0, help="maximum discount for long passes, e.g. 0.2")
    ap.add_argument("--train-gpu", help="Modal GPU for the update only, e.g. H100")
    ap.add_argument("--where")
    a = ap.parse_args(argv)
    out = run(Path(a.state), a.base_model, tasks=[t for t in a.tasks.split(",") if t] or None,
              log=lambda line: print(time.strftime("%H:%M:%S"), line, flush=True),
              rounds=a.rounds, tasks_per_round=a.tasks_per_round, attempts=a.attempts, workers=a.workers,
              lora_rank=a.lora_rank, updates_per_round=a.updates_per_round, learning_rate=a.learning_rate,
              warmup_rounds=a.warmup_rounds, timeouts=a.timeouts, where=a.where, train_gpu=a.train_gpu,
              efficiency=a.efficiency)
    print(json.dumps(out, indent=1, default=str))
    return 0 if out["adapter"] and not any("error" in step for step in out["steps"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
