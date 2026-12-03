"""Multi-turn RL on Harbor tasks, on Tinker (``extra["environment"] = "harbor"``, method ``rl``).

Each step the current weights are saved for sampling, and OpenTrain's own agent loop (``DirectRunner``,
the tools the evaluator gives every model) works ``prompts_per_step`` training tasks ``samples`` times each
through Tinker's OpenAI-compatible endpoint, in fresh checkouts. The task's verifier scores each attempt
(1 passed, 0 not); nothing grades itself. The advantage is the attempt's reward minus its task's mean
(Dr. GRPO; a task every attempt passed or failed carries no signal and is skipped). Each transcript is
rendered with the same renderer SFT uses, so only the model's own turns carry the advantage (tool output
and the instructions do not), and trained with Tinker's ``importance_sampling`` loss against the sampling
weights' logprobs of that rendering (``compute_logprobs``), divided by the batch's trained tokens.

Held-out tasks are never read: the task store here is the training store. The sampling runs through the
endpoint, so the rendering Tinker sampled from and the one trained on can differ slightly (for example
older turns' reasoning); the importance ratio accounts for it rather than assuming it is 1.
"""

from __future__ import annotations

import random
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from . import JobStore, missing_modules, spec_from_dict

DEFAULTS = {"steps": 10, "prompts_per_step": 4, "samples": 4, "temperature": 1.0, "max_new_tokens": 2048,
            "max_turns": 30, "task_timeout": 900, "test_timeout": 900, "workers": 8, "context_tokens": 16000}
"""Per step: ``prompts_per_step`` tasks, ``samples`` attempts each; an attempt has up to ``max_turns`` model
turns of up to ``max_new_tokens`` each. ``context_tokens`` is only for the pre-launch estimate."""


def settings(extra: dict[str, Any]) -> dict[str, Any]:
    return {**DEFAULTS, **{k: v for k, v in (extra or {}).items() if k in DEFAULTS or k in ("seed", "tasks")}}


def tokens_estimate(extra: dict[str, Any]) -> dict[str, int]:
    """Upper-ish bounds for the budget's hold: every attempt runs every turn, its context growing to
    ``context_tokens``, and its whole transcript is trained on."""
    s = settings(extra)
    attempts = int(s["steps"]) * int(s["prompts_per_step"]) * int(s["samples"])
    turns, ctx, new = int(s["max_turns"]), int(s["context_tokens"]), int(s["max_new_tokens"])
    return {"prefill": attempts * turns * ctx // 2, "sample": attempts * turns * min(new, 1024),
            "train": attempts * ctx * 2}  # forward on the logprob pass and the training pass


def _ints(x: Any) -> list[float]:
    x = getattr(x, "data", x)
    return list(x.tolist() if hasattr(x, "tolist") else x)


def token_rows(messages: list[dict[str, Any]], tokenizer: Any, spec, log) -> list[tuple[list[int], list[float]]]:
    """A transcript as ``(tokens, mask over tokens[1:])``: 1 where the model wrote the token. The same renderer
    SFT trains with (tinker-cookbook, tml-renderers for Inkling, or the HF chat template)."""
    from ..runtime.direct import TOOLS, strip_timing
    from .tinker_worker import _cookbook_datums, _hf_datums, _tml_datums, tml_model

    row = {"messages": [strip_timing(m) for m in messages], "tools": TOOLS}
    if tml_model(spec.base_model):
        build = _tml_datums
    else:
        build = _hf_datums if missing_modules("tinker_cookbook") else _cookbook_datums
    out = []
    for d in build([row], tokenizer, spec, lambda _line: None):
        inp, target = [int(t) for t in _ints(d.model_input.to_ints())], [int(t) for t in _ints(d.loss_fn_inputs["target_tokens"])]
        mask = [1.0 if float(w) > 0 else 0.0 for w in _ints(d.loss_fn_inputs["weights"])]
        if any(mask):
            out.append((inp + target[-1:], mask))
    return out


def run_harbor(store: JobStore, job: dict[str, Any]) -> None:
    import tinker

    from ..plugs import Endpoint
    from ..runtime.direct import DirectRunner
    from ..sample import attempt_task
    from ..tasks import Store
    from .tinker import KEY_ENV, OPENAI_BASE
    from .tinker_worker import _clients, _finish, tml_model

    jid = job["job_id"]
    spec = spec_from_dict(job["spec"])
    prices = job.get("prices") or {"train": float(job["usd_per_mtok"])}
    s = settings(spec.extra)

    def log(line: str) -> None:
        store.log(jid, line)

    tasks = list(Store(store.root.parent))  # the training store: held-out tasks live elsewhere and stay sealed
    if s.get("tasks"):
        tasks = [t for t in tasks if t.task_id in set(s["tasks"])]
    if not tasks:
        raise RuntimeError("no training tasks to run: mine or add Harbor tasks first (tasks_mine, task_add)")
    service, training = _clients(spec, log)
    tokenizer = None if tml_model(spec.base_model) else training.get_tokenizer()
    steps, per_step, k = int(s["steps"]), int(s["prompts_per_step"]), int(s["samples"])
    log(f"{len(tasks)} Harbor tasks; {steps} steps of {per_step} tasks x {k} attempts, up to {s['max_turns']} turns")
    usage = {"prefill": 0, "sample": 0, "train": 0}

    def cost() -> float:
        return round(sum(usage[u] * prices.get(u, 0.0) for u in usage) / 1e6, 4)

    rng = random.Random(int(s.get("seed", 0)))
    pool: list[Any] = []
    rewards_seen: list[float] = []
    done = 0
    t0 = time.time()
    for step in range(steps):
        if store.cancel_requested(jid):
            log("cancelled")
            store.update(jid, state="cancelled", cost_usd=cost(), usage=dict(usage),
                         detail=f"cancelled at step {step}/{steps}; ~${cost()} accrued (estimate)")
            return
        path = training.save_weights_for_sampler(name=f"{jid}-step{step}").result().path
        runner = DirectRunner(Endpoint(base_url=OPENAI_BASE, model=path, api_key_env=KEY_ENV),
                              max_steps=int(s["max_turns"]), name=f"tinker-rl-step{step}",
                              temperature=float(s["temperature"]), max_tokens=int(s["max_new_tokens"]))
        if len(pool) < per_step:
            pool += rng.sample(tasks, len(tasks))
        batch, pool = pool[:per_step], pool[per_step:]
        jobs = [t for t in batch for _ in range(k)]
        with ThreadPoolExecutor(max_workers=max(1, int(s["workers"]))) as ex:
            attempts = list(ex.map(lambda t, r=runner: attempt_task(t, r, timeout=float(s["task_timeout"]),
                                                                    test_timeout=float(s["test_timeout"])), jobs))
        groups: dict[str, list[Any]] = defaultdict(list)
        for att in attempts:
            usage["prefill"] += att.tokens_in
            usage["sample"] += att.tokens_out
            groups[att.task_id].append(att)
        rewards = [1.0 if a.passed else 0.0 for a in attempts]
        rewards_seen += rewards
        sampler = service.create_sampling_client(model_path=path).result()
        rendered: list[tuple[list[int], list[float], float]] = []
        for group in groups.values():
            r = [1.0 if a.passed else 0.0 for a in group]
            mean = sum(r) / len(r)
            if max(r) - min(r) < 1e-6:
                continue  # every attempt passed, or none did: no signal
            for att, g in zip(group, r):
                rendered += [(full, mask, g - mean) for full, mask in token_rows(att.messages, tokenizer, spec, log)]
        loss = 0.0
        if rendered:
            trained = sum(sum(m) for _, m, _ in rendered) or 1.0
            futures = [sampler.compute_logprobs(tinker.ModelInput.from_ints(full)) for full, _, _ in rendered]
            data = []
            for (full, mask, adv), f in zip(rendered, futures):
                lps = [float(v) if v is not None else 0.0 for v in list(f.result())[1:]]
                usage["prefill"] += len(full)
                usage["train"] += len(full)
                data.append(tinker.Datum(model_input=tinker.ModelInput.from_ints(full[:-1]), loss_fn_inputs={
                    "target_tokens": full[1:], "logprobs": lps,
                    "advantages": [adv / trained if m else 0.0 for m in mask]}))
            fwd = training.forward_backward(data, "importance_sampling")
            opt = training.optim_step(tinker.AdamParams(learning_rate=spec.learning_rate, beta1=0.9, beta2=0.99,
                                                        grad_clip_norm=1.0))
            loss = float(fwd.result().metrics.get("loss:sum") or 0.0)
            opt.result()
        done = step + 1
        reward = sum(rewards) / max(1, len(rewards))
        passed = sum(1 for a in attempts if a.passed)
        log(f"step {done}/{steps} loss={loss} reward={reward:.3f} ({passed}/{len(attempts)} attempts passed, "
            f"{len(rendered)} transcripts trained) ~${cost()} ({round(time.time() - t0)}s)")
        store.update(jid, progress=round(done / steps, 4), loss=loss, reward=reward, cost_usd=cost(),
                     usage=dict(usage), detail=f"step {done}/{steps} · {passed}/{len(attempts)} attempts passed · "
                                               f"~${cost()} (estimate; Tinker billing is authoritative)")
    mean = sum(rewards_seen) / max(1, len(rewards_seen))
    _finish(store, jid, training, cost(), f"done: Harbor RL, {done} steps, {mean:.0%} of attempts passed, ~${cost()} "
                                          "(estimate; Tinker billing is authoritative)", usage=dict(usage),
            summary={"steps": done, "environment": "harbor", "tasks": len(tasks), "pass_rate": round(mean, 4)})
