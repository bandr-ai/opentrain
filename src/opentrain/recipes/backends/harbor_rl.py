"""Multi-turn RL on Harbor tasks, on Tinker (``extra["environment"] = "harbor"``, method ``rl``).

The agent is pi, in each task's own container: the same harness, tools and request format the evaluator
scores with, so the model is trained in the harness it is measured in. Each step:

1. The current weights are saved for sampling, and pi works ``prompts_per_step`` training tasks
   ``samples`` times each through Tinker's OpenAI-compatible endpoint (``sample_harbor``, Harbor, Docker
   by default). The task's own tests score each attempt: 1 passed, 0 not. Nothing grades itself.
2. An attempt that errored or was never graded (the container did not build, the verifier crashed, the
   endpoint failed) is masked: it is neither a 0 nor a 1, because training on an infrastructure failure
   teaches the model to cause one. A task whose graded attempts all passed or all failed carries no signal
   and is skipped (Dr. GRPO advantage: the attempt's reward minus its task's mean).
3. Each graded transcript is rendered with pi's own tools (``scaffolds.get("pi")``) by the same renderer
   SFT on Tinker uses, so only the model's turns carry the advantage (tool output and instructions do
   not), and trained with Tinker's ``importance_sampling`` loss against the sampling weights' logprobs of
   that rendering (``compute_logprobs``), divided by the batch's trained tokens.

A run that never takes a step (every group was all-pass or all-fail, or every attempt was masked) registers
no adapter: an adapter nothing trained is the base model under a new name.

Held-out tasks are never read: the task store here is the training store, and ``sample_harbor`` refuses
sealed ids. ``extra["dry_run"]`` plans the run (tasks, batches, the token and dollar estimate, the pi
rendering of a saved attempt) and makes no billed call.
"""

from __future__ import annotations

import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from opentrain.recipes.backends import JobStore, missing_modules, spec_from_dict

DEFAULTS = {"steps": 10, "prompts_per_step": 4, "samples": 4, "temperature": 1.0, "max_new_tokens": 2048,
            "max_turns": 30, "workers": 8, "context_tokens": 16000, "where": "docker"}
"""Per step: ``prompts_per_step`` tasks, ``samples`` attempts each, run ``workers`` at a time in ``where``
(docker, or a Harbor cloud environment). ``context_tokens`` and ``max_turns`` are only for the estimate:
pi decides its own turns, and its request caps each answer."""


def settings(extra: dict[str, Any]) -> dict[str, Any]:
    return {**DEFAULTS, **{k: v for k, v in (extra or {}).items()
                           if k in DEFAULTS or k in ("seed", "tasks", "dry_run")}}


def tokens_estimate(extra: dict[str, Any]) -> dict[str, int]:
    """Upper-ish bounds for the budget's hold: every attempt runs ``max_turns`` turns, its context growing to
    ``context_tokens`` (so the average turn re-reads half of it), and its whole transcript is trained on."""
    s = settings(extra)
    attempts = int(s["steps"]) * int(s["prompts_per_step"]) * int(s["samples"])
    turns, ctx, new = int(s["max_turns"]), int(s["context_tokens"]), int(s["max_new_tokens"])
    return {"prefill": attempts * turns * ctx // 2, "sample": attempts * turns * min(new, 1024),
            "train": attempts * ctx * 2}  # forward on the logprob pass and the training pass


def usd(tokens: dict[str, int], prices: dict[str, float]) -> float:
    return round(sum(tokens[k] * prices.get(k, 0.0) for k in tokens) / 1e6, 4)


def _ints(x: Any) -> list[float]:
    x = getattr(x, "data", x)
    return list(x.tolist() if hasattr(x, "tolist") else x)


def transcript(att: Any) -> list[dict[str, Any]]:
    """An attempt's messages in pi's format for training. A pass always has a full transcript; an attempt
    that stopped mid-step (its last message a tool result, so ``Trial.example`` gives none) is cut at its
    last model turn, so a failure still carries its negative advantage instead of vanishing from the group."""
    if att.messages:
        return att.messages
    trial = (att.settings or {}).get("trial")
    p = Path(trial) / "agent" / "trajectory.json" if trial else None
    if not p or not p.exists():
        return []
    from opentrain.evals.harbor import atif_example

    traj = json.loads(p.read_text())
    steps = [dict(s) for s in traj.get("steps") or []]
    for s in reversed(steps):  # drop the trailing tool output of the last agent step, keep its calls
        if s.get("source") == "agent":
            s["observation"] = None
            break
    ex = atif_example({**traj, "steps": steps}, "pi")
    return ex["messages"] if ex else []


def timed_out(att: Any) -> bool:
    """The agent used its whole time without finishing."""
    return getattr(att, "end_reason", None) == "timed_out" or "Agent execution timed out" in (att.error or "")


def graded(att: Any) -> bool:
    """Scored by the task's tests: not an infrastructure error and not left ungraded."""
    if att.passed is None:
        return False  # no verdict (a timeout Harbor never graded may be the sandbox's stall): masked
    if not att.error:
        return True
    # trial_attempt sets passed=False only when Harbor received a valid verdict.
    # A verified zero after an agent timeout is a learning signal (masking those hid most failures).
    from opentrain.evals.harbor import MODEL_OWN

    return att.passed is False and getattr(att, "end_reason", None) in MODEL_OWN.values()


def reward(att: Any) -> float:
    return 1.0 if att.passed else 0.0


def token_rows(messages: list[dict[str, Any]], tokenizer: Any, spec, log) -> list[tuple[list[int], list[float]]]:
    """A transcript as ``(tokens, mask over tokens[1:])``: 1 where the model wrote the token. Rendered with
    pi's tools by the same renderer SFT trains with (tinker-cookbook, tml-renderers for Inkling, or the HF
    chat template), so the model is trained on exactly the request pi sends it."""
    from opentrain.recipes.backends.tinker_worker import _cookbook_datums, _hf_datums, _tml_datums, tml_model
    from opentrain.recipes.scaffolds import get as scaffold

    row = {"messages": messages, "tools": scaffold("pi").tools}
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


def task_reward(passed: bool, tokens: int, efficiency: float) -> float:
    """Correctness first. Optionally prefer shorter passes within the same task."""
    if not 0 <= efficiency < 1:
        raise ValueError("efficiency must be in [0, 1)")
    return 1.0 - efficiency * min(tokens / 8192, 1.0) if passed else 0.0


def advantages(attempts: list[Any], *, efficiency: float = 0.0) -> tuple[list[tuple[Any, float]], dict[str, int]]:
    """``[(attempt, advantage)]`` for the attempts that carry signal, and counts of what was left out."""
    groups: dict[str, list[Any]] = defaultdict(list)
    masked = 0
    for a in attempts:
        if graded(a) and not (efficiency and a.passed and not a.tokens_out):
            groups[a.task_id].append(a)
        else:
            masked += 1
    out: list[tuple[Any, float]] = []
    flat = 0
    for group in groups.values():
        r = [task_reward(a.passed, a.tokens_out if efficiency else 0, efficiency) for a in group]
        if len(r) < 2 or max(r) - min(r) < 1e-6:
            flat += 1  # No reward variation within this task.
            continue
        mean = sum(r) / len(r)
        out += [(a, g - mean) for a, g in zip(group, r)]
    return out, {"masked": masked, "flat_tasks": flat, "tasks": len(groups)}


def _tasks(state: Path, s: dict[str, Any]) -> list[Any]:
    from opentrain.data.tasks import Store

    tasks = list(Store(state))  # the training store: held-out tasks live elsewhere and stay sealed
    if s.get("tasks"):
        want = set(s["tasks"])
        tasks = [t for t in tasks if t.task_id in want]
    if not tasks:
        raise RuntimeError("no training tasks to run: mine or add Harbor tasks first (tasks_mine, tasks_generate)")
    return tasks


def plan(state: Path, spec, prices: dict[str, float]) -> dict[str, Any]:
    """What a run would do, with no billed call: the tasks, the batches, the token and dollar estimate, and
    (when a saved pi attempt exists and the tokenizer loads) how many model tokens its rendering trains."""
    s = settings(spec.extra)
    tasks = _tasks(state, s)
    tokens = tokens_estimate(spec.extra)
    per_step = {k: v // max(1, int(s["steps"])) for k, v in tokens.items()}
    out = {"base_model": spec.base_model, "tasks": len(tasks), "steps": int(s["steps"]),
           "attempts_per_step": int(s["prompts_per_step"]) * int(s["samples"]), "where": s["where"],
           "tokens": tokens, "usd": usd(tokens, prices), "usd_per_step": usd(per_step, prices)}
    from opentrain.evals.sample import attempts_dir, load_attempts

    for a in load_attempts(state) if attempts_dir(state).exists() else []:
        if (a.settings or {}).get("scaffold") == "pi" and transcript(a):
            out["sample_attempt"] = a.task_id
            try:
                from transformers import AutoTokenizer

                tok = AutoTokenizer.from_pretrained(spec.base_model)
                rows = token_rows(transcript(a), tok, spec, lambda _line: None)
                out["sample_trained_tokens"] = int(sum(sum(m) for _, m in rows))
                out["sample_total_tokens"] = int(sum(len(f) for f, _ in rows))
            except Exception as exc:  # noqa: BLE001 - a plan still prints without the tokenizer
                out["render_error"] = f"{type(exc).__name__}: {exc}"
            break
    return out


def run_harbor(store: JobStore, job: dict[str, Any]) -> None:
    from opentrain.kernel.plugs import Endpoint
    from opentrain.recipes.backends.tinker import KEY_ENV, OPENAI_BASE

    jid = job["job_id"]
    spec = spec_from_dict(job["spec"])
    prices = job.get("prices") or {"train": float(job["usd_per_mtok"])}
    s = settings(spec.extra)
    state = store.root.parent

    def log(line: str) -> None:
        store.log(jid, line)

    if s.get("dry_run"):
        p = plan(state, spec, prices)
        log("dry run, nothing billed: " + json.dumps(p))
        store.update(jid, state="succeeded", progress=1.0, cost_usd=0.0, summary={"dry_run": p},
                     detail=f"dry run: {p['tasks']} tasks, {p['steps']} steps x {p['attempts_per_step']} attempts, "
                            f"about ${p['usd']} if run (${p['usd_per_step']} a step)")
        return

    import tinker

    from opentrain.evals.sample import sample_harbor
    from opentrain.recipes.backends.tinker_worker import _clients, _finish, tml_model

    tasks = _tasks(state, s)
    service, training = _clients(spec, log)
    tokenizer = None if tml_model(spec.base_model) else training.get_tokenizer()
    steps, per_step, k = int(s["steps"]), int(s["prompts_per_step"]), int(s["samples"])
    log(f"{len(tasks)} Harbor tasks; {steps} steps of {per_step} tasks x {k} attempts by pi in {s['where']}")
    usage = {"prefill": 0, "sample": 0, "train": 0}

    def cost() -> float:
        return usd(usage, prices)

    rng = random.Random(int(s.get("seed", 0)))
    pool: list[Any] = []
    rewards_seen: list[float] = []
    done = trained_steps = 0
    t0 = time.time()
    for step in range(steps):
        if store.cancel_requested(jid):
            log("cancelled")
            store.update(jid, state="cancelled", cost_usd=cost(), usage=dict(usage),
                         detail=f"cancelled at step {step}/{steps}; ~${cost()} accrued (estimate)")
            return
        path = training.save_weights_for_sampler(name=f"{jid}-step{step}").result().path
        ep = Endpoint(base_url=OPENAI_BASE, model=path, api_key_env=KEY_ENV)
        if len(pool) < per_step:
            pool += rng.sample(tasks, len(tasks))
        batch, pool = pool[:per_step], pool[per_step:]
        attempts = sample_harbor(batch, ep, k, state, where=str(s["where"]), name=f"rl-step{step}",
                                 concurrent=max(1, int(s["workers"])))
        for att in attempts:
            usage["prefill"] += att.tokens_in
            usage["sample"] += att.tokens_out
        scored, counts = advantages(attempts)
        rewards = [1.0 if a.passed else 0.0 for a in attempts if graded(a)]
        rewards_seen += rewards
        rendered: list[tuple[list[int], list[float], float]] = []
        for att, adv in scored:
            msgs = transcript(att)
            if msgs:
                rendered += [(full, mask, adv) for full, mask in token_rows(msgs, tokenizer, spec, log)]
        loss = 0.0
        if rendered:
            sampler = service.create_sampling_client(model_path=path).result()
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
            trained_steps += 1
        done = step + 1
        reward = sum(rewards) / max(1, len(rewards))
        passed = sum(1 for a in attempts if a.passed)
        log(f"step {done}/{steps} loss={loss} reward={reward:.3f} ({passed}/{len(attempts)} attempts passed, "
            f"{counts['masked']} masked as infrastructure errors, {counts['flat_tasks']} of {counts['tasks']} tasks "
            f"without signal, {len(rendered)} transcripts trained) ~${cost()} ({round(time.time() - t0)}s)")
        store.update(jid, progress=round(done / steps, 4), loss=loss, reward=reward, cost_usd=cost(),
                     usage=dict(usage), detail=f"step {done}/{steps} · {passed}/{len(attempts)} attempts passed · "
                                               f"~${cost()} (estimate; Tinker billing is authoritative)")
    mean = sum(rewards_seen) / max(1, len(rewards_seen))
    if not trained_steps:  # an adapter nothing trained is the base model under a new name: never register it
        store.update(jid, state="failed", cost_usd=cost(), usage=dict(usage),
                     error="no step trained: every task's graded attempts all passed or all failed (or every "
                           "attempt was an infrastructure error), so there was no signal. Pick tasks the model "
                           "solves sometimes (sample_run n 4, keep the mixed ones), then run again.",
                     detail=f"no adapter: 0 of {done} steps had signal; ~${cost()} spent on attempts")
        return
    _finish(store, jid, training, cost(), f"done: Harbor RL with pi, {done} steps ({trained_steps} trained), "
                                          f"{mean:.0%} of graded attempts passed, ~${cost()} "
                                          "(estimate; Tinker billing is authoritative)", usage=dict(usage),
            summary={"steps": done, "trained_steps": trained_steps, "environment": "harbor", "agent": "pi",
                     "tasks": len(tasks), "pass_rate": round(mean, 4)})
