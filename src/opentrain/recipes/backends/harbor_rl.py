"""Multi-turn RL on Harbor tasks, on Tinker (``extra["environment"] = "harbor"``, method ``rl``).

The agent is pi, in each task's own container: the same harness, tools and request format the evaluator
scores with, so the model is trained in the harness it is measured in. Each step:

1. The current weights are saved for sampling, and pi works ``prompts_per_step`` training tasks
   ``samples`` times each through Tinker's OpenAI-compatible endpoint (``sample_harbor``, Harbor, Docker
   by default). The task's own tests score each attempt: 1 passed, 0 not. Nothing grades itself.
2. An attempt that errored or was never graded (the container did not build, the verifier crashed, the
   endpoint failed) is masked: it is neither a 0 nor a 1, because training on an infrastructure failure
   teaches the model to cause one. So is one that ran out of time: running out of time is not evidence the
   agent was wrong. The step log counts both. A task whose graded attempts all passed or all failed carries no signal
   and is skipped (Dr. GRPO advantage: the attempt's reward minus its task's mean).
3. Each graded transcript is rendered with pi's own tools (``scaffolds.get("pi")``) by the same renderer
   SFT on Tinker uses, so only the model's turns carry the advantage (tool output and instructions do
   not), and trained with Tinker's ``importance_sampling`` loss against the sampling weights' logprobs of
   that rendering (``compute_logprobs``), token mean over each update. A round is several updates, one
   per task by default (``algorithm.round_updates``), at the run's warmed-up rates (``algorithm.round_lrs``),
   as on Modal.

A run that never takes a step (every group was all-pass or all-fail, or every attempt was masked) registers
no adapter: an adapter nothing trained is the base model under a new name.

Held-out tasks are never read: the task store here is the training store, and ``sample_harbor`` refuses
sealed ids. ``extra["dry_run"]`` plans the run (tasks, batches, the token and dollar estimate, the pi
rendering of a saved attempt) and makes no billed call.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from opentrain.recipes.backends import JobStore, agent_rl, missing_modules, spec_from_dict

DEFAULTS = {**agent_rl.DEFAULTS, "temperature": 1.0, "max_turns": 30, "workers": 8, "context_tokens": 16000}
"""The coding-task RL recipe's settings (``agent_rl.DEFAULTS``), and for Tinker: ``workers`` attempts at a time,
and ``context_tokens`` and ``max_turns`` for the estimate only (pi decides its own turns, and its request caps
each answer). Old names (``steps``, ``prompts_per_step``, ``samples``) still read as the new ones."""


def settings(extra: dict[str, Any]) -> dict[str, Any]:
    given = {agent_rl.ALIASES.get(k, k): v for k, v in (extra or {}).items()}
    return agent_rl.settings({**DEFAULTS, **{k: v for k, v in given.items()
                                             if k in DEFAULTS or k in ("tasks", "dry_run")}})


def tokens_estimate(extra: dict[str, Any]) -> dict[str, int]:
    """Upper-ish bounds for the budget's hold: every attempt runs ``max_turns`` turns, its context growing to
    ``context_tokens`` (so the average turn re-reads half of it), and its whole transcript is trained on."""
    s = settings(extra)
    attempts = int(s["rounds"]) * int(s["tasks_per_round"]) * int(s["attempts"])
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
    """The agent ran out of time (Harbor's ``AgentTimeoutError``)."""
    return getattr(att, "end_reason", None) == "timed_out"


TIMEOUTS = ("fail", "skip")


def timeout_rule(setting: Any, task_id: str) -> str:
    """How an attempt that ran out of time at ``task_id`` trains, picked per run or per task (``setting``: one
    value, or ``{task_id: value, "*": default}``): ``fail`` scores it 0, as evals do, so a model that stalls
    until the cap is penalised (a short task with a fair cap); ``skip`` leaves it out (a cap tight for the
    task, or slow infrastructure: running out of time there says little). Unset: ``fail``, as evals count it."""
    v = setting.get(task_id, setting.get("*")) if isinstance(setting, dict) else setting
    v = v or "fail"
    if v not in TIMEOUTS:
        raise ValueError(f"timeouts must be fail or skip (per task: {{task_id: fail|skip, '*': ...}}), not {v!r}")
    return v


def graded(att: Any, timeouts: Any = None) -> bool:
    """Scored by the task's tests and fit to learn from: not an infrastructure error and not left ungraded. An
    attempt that ran out of time counts as a fail or is left out, as ``timeouts`` says (``timeout_rule``)."""
    if timed_out(att):
        return timeout_rule(timeouts, att.task_id) == "fail"
    if att.passed is None:
        return False
    if not att.error:
        return True
    # trial_attempt sets passed=False only when Harbor received a valid verdict: a verified zero after the
    # model's own failure (out of context, a refusal) is a learning signal.
    from opentrain.evals.harbor import MODEL_OWN

    return att.passed is False and getattr(att, "end_reason", None) in MODEL_OWN.values()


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


def advantages(attempts: list[Any], *, efficiency: float = 0.0,
               timeouts: Any = None) -> tuple[list[tuple[Any, float]], dict[str, int]]:
    """``[(attempt, advantage)]`` for the attempts that carry signal, and counts of what was left out
    (``timed_out``: the attempts that ran out of time and were left out, ``timeouts="skip"``)."""
    groups: dict[str, list[Any]] = defaultdict(list)
    masked = left_out = 0
    for a in attempts:
        if graded(a, timeouts) and not (efficiency and a.passed and not a.tokens_out):
            groups[a.task_id].append(a)
        else:
            masked += 1
            left_out += timed_out(a)
    out: list[tuple[Any, float]] = []
    flat = 0
    for group in groups.values():
        r = [task_reward(bool(a.passed), a.tokens_out if efficiency else 0, efficiency) for a in group]
        if len(r) < 2 or max(r) - min(r) < 1e-6:
            flat += 1  # No reward variation within this task.
            continue
        mean = sum(r) / len(r)
        out += [(a, g - mean) for a, g in zip(group, r)]
    return out, {"masked": masked, "timed_out": left_out, "flat_tasks": flat, "tasks": len(groups)}


def masked_note(counts: dict[str, int]) -> str:
    """How many attempts were left out of the update, and why, in words."""
    other = counts["masked"] - counts.get("timed_out", 0)
    parts = ([f"{counts['timed_out']} ran out of time"] if counts.get("timed_out") else []) + \
        ([f"{other} errored or went ungraded"] if other else [])
    return f"{counts['masked']} masked" + (f" ({', '.join(parts)}; not counted as fails)" if parts else "")


def token_mean(rendered: list[tuple[list[int], list[float], float, Any]]) -> list[list[float]]:
    """Per-token advantages for each rendered window ``(tokens, mask, advantage, task)`` of one update: the
    token mean over the update, as Modal's ``gpu_train.masked_step`` does."""
    trained = sum(sum(mask) for _, mask, _, _ in rendered) or 1.0
    return [[adv / trained if m else 0.0 for m in mask] for _, mask, adv, _ in rendered]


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
    per_step = {k: v // max(1, int(s["rounds"])) for k, v in tokens.items()}
    out = {"base_model": spec.base_model, "tasks": len(tasks), "steps": int(s["rounds"]),
           "attempts_per_step": int(s["tasks_per_round"]) * int(s["attempts"]), "where": s["where"],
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


class TinkerTrainer:
    """The model served by Tinker for pi (the round's sampler weights), each round's updates trained with
    ``importance_sampling`` against the sampler's logprobs, token mean over each update."""

    def __init__(self, state: Path, jid: str, spec, service, training, tokenizer, usage: dict[str, int], log):
        self.state, self.jid, self.spec, self.log = state, jid, spec, log
        self.service, self.training, self.tokenizer, self.usage = service, training, tokenizer, usage
        self.path = ""

    def endpoint(self, round_index: int) -> tuple[Any, str]:
        from opentrain.kernel.plugs import Endpoint
        from opentrain.recipes.backends.tinker import KEY_ENV, OPENAI_BASE

        self.path = self.training.save_weights_for_sampler(name=f"{self.jid}-step{round_index}").result().path
        return Endpoint(base_url=OPENAI_BASE, model=self.path, api_key_env=KEY_ENV), f"step{round_index}"

    def update(self, round_index: int, scored: list[tuple[Any, float]], lrs: list[float]) -> dict[str, Any]:
        import tinker

        from opentrain.recipes.backends.algorithm import round_updates

        rendered: list[tuple[list[int], list[float], float, Any]] = []
        for att, adv in scored:
            msgs = transcript(att)
            if msgs:
                rendered += [(full, mask, adv, att.task_id)
                             for full, mask in token_rows(msgs, self.tokenizer, self.spec, self.log)]
        if not rendered:
            return {}
        sampler = self.service.create_sampling_client(model_path=self.path).result()
        futures = [sampler.compute_logprobs(tinker.ModelInput.from_ints(full)) for full, _, _, _ in rendered]
        lps = [[float(v) if v is not None else 0.0 for v in list(f.result())[1:]] for f in futures]
        loss = 0.0
        for idx, lr in zip(round_updates([g for *_, g in rendered], len(lrs)), lrs):
            part = [rendered[i] for i in idx]
            data = []
            for (full, _, _, _), w, lp in zip(part, token_mean(part), [lps[i] for i in idx]):
                self.usage["prefill"] += len(full)
                self.usage["train"] += len(full)
                data.append(tinker.Datum(model_input=tinker.ModelInput.from_ints(full[:-1]), loss_fn_inputs={
                    "target_tokens": full[1:], "logprobs": lp, "advantages": w}))
            fwd = self.training.forward_backward(data, "importance_sampling")
            opt = self.training.optim_step(tinker.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.99,
                                                             grad_clip_norm=1.0))
            loss += float(fwd.result().metrics.get("loss:sum") or 0.0)
            opt.result()
        return {"trained": f"step{round_index + 1}", "loss": loss,
                "transcripts": len({id(a) for a, _ in scored})}


def run_harbor(store: JobStore, job: dict[str, Any]) -> None:
    """The coding-task RL recipe (``agent_rl.run``) on Tinker, as a Tinker job."""
    from opentrain.recipes.backends import agent_rl

    jid = job["job_id"]
    spec = spec_from_dict(job["spec"])
    prices = job.get("prices") or {"train": float(job["usd_per_mtok"])}
    s = {**settings(spec.extra), "learning_rate": float(spec.learning_rate)}
    state = store.root.parent

    def log(line: str) -> None:
        store.log(jid, line)

    if s.get("dry_run"):
        p = plan(state, spec, prices)
        log("dry run, nothing billed: " + json.dumps(p))
        store.update(jid, state="succeeded", progress=1.0, cost_usd=0.0, summary={"dry_run": p},
                     detail=f"dry run: {p['tasks']} tasks, {p['steps']} rounds x {p['attempts_per_step']} attempts, "
                            f"about ${p['usd']} if run (${p['usd_per_step']} a round)")
        return

    from opentrain.recipes.backends.tinker_worker import _clients, _finish, tml_model

    tasks = _tasks(state, s)
    service, training = _clients(spec, log)
    tokenizer = None if tml_model(spec.base_model) else training.get_tokenizer()
    usage = {"prefill": 0, "sample": 0, "train": 0}

    def cost() -> float:
        return usd(usage, prices)

    rounds = int(s["rounds"])

    def after_round(r: int, rec: dict[str, Any], attempts: list[Any]) -> None:
        for att in attempts:
            usage["prefill"] += att.tokens_in
            usage["sample"] += att.tokens_out
        rec["cost_usd"] = cost()
        store.update(jid, progress=round((r + 1) / rounds, 4), loss=rec.get("loss"), reward=rec.get("reward"),
                     cost_usd=cost(), usage=dict(usage),
                     detail=f"round {r + 1}/{rounds} · {rec['pass_rate']:.0%} of {rec['scored']} attempts passed · "
                            f"~${cost()} (estimate; Tinker billing is authoritative)")

    trainer = TinkerTrainer(state, jid, spec, service, training, tokenizer, usage, log)
    by_id = {t.task_id: t for t in tasks}
    out = agent_rl.run(trainer, list(by_id), by_id.__getitem__, s, base_model=spec.base_model, log=log,
                       cancelled=lambda: store.cancel_requested(jid), after_round=after_round)
    done = len(out["steps"])
    if out.get("cancelled"):
        store.update(jid, state="cancelled", cost_usd=cost(), usage=dict(usage),
                     detail=f"cancelled at round {done}/{rounds}; ~${cost()} accrued (estimate)")
        return
    if not out["trained"]:  # an adapter nothing trained is the base model under a new name: never register it
        store.update(jid, state="failed", cost_usd=cost(), usage=dict(usage),
                     error="no round trained: every task's attempts all passed or all failed (or every attempt was "
                           "an infrastructure error), so there was no signal. Pick tasks the model solves "
                           "sometimes (sample_run n 4, keep the mixed ones), then run again.",
                     detail=f"no adapter: 0 of {done} rounds had signal; ~${cost()} spent on attempts")
        return
    left = out["timed_out"]
    _finish(store, jid, training, cost(), f"done: agent RL with pi, {done} rounds ({out['trained']} trained), "
                                          f"{out['pass_rate']:.0%} of attempts passed"
                                          + (f" ({left} ran out of time: counted as fails here, as evals count "
                                             "them, and left out of training: timeouts=skip)" if left else "")
                                          + f", ~${cost()} (estimate; Tinker billing is authoritative)",
            usage=dict(usage),
            summary={"steps": done, "trained_steps": out["trained"], "environment": "harbor", "agent": "pi",
                     "tasks": len(tasks), "pass_rate": out["pass_rate"], "timed_out": left})
