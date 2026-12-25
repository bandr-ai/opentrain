"""RL from one batch of pi's attempts at Harbor training tasks: the building block ``rl_update`` runs.

The agent drives the rounds: it samples (``sample_run``: pi works training tasks in each task's own container,
the task's tests score each attempt), then asks for one update from that batch (``rl_update``), samples again
with the new version, and decides what to do next from what each round showed. Nothing here loops.

From one batch:

1. Each attempt's reward is 1 passed, 0 not (``task_reward``, optionally less for long passes). Attempts that
   errored or went ungraded are left out: training on an infrastructure failure teaches the model to cause one.
   An attempt that ran out of time counts as a fail or is left out, as the update's ``timeouts`` says, for every
   task or per task (``timeout_rule``). A task whose attempts all agree carries no signal and is skipped.
2. Advantage = reward minus the task's mean (Dr. GRPO, no std division, ``advantages``).
3. One training row per attempt with signal (``rows_for``): pi's transcript, pi's tools, its advantage and its
   task. The trainer splits them into a few small updates, a task's attempts together
   (``algorithm.round_updates``), token mean over each. Modal runs it in OpenTrain's own loop
   (``gpu_train``); Tinker in ``run_update`` here, with ``importance_sampling`` against the logprobs of the
   weights that made the attempts.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from opentrain.recipes.backends import JobStore, missing_modules, spec_from_dict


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


def transcripts(att: Any) -> list[list[dict[str, Any]]]:
    """The conversations to train an attempt on, exactly as the model was sent them: its transcript, or one per
    context window when the agent summarised its context on the way (``harbor.context_windows``). [] when nothing was
    recorded, or when the context was summarised and the record does not say where."""
    from opentrain.evals.harbor import attempt_context

    state, windows = attempt_context(att)
    if windows or state == "unplaced":
        return windows
    msgs = transcript(att)
    return [msgs] if msgs else []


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


SUMMARISED = ("train", "skip")
"""An attempt whose agent summarised its context on the way: ``train`` on each window as the model was sent it, or
``skip`` it."""


def advantages(attempts: list[Any], *, efficiency: float = 0.0, timeouts: Any = None,
               summarised: str = "train") -> tuple[list[tuple[Any, float]], dict[str, int]]:
    """``[(attempt, advantage)]`` for the attempts that carry signal, and counts of what was left out
    (``timed_out``: the attempts that ran out of time and were left out, ``timeouts="skip"``; ``summarised``: those
    left out because their context was summarised, ``summarised="skip"``; ``unplaced``: those left out either way,
    because the record does not say what the model was sent after the summary). All are left out before a task's
    attempts are compared, so the rest of the task still trains, on its own mean."""
    from opentrain.evals.harbor import attempt_context

    if summarised not in SUMMARISED:
        raise ValueError(f"summarised must be {' or '.join(SUMMARISED)}, not {summarised!r}")
    context = [attempt_context(a)[0] for a in attempts]
    unplaced = context.count("unplaced")
    cut = context.count("split") if summarised == "skip" else 0
    attempts = [a for a, c in zip(attempts, context) if c != "unplaced" and not (c == "split" and summarised == "skip")]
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
    return out, {"masked": masked + cut + unplaced, "timed_out": left_out, "flat_tasks": flat, "tasks": len(groups),
                 **({"summarised": cut} if cut else {}), **({"unplaced": unplaced} if unplaced else {})}


def masked_note(counts: dict[str, int]) -> str:
    """How many attempts were left out of the update, and why, in words."""
    other = counts["masked"] - counts.get("timed_out", 0) - counts.get("summarised", 0) - counts.get("unplaced", 0)
    parts = ([f"{counts['timed_out']} ran out of time"] if counts.get("timed_out") else []) + \
        ([f"{counts['summarised']} had their context summarised"] if counts.get("summarised") else []) + \
        ([f"{counts['unplaced']} had it summarised with no record of where"] if counts.get("unplaced") else []) + \
        ([f"{other} errored or went ungraded"] if other else [])
    return f"{counts['masked']} masked" + (f" ({', '.join(parts)}; not counted as fails)" if parts else "")


def token_mean(rendered: list[tuple[list[int], list[float], float, Any]]) -> list[list[float]]:
    """Per-token advantages for each rendered window ``(tokens, mask, advantage, task)`` of one update: the
    token mean over the update, as Modal's ``gpu_train.masked_step`` does."""
    trained = sum(sum(mask) for _, mask, _, _ in rendered) or 1.0
    return [[adv / trained if m else 0.0 for m in mask] for _, mask, adv, _ in rendered]


def rows_for(scored: list[tuple[Any, float]]) -> list[dict[str, Any]]:
    """A training row per conversation of each attempt with signal (one, or one per context window: ``transcripts``):
    its messages, pi's tools, its attempt's advantage and its task. A mixed group with a transcript missing is
    refused: training on part of a group biases the update."""
    from opentrain.recipes.scaffolds import get

    tools = get("pi").tools
    out = []
    incomplete = set()
    for att, adv in scored:
        got = [w for w in transcripts(att) if any(m.get("role") == "assistant" for m in w)]
        out += [{"messages": w, "tools": tools, "advantage": round(float(adv), 6), "group": att.task_id} for w in got]
        if not got:
            incomplete.add(att.task_id)
    if incomplete:
        raise ValueError(f"missing transcript in a mixed group ({', '.join(sorted(incomplete))}), refusing a "
                         "biased update")
    return out


def update_tokens(rows: list[dict[str, Any]]) -> int:
    """About how many tokens the rows' transcripts render to (characters / 4)."""
    return sum(len(json.dumps(r["messages"])) for r in rows) // 4


def run_update(store: JobStore, job: dict[str, Any]) -> None:
    """One RL update on Tinker from a batch of scored attempts (the rows ``rows_for`` wrote): from the version
    that made them (its save, ``extra.resume_from``, with its optimizer) or a fresh LoRA, a few small
    ``importance_sampling`` updates at ``extra.lrs`` against the logprobs of the weights that sampled them
    (``extra.sampler``, else the base model). Saves its state, so the next update goes on from here."""
    import tinker

    from opentrain.recipes.backends.algorithm import ADAM, round_updates
    from opentrain.recipes.backends.tinker import read_examples
    from opentrain.recipes.backends.tinker_worker import StateSaves, _clients, _finish, resume_point, tml_model

    jid = job["job_id"]
    spec = spec_from_dict(job["spec"])
    extra = spec.extra
    prices = job.get("prices") or {"train": float(job["usd_per_mtok"])}

    def log(line: str) -> None:
        store.log(jid, line)

    point = resume_point(store, extra)
    service, training = _clients(spec, log, resume=point[1] if point else None)
    tokenizer = None if tml_model(spec.base_model) else training.get_tokenizer()
    usage = {"prefill": 0, "sample": 0, "train": 0}
    rendered: list[tuple[list[int], list[float], float, Any]] = []
    for row in read_examples(spec.data):
        rendered += [(full, mask, float(row["advantage"]), row.get("group"))
                     for full, mask in token_rows(row["messages"], tokenizer, spec, log)]
    if not rendered:
        store.update(jid, state="failed", error="no attempt rendered to trainable tokens: nothing to learn from")
        return
    sampler = service.create_sampling_client(model_path=extra["sampler"]).result() if extra.get("sampler") else \
        service.create_sampling_client(base_model=spec.base_model).result()
    futures = [sampler.compute_logprobs(tinker.ModelInput.from_ints(full)) for full, _, _, _ in rendered]
    lps = [[float(v) if v is not None else 0.0 for v in list(f.result())[1:]] for f in futures]
    lrs = [float(v) for v in extra.get("lrs") or [spec.learning_rate]]
    chunks = round_updates([g for *_, g in rendered], len(lrs))
    loss = 0.0
    for n, (idx, lr) in enumerate(zip(chunks, lrs), 1):
        if store.cancel_requested(jid):
            store.update(jid, state="cancelled", cost_usd=usd(usage, prices), usage=dict(usage),
                         detail=f"cancelled after {n - 1} of {len(chunks)} updates")
            return
        part = [rendered[i] for i in idx]
        data = []
        for (full, _, _, _), w, lp in zip(part, token_mean(part), [lps[i] for i in idx]):
            usage["prefill"] += len(full)
            usage["train"] += len(full)
            data.append(tinker.Datum(model_input=tinker.ModelInput.from_ints(full[:-1]), loss_fn_inputs={
                "target_tokens": full[1:], "logprobs": lp, "advantages": w}))
        fwd = training.forward_backward(data, "importance_sampling")
        opt = training.optim_step(tinker.AdamParams(learning_rate=lr, **ADAM))
        loss += float(fwd.result().metrics.get("loss:sum") or 0.0)
        opt.result()
        log(f"update {n}/{len(chunks)}: learning rate {lr:.2g}, {len(part)} windows")
        store.update(jid, progress=round(n / len(chunks), 4), loss=loss, cost_usd=usd(usage, prices),
                     usage=dict(usage))
    StateSaves(store, jid, training, extra, service).save((point[0] if point else 0) + len(chunks))
    _finish(store, jid, training, usd(usage, prices),
            f"done: one RL update from {len({g for *_, g in rendered})} tasks' attempts, {len(chunks)} small "
            f"updates, ~${usd(usage, prices)} (estimate; Tinker billing is authoritative)", usage=dict(usage),
            loss=loss, summary={"updates": len(chunks), "lrs": lrs, "windows": len(rendered)})
