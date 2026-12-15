"""The detached River training worker: ``python -m opentrain.recipes.backends.river_worker <job.json>``.

One River session holds one LoRA model for the whole job. SFT trains on conversations rendered by River's own
renderer for the model family (``run_sft``). Rejection sampling, on-policy distillation and RL run the shared
recipes (``algorithm``) on ``RiverPolicy``: ``Model.sample`` samples the current in-memory weights (no sampler
to save between steps), ``forward_backward`` + ``optim_step`` take each step. Calls are River's sync form,
which blocks until the server has the result. See ``opentrain.recipes.backends.river`` for the doc links.
"""

from __future__ import annotations

import math
import os
import random
import sys
import time
from contextlib import closing
from typing import Any

from opentrain.recipes.backends import JobStore, spec_from_dict, worker_main
from opentrain.recipes.backends.river import CONSOLE, KEY_ENV
from opentrain.recipes.backends.tinker import read_examples
from opentrain.recipes.backends.tinker_worker import PROBE, loop_items

ADAM = {"beta1": 0.9, "beta2": 0.99, "grad_clip_norm": 1.0}
"""Adam as the GPU loop and Tinker loop run it for RL, OPD and rejection sampling."""


def lora_config(river: Any, spec) -> Any:
    """River's switches for ``extra.lora_target``: "attention" trains the attention projections only; otherwise
    River's default (attention and MLP)."""
    if spec.extra.get("lora_target") == "attention":
        return river.LoraConfig(rank=spec.lora_rank, train_attn=True, train_mlp=False, train_unembed=False)
    return river.LoraConfig(rank=spec.lora_rank)


def river_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """OpenAI chat messages in River's ``Message`` shape (it takes OpenAI tool calls as they are)."""
    out = []
    for m in messages:
        msg: dict[str, Any] = {"role": m["role"], "content": m.get("content") or ""}
        for k in ("tool_calls", "tool_call_id", "name", "reasoning_content"):
            if m.get(k):
                msg[k] = m[k]
        out.append(msg)
    return out


def tool_specs(row: dict[str, Any]) -> list[dict[str, Any]] | None:
    specs = []
    for t in row.get("tools") or []:
        fn = t.get("function", t)
        specs.append({"name": fn["name"], "description": fn.get("description", ""),
                      "parameters": fn.get("parameters", {"type": "object", "properties": {}})})
    return specs or None


def open_model(spec, jid: str, log):
    """A River client, session and LoRA model for this job, and the renderer for the model family. The caller
    closes the session and client (``with`` on the two context managers returned)."""
    import river_client as river
    from river_client.renderers import get_renderer

    client = river.Client(api_key=os.environ[KEY_ENV])
    session_cm = client.session(project="opentrain", job=jid)
    session = session_cm.__enter__()
    renderer = get_renderer(spec.base_model)
    model = session.create_model(base_model=spec.base_model, lora=lora_config(river, spec),
                                 tokenizer=renderer.tokenizer)
    log(f"River model ready: {spec.base_model}, LoRA rank {spec.lora_rank}"
        + (" (attention layers only)" if spec.extra.get("lora_target") == "attention" else "")
        + f"; run {getattr(model, 'training_run_id', '?')} ({CONSOLE})")
    return client, session_cm, session, model, renderer


def run(store: JobStore, job: dict[str, Any]) -> None:
    spec = spec_from_dict(job["spec"])
    jid = job["job_id"]

    def log(line: str) -> None:
        store.log(jid, line)

    client, session_cm, session, model, renderer = open_model(spec, jid, log)
    with closing(client):
        try:
            if spec.method == "sft":
                run_sft(store, job, model, renderer)
            else:
                run_loop(store, job, session, model, renderer)
        finally:
            session_cm.__exit__(*sys.exc_info())


def _finish(store: JobStore, jid: str, model: Any, cost: float, detail: str, **fields: Any) -> None:
    """Save the adapter for inference (the checkpoint River serves) and close the job."""
    saved = model.save_weights(jid, mode="inference")
    store.log(jid, f"inference weights saved: {saved.path} (served at the OpenAI-compatible API as that model; "
                   f"the PEFT files come from {CONSOLE}, Checkpoints, Download HF export script)")
    store.update(jid, state="succeeded", progress=1.0, checkpoint=saved.path, cost_usd=cost, detail=detail, **fields)


def sft_datums(rows: list[dict[str, Any]], renderer: Any, max_tokens: int, log) -> list[dict[str, Any]]:
    """``cross_entropy`` datums from River's renderer: every assistant turn trained, weights pre-shifted and
    normalised per example (as River's SFT guide builds them)."""
    from river_client.renderers import TrainOnWhat

    out, dropped = [], 0
    for row in rows:
        ex = renderer.build_training_example(river_messages(row["messages"]), train_on=TrainOnWhat.ALL_ASSISTANT,
                                             max_length=max_tokens, tools=tool_specs(row))
        d = ex.to_dict()
        if not any(float(w) for w in d["weights"]):
            dropped += 1
            continue
        out.append(d)
    if dropped:
        log(f"left out {dropped} example(s) whose answers start after max_tokens ({max_tokens})")
    if not out:
        raise RuntimeError(f"every example's answers start after max_tokens ({max_tokens}): raise max_tokens or "
                           "shorten the examples")
    return out


def _length(d: dict[str, Any]) -> int:
    return len(d.get("input_ids") or d.get("model_input") or [])


def run_sft(store: JobStore, job: dict[str, Any], model: Any, renderer: Any) -> None:
    jid = job["job_id"]
    spec = spec_from_dict(job["spec"])
    price = float(job["usd_per_mtok"])

    def log(line: str) -> None:
        store.log(jid, line)

    datums = sft_datums(read_examples(spec.data), renderer, spec.max_tokens, log)
    log(f"{len(datums)} examples, {sum(_length(d) for d in datums)} tokens per epoch")
    rng = random.Random(spec.extra.get("seed", 0))
    steps_per_epoch = math.ceil(len(datums) / spec.batch_size)
    total = steps_per_epoch * spec.epochs
    tokens_done, step = 0, 0
    for epoch in range(spec.epochs):
        order = list(datums)
        rng.shuffle(order)
        for b in range(steps_per_epoch):
            if store.cancel_requested(jid):
                cost = round(tokens_done * price / 1e6, 4)
                log(f"cancelled at step {step}/{total}")
                store.update(jid, state="cancelled", cost_usd=cost,
                             detail=f"cancelled at step {step}/{total}; ~${cost} accrued (estimate)")
                return
            batch = order[b * spec.batch_size:(b + 1) * spec.batch_size]
            result = model.forward_backward(batch, loss_fn="cross_entropy")
            model.optim_step(lr=spec.learning_rate)
            step += 1
            tokens_done += sum(_length(d) for d in batch)
            cost = round(tokens_done * price / 1e6, 4)
            loss = (result.metrics or {}).get("loss")
            log(f"epoch {epoch + 1} step {step}/{total} loss={loss} tokens={tokens_done} ~${cost}")
            store.update(jid, progress=round(step / total, 4), cost_usd=cost, tokens=tokens_done, loss=loss,
                         detail=f"step {step}/{total}; ~${cost} from {tokens_done} tokens x ${price}/Mtok "
                                "(estimate; River billing is authoritative)")
    cost = round(tokens_done * price / 1e6, 4)
    _finish(store, jid, model, cost, f"done: {total} steps, {tokens_done} tokens, ~${cost} (estimate; River billing "
                                     "is authoritative)")


# ---------------------------------------------------------------- rejection sampling, OPD and RL


class RiverPrompter:
    """Prompts, stop strings and decoding from River's renderer for the model family: the model is sampled
    the way River trains and serves it. Same interface as ``tinker_worker.Prompter``."""

    kind = "river"

    def __init__(self, renderer: Any):
        self.renderer, self.tokenizer = renderer, renderer.tokenizer

    def prompt(self, messages: list[dict[str, Any]]) -> list[int]:
        text = self.renderer.build_prompt_str(river_messages(messages))
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def stop(self) -> list[str]:
        return list(self.renderer.get_stop_strings())

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=True)

    def probe(self) -> list[int]:
        return list(self.tokenizer.encode(PROBE, add_special_tokens=False))


class RiverPolicy:
    """The policy operations ``algorithm`` runs on, on one River model.

    * ``sample``: ``Model.sample`` on the current in-memory weights; each token's logprob is kept for the step.
    * ``step``: an advantage of 1 on every completion is supervised learning on those tokens (rejection
      sampling): ``cross_entropy`` with each completion token weighted ``1 / tokens``. Otherwise (RL, OPD)
      ``importance_sampling`` with the sampler's logprobs as ``old_logprobs`` and the per-token advantages
      divided by the batch's completion tokens: the GPU loop's ``-sum(adv * logprob) / tokens``. River's
      per-token fields are pre-shift (position ``i`` scores token ``i+1``), so a completion starting at
      ``len(prompt)`` sits at ``len(prompt) - 1``. Then Adam (betas 0.9, 0.99, clipped at norm 1).
    * ``token_logprobs``: the sampler's own for the student; the teacher's from a prompt-logprob request on
      its base model.
    """

    def __init__(self, session: Any, model: Any, spec, prompter: RiverPrompter, stop: Any, log: Any):
        from opentrain.recipes.backends.algorithm import settings

        self.session, self.model, self.prompter, self.log = session, model, prompter, log
        self.stop = stop  # () -> bool: the recipes end at the next step once the job is cancelled
        self.s = settings({"method": spec.method, "extra": spec.extra})
        self.spec = {"learning_rate": spec.learning_rate, "batch_size": spec.batch_size, "base_model": spec.base_model}
        self.lr = spec.learning_rate
        self.usage = {"prefill": 0, "sample": 0, "train": 0, "teacher_prefill": 0}
        self.teacher_id: str | None = None
        self._lp: dict[tuple, list[float]] = {}

    def sample(self, prompts: list[list[int]], n: int, temperature: float, max_new: int) -> list[list[list[int]]]:
        res = self.model.sample(prompt_token_ids=[list(p) for p in prompts], num_samples=n, max_tokens=max_new,
                                temperature=temperature, stop=self.prompter.stop())
        out = []
        for p, group in zip(prompts, res):
            got = []
            for smp in group:
                c = list(smp.tokens)
                self._lp[(tuple(p), tuple(c))] = [float(v) for v in (smp.logprobs or [0.0] * len(c))][:len(c)]
                self.usage["sample"] += len(c)
                got.append(c)
            self.usage["prefill"] += len(p)
            out.append(got)
        return out

    def decode(self, ids: list[int]) -> str:
        return self.prompter.decode(ids)

    def token_logprobs(self, seqs: list[tuple[list[int], list[int]]], teacher: bool = False) -> list[list[float]]:
        if not teacher and all((tuple(p), tuple(c)) in self._lp for p, c in seqs):
            return [self._lp[(tuple(p), tuple(c))] for p, c in seqs]
        ids = [list(p) + list(c) for p, c in seqs]
        if teacher:
            res = self.session.sample(base_model=self.teacher_id, prompt_token_ids=ids, max_tokens=1,
                                      return_prompt_logprobs=True)
        else:
            res = self.model.sample(prompt_token_ids=ids, max_tokens=1, return_prompt_logprobs=True)
        out = []
        for (p, c), group in zip(seqs, res):
            lps = list(group[0].prompt_logprobs or [])[-len(c):] if c else []  # aligned from the end
            out.append([float(v) if v is not None else 0.0 for v in lps])
            self.usage["teacher_prefill" if teacher else "prefill"] += len(p) + len(c)
        return out

    def load_teacher(self, teacher_id: str) -> None:
        from river_client.renderers import get_renderer

        theirs = list(get_renderer(teacher_id).tokenizer.encode(PROBE, add_special_tokens=False))
        if theirs != self.prompter.probe():
            raise ValueError(f"teacher {teacher_id} tokenizes differently from {self.spec['base_model']}; "
                             "on-policy distillation needs a teacher of the same family")
        self.teacher_id = teacher_id

    def drop_teacher(self) -> None:
        self.teacher_id = None

    def set_lr(self, lr: float) -> None:
        self.lr = lr

    def step(self, seqs: list[tuple[list[int], list[int]]], advantages: list[Any]) -> float:
        seqs = [(list(p), list(c)) for p, c in seqs if c]
        tokens = sum(len(c) for _, c in seqs) or 1
        supervised = all(not isinstance(a, list) and a == 1.0 for a in advantages)
        data = []
        for (p, c), adv in zip(seqs, advantages):
            full = p + c
            pad, tail = [0.0] * (len(p) - 1), [0.0]  # pre-shift: completion token j is predicted at j - 1
            if supervised:
                data.append({"input_ids": full, "weights": pad + [1.0 / tokens] * len(c) + tail})
            else:
                per = adv if isinstance(adv, list) else [adv] * len(c)
                lp = self._lp.get((tuple(p), tuple(c))) or self.token_logprobs([(p, c)])[0]
                data.append({"input_ids": full, "old_logprobs": pad + list(lp) + tail,
                             "advantages": pad + [float(a) / tokens for a in per] + tail})
            self.usage["train"] += len(full)
        result = self.model.forward_backward(data, loss_fn="cross_entropy" if supervised else "importance_sampling")
        self.model.optim_step(lr=self.lr, **ADAM)
        self._lp.clear()
        return float((result.metrics or {}).get("loss") or 0.0)


def run_loop(store: JobStore, job: dict[str, Any], session: Any, model: Any, renderer: Any) -> None:
    """Rejection sampling, on-policy distillation or RL on River, through ``algorithm``."""
    from opentrain.recipes.backends import algorithm
    from opentrain.recipes.backends.gpu_train import grader_fn

    jid = job["job_id"]
    spec = spec_from_dict(job["spec"])
    prices = job.get("prices") or {"train": float(job["usd_per_mtok"])}

    def log(line: str) -> None:
        store.log(jid, line)

    grade = grader_fn(spec.extra.get("grader"), inprocess=False)
    if grade is None and spec.method in ("rejection", "rl"):
        raise RuntimeError(f"{spec.method} needs a grader that runs in the loop (exact, contains, regex, json, number, "
                           "python)")
    prompter = RiverPrompter(renderer)
    items = loop_items(read_examples(spec.data), prompter, spec.method)
    log(f"{len(items)} prompts; {spec.method}")
    pol = RiverPolicy(session, model, spec, prompter, lambda: store.cancel_requested(jid), log)

    def cost() -> float:
        u = pol.usage
        return round(sum(u[k] * prices.get(k, 0.0) for k in u) / 1e6, 4)

    from opentrain.recipes.backends.algorithm import metrics_of

    def emit(ev: dict[str, Any]) -> None:
        if ev["event"] == "log":
            log(ev["note"])
            return
        if ev["event"] != "step":
            return
        extra = {k: ev[k] for k in ("reward", "kl") if k in ev}
        log(f"step {ev['step']}/{ev['total']} loss={ev['loss']}"
            + "".join(f" {k}={v}" for k, v in extra.items()) + f" ~${cost()}")
        store.update(jid, progress=round(ev["step"] / max(1, ev["total"]), 4), loss=ev["loss"], cost_usd=cost(),
                     usage=dict(pol.usage), **({"reward": ev["reward"]} if "reward" in ev else {}),
                     metrics=metrics_of(ev),
                     detail=f"step {ev['step']}/{ev['total']}"
                            + (f" · reward {ev['reward']:.0%}" if "reward" in ev else "")
                            + f" · ~${cost()} (estimate; River billing is authoritative)")

    rng = random.Random(int(pol.s.get("seed", 0)))
    try:
        summary = algorithm.run(spec.method, pol, items, emit, grade, rng, time.time())
    except RuntimeError:
        store.update(jid, cost_usd=cost(), usage=dict(pol.usage))  # the sampling was paid for
        raise
    if store.cancel_requested(jid):
        log("cancelled")
        store.update(jid, state="cancelled", cost_usd=cost(), usage=dict(pol.usage),
                     detail=f"cancelled; ~${cost()} accrued (estimate)")
        return
    _finish(store, jid, model, cost(), f"done: {spec.method}, {summary.get('steps')} steps, ~${cost()} (estimate; "
                                       "River billing is authoritative)", usage=dict(pol.usage),
            summary={k: v for k, v in summary.items() if k != "method"})


if __name__ == "__main__":
    raise SystemExit(worker_main(sys.argv[1:], run))
