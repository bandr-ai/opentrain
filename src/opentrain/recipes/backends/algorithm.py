"""The sampling recipes, written once for every policy: rejection sampling, on-policy distillation, RL.

The math lives here and nowhere else. What differs between where a model trains (vLLM + PEFT on one
GPU in ``gpu_train``, Tinker's hosted clients, a test's fake) is only the policy: the model being
trained, its sampler, and its optimizer. A policy offers these operations:

* ``sample(prompts, n, temperature, max_new) -> [[completion ids] * n] * len(prompts)``: completions
  from the current weights (end-of-turn token included when the model stopped).
* ``decode(ids) -> str``.
* optional ``finished(ids) -> bool``: the completion ended on an end-of-turn token. A sample that used all
  ``max_new`` tokens and did not is cut off, and scores 0 (``grade_groups``); without it, using the whole
  budget counts as cut off.
* ``step(seqs, advantages) -> loss``: one optimizer step on ``-sum(adv * logprob) / tokens`` over
  ``seqs = [(prompt ids, completion ids)]``; ``advantages[i]`` is a number (the whole completion) or a
  per-token list. Afterwards ``sample`` follows the new weights.
* ``set_lr(lr)``, ``stop() -> bool`` (asked before each step: the person asked it to stop or a cancel came).
* ``token_logprobs(seqs, teacher=False) -> [[float]]``: per-token logprobs of each completion under the
  policy, or under the teacher once ``load_teacher(id)`` loaded one; ``drop_teacher()`` frees it.
  On-policy distillation only. ``load_teacher`` refuses a teacher that tokenizes differently.
* attributes ``s`` (the method's settings: ``settings(spec)``) and ``spec``.

This file is shipped to the GPU as it stands, next to ``gpu_train.py`` and ``defaults.py`` (its settings):
standard library only.

The methods:

* ``rejection`` (rejection-sampling fine-tuning, a.k.a. RFT / STaR): each round, sample ``k`` answers
  per prompt from the current model, grade them, keep the correct ones (at most ``keep`` distinct per
  prompt) and fine-tune on those. The model learns from its own correct reasoning, not a reference's.
* ``opd`` (on-policy distillation): the student samples, a frozen teacher of the same tokenizer
  scores every sampled token, and the student is pushed toward the teacher on its own outputs:
  per-token advantage ``teacher_logprob - student_logprob`` (sampled reverse KL), as in
  Agarwal et al. 2024 (GKD) and Thinking Machines' "On-Policy Distillation" (2025).
* ``rl`` (GRPO): per prompt a group of ``k`` samples, reward from the grader, advantage = reward minus
  the group mean (no std division, Dr. GRPO, Liu et al. 2025), token-mean loss (DAPO, Yu et al. 2025),
  one optimizer step per batch, so the update is on-policy and needs no ratio clipping.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Any

try:  # the package, or ``defaults.py`` shipped as a loose file next to this one on a GPU
    from opentrain.recipes import defaults as _defaults
except ImportError:
    import defaults as _defaults

METHODS = ("sft", "rejection", "opd", "rl")
SAMPLING = ("rejection", "opd", "rl")
"""The methods this file runs; ``sft`` stays with each policy, which knows its own data formats."""

# Defaults per method, from ``recipes/defaults.py`` (the one place they are written); spec["extra"] overrides
# any of them.
DEFAULTS: dict[str, dict[str, Any]] = {"sft": {}, **{m: dict(v) for m, v in _defaults.SAMPLING.items()}}
ADAM: dict[str, float] = dict(_defaults.ADAM)
"""Adam's betas and gradient clip for the sampling methods (``recipes/defaults.py``)."""


def settings(spec: dict[str, Any]) -> dict[str, Any]:
    return {**DEFAULTS[spec.get("method", "sft")], **(spec.get("extra") or {})}


THINK_END = "</think>"


def final_answer(text: str) -> str:
    """The answer after a reasoning block, which is what a grader should read."""
    return text.rsplit(THINK_END, 1)[-1].strip() if THINK_END in text else text


def cosine(step: int, total: int, lr: float, warmup: float = 0.05) -> float:
    w = max(1, int(total * warmup))
    if step < w:
        return lr * (step + 1) / w
    return lr * 0.5 * (1 + math.cos(math.pi * (step - w) / max(1, total - w)))


def shaped(score: float, tokens: int, s: dict[str, Any]) -> float:
    """The RL reward with ``length_penalty``: a correct answer is worth less the longer it runs (same accuracy,
    fewer tokens). Every loop that applies the option shapes its reward here, so they agree."""
    lp = max(0.0, min(1.0, float(s.get("length_penalty") or 0.0)))  # above 1 a correct answer would score below 0
    if not lp or score <= 0:
        return score
    return score * (1.0 - lp * min(1.0, tokens / max(1, int(s.get("max_new_tokens") or 512))))


METRICS = ("kl", "signal", "length", "solved", "kept", "round", "val_loss", "token_acc")
"""Numbers a step event may carry besides loss and reward; each is charted by name (``round`` is an x axis)."""


def metrics_of(ev: dict) -> dict:
    return {k: ev[k] for k in METRICS if isinstance(ev.get(k), (int, float))}


def emit_step(emit, t0, step, total, loss, **kw):
    emit({"event": "step", "step": step, "total": total, "loss": round(loss, 5),
          "seconds": round(time.time() - t0, 1), **kw})


def batches(items, size, rng):
    order = list(items)
    rng.shuffle(order)
    return [order[i:i + size] for i in range(0, len(order), size)]


def round_updates(groups: list[Any], updates: int | None = None) -> list[list[int]]:
    """Agent RL: the indices of one round's examples for each optimizer update. A task's attempts stay together
    (their advantages sum to zero, so each update is balanced), and the tasks are dealt over ``updates``
    updates: by default one per task, so a round is several small steps, not one big one."""
    order = list(dict.fromkeys(groups))
    n = max(1, min(len(order), int(updates or len(order))))
    slot = {g: i % n for i, g in enumerate(order)}
    out: list[list[int]] = [[] for _ in range(n)]
    for i, g in enumerate(groups):
        out[slot[g]].append(i)
    return [u for u in out if u]


def update_lrs(updates: int, lr: float, warmup: int | None = None, fresh: bool = True) -> list[float]:
    """The learning rate of each of an RL update's ``updates`` small steps: from a fresh optimizer (Adam has no
    estimate of the gradient's scale yet, so its first steps are its largest) a linear ramp over ``warmup``
    steps (default all of them, so the first is never a full step), then ``lr``; going on from a carried
    optimizer, ``lr`` throughout unless ``warmup`` says otherwise."""
    w = (updates if fresh else 0) if warmup is None else max(0, int(warmup))
    return [round(lr * min(1.0, (i + 1) / (w + 1)), 12) if i < w else lr for i in range(updates)]


def cut_off(pol, ids, max_new: int | None) -> bool:
    """A sample that used all ``max_new`` tokens without ending on its own: unfinished. A policy that can tell
    (``finished(ids)``: ended on an end-of-turn token) says so; otherwise using the whole budget counts as cut."""
    if not max_new or len(ids) < max_new:
        return False
    done = getattr(pol, "finished", None)
    return not (done and done(ids))


def grade_groups(pol, batch, groups, grade, max_new: int | None = None):
    """``([[(ids, answer, score)] per prompt], samples cut off)``. A cut-off sample scores 0 ungraded: its
    "answer" is half its reasoning, which a lenient check can pass, teaching the model to ramble."""
    out, cut = [], 0
    for x, group in zip(batch, groups):
        scored = []
        for c in group:
            a, unfinished = pol.decode(c), cut_off(pol, c, max_new)
            cut += unfinished
            scored.append((c, a, 0.0 if unfinished else float(grade(x["text"], final_answer(a), x["reference"]))))
        out.append(scored)
    return out, cut


def cut_note(cut: int, sampled: int, max_new: int) -> str:
    """The share of samples cut off at ``max_new_tokens``, in words, or "" when none were."""
    if not cut:
        return ""
    rate = cut / max(1, sampled)
    return (f"{rate:.0%} of answers were cut off at max_new_tokens ({max_new}) before they finished and scored 0"
            + (": raise max_new_tokens" if rate >= 0.1 else ""))


def run(method: str, pol, items: list[dict[str, Any]], emit: Callable[[dict], None],
        grade: Callable[[str, str, str], float] | None, rng, t0: float, start: int = 0) -> dict[str, Any]:
    """Run one sampling method. ``items`` are ``{"p": prompt ids, "text", "reference"}``. ``start``: the
    optimizer steps a resumed run already took, so it goes on at that step of the same schedule (the learning
    rate where it was, not back at its peak) and does not take them again."""
    fn = {"rejection": rejection, "opd": opd, "rl": rl}[method]
    return fn(pol, items, pol.s, emit, grade, rng, t0, start=start)


def rejection(pol, items, s, emit, grade, rng, t0, start: int = 0):
    rounds, k, keep, max_new = int(s["rounds"]), int(s["samples"]), int(s["keep"]), int(s["max_new_tokens"])
    bs, lr = int(pol.spec["batch_size"]), float(pol.spec["learning_rate"])
    step, history = start, []
    est_total = rounds * math.ceil(len(items) * min(k, keep) / bs)
    # a resumed run skips the rounds its save says were finished (``rounds_done``, kept with the step); a round
    # cut off mid-way is sampled again
    first = int(getattr(pol, "rounds_done", 0) or 0) if start else 0
    for rnd in range(first, rounds):
        if pol.stop():
            break
        kept, solved, rewards, lengths, cut = [], 0, [], [], 0
        for chunk in [items[i:i + 64] for i in range(0, len(items), 64)]:
            groups = pol.sample([x["p"] for x in chunk], k, float(s["temperature"]), max_new)
            graded_groups, chunk_cut = grade_groups(pol, chunk, groups, grade, max_new)
            cut += chunk_cut
            for x, graded in zip(chunk, graded_groups):
                rewards += [g for _, _, g in graded]
                seen, good = set(), []
                for c, a, g in graded:
                    if g >= 1.0 and a.strip() not in seen:
                        seen.add(a.strip())
                        good.append(c)
                solved += bool(good)
                lengths += [len(c) for c in good]
                if s.get("prefer") == "shortest":  # same answer, less reasoning: keep the shortest correct ones
                    good.sort(key=len)
                kept += [(x["p"], c) for c in good[:keep]]
        rate = sum(rewards) / max(1, len(rewards))
        history.append({"round": rnd + 1, "sample_accuracy": round(rate, 4), "prompts_solved": solved,
                        "kept": len(kept), "cut_off": round(cut / max(1, len(rewards)), 4),
                        "correct_tokens_mean": round(sum(lengths) / len(lengths), 1) if lengths else None})
        emit({"event": "log", "note": f"round {rnd + 1}: {rate:.1%} of samples correct, {solved}/{len(items)} "
                                      f"prompts solved, training on {len(kept)} answers"
                                      + (f"; {cut_note(cut, len(rewards), max_new)}" if cut else ""),
              "seconds": round(time.time() - t0, 1)})
        if not kept:
            pol.rounds_done = rnd + 1
            continue
        rng.shuffle(kept)
        chunks = [kept[i:i + bs] for i in range(0, len(kept), bs)]
        for b in chunks:
            pol.set_lr(cosine(min(step, est_total - 1), est_total, lr))
            loss = pol.step(b, [1.0] * len(b))
            step += 1
            emit_step(emit, t0, step, max(est_total, step), loss, reward=round(rate, 4),
                      solved=round(solved / max(1, len(items)), 4), kept=len(kept), round=rnd + 1)
        pol.rounds_done = rnd + 1
    if not step:
        raise RuntimeError("no sampled answer was correct in any round: the base model cannot solve these prompts "
                           "yet; train with sft (or opd) first")
    return {"method": "rejection", "steps": step, "rounds": history}


def rl(pol, items, s, emit, grade, rng, t0, start: int = 0):
    steps, n, k, max_new = int(s["steps"]), int(s["prompts_per_step"]), int(s["samples"]), int(s["max_new_tokens"])
    lr = float(pol.spec["learning_rate"])
    pool: list = []
    rewards_seen, cuts = [], []
    for step in range(start, steps):
        if pol.stop():
            break
        if len(pool) < n:
            pool += batches(items, len(items), rng)[0]
        batch, pool = pool[:n], pool[n:]
        groups = pol.sample([x["p"] for x in batch], k, float(s["temperature"]), max_new)
        seqs, advs, rs, live = [], [], [], 0
        lens = [len(c) for g in groups for c in g if c]
        graded_groups, cut = grade_groups(pol, batch, groups, grade, max_new)
        for x, graded in zip(batch, graded_groups):
            graded = [(c, a, shaped(g, len(c), s)) for c, a, g in graded]
            r = [g for _, _, g in graded]
            rs += r
            mean = sum(r) / len(r)
            if max(r) - min(r) < 1e-6:
                continue  # every sample scored the same: no signal in this group
            live += 1
            for (c, _, g) in graded:
                if c:
                    seqs.append((x["p"], c))
                    advs.append(g - mean)
        reward = sum(rs) / max(1, len(rs))
        rewards_seen.append(reward)
        pol.set_lr(cosine(step, steps, lr, warmup=0.0))
        loss = pol.step(seqs, advs) if seqs else 0.0
        cut_rate = cut / max(1, len(rs))
        cuts.append(cut_rate)
        emit_step(emit, t0, step + 1, steps, loss, reward=round(reward, 4), cut_off=round(cut_rate, 4),
                  signal=round(live / max(1, len(batch)), 4),
                  **({"length": round(sum(lens) / len(lens), 1)} if lens else {}),
                  note=f"{len(seqs)} samples with signal" + (f"; {cut_note(cut, len(rs), max_new)}" if cut else ""))
    return {"method": "rl", "steps": start + len(rewards_seen),
            **({"reward_first": rewards_seen[0], "reward_last": rewards_seen[-1],
                "cut_off": round(sum(cuts) / len(cuts), 4)} if rewards_seen else {})}


def opd(pol, items, s, emit, grade, rng, t0, start: int = 0):
    teacher_id = s.get("teacher")
    if not teacher_id:
        raise ValueError("opd needs a teacher model (extra.teacher), of the same tokenizer as the student")
    pol.load_teacher(teacher_id)
    emit({"event": "log", "note": f"teacher {teacher_id} loaded", "seconds": round(time.time() - t0, 1)})
    steps, n, k, max_new = int(s["steps"]), int(s["prompts_per_step"]), int(s["samples"]), int(s["max_new_tokens"])
    lr = float(pol.spec["learning_rate"])
    pool: list = []
    try:
        for step in range(start, steps):
            if pol.stop():
                break
            if len(pool) < n:
                pool += batches(items, len(items), rng)[0]
            batch, pool = pool[:n], pool[n:]
            groups = pol.sample([x["p"] for x in batch], k, float(s["temperature"]), max_new)
            seqs = [(x["p"], c) for x, g in zip(batch, groups) for c in g if c]
            t_lp = pol.token_logprobs(seqs, teacher=True)
            s_lp = pol.token_logprobs(seqs)
            advs = [[t - st for t, st in zip(tl, sl)] for tl, sl in zip(t_lp, s_lp)]
            kl = sum(st - t for tl, sl in zip(t_lp, s_lp) for t, st in zip(tl, sl)) / max(1, sum(len(c) for _, c in seqs))
            rs = ([g for graded in grade_groups(pol, batch, groups, grade, max_new)[0] for _, _, g in graded]
                  if grade is not None else [])
            pol.set_lr(cosine(step, steps, lr, warmup=0.0))
            loss = pol.step(seqs, advs)
            extra = {"reward": round(sum(rs) / len(rs), 4)} if rs else {}
            emit_step(emit, t0, step + 1, steps, loss, kl=round(kl, 5), **extra)
    finally:
        pol.drop_teacher()
    return {"method": "opd", "steps": steps, "teacher": teacher_id}
