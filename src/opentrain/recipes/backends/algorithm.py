"""The sampling recipes, written once for every policy: rejection sampling, on-policy distillation, RL.

The math lives here and nowhere else. What differs between where a model trains (vLLM + PEFT on one
GPU in ``gpu_train``, Tinker's hosted clients, a test's fake) is only the policy: the model being
trained, its sampler, and its optimizer. A policy offers these operations:

* ``sample(prompts, n, temperature, max_new) -> [[completion ids] * n] * len(prompts)``: completions
  from the current weights (end-of-turn token included when the model stopped).
* ``decode(ids) -> str``.
* ``step(seqs, advantages) -> loss``: one optimizer step on ``-sum(adv * logprob) / tokens`` over
  ``seqs = [(prompt ids, completion ids)]``; ``advantages[i]`` is a number (the whole completion) or a
  per-token list. Afterwards ``sample`` follows the new weights.
* ``set_lr(lr)``, ``stop() -> bool`` (asked before each step: the budget ran out or a cancel came).
* ``token_logprobs(seqs, teacher=False) -> [[float]]``: per-token logprobs of each completion under the
  policy, or under the teacher once ``load_teacher(id)`` loaded one; ``drop_teacher()`` frees it.
  On-policy distillation only. ``load_teacher`` refuses a teacher that tokenizes differently.
* attributes ``s`` (the method's settings: ``settings(spec)``) and ``spec``.

This file is shipped to the GPU as it stands, next to ``gpu_train.py``: standard library only.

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

import json
import math
import time
from collections.abc import Callable
from typing import Any

METHODS = ("sft", "rejection", "opd", "rl")
SAMPLING = ("rejection", "opd", "rl")
"""The methods this file runs; ``sft`` stays with each policy, which knows its own data formats."""

# Defaults per method; spec["extra"] overrides any of them.
DEFAULTS: dict[str, dict[str, Any]] = {
    "sft": {},
    "rejection": {"rounds": 2, "samples": 8, "keep": 2, "temperature": 1.0, "max_new_tokens": 512},
    "opd": {"steps": 40, "prompts_per_step": 16, "samples": 2, "temperature": 1.0, "max_new_tokens": 512},
    "rl": {"steps": 40, "prompts_per_step": 16, "samples": 8, "temperature": 1.0, "max_new_tokens": 512},
}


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


def emit_step(emit, t0, step, total, loss, **kw):
    emit({"event": "step", "step": step, "total": total, "loss": round(loss, 5),
          "seconds": round(time.time() - t0, 1), **kw})


def batches(items, size, rng):
    order = list(items)
    rng.shuffle(order)
    return [order[i:i + size] for i in range(0, len(order), size)]


def grade_groups(pol, batch, groups, grade):
    """Decoded answers and their scores, per prompt."""
    out = []
    for x, group in zip(batch, groups):
        answers = [pol.decode(c) for c in group]
        out.append([(c, a, float(grade(x["text"], final_answer(a), x["reference"]))) for c, a in zip(group, answers)])
    return out


def run(method: str, pol, items: list[dict[str, Any]], emit: Callable[[dict], None],
        grade: Callable[[str, str, str], float] | None, rng, t0: float) -> dict[str, Any]:
    """Run one sampling method. ``items`` are ``{"p": prompt ids, "text", "reference"}``."""
    fn = {"rejection": rejection, "opd": opd, "rl": rl}[method]
    return fn(pol, items, pol.s, emit, grade, rng, t0)


def rejection(pol, items, s, emit, grade, rng, t0):
    rounds, k, keep = int(s["rounds"]), int(s["samples"]), int(s["keep"])
    bs, lr = int(pol.spec["batch_size"]), float(pol.spec["learning_rate"])
    step, history = 0, []
    est_total = rounds * math.ceil(len(items) * min(k, keep) / bs)
    for rnd in range(rounds):
        if pol.stop():
            break
        kept, solved, rewards, lengths = [], 0, [], []
        for chunk in [items[i:i + 64] for i in range(0, len(items), 64)]:
            groups = pol.sample([x["p"] for x in chunk], k, float(s["temperature"]), int(s["max_new_tokens"]))
            for x, graded in zip(chunk, grade_groups(pol, chunk, groups, grade)):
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
                        "kept": len(kept),
                        "correct_tokens_mean": round(sum(lengths) / len(lengths), 1) if lengths else None})
        emit({"event": "log", "note": f"round {rnd + 1}: {rate:.1%} of samples correct, {solved}/{len(items)} "
                                      f"prompts solved, training on {len(kept)} answers",
              "seconds": round(time.time() - t0, 1)})
        if not kept:
            continue
        rng.shuffle(kept)
        chunks = [kept[i:i + bs] for i in range(0, len(kept), bs)]
        for b in chunks:
            pol.set_lr(cosine(min(step, est_total - 1), est_total, lr))
            loss = pol.step(b, [1.0] * len(b))
            step += 1
            emit_step(emit, t0, step, max(est_total, step), loss, reward=round(rate, 4))
    if not step:
        raise RuntimeError("no sampled answer was correct in any round: the base model cannot solve these prompts "
                           "yet; train with sft (or opd) first")
    return {"method": "rejection", "steps": step, "rounds": history}


def stage_of(x: dict[str, Any]) -> str | None:
    """An item's stage: its own ``stage``, else the ``stage`` in its JSON reference (``data.pieces`` rows)."""
    if x.get("stage"):
        return str(x["stage"])
    try:
        ref = json.loads(x.get("reference") or "")
    except ValueError:
        return None
    return ref.get("stage") if isinstance(ref, dict) else None


def whole_of(x: dict[str, Any]) -> dict[str, Any]:
    """A ``fix`` row as a ``whole`` one: the same task and answer key, nothing given away, one episode paid at
    each milestone (``pi_env.score``)."""
    ref = json.loads(x["reference"])
    return {**x, "stage": "whole", "reference": json.dumps({**ref, "stage": "whole"})}


def schedule(stages: list, steps: int) -> list[str]:
    """``stages`` (``[[name, steps], ...]``, run in that order) as one stage name per step. When the run has
    fewer ``steps`` than the stages ask for (the budget fitted it), every stage shrinks in proportion and
    keeps at least one step, so a later stage is never dropped."""
    want = [(str(name), max(1, int(n))) for name, n in stages]
    total = sum(n for _, n in want)
    if steps < total:
        want = [(name, max(1, round(n * steps / total))) for name, n in want]
    return [name for name, n in want for _ in range(n)]


def rl(pol, items, s, emit, grade, rng, t0):
    """GRPO. ``s["stages"]`` (optional, ``[[stage, steps], ...]``): train one stage's items at a time, in order
    (localize, then fix: SWE-Ladder's order), instead of all items mixed."""
    steps, n, k = int(s["steps"]), int(s["prompts_per_step"]), int(s["samples"])
    lr = float(pol.spec["learning_rate"])
    plan = schedule(s["stages"], steps) if s.get("stages") else None
    by_stage: dict[str, list] = {}
    if plan:
        for x in items:
            by_stage.setdefault(stage_of(x) or "", []).append(x)
        if "whole" in plan and not by_stage.get("whole"):
            by_stage["whole"] = [whole_of(x) for x in by_stage.get("fix", []) if x.get("env")]
        missing = sorted({st for st in plan if not by_stage.get(st)})
        if missing:
            raise ValueError(f"no training rows for stage {', '.join(missing)} (stages in the data: "
                             f"{', '.join(sorted(k for k in by_stage if k)) or 'none'})")
        steps = len(plan)
    pools: dict[str, list] = {}
    rewards_seen = []
    for step in range(steps):
        if pol.stop():
            break
        stage = plan[step] if plan else ""
        source = by_stage[stage] if plan else items
        pool = pools.get(stage, [])
        if len(pool) < n:
            pool += batches(source, len(source), rng)[0]
        batch, pools[stage] = pool[:n], pool[n:]
        seqs, advs, rs, own = [], [], [], 0
        if any(x.get("env") for x in batch):  # repair pieces as pi episodes: several turns each, tools run
            for episodes in pol.rollouts(batch, k, s):
                r = [g for _, _, _, g in episodes]
                rs += r
                mean = sum(r) / len(r)
                if max(r) - min(r) < 1e-6:
                    continue
                for p, c, m, g in episodes:
                    if c:  # the advantage on the model's own tokens only; pi's tool results are context
                        seqs.append((p, c))
                        advs.append([(g - mean) * w for w in m])
                        own += sum(m)
            reward = sum(rs) / max(1, len(rs))
            rewards_seen.append(reward)
            pol.set_lr(cosine(step, steps, lr, warmup=0.0))
            loss = pol.step(seqs, advs, tokens=own) if seqs else 0.0
            emit_step(emit, t0, step + 1, steps, loss, reward=round(reward, 4),
                      note=f"{len(seqs)} episodes with signal", **({"stage": stage} if plan else {}))
            continue
        groups = pol.sample([x["p"] for x in batch], k, float(s["temperature"]), int(s["max_new_tokens"]))
        for x, graded in zip(batch, grade_groups(pol, batch, groups, grade)):
            graded = [(c, a, shaped(g, len(c), s)) for c, a, g in graded]
            r = [g for _, _, g in graded]
            rs += r
            mean = sum(r) / len(r)
            if max(r) - min(r) < 1e-6:
                continue  # every sample scored the same: no signal in this group
            for (c, _, g) in graded:
                if c:
                    seqs.append((x["p"], c))
                    advs.append(g - mean)
        reward = sum(rs) / max(1, len(rs))
        rewards_seen.append(reward)
        pol.set_lr(cosine(step, steps, lr, warmup=0.0))
        loss = pol.step(seqs, advs) if seqs else 0.0
        emit_step(emit, t0, step + 1, steps, loss, reward=round(reward, 4),
                  note=f"{len(seqs)} samples with signal", **({"stage": stage} if plan else {}))
    return {"method": "rl", "steps": len(rewards_seen),
            **({"stages": [[st, plan.count(st)] for st in dict.fromkeys(plan)]} if plan else {}),
            **({"reward_first": rewards_seen[0], "reward_last": rewards_seen[-1]} if rewards_seen else {})}


def opd(pol, items, s, emit, grade, rng, t0):
    teacher_id = s.get("teacher")
    if not teacher_id:
        raise ValueError("opd needs a teacher model (extra.teacher), of the same tokenizer as the student")
    pol.load_teacher(teacher_id)
    emit({"event": "log", "note": f"teacher {teacher_id} loaded", "seconds": round(time.time() - t0, 1)})
    steps, n, k = int(s["steps"]), int(s["prompts_per_step"]), int(s["samples"])
    lr = float(pol.spec["learning_rate"])
    pool: list = []
    try:
        for step in range(steps):
            if pol.stop():
                break
            if len(pool) < n:
                pool += batches(items, len(items), rng)[0]
            batch, pool = pool[:n], pool[n:]
            groups = pol.sample([x["p"] for x in batch], k, float(s["temperature"]), int(s["max_new_tokens"]))
            seqs = [(x["p"], c) for x, g in zip(batch, groups) for c in g if c]
            t_lp = pol.token_logprobs(seqs, teacher=True)
            s_lp = pol.token_logprobs(seqs)
            advs = [[t - st for t, st in zip(tl, sl)] for tl, sl in zip(t_lp, s_lp)]
            kl = sum(st - t for tl, sl in zip(t_lp, s_lp) for t, st in zip(tl, sl)) / max(1, sum(len(c) for _, c in seqs))
            rs = []
            if grade is not None:
                for x, g in zip(batch, groups):
                    rs += [float(grade(x["text"], final_answer(pol.decode(c)), x["reference"])) for c in g]
            pol.set_lr(cosine(step, steps, lr, warmup=0.0))
            loss = pol.step(seqs, advs)
            extra = {"reward": round(sum(rs) / len(rs), 4)} if rs else {}
            emit_step(emit, t0, step + 1, steps, loss, kl=round(kl, 5), **extra)
    finally:
        pol.drop_teacher()
    return {"method": "opd", "steps": steps, "teacher": teacher_id}
