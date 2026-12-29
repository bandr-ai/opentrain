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
* optional, on-policy distillation: ``top_tokens(seqs, k, positions, teacher=False)`` (the ``k`` likeliest next
  tokens at those positions of each completion), ``rest_sampler()`` (give the sampler's memory back until the next
  ``sample``), ``hold()`` and ``go_back() -> step`` (keep the current weights; return to the ones last kept),
  ``keep_rollouts(head, rows)`` and ``kept_rollouts()`` (scored answers, for a restart or another run).
* attributes ``s`` (the method's settings: ``settings(spec)``) and ``spec``.

This file is shipped to the GPU as it stands, next to ``gpu_train.py`` and ``defaults.py`` (its settings):
standard library only.

The methods:

* ``rejection`` (rejection-sampling fine-tuning, a.k.a. RFT / STaR): each round, sample ``k`` answers
  per prompt from the current model, grade them, keep the correct ones (at most ``keep`` distinct per
  prompt) and fine-tune on those. The model learns from its own correct reasoning, not a reference's.
* ``opd`` (on-policy distillation): the student answers, a frozen teacher of the same tokenizer scores every
  token it wrote, and the student is pushed toward the teacher there: per-token advantage
  ``teacher_logprob - student_logprob`` (sampled reverse KL), as in Agarwal et al. 2024 (GKD) and Thinking
  Machines' "On-Policy Distillation" (2025). ``rollouts``: ``fixed`` samples the starting student once and scores
  its answers once (Semi-OPD, arXiv 2610.11291), ``fresh`` samples and scores again at every step. Either way it
  first measures how close the two models are (``Match``) and watches the student's answers (``Health``).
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
DEFAULTS["opd"].update(_defaults.OPD_LOOP)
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


METRICS = ("kl", "gap", "unfinished", "repeats", "signal", "length", "solved", "kept", "round", "val_loss", "token_acc")
"""Numbers a step event may carry besides loss and reward; each is charted by name (``round`` is an x axis)."""


def metrics_of(ev: dict) -> dict:
    return {k: ev[k] for k in METRICS if isinstance(ev.get(k), (int, float))}


def facts_of(ev: dict) -> dict:
    """What a ``log`` event measured besides its note, as job fields: a health check's ``metrics`` and ``reward``."""
    return {k: ev[k] for k in ("metrics", "reward") if ev.get(k) is not None}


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


ROLLOUTS = ("fixed", "fresh")
MATCH_ANSWERS, MATCH_TOP, MATCH_POSITIONS = 64, 64, 256
"""The student-teacher match is measured on this many of the starting student's answers: the overlap of the two
models' ``MATCH_TOP`` likeliest next tokens, at up to ``MATCH_POSITIONS`` evenly spaced positions of each."""
CHECK_ANSWERS = 32
"""Answers sampled from the current student at each health check."""
CHUNK = 256
"""Prompts sampled or scored between two looks at ``stop()``."""


def check_every(steps: int) -> int:
    """Optimizer steps between two health checks of a run on fixed answers: about eight in a run, at least 10 apart
    (a smoke run has only the one after its last step)."""
    return max(10, -(-steps // 8))


def draw(items: list, n: int, rng) -> list:
    """``n`` prompts: whole shuffled passes over ``items``, so none is used again before every one was used. The
    same seed draws the same ones, so a resumed run goes on where it stopped."""
    out: list = []
    while len(out) < n:
        out += batches(items, len(items), rng)[0]
    return out[:n]


def looping(ids: list[int], copies: int = 4, least: int = 24, longest: int = 256) -> bool:
    """The answer ends in one block of tokens said over and over: at least ``copies`` times, and ``least`` tokens."""
    n = len(ids)
    for period in range(1, min(longest, n // copies) + 1):
        span = max(least, copies * period)
        if span > n:
            continue
        if all(ids[-i] == ids[-i - period] for i in range(1, span - period + 1)):
            return True
    return False


def health(pol, answers: list[list[int]], max_new: int) -> dict[str, float]:
    """How a batch of answers ended: the share ``unfinished`` (cut off at ``max_new``), the share that ``repeats``,
    either one (``broken``), and their mean ``length``."""
    n = max(1, len(answers))
    cut, rep = [cut_off(pol, c, max_new) for c in answers], [looping(c) for c in answers]
    return {"unfinished": round(sum(cut) / n, 4), "repeats": round(sum(rep) / n, 4),
            "broken": round(sum(a or b for a, b in zip(cut, rep)) / n, 4),
            "length": round(sum(map(len, answers)) / n, 1)}


def _said(h: dict[str, float]) -> str:
    return f"{h['unfinished']:.0%} cut off, {h['repeats']:.0%} repeating, {h['length']:.0f} tokens on average"


def _shown(h: dict[str, float]) -> dict[str, float]:
    return {k: h[k] for k in ("unfinished", "repeats", "length")}


class Collapse(Exception):
    """The student's answers stopped being answers (cut off or repeating far more than when it started)."""


class NothingKept(RuntimeError):
    """The run ended with no weights worth keeping: it fails, and its saves are not gone on from."""


class Health:
    """Watches the student's own answers while it is distilled. The loss cannot: it can keep falling while the
    student turns to repetition. ``rise``: how much larger than at the start the share of broken answers may get
    (``stop_on_collapse``; 0 never stops). A bad batch is confirmed on fresh prompts before the run ends, and the
    student goes back to the last weights whose answers were healthy, when the policy keeps them (``hold``)."""

    def __init__(self, pol, items, s, emit, grade, rng, t0):
        self.pol, self.items, self.s, self.emit, self.grade, self.rng, self.t0 = pol, items, s, emit, grade, rng, t0
        self.max_new, self.rise = int(s["max_new_tokens"]), float(s.get("stop_on_collapse") or 0)
        self.base: dict[str, float] | None = None
        self.probe = draw(items, min(CHECK_ANSWERS, len(items)), rng)

    def sample(self, batch) -> tuple[dict[str, float], dict[str, float]]:
        """``(health, reward)`` of one answer per prompt from the current student."""
        groups = self.pol.sample([x["p"] for x in batch], 1, float(self.s["temperature"]), self.max_new)
        return health(self.pol, [g[0] for g in groups], self.max_new), scored(self.pol, batch, groups, self.grade,
                                                                             self.max_new)

    def bad(self, h: dict[str, float]) -> bool:
        return bool(self.rise and self.base and h["broken"] >= self.base["broken"] + self.rise)

    def passed(self, h: dict[str, float]) -> None:
        """Go on from a healthy batch (its weights are kept), or raise ``Collapse`` when a second one is bad too."""
        if self.bad(h):
            again, _ = self.sample(draw(self.items, min(CHECK_ANSWERS, len(self.items)), self.rng))
            if self.bad(again):
                raise Collapse(f"the student's answers collapsed: {_said(again)}, against {_said(self.base)} at the start")
        elif hold := getattr(self.pol, "hold", None):
            hold()

    def check(self, step: int, total: int) -> None:
        h, reward = self.sample(self.probe)
        self.emit({"event": "log", "note": f"check at step {step}/{total}: {_said(h)}"
                                          + (f", reward {reward['reward']:.0%}" if reward else ""),
                   "metrics": _shown(h), **reward, "seconds": round(time.time() - self.t0, 1)})
        self.passed(h)

    def back(self, why: Collapse) -> int:
        """The student as it last was healthy: the step it is back at. Raises when there is none (nothing after the
        start was healthy, or this policy keeps no weights to go back to): there is no adapter to keep."""
        levers = "lower learning_rate, a closer teacher (see the match), or more max_new_tokens if answers were cut off"
        go = getattr(self.pol, "go_back", None)
        step = go() if go else None
        if not step:
            raise NothingKept(f"{why}; no healthy step to keep. Next: {levers}")
        self.emit({"event": "log", "note": f"{why}; stopped, and went back to step {step}, the last whose answers were "
                                          f"healthy. Next: {levers}"})
        return step


def scored(pol, batch, groups, grade, max_new) -> dict[str, float]:
    if grade is None:
        return {}
    rs = [g for graded in grade_groups(pol, batch, groups, grade, max_new)[0] for _, _, g in graded]
    return {"reward": round(sum(rs) / len(rs), 4)} if rs else {}


def _positions(n: int) -> list[int]:
    return list(range(n)) if n <= MATCH_POSITIONS else [i * n // MATCH_POSITIONS for i in range(MATCH_POSITIONS)]


def _flat(xs: list[list[float]]) -> list[float]:
    return [x for row in xs for x in row]


class Match:
    """How close the teacher is to the student, on the starting student's own answers, before any training: what
    decides whether distillation can work and whether fixed or fresh answers suit the pair. ``student()`` runs before
    the teacher is loaded, so the two need not be in memory together."""

    def __init__(self, pol, seqs, max_new: int):
        self.pol, self.seqs, self.max_new = pol, seqs[:MATCH_ANSWERS], max_new
        self.at = [_positions(len(c)) for _, c in self.seqs]

    def _tops(self, teacher: bool):
        top = getattr(self.pol, "top_tokens", None)
        return top(self.seqs, MATCH_TOP, self.at, teacher=teacher) if top else None

    def student(self) -> Match:
        self.s_lp, self.s_top = self.pol.token_logprobs(self.seqs), self._tops(False)
        return self

    def teacher(self, t_lp: list[list[float]]) -> dict[str, float]:
        t_top, pairs = self._tops(True), list(zip(_flat(self.s_lp), _flat(t_lp)))
        ends = [math.exp(min(0.0, t[-1])) for (_, c), t in zip(self.seqs, t_lp)
                if t and not cut_off(self.pol, c, self.max_new)]
        out = {"answers": len(self.seqs), "kl": round(sum(s - t for s, t in pairs) / max(1, len(pairs)), 4),
               "gap": round(sum(abs(s - t) for s, t in pairs) / max(1, len(pairs)), 4)}
        if ends:
            out["teacher_ends"] = round(sum(ends) / len(ends), 4)
        if self.s_top and t_top:
            shared = [len(set(a) & set(b)) / max(1, len(a)) for x, y in zip(self.s_top, t_top) for a, b in zip(x, y)]
            out.update(overlap=round(sum(shared) / max(1, len(shared)), 4), top=MATCH_TOP)
        return out


def match_note(m: dict[str, Any]) -> str:
    """The measured match in words: facts, for the agent to choose the teacher and ``rollouts`` from."""
    return (f"student-teacher match with {m['teacher']}, on {m['answers']} of the starting student's answers: "
            + (f"{m['overlap']:.0%} of the top {m['top']} next tokens shared, " if "overlap" in m else "")
            + f"KL {m['kl']:.3f} per token"
            + (f", the teacher would also end where the student ends {m['teacher_ends']:.0%} of the time"
               if "teacher_ends" in m else "")
            + f"; the student's answers: {_said(m)}" + (f", reward {m['reward']:.0%}" if "reward" in m else ""))


def advantages(t_lp: list[list[float]], s_lp: list[list[float]], clip: float) -> list[list[float]]:
    """Per token, teacher minus student log-probability, held within ``clip`` (0: not): a few tokens the teacher finds
    near impossible would otherwise carry most of an update."""
    def one(t: float, s: float) -> float:
        return max(-clip, min(clip, t - s)) if clip else t - s

    return [[one(t, s) for t, s in zip(tl, sl)] for tl, sl in zip(t_lp, s_lp)]


def opd(pol, items, s, emit, grade, rng, t0, start: int = 0):
    teacher_id, mode = s.get("teacher"), str(s.get("rollouts") or "fixed")
    if not teacher_id:
        raise ValueError("opd needs a teacher model (extra.teacher), of the same tokenizer as the student")
    if mode not in ROLLOUTS:
        raise ValueError(f"rollouts {mode!r}: fixed (the starting student's answers, scored once) or fresh (sampled "
                         "again from the current student at every step)")
    steps, n = int(s["steps"]), int(s["prompts_per_step"])
    order, watch = draw(range(len(items)), steps * n, rng), Health(pol, items, s, emit, grade, rng, t0)
    out: dict[str, Any] = {"method": "opd", "steps": start, "teacher": teacher_id, "rollouts": mode}
    try:
        return (_opd_fixed if mode == "fixed" else _opd_fresh)(pol, items, s, emit, grade, t0, start, order, watch, out)
    except Collapse as why:
        back = watch.back(why)
        return {**out, "steps": back, "step": back, "stopped_on_collapse": True}


def _measured(emit, m: dict[str, Any], t0) -> dict[str, Any]:
    emit({"event": "log", "note": match_note(m), "match": m, "metrics": _shown(m),
          **({"reward": m["reward"]} if "reward" in m else {}), "seconds": round(time.time() - t0, 1)})
    return m


def _opd_fresh(pol, items, s, emit, grade, t0, start, order, watch, out):
    """Every step samples the current student and the teacher scores those answers: the two stay loaded together."""
    steps, n, k, max_new = int(s["steps"]), int(s["prompts_per_step"]), int(s["samples"]), int(s["max_new_tokens"])
    lr, clip = float(pol.spec["learning_rate"]), abs(float(s.get("advantage_clip") or 0))
    pol.load_teacher(out["teacher"])
    emit({"event": "log", "note": f"teacher {out['teacher']} loaded", "seconds": round(time.time() - t0, 1)})
    try:
        for step in range(start, steps):
            if pol.stop():
                break
            batch = [items[i] for i in order[step * n:(step + 1) * n]]
            groups = pol.sample([x["p"] for x in batch], k, float(s["temperature"]), max_new)
            seqs = [(x["p"], c) for x, g in zip(batch, groups) for c in g if c]
            h, reward = health(pol, [c for _, c in seqs], max_new), scored(pol, batch, groups, grade, max_new)
            t_lp = pol.token_logprobs(seqs, teacher=True)
            if watch.base is None:
                watch.base = h
                if not start:  # a resumed student is no longer the one the match is about
                    m = Match(pol, seqs, max_new).student()
                    out["match"] = _measured(emit, {**m.teacher(t_lp[:len(m.seqs)]), **h, **reward,
                                                    "teacher": out["teacher"], "rollouts": "fresh"}, t0)
            watch.passed(h)
            s_lp = pol.token_logprobs(seqs)
            kl = sum(a - b for a, b in zip(_flat(s_lp), _flat(t_lp))) / max(1, sum(len(c) for _, c in seqs))
            pol.set_lr(cosine(step, steps, lr, warmup=0.0))
            loss = pol.step(seqs, advantages(t_lp, s_lp, clip))
            out["steps"] = step + 1
            emit_step(emit, t0, step + 1, steps, loss, kl=round(kl, 5), **_shown(h), **reward)
        if out["steps"] > start:  # the last update's weights have not answered anything yet
            watch.check(out["steps"], steps)
    finally:
        pol.drop_teacher()
    return out


def _opd_fixed(pol, items, s, emit, grade, t0, start, order, watch, out):
    """Three stages, each with the GPU to itself: the starting student answers every prompt of the run, the teacher
    scores those answers once, then the student trains on them. Its own log-probabilities are taken again at every
    step, so each token's advantage goes to 0 as the student reaches the teacher there."""
    steps, per = int(s["steps"]), int(s["prompts_per_step"]) * int(s["samples"])
    lr, clip = float(pol.spec["learning_rate"]), abs(float(s.get("advantage_clip") or 0))
    got = _kept(pol, items, emit) or _answers(pol, items, s, emit, grade, t0, start, order, out)
    if got is None:  # asked to stop while sampling or scoring: nothing trained
        return out
    rows, watch.base = got["rows"], got["health"]
    if m := got.get("match"):
        out["match"] = m
    began = int(got.get("from_step") or 0)  # the step whose batch is the first of them (a resumed run's own)
    if 1.1 * len(rows) < (need := (steps - began) * per):  # a few empty answers short is not worth a line
        emit({"event": "log", "note": f"{len(rows)} scored answers for {need} places: some are trained on more than once"})
    every = check_every(steps)
    if start:  # a save is not known to be healthy: made between two checks, it may already be collapsed
        watch.check(start, steps)
        _rest(pol)
    for step in range(start, steps):
        if pol.stop():
            break
        at = (step - began) * per
        batch = [rows[(at + j) % len(rows)] for j in range(per)]
        seqs, t_lp = [(items[i]["p"], c) for i, c, _ in batch], [t for _, _, t in batch]
        s_lp = pol.token_logprobs(seqs)
        off = [abs(a - b) for a, b in zip(_flat(t_lp), _flat(s_lp))]
        pol.set_lr(cosine(step, steps, lr, warmup=0.0))
        loss = pol.step(seqs, advantages(t_lp, s_lp, clip))
        out["steps"] = step + 1
        emit_step(emit, t0, step + 1, steps, loss, gap=round(sum(off) / max(1, len(off)), 5))
        if (step + 1) % every == 0 and step + 1 < steps:
            watch.check(step + 1, steps)
            _rest(pol)
    if out["steps"] > start:
        watch.check(out["steps"], steps)
    return out


def _rest(pol) -> None:
    if rest := getattr(pol, "rest_sampler", None):
        rest()


def _kept(pol, items, emit) -> dict[str, Any] | None:
    """The scored answers an earlier container of this run, or the run named by ``rollouts_from``, kept: only those
    whose prompt is in this run's training set."""
    load = getattr(pol, "kept_rollouts", None)
    if not load or not (got := load()):
        return None
    index = {tuple(x["p"]): i for i, x in enumerate(items)}
    rows = [(index[tuple(p)], c, t) for p, c, t in got["rows"] if tuple(p) in index]
    left = len(got["rows"]) - len(rows)
    if not rows:
        raise ValueError("none of the kept answers' prompts is in this training set: leave rollouts_from out")
    emit({"event": "log", "note": f"{len(rows)} answers already sampled and scored: training starts now"
                                  + (f" ({left} left out: their prompts are not in this training set)" if left else "")})
    if m := got["head"].get("match"):  # measured then, on the same student and teacher
        emit({"event": "log", "note": match_note(m), "match": {k: v for k, v in m.items() if k != "prepare"}})
    return {"rows": rows, "health": got["head"]["health"], "match": m, "from_step": got["head"].get("from_step")}


def _answers(pol, items, s, emit, grade, t0, start, order, out) -> dict[str, Any] | None:
    """Sample the student, then load the teacher and score what it said."""
    k, n, max_new = int(s["samples"]), int(s["prompts_per_step"]), int(s["max_new_tokens"])
    picked, rows, rewards, began = order[start * n:], [], [], time.time()
    for at in range(0, len(picked), CHUNK):
        if pol.stop():
            return None
        idx = picked[at:at + CHUNK]
        batch = [items[i] for i in idx]
        groups = pol.sample([x["p"] for x in batch], k, float(s["temperature"]), max_new)
        rows += [(i, c) for i, g in zip(idx, groups) for c in g if c]
        if r := scored(pol, batch, groups, grade, max_new):
            rewards += [r["reward"]] * len(batch)
        emit({"event": "log", "note": f"sampled {len(rows)}/{len(picked) * k} answers from the "
                                      + ("student" if not start else f"student at step {start}"),
              "seconds": round(time.time() - t0, 1)})
    if not rows:
        raise RuntimeError("the student answered nothing (every answer was empty): there is nothing to distill")
    sample_s, seqs = time.time() - began, [(items[i]["p"], c) for i, c in rows]
    _rest(pol)
    h, match = health(pol, [c for _, c in seqs], max_new), Match(pol, seqs, max_new).student()
    pol.load_teacher(out["teacher"])
    began, scores = time.time(), []
    try:
        for at in range(0, len(seqs), CHUNK):
            if pol.stop():
                return None
            scores += pol.token_logprobs(seqs[at:at + CHUNK], teacher=True)
            emit({"event": "log", "note": f"{out['teacher']} scored {len(scores)}/{len(seqs)} answers",
                  "seconds": round(time.time() - t0, 1)})
        score_s = time.time() - began
        m = {**match.teacher(scores[:len(match.seqs)]), **h,
             **({"reward": round(sum(rewards) / len(rewards), 4)} if rewards else {}), "teacher": out["teacher"],
             "rollouts": "fixed", "prepare": {"answers": len(seqs), "sample_s": round(sample_s, 1),
                                              "score_s": round(score_s, 1)}}
    finally:
        pol.drop_teacher()
    if start:  # the match and the baseline are the starting student's, which this no longer is
        m = {}
    else:
        _measured(emit, m, t0)
    scored_rows = [(i, c, [round(x, 4) for x in t]) for (i, c), t in zip(rows, scores)]
    if keep := getattr(pol, "keep_rollouts", None):
        keep({"health": h, "match": m, "from_step": start}, [(items[i]["p"], c, t) for i, c, t in scored_rows])
    return {"rows": scored_rows, "health": h, "match": m, "from_step": start}
