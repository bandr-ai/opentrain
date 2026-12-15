"""Step 0 of every recipe: optimize the base model's system prompt with GEPA before paying to train.

A strong prompt on the base model often closes much of the gap for cents, and training has to beat it to
be worth its cost. GEPA (``pip install opentrain-cli[prompt]``) proposes a new system prompt from the
model's graded answers (a reflection model reads what went wrong) and keeps the candidates that score
better.

Everything here uses training rows only: GEPA's train and validation splits are both carved from them, and
the metric is the dataset's own grader. The held-out rows are never read; the result becomes a prompt
version, which ``dataset_eval`` scores on the held-out rows like any other version.
"""

from __future__ import annotations

import random
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from opentrain.data.datasets import DatasetError, Datasets, prompt_of, prompt_text, reference_of, with_system
from opentrain.evals.graders import GraderError, grade
from opentrain.kernel.complete import CompletionError, complete, with_prompt

COMPONENT = "system_prompt"
SEED = ("Answer the user's request accurately and completely. Follow any output format the request or the "
        "task asks for exactly, and give the final answer without extra commentary.")
DEFAULTS = {"budget": 150, "minibatch": 3, "val_rows": 30}
"""Metric calls (one = one answer graded), rows per reflection step, and the most validation rows."""
TOKENS = {"task": (600, 300), "reflection": (4000, 800)}
"""Rough tokens in/out per call, for the cost estimate only."""


class PromptOptError(RuntimeError):
    pass


def split(rows: list[dict[str, Any]], val_rows: int = DEFAULTS["val_rows"], seed: int = 0):
    """GEPA's own train/validation split, from training rows (seeded, so a rerun sees the same rows)."""
    rows = list(rows)
    if len(rows) < 6:
        raise PromptOptError(f"only {len(rows)} training rows: prompt optimization needs at least 6 (aim for 30+)")
    random.Random(seed).shuffle(rows)
    n_val = max(3, min(int(val_rows), len(rows) // 3))
    return rows[n_val:], rows[:n_val]


def estimate(budget: int, minibatch: int, task_model: str, reflection_model: str) -> dict[str, Any]:
    """Calls and dollars a run may take: every metric call is one answer from the task model (plus a grade),
    and about one reflection call per two minibatches."""
    from opentrain.kernel.engines import model_info

    reflections = max(1, budget // max(1, 2 * minibatch))
    usd = 0.0
    for ref, calls, (tin, tout) in ((task_model, budget, TOKENS["task"]),
                                    (reflection_model, reflections, TOKENS["reflection"])):
        try:
            m = model_info(ref)
            usd += calls * (tin * m.input_price + tout * m.output_price) / 1e6
        except ValueError:
            pass
    out = {"task_calls": budget, "reflection_calls": reflections, "usd": round(usd, 2)}
    if task_model.split("/", 1)[0] in ("modal", "runpod"):
        out["note"] = "the task model runs on your GPU account: GPU minutes while it serves, not per call"
    return out


class Adapter:
    """GEPA's adapter: one component (the system prompt), scored by the dataset's grader."""

    propose_new_texts = None  # GEPA's own reflective proposer, with our reflection model

    def __init__(self, *, state: Path, directory: Path, meta: dict[str, Any], task_model: str,
                 judge_model: str | None, on_cost: Callable[[float], None], workers: int = 4):
        self.state, self.directory, self.meta = state, directory, meta
        self.task_model, self.judge_model, self.on_cost, self.workers = task_model, judge_model, on_cost, workers
        self.spec = meta.get("grader") or {"type": "judge"}
        inf = meta.get("inference") or {}
        self.max_tokens, self.thinking = int(inf.get("max_tokens") or 2048), inf.get("thinking")

    def _one(self, row: dict[str, Any], prompt: str) -> dict[str, Any]:
        # exactly what an eval of the prompt version sends: the version's prompt, then the dataset's system
        msgs = with_prompt(prompt, prompt_of(with_system(row, self.meta.get("system"))))
        out = {"prompt": prompt_text(row), "reference": reference_of(row) or "", "answer": "", "score": 0.0,
               "feedback": ""}
        try:
            c = complete(self.task_model, msgs, state=self.state, max_tokens=self.max_tokens, thinking=self.thinking)
            g = grade(self.spec, out["prompt"], c.text, reference_of(row), directory=self.directory,
                      default_model=self.judge_model)
            self.on_cost(c.cost + g.cost)
            out.update(answer=c.text, score=float(g.score), feedback=g.reason or ("passed" if g.passed else "failed"))
        except (CompletionError, GraderError) as exc:
            out["feedback"] = f"error: {str(exc)[:200]}"
        return out

    def evaluate(self, batch, candidate, capture_traces=False):
        from gepa import EvaluationBatch

        prompt = candidate[COMPONENT]
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            res = list(pool.map(lambda r: self._one(r, prompt), batch))
        return EvaluationBatch(outputs=[r["answer"] for r in res], scores=[r["score"] for r in res],
                               trajectories=res if capture_traces else None)

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        recs = [{"Inputs": r["prompt"][:2000], "Generated Outputs": r["answer"][:1500],
                 "Feedback": f"score {r['score']:.2f}: {r['feedback'][:400]}"
                             + (f". Reference answer: {r['reference'][:600]}" if r["reference"] else "")}
                for r in eval_batch.trajectories or []]
        return {c: recs for c in components_to_update}


class _Log:
    """GEPA's progress lines go to the job's log, not to stdout."""

    def __init__(self, sink: Callable[[str], None] | None):
        self.sink = sink

    def log(self, message: str) -> None:
        if self.sink:
            self.sink(str(message)[:500])


def optimize(state: Path, directory: Path, dataset: str, *, task_model: str, reflection_model: str,
             seed_prompt: str | None = None, budget: int = DEFAULTS["budget"], minibatch: int = DEFAULTS["minibatch"],
             val_rows: int = DEFAULTS["val_rows"], judge_model: str | None = None, max_usd: float | None = None,
             cancelled: Callable[[], bool] | None = None, log: Callable[[str], None] | None = None,
             seed: int = 0, exclude: list[str] | None = None) -> dict[str, Any]:
    """Run GEPA on ``dataset``'s training rows (less ``exclude``, a ladder's dev slice) and return the best prompt
    with its validation scores."""
    try:
        import gepa
    except ImportError:
        raise PromptOptError("GEPA is not installed: pip install 'opentrain-cli[prompt]' (or uv tool install "
                             "'opentrain-cli[prompt]'), then try again") from None
    ds = Datasets(state)
    try:
        meta, rows = ds.meta(dataset), [r for r in ds.rows(dataset) if r["id"] not in set(exclude or ())]
    except DatasetError as exc:
        raise PromptOptError(str(exc)) from None
    train, val = split(rows, val_rows, seed)
    spent = [0.0]
    lock = threading.Lock()

    def on_cost(usd: float) -> None:
        with lock:
            spent[0] += usd or 0.0

    def reflect(prompt: str | list[dict[str, Any]]) -> str:
        msgs = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
        try:
            c = complete(reflection_model, msgs, state=state, max_tokens=4096)
        except CompletionError as exc:
            raise PromptOptError(f"the reflection model {reflection_model} failed: {exc}") from None
        on_cost(c.cost)
        return c.text

    def stop(_state: Any) -> bool:
        return bool((cancelled and cancelled()) or (max_usd is not None and spent[0] > max_usd))

    adapter = Adapter(state=state, directory=directory, meta=meta, task_model=task_model, judge_model=judge_model,
                      on_cost=on_cost)
    seed_text = (seed_prompt or SEED).strip()
    if log:
        log(f"GEPA: {len(train)} train / {len(val)} validation rows (all training rows), budget {budget} "
            f"metric calls, reflection by {reflection_model}")
    res = gepa.optimize(seed_candidate={COMPONENT: seed_text}, trainset=train, valset=val, adapter=adapter,
                        reflection_lm=reflect, reflection_minibatch_size=max(1, int(minibatch)),
                        max_metric_calls=max(len(val) + 1, int(budget)), stop_callbacks=[stop], seed=seed,
                        raise_on_exception=False, logger=_Log(log))
    best = res.best_idx
    scores = list(res.val_aggregate_scores)
    return {"prompt": res.candidates[best][COMPONENT], "seed_prompt": seed_text,
            "val_score": round(scores[best], 4), "seed_val_score": round(scores[0], 4) if scores else None,
            "candidates": len(res.candidates), "candidate_scores": [round(x, 4) for x in scores],
            "metric_calls": res.total_metric_calls,
            "train_rows": len(train), "val_rows": len(val), "cost_usd": round(spent[0], 4),
            "stopped_early": stop(None)}
