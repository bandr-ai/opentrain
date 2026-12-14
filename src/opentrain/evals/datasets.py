"""Evaluate any model on a dataset's held-out rows, and decide promotion from the results.

An eval runs a target (an engine model like ``claude-code/haiku`` or a trained version like
``v3``) on held-out rows, grades each answer with the dataset's grader, and stores:

    .opentrain/evals/<eval_id>.json              summary + per-row id, score, pass, time (no content)
    .opentrain/heldout/evals/<eval_id>.jsonl     the answers themselves (sealed, like the rows)

Only ids and numbers leave the sealed area, so the training agent can read results without ever
seeing a held-out prompt or answer. The same code runs on training rows (``split="train"``) for a
quick look at a model's outputs, which may be shown.

A row that never reached a verdict about the model (the model's server failed, the completion or the
judge errored) is ungraded: it keeps its error, has no score, and is left out of every mean and pass
rate, counted on its own. A cancelled eval is not saved: its rows are not a result.

The gate (``decide``) compares a candidate with the baseline on the held-out rows both graded: it must
score at least ``MIN_GAIN`` higher with the 95% interval of the paired gain (bootstrap over rows) above 0,
must not lose rows the baseline passed (unless the Trainfile allows regressions), needs enough graded rows
to mean anything (``OPENTRAIN_MIN_HELDOUT``), and its training data must not contain held-out text.

Each held-out eval records a hash of the held-out rows and the system prompt, and the inference settings
(max_tokens, thinking); evals that differ in any of them never compare. The eval that speaks for a model
is its first full one (``latest``), and a model has at most ``OPENTRAIN_HELDOUT_EVALS`` held-out evals on a
dataset as it is now: no best of many. The
first held-out eval also seals the dataset (``<state>/heldout/datasets/<name>.seal.json``): from then on
its held-out rows and its grader are fixed for the agent (changing the grader takes the person, in the app).
"""

from __future__ import annotations

import json
import math
import os
import queue
import statistics
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

from opentrain.data.datasets import DatasetError, Datasets, norm_text, prompt_of, prompt_text, reference_of, with_system
from opentrain.evals.graders import DEFAULT_JUDGE, Grade, GraderError, fingerprint, grade, is_script
from opentrain.kernel.budget import BudgetExceeded, Meter
from opentrain.kernel.complete import (
    THINK_OPEN,
    Completion,
    CompletionError,
    ServerDown,
    Timeout,
    batch_target,
    complete,
    is_version,
    prepare,
    template_kwargs,
    with_prompt,
)
from opentrain.kernel.progress import carry, say

CONCURRENCY = {"claude-code": 4, "anthropic": 8, "openai": 8, "openrouter": 8, "fireworks": 16, "tinker": 16,
               "river": 16, "modal": 32, "runpod": 32}
"""Rows asked at once, by who answers: Claude Code runs a process per answer on the person's plan; the APIs take
a few at once before they throttle; our own vLLM servers take 64 (``opentrain_modal.serve``)."""
DEFAULT_CONCURRENCY = 8
BATCH_ROWS = 256  # rows vLLM answers together in a batched eval, and between progress reports
READY_SECONDS = 1800  # a cold start: an image built, weights downloaded, the model loaded
ROW_SECONDS = 300  # the longest one request waits for its answer (``complete``'s timeout)
STALL_SECONDS = 600
DOWN_AFTER = 3  # requests in a row that got no answer: the server stopped answering
WATCH_SECONDS = 1.0
MIN_GAIN = 0.05
"""How much higher the candidate's mean held-out score must be: the coding gate's default (``gate.decide``)."""
UNPAID = "not run: the budget is spent"


def _dir(state: Path) -> Path:
    return state / "evals"


def _sealed(state: Path) -> Path:
    return state / "heldout" / "evals"


def _seal_file(state: Path, dataset: str) -> Path:
    return Datasets(state).sealed / f"{dataset}.seal.json"


def heldout_evaluated(state: Path, dataset: str) -> bool:
    """Whether ``dataset`` has a held-out eval on record: its held-out rows are then fixed."""
    return _seal_file(state, dataset).exists() or any(
        e["split"] == "heldout" for e in list_evals(state, dataset))


def approve_grader(state: Path, dataset: str, spec: dict[str, Any], directory: Path | None) -> None:
    """The person set ``spec``: it is the frozen grader from now on (the agent cannot call this)."""
    p = _seal_file(state, dataset)
    if p.exists():
        rec = json.loads(p.read_text())
        rec["grader"] = fingerprint(spec, directory)
        p.write_text(json.dumps(rec))


def pin_judge(state: Path, dataset: str, judge_model: str | None) -> None:
    """Before a held-out eval: a judge grader that names no model is pinned to the one about to judge, so the
    judge is part of the grader from then on (another chat's model never grades the next eval)."""
    ds = Datasets(state)
    spec = ds.meta(dataset).get("grader") or {"type": "judge"}
    if spec.get("type") == "judge" and not spec.get("model"):
        ds.update_meta(dataset, grader={**spec, "model": judge_model or DEFAULT_JUDGE})


HELDOUT_EVALS = 3


def heldout_eval_cap() -> int:
    """Held-out evals one model may have on one dataset as it is now (``OPENTRAIN_HELDOUT_EVALS``)."""
    import os

    return int(os.environ.get("OPENTRAIN_HELDOUT_EVALS", str(HELDOUT_EVALS)))


def _seal(state: Path, directory: Path, dataset: str, spec: dict[str, Any]) -> None:
    """Record the grader at the first held-out eval; after that a script grader must be the one recorded,
    sandbox or not: a script swapped in between evals could read held-out answers and leak them in its
    scores. (The agent's tools refuse any grader change by then; this also catches a meta.json edited by hand.)"""
    p = _seal_file(state, dataset)
    now = fingerprint(spec, directory)
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"since": time.time(), "grader": now}))
        return
    if is_script(spec) and json.loads(p.read_text()).get("grader") != now:
        raise GraderError(f"the grader of {dataset} changed after its first held-out eval; a grader is fixed once "
                          "held-out rows have been scored. Ask the person to set or approve this grader in the "
                          "OpenTrain app.")


def concurrency(target: str, state: Path | None = None) -> int:
    """Rows asked at once when they go to a model one request each: ``OPENTRAIN_EVAL_CONCURRENCY``, else what
    the model's provider takes without throttling (``CONCURRENCY``)."""
    if os.environ.get("OPENTRAIN_EVAL_CONCURRENCY"):
        return max(1, int(os.environ["OPENTRAIN_EVAL_CONCURRENCY"]))
    return CONCURRENCY.get(_provider(target, state), DEFAULT_CONCURRENCY)


def _provider(target: str, state: Path | None, depth: int = 0) -> str:
    """Who answers ``target``: the provider of ``provider/model``, the backend a version is served from."""
    if is_version(target) and state is not None and depth < 3:
        from opentrain.evals.registry import Registry, RegistryError

        try:
            v = Registry(state).get(target.removeprefix("version:"))
        except RegistryError:
            return ""
        if v.is_prompt:
            return _provider(v.checkpoint, state, depth + 1)
        return "" if (v.serving or {}).get("base_url") else v.backend
    return (target or "").split("/", 1)[0]


def deadline_seconds(rows: int, at_once: int, max_tokens: int) -> float:
    """The longest a whole eval may take (``OPENTRAIN_EVAL_DEADLINE``, seconds): a cold start, then each round
    of ``at_once`` rows at a request's longest (longer when answers may be long)."""
    if os.environ.get("OPENTRAIN_EVAL_DEADLINE"):
        return float(os.environ["OPENTRAIN_EVAL_DEADLINE"])
    return READY_SECONDS + math.ceil(rows / max(1, at_once)) * max(ROW_SECONDS, max_tokens / 10)


def stall_seconds(max_tokens: int) -> float:
    """How long an eval waits with no row answered before it calls the model stuck (``OPENTRAIN_EVAL_STALL``):
    ten minutes, longer when one answer may take that long (about ten tokens a second)."""
    if os.environ.get("OPENTRAIN_EVAL_STALL"):
        return float(os.environ["OPENTRAIN_EVAL_STALL"])
    return max(STALL_SECONDS, max_tokens / 10)


def admit(state: Path, directory: Path, dataset: str, split: str = "heldout") -> dict[str, Any]:
    """What an eval of ``dataset`` runs with, fixed when it is started: the inference settings, the grader (and
    its fingerprint), the system prompt and the held-out rows' hash."""
    ds = Datasets(state)
    meta = ds.meta(dataset)
    spec = meta.get("grader") or {"type": "judge"}
    # How every model answers this dataset, recorded with each eval: the base and a trained version get
    # the same settings, so a change in score or tokens is the model's, not the settings'.
    return {"inference": settings(meta.get("inference")), "grader": spec, "grader_fp": fingerprint(spec, directory),
            "system": meta.get("system"), "heldout_sha": ds.heldout_hash(dataset) if split == "heldout" else None}


def run(state: Path, directory: Path, dataset: str, target: str, *, split: str = "heldout", limit: int | None = None,
        judge_model: str | None = None, budget: Meter | None = None,
        progress: Callable[[int, int], None] | None = None, cancelled: Callable[[], bool] | None = None,
        ids: list[str] | None = None, batched: bool | None = None,
        admitted: dict[str, Any] | None = None) -> dict[str, Any]:
    """Answer and grade ``target`` on the dataset's rows and save the eval. An open model on Modal answers every
    row in one batch (``batched``: None picks that when it can, False sends rows to its server one request
    each); any other model gets ``concurrency`` requests at once. Either way the answers are graded here, and
    the eval stops early (nothing saved) when it is cancelled, its server is down or stops answering, or it runs
    past its deadline. It runs with ``admitted`` (``admit`` when it was started): a job that waited runs with what
    was admitted, and fails if the grader, system prompt or held-out rows changed while it waited."""
    from opentrain.data.datasets import reference_hash

    ds = Datasets(state)
    now = admit(state, directory, dataset, split)
    changed = [what for key, what in (("grader_fp", "grader"), ("system", "system prompt"),
                                      ("heldout_sha", "held-out rows")) if admitted and admitted[key] != now[key]]
    if changed:
        raise DatasetError(f"{dataset} changed after this eval was admitted (its {', '.join(changed)}); start it "
                           "again so it runs on the dataset as it is now")
    conf = admitted or now
    rows = ds.heldout_rows(dataset) if split == "heldout" else ds.rows(dataset)
    if ids:
        want = set(ids)
        rows = [r for r in rows if r["id"] in want]
    if limit and split == "train" and not ids and int(limit) < len(rows):
        step = len(rows) / int(limit)  # a look at training rows: spread across the set, not its head
        rows = [rows[int(i * step)] for i in range(int(limit))]
    elif limit:
        rows = rows[: int(limit)]  # held-out: the same first rows for every model, so they compare
    if not rows:
        raise DatasetError(f"{dataset} has no {split} rows to evaluate")
    spec, held_sha, inference = conf["grader"], conf["heldout_sha"], conf["inference"]
    from opentrain.kernel.complete import thinking_mismatch

    why = thinking_mismatch(state, target, inference.get("thinking"))  # scored as it was trained and is served
    if why:
        raise DatasetError(why)
    plan = batch_target(target, state) if batched is not False else None
    if batched and plan is None:
        raise DatasetError(f"{target} cannot be answered in one batch: that is for open models on Modal (modal/<id>, "
                           "a version trained there or registered with `ship register`); leave batched unset")
    if split == "heldout":
        _seal(state, directory, dataset, spec)
    max_tokens = int(inference.get("max_tokens") or 2048)
    eid = "eval_" + time.strftime("%Y%m%d%H%M%S") + "_" + uuid.uuid4().hex[:6]
    lock = threading.Lock()
    st: dict[str, Any] = {"done": 0, "streak": 0, "answered": None, "over": False, "gpu_usd": 0.0}
    stopped: list[str] = []  # the budget refused the next row: no row after it starts
    down: list[str] = []  # the model's server is down or stopped answering: every row stops, none waits on its own

    def one(row: dict[str, Any], answer: Callable[[dict[str, Any]], Completion]) -> dict[str, Any]:
        if cancelled and cancelled():
            return {"id": row["id"], "score": None, "passed": None, "error": "cancelled"}
        if down:
            return {"id": row["id"], "score": None, "passed": None, "error": "not run: the server is down"}
        if stopped:
            return {"id": row["id"], "score": None, "passed": None, "error": UNPAID}
        rid = None
        if budget is not None:
            try:
                rid = budget.hold()
            except BudgetExceeded as exc:
                stopped.append(str(exc))
                return {"id": row["id"], "score": None, "passed": None, "error": UNPAID}
        out: dict[str, Any] = {"id": row["id"]}
        try:
            c = answer(row)
            with lock:
                st["streak"], st["answered"] = 0, time.time()
            out.update(seconds=round(c.seconds, 3), tokens=c.output_tokens, cost=c.cost, answer=c.text)
            g: Grade = grade(spec, prompt_text(row), c.text, reference_of(row), directory=directory,
                             default_model=judge_model, heldout_state=state if split == "heldout" else None)
            out.update(score=round(g.score, 4), passed=g.passed, reason=g.reason, cost=c.cost + g.cost)
            if split == "train":  # the reference this verdict was graded against, so a later edit makes it stale
                out["ref"] = reference_hash(row)
        except ServerDown as exc:
            down.append(str(exc))
            out.update(score=None, passed=None, error=str(exc)[:300])
        except Timeout as exc:  # one is bad luck; several in a row are a server that stopped answering
            with lock:
                st["streak"] += 1
                if st["streak"] >= DOWN_AFTER and not down:
                    down.append(f"{target} stopped answering: {st['streak']} requests in a row got no answer ({exc})")
            out.update(score=None, passed=None, error=str(exc)[:300])
        except (CompletionError, GraderError) as exc:  # no verdict about the model: ungraded, never a 0
            out.update(score=None, passed=None, error=str(exc)[:300])
        finally:
            if rid is not None:  # what the row cost is recorded whatever happened after it was paid for
                budget.settle(rid, out.get("cost", 0.0))
        with lock:
            st["done"] += 1
            n_done = st["done"]
        if progress and not st["over"]:
            progress(n_done, len(rows))
        return out

    def ask(row: dict[str, Any]) -> Completion:
        return complete(target, prompt_of(with_system(row, conf["system"])), state=state, max_tokens=max_tokens,
                        thinking=inference.get("thinking"), probe=False)

    def why_stop(deadline: float, stall: float | None) -> str | None:
        """Why the eval must stop now, or None: a cancel, a server down, the deadline, no answer for too long."""
        if cancelled and cancelled():
            return "cancelled"
        if down:
            return "down"
        now, k = time.time(), st["done"]
        if now > deadline:
            return (f"the eval of {target} ran past its deadline ({round((deadline - t0) / 60)} min for {len(rows)} "
                    f"rows) at {k}/{len(rows)} rows")
        if stall and st["answered"] and now - st["answered"] > stall:
            return (f"{target} stopped answering at {k}/{len(rows)} rows: no row was answered in the last "
                    f"{round(stall / 60)} min")
        return None

    def watch(futs: list[Any], deadline: float, stall: float | None) -> str | None:
        while True:
            _, pending = wait(futs, timeout=WATCH_SECONDS)
            if not pending:
                return None
            why = why_stop(deadline, stall)
            if why:
                return why

    t0 = time.time()
    workers = concurrency(target, state)
    pool = ThreadPoolExecutor(max_workers=workers)
    why: str | None = None
    try:
        if plan:
            convs = [prompt_of(with_system(r, conf["system"])) for r in rows]
            for p in plan["prompts"]:
                convs = [with_prompt(p, c) for c in convs]
            deadline = t0 + deadline_seconds(len(rows), BATCH_ROWS, max_tokens)
            futs, why = _batched(target, plan, rows, convs, inference, pool, one, st, budget,
                                 deadline=deadline, why_stop=why_stop)
        else:
            deadline = t0 + deadline_seconds(len(rows), workers, max_tokens)
            try:
                prepare(target, state)  # once for the job: a hung server is found here, not by every row
            except ServerDown as exc:
                down.append(str(exc))
            st["answered"] = time.time()
            futs = [] if down else [pool.submit(carry(one), r, ask) for r in rows]
        why = why or watch(futs, deadline, None if plan else stall_seconds(max_tokens))
    finally:
        st["over"] = True  # rows still running when the eval stops are not waited for; their spend still settles
        pool.shutdown(wait=False, cancel_futures=True)
    if why == "cancelled" or (why is None and any(f.result().get("error") == "cancelled" for f in futs)):
        from opentrain.kernel.progress import Cancelled

        raise Cancelled(f"the eval of {target} on {dataset} was cancelled; a part-run is not kept as a result")
    if down:
        raise CompletionError(f"{down[0][:600]}. The eval stopped instead of waiting on every row; read the "
                              "server's log lines above, fix the cause and run it again.")
    if why:
        raise CompletionError(f"{why}. The eval stopped instead of waiting; nothing was saved. Read the job log (the "
                              "server's own lines), then run it again; OPENTRAIN_EVAL_STALL and OPENTRAIN_EVAL_DEADLINE "
                              "(seconds) give a slow model longer.")
    results = [f.result() for f in futs]
    if stopped:  # rows the budget never paid for are not scored: the eval covers the rows that ran
        results = [r for r in results if r.get("error") != UNPAID]
        if not results:
            raise BudgetExceeded(f"the eval did not start: {stopped[0]}")
    errors = [r for r in results if r.get("error")]
    if errors and len(errors) == len(results):
        raise CompletionError(f"every row failed; first error: {errors[0]['error']}")
    graded = [r for r in results if not r.get("error")]
    secs = [r["seconds"] for r in results if "seconds" in r]
    summary = {"rows": len(results), "graded": len(graded), "passed": sum(1 for r in graded if r["passed"]),
               "mean_score": round(statistics.fmean(r["score"] for r in graded), 4),
               "errors": len(errors), "median_seconds": round(statistics.median(secs), 3) if secs else None,
               "cost_usd": round(sum(r.get("cost", 0.0) for r in results) + st["gpu_usd"], 4),
               "wall_seconds": round(time.time() - t0, 1),
               **({"stopped_by_budget": stopped[0]} if stopped else {})}
    summary["pass_rate"] = round(summary["passed"] / summary["graded"], 4)
    toks = [r["tokens"] for r in graded if r.get("tokens")]
    passed_toks = [r["tokens"] for r in results if r.get("tokens") and r.get("passed")]
    # what an answer costs in tokens (reasoning included): for goals like "same accuracy, fewer tokens"
    summary["mean_tokens"] = round(statistics.fmean(toks), 1) if toks else None
    summary["mean_tokens_passed"] = round(statistics.fmean(passed_toks), 1) if passed_toks else None
    if split == "train" and fingerprint(spec, directory) != conf["grader_fp"]:
        # the grader's code changed while rows were graded: which code gave which verdict is unknown, so none is saved
        raise DatasetError(f"{dataset}'s grader code changed while this eval ran; start it again so every verdict "
                           "comes from one version of the grader")
    record = {"id": eid, "dataset": dataset, "target": target, "split": split, "grader": spec, "time": time.time(),
              "inference": {"max_tokens": int(inference.get("max_tokens") or 2048),
                            "thinking": bool(inference.get("thinking"))},
              "answered": "one batch on Modal" if plan else f"{workers} requests at a time",
              "summary": summary, **({"heldout_sha": held_sha} if held_sha else {}),
              # the grader's code as well as its spec: a reward file edited in place makes these verdicts stale
              **({"grader_fingerprint": conf["grader_fp"]} if split == "train" else {}),  # the code that graded
              "rows": [{k: r.get(k) for k in ("id", "score", "passed", "seconds", "tokens", "error")}
                       | ({"ref": r["ref"]} if "ref" in r else {})
                       | ({"reason": r.get("reason")} if split != "heldout" else {}) for r in results]}
    _dir(state).mkdir(parents=True, exist_ok=True)
    (_dir(state) / f"{eid}.json").write_text(json.dumps(record, indent=1))
    answers_dir = _sealed(state) if split == "heldout" else _dir(state) / "answers"
    answers_dir.mkdir(parents=True, exist_ok=True)
    with open(answers_dir / f"{eid}.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps({"id": r["id"], "answer": r.get("answer"), "reason": r.get("reason"),
                                "error": r.get("error")}, ensure_ascii=False) + "\n")
    return record


def _batched(target: str, plan: dict[str, Any], rows: list[dict[str, Any]], convs: list[list[dict[str, str]]],
             inference: dict[str, Any], pool: ThreadPoolExecutor, one: Callable[..., dict[str, Any]],
             st: dict[str, Any], budget: Meter | None, *, deadline: float,
             why_stop: Callable[[float, float | None], str | None]) -> tuple[list[Any], str | None]:
    """Answer every row in one batch on Modal (``modal_backend.batch_generate``) and hand each part of answers to
    ``one`` to be graded here as it arrives. Returns the rows' futures and why it stopped early (None: every row
    was answered). Only prompts go to Modal; references and grading stay here. The GPU's time is held from the
    budget before it starts and settled at what it ran."""
    from opentrain.recipes.backends import modal_backend as mb
    from opentrain.recipes.models import serve_context

    base, max_tokens = plan["base"], int(inference.get("max_tokens") or 2048)
    spec = {"base": base, "adapter": plan["adapter"], "max_tokens": max_tokens, "max_model_len": serve_context(base),
            "chat_template_kwargs": template_kwargs(base, inference.get("thinking")), "chunk": BATCH_ROWS}
    rid = None
    if budget is not None:  # refused (BudgetExceeded) before anything starts when the budget cannot cover it
        rid = budget.ledger.reserve(mb.eval_estimate(base, len(rows), max_tokens), f"{budget.what} (Modal GPU)",
                                    budget.run_id)
    events: queue.Queue = queue.Queue()

    def produce() -> None:
        try:
            for ev in mb.batch_generate(spec, convs, timeout_s=int(deadline - time.time()) + 60):
                events.put(ev)
                if st["over"]:
                    return  # leaving the generator stops the app
        except Exception as exc:  # noqa: BLE001 - the eval fails with it
            events.put({"event": "error", "error": f"{type(exc).__name__}: {exc}"})
        finally:
            events.put({"event": "end"})

    threading.Thread(target=carry(produce), daemon=True).start()
    futs: list[Any] = [None] * len(rows)
    got, started, app, why = 0, None, None, None
    per_s = mb.rate(mb.eval_gpus(base))
    stall = stall_seconds(max_tokens)
    try:
        while True:
            try:
                ev = events.get(timeout=WATCH_SECONDS)
            except queue.Empty:
                ev = {"event": "tick"}
            kind = ev["event"]
            if kind == "app":
                app = ev["app_id"]
                say(f"answering {len(rows)} rows of {target} in one batch on Modal "
                    f"({' or '.join(ev.get('gpus') or [])}); the first time builds the image")
            elif kind == "started":
                started = time.time()
                gpu = mb.device_gpu(ev.get("gpu") or "")
                per_s = mb.rate(gpu) if gpu else per_s
                say(f"container up on {ev.get('gpu')}: {ev.get('versions')}; loading {base}")
            elif kind == "loaded":
                st["answered"] = time.time()  # from here, a part that takes too long is a stall
                say(f"{base} loaded in {ev.get('seconds')}s; answering")
            elif kind == "rows":
                for i, a in enumerate(ev["answers"]):
                    c = Completion(text=THINK_OPEN.sub("", a.get("text") or ""), seconds=float(ev.get("seconds") or 0),
                                   input_tokens=int(a.get("input_tokens") or 0),
                                   output_tokens=int(a.get("output_tokens") or 0), billing="modal-gpu")
                    futs[ev["start"] + i] = pool.submit(carry(one), rows[ev["start"] + i], lambda _row, c=c: c)
                got += len(ev["answers"])
                st["answered"] = time.time()
                say(f"{got}/{len(rows)} rows answered")
            elif kind == "error":
                if ev.get("trace"):
                    say(ev["trace"])
                why = f"{target} could not answer in one batch on Modal ({got}/{len(rows)} rows answered): {ev['error']}"
                break
            elif kind in ("done", "end"):
                if got < len(rows):
                    why = f"the batch on Modal ended with {got}/{len(rows)} rows answered"
                break
            why = why_stop(deadline, stall)
            if why:
                break
    finally:
        cost = round((time.time() - started) * per_s, 6) if started else 0.0
        st["gpu_usd"] = cost
        if rid is not None:
            budget.ledger.settle(rid, cost)
        if why and app:  # stopped early: stop the GPU now, not when Modal's time limit ends it
            ok, msg = mb.stop_app(app)
            say(msg if ok else f"{msg}. It may still be billing: `opentrain gpus --stop` stops it")
    return [f for f in futs if f is not None], why


def answers(state: Path, eval_id: str, *, sealed_ok: bool = False) -> list[dict[str, Any]]:
    rec = get(state, eval_id)
    if rec["split"] == "heldout" and not sealed_ok:
        raise DatasetError("answers on held-out rows are sealed")
    p = (_sealed(state) if rec["split"] == "heldout" else _dir(state) / "answers") / f"{eval_id}.jsonl"
    return [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()] if p.exists() else []


def get(state: Path, eval_id: str) -> dict[str, Any]:
    p = _dir(state) / f"{eval_id}.json"
    if not p.exists() or "/" in eval_id:
        raise DatasetError(f"no eval {eval_id}")
    return json.loads(p.read_text())


def list_evals(state: Path, dataset: str | None = None, target: str | None = None) -> list[dict[str, Any]]:
    d = _dir(state)
    out = []
    for p in sorted(d.glob("eval_*.json"), reverse=True) if d.exists() else []:
        try:
            rec = json.loads(p.read_text())
        except ValueError:
            continue
        if (dataset and rec["dataset"] != dataset) or (target and rec["target"] != target):
            continue
        out.append({k: rec[k] for k in ("id", "dataset", "target", "split", "time", "summary")})
    return out


def settings(inference: dict[str, Any] | None) -> dict[str, Any]:
    """How a model answered: the same for every model an eval compares (older evals recorded none: the defaults)."""
    inference = inference or {}
    return {"max_tokens": int(inference.get("max_tokens") or 2048), "thinking": bool(inference.get("thinking"))}


def _describe(s: dict[str, Any]) -> str:
    return f"max_tokens {s['max_tokens']}, thinking {'on' if s['thinking'] else 'off'}"


def comparable(state: Path, dataset: str, target: str) -> list[dict[str, Any]]:
    """``target``'s held-out evals on ``dataset`` as it is now, oldest first: the grader it has now, its
    held-out rows and system prompt now (older evals carry no hash) and its inference settings now. Any other
    eval measured something else."""
    try:
        meta = Datasets(state).meta(dataset)
        grader, rows_now = meta.get("grader") or {"type": "judge"}, Datasets(state).heldout_hash(dataset)
    except DatasetError:
        meta, grader, rows_now = {}, None, None
    now = settings(meta.get("inference"))
    recs = sorted((get(state, e["id"]) for e in list_evals(state, dataset, target) if e["split"] == "heldout"),
                  key=lambda r: r["time"])
    return [r for r in recs if (grader is None or _same_grader(r.get("grader"), grader))
            and r.get("heldout_sha") in (None, rows_now) and settings(r.get("inference")) == now
            # a cancelled run (saved by older versions) is not a result
            and not any(x.get("error") == "cancelled" for x in r["rows"])]


def latest(state: Path, dataset: str, target: str) -> dict[str, Any] | None:
    """The held-out eval that speaks for ``target``: the first of those grading the most rows. It is fixed
    once made: running the same eval again until a lucky draw never replaces it, and a quick eval on a few
    rows (or one where many rows errored) never stands in for a full one at the gate."""
    held = comparable(state, dataset, target)
    if not held:
        return None
    n = lambda r: r["summary"].get("graded", r["summary"]["rows"])  # noqa: E731
    most = max(n(r) for r in held)
    return next(r for r in held if n(r) == most)


def _same_grader(a: dict[str, Any] | None, b: dict[str, Any]) -> bool:
    strip = lambda g: {k: v for k, v in (g or {"type": "judge"}).items() if k != "source"}  # noqa: E731
    return strip(a) == strip(b)


def _missing(state: Path, dataset: str, target: str, role: str) -> str:
    """Why ``target`` has no eval the gate can use, naming what differs when it was evaluated another way."""
    try:
        now = settings(Datasets(state).meta(dataset).get("inference"))
    except DatasetError:
        now = None
    other = [settings(get(state, e["id"]).get("inference")) for e in list_evals(state, dataset, target)
             if e["split"] == "heldout"]
    if now is not None and other and now not in other:
        return (f"{role} {target} was evaluated on {dataset} with {_describe(other[0])}, and {dataset} now answers "
                f"with {_describe(now)}: scores under different settings do not compare. Re-evaluate {target} "
                "(dataset_eval) so both answer the same way.")
    return (f"{role} {target} has no held-out eval on {dataset} under its current grader, rows and system prompt "
            "yet (re-evaluate it after any of those changed)")


def contamination(state: Path, dataset: str, training_file: Path) -> list[dict[str, Any]]:
    """Held-out rows whose prompt or reference appears (13-gram overlap >= 50%) in the training file, and
    short held-out prompts (too few words for 13-grams) that some training prompt equals, normalized."""
    from opentrain.kernel.integrity import OVERLAP, boilerplate, ngrams

    if not training_file.exists():
        return []
    text = training_file.read_text(errors="replace")
    held_rows = Datasets(state).heldout_rows(dataset)
    train = ngrams(text)
    prompts, train_prompts = set(), []
    for line in text.splitlines():
        try:
            msgs = json.loads(line).get("messages") or []
        except (ValueError, AttributeError):
            continue
        train_prompts.append(prompt_text({"messages": msgs}))
        prompts.add(norm_text(train_prompts[-1]))
        prompts.update(norm_text(m.get("content") or "") for m in msgs if m.get("role") == "user")
    # an instruction most prompts share is not a leak: learned from prompts only, ignored only in held-out prompts
    template = boilerplate([*train_prompts, *(prompt_text(r) for r in held_rows)])
    out = []
    for r in held_rows:
        for label, text in (("prompt", prompt_text(r)), ("reference", reference_of(r) or "")):
            full = ngrams(text)
            g = full - template if label == "prompt" else full
            if len(g) >= 3 and train and len(g & train) / len(g) >= OVERLAP:
                out.append({"id": r["id"], "what": label})
            elif label == "prompt" and len(full) < 3 and norm_text(text) and norm_text(text) in prompts:
                out.append({"id": r["id"], "what": label})
    return out


def decide(state: Path, dataset: str, candidate: str, baseline: str, *, allow_regressions: bool = False,
           min_rows: int | None = None, min_gain: float = MIN_GAIN) -> dict[str, Any]:
    from opentrain.evals.gate import noise_hint
    from opentrain.evals.harness.decisions.stats import bootstrap
    from opentrain.kernel.integrity import min_heldout

    need = min_rows if min_rows is not None else min_heldout()
    cand, base = latest(state, dataset, candidate), latest(state, dataset, baseline)
    reasons: list[str] = []
    if cand is None:
        return {"promote": False, "reasons": [_missing(state, dataset, candidate, "the candidate")]}
    if base is None:
        return {"promote": False, "reasons": [_missing(state, dataset, baseline, "the baseline")]}
    if cand.get("heldout_sha") != base.get("heldout_sha"):
        return {"promote": False, "reasons": [f"{candidate} and {baseline} were evaluated on different held-out rows "
                                              f"or system prompts of {dataset}; re-evaluate both on what it has now"]}
    c_rows = {r["id"]: r for r in cand["rows"]}
    b_rows = {r["id"]: r for r in base["rows"]}
    both = set(c_rows) & set(b_rows)
    # rows the baseline graded and the candidate did not (errored, or never ran): comparing the rest could
    # select away the candidate's hardest inputs, so the gate refuses, as the coding gate does
    lost = sorted(i for i, r in b_rows.items() if not r.get("error") and (i not in c_rows or c_rows[i].get("error")))
    if lost:
        return {"promote": False, "rows": 0, "candidate": candidate, "baseline": baseline,
                "ungraded_for_candidate": lost,
                "reasons": [f"{candidate} has no grade on {len(lost)} held-out rows {baseline} was graded on "
                            "(errored or not run); fix what stopped them and re-evaluate it on every row"]}
    # a row that errored only for the baseline says nothing about either model: compare the rows both graded
    errored = sorted(i for i in both if c_rows[i].get("error") or b_rows[i].get("error"))
    common = sorted(both - set(errored))
    c_mean = statistics.fmean(c_rows[i]["score"] for i in common) if common else 0.0
    b_mean = statistics.fmean(b_rows[i]["score"] for i in common) if common else 0.0
    # paired: the gain on each row both graded, and the 95% interval of its mean (bootstrap over rows)
    low, high = bootstrap([c_rows[i]["score"] - b_rows[i]["score"] for i in common])
    hint = noise_hint(len(common), b_mean, c_mean - b_mean, "held-out rows",
                      "add held-out rows (a new dataset with heldout=1; evaluate both there)", floor=need)
    if len(common) < need:
        reasons.append(f"only {len(common)} held-out rows graded for both (need {need})"
                       + (f"; {len(errored)} more errored on one side, fix that and re-evaluate" if errored else "")
                       + f"; {hint}")
    regressed = [i for i in common if b_rows[i]["passed"] and not c_rows[i]["passed"]]
    fixed = [i for i in common if c_rows[i]["passed"] and not b_rows[i]["passed"]]
    if c_mean - b_mean < min_gain:
        reasons.append(f"{candidate} scores {c_mean:.3f} against {baseline} at {b_mean:.3f}: a gain under "
                       f"{min_gain:.2f}")
    elif low <= 0 and len(common) >= need:
        reasons.append(f"{candidate} scores {c_mean:.3f} against {baseline} at {b_mean:.3f}, but the gain's 95% "
                       f"interval ({low:+.3f} to {high:+.3f}) includes no gain: it may be noise; {hint}")
    if regressed and not allow_regressions:
        reasons.append(f"{len(regressed)} rows regressed")
    return {"promote": not reasons, "reasons": reasons, "rows": len(common), "errored": len(errored),
            "candidate": candidate,
            "baseline": baseline, "candidate_score": round(c_mean, 4), "baseline_score": round(b_mean, 4),
            "gain_interval": [low, high], "settings": settings(cand.get("inference")),
            "fixed": fixed, "regressed": regressed, "candidate_eval": cand["id"], "baseline_eval": base["id"]}
