"""Evaluate any model on a dataset's held-out rows, and decide promotion from the results.

An eval runs a target (an engine model like ``claude-code/haiku`` or a trained version like
``v3``) on held-out rows, grades each answer with the dataset's grader, and stores:

    .opentrain/evals/<eval_id>.json              summary + per-row id, score, pass, time (no content)
    .opentrain/heldout/evals/<eval_id>.jsonl     the answers themselves (sealed, like the rows)

Only ids and numbers leave the sealed area, so the training agent can read results without ever
seeing a held-out prompt or answer. The same code runs on training rows (``split="train"``) for a
quick look at a model's outputs, which may be shown.

A row that never reached a verdict about the model (the model's server failed, the completion or the
judge could not be reached or gave no score, a script grader crashed) is ungraded: it keeps its error, has no
score, and is left out of both scores and every comparison. ``grader_errors`` counts the rows the grader itself
failed on, apart from the rest (``errors``): a crash may be the answer or the grader's own setup, and the record
says which rows and the error, never which it was. ``errors_note`` says how each kind was treated. A cancelled eval is not saved: its rows are not a result.

The gate (``decide``) compares a candidate with the baseline on the held-out rows both graded, by the bar the
Trainfile's promote line sets (``opentrain.evals.rule``): by default any higher mean (a size floor only when the person set
one) that the paired test (exact for pass/fail rows: fixed against regressed) says chance gives at most 1 time in 20,
split over the versions tried on these rows in this chat; regressions are weighed by that test unless the Trainfile says no
row may regress. It needs enough graded rows to mean anything (``OPENTRAIN_MIN_HELDOUT``), both models answered
the same way where they could have been (``mixed_paths``), and training data free of held-out text.

Each held-out eval records a hash of the held-out rows and the system prompt, and the inference settings
(max_tokens, thinking); evals that differ in any of them never compare. The eval that speaks for a model
is its first full one (``latest``), and a model has at most ``OPENTRAIN_HELDOUT_EVALS`` held-out evals on a
dataset, whatever settings each ran with: no best of many. The first held-out eval also seals the dataset
(``<state>/heldout/datasets/<name>.seal.json``): from then on its held-out rows, its grader and how rows are asked
(inference settings, system prompt) are fixed for the agent (changing the grader takes the person, in the app).
The seal is the rows', not the name's: a dataset whose held-out rows are the same rows (``twins``: the same inputs
and references, whatever the names and ids) carries their seal, their per-model eval cap and their history
(``scored_before``, stated with each held-out eval).

A dataset's ``group_by`` fields (a class label, a category) break every eval's score down per value
(``summary.groups``: rows, graded, passed, pass rate, mean), and a comparison of two evals states the change per
value too: arithmetic on the rows' own values, beside the whole-set number.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import queue
import statistics
import threading
import time
import uuid
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

from opentrain import jsonl
from opentrain.data.datasets import (
    DatasetError,
    Datasets,
    groups_of,
    prompt_of,
    prompt_text,
    reference_of,
    with_system,
)
from opentrain.evals.graders import (
    DEFAULT_JUDGE,
    Grade,
    GraderError,
    JudgeUnavailable,
    fingerprint,
    fingerprints,
    grade,
    is_script,
)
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
from opentrain.kernel.failures import JobFailure
from opentrain.kernel.progress import carry, say
from opentrain.kernel.spend import Meter


class GraderChanged(JobFailure, GraderError):
    """A dataset's grader changed after held-out rows were scored with it: OpenTrain's own rule, raised with its
    kind (``grader_changed``) so a job that stops on it is stored as that, never read back from text."""


CONCURRENCY = {"claude-code": 4, "anthropic": 8, "openai": 8, "openrouter": 8, "fireworks": 16, "tinker": 16,
               "river": 16, "modal": 32, "runpod": 32}
"""Rows asked at once, by who answers: Claude Code runs a process per answer on the person's plan; the APIs take
a few at once before they throttle; our own vLLM servers take 64 (``opentrain_modal.serve``)."""
DEFAULT_CONCURRENCY = 8
MLX_CONCURRENCY = 4  # mlx_lm.server queues 5 new connections and resets the rest, which would lose rows
BATCH_ROWS = 256  # rows vLLM answers together in a batched eval, and between progress reports
READY_SECONDS = 1800  # a cold start: an image built, weights downloaded, the model loaded
ROW_SECONDS = 300  # the longest one request waits for its answer (``complete``'s timeout)
STALL_SECONDS = 600
DOWN_AFTER = 3  # requests in a row that got no answer: the server stopped answering
WATCH_SECONDS = 1.0


def _dir(state: Path) -> Path:
    return state / "evals"


def _sealed(state: Path) -> Path:
    return state / "heldout" / "evals"


def _seal_file(state: Path, dataset: str) -> Path:
    return Datasets(state).sealed / f"{dataset}.seal.json"


def _own_scored(state: Path, dataset: str) -> bool:
    """A model has been scored on these held-out rows under this name: a practice, held-out or final eval exists.
    A seal alone is not a score (``eval freeze`` writes one before any model runs)."""
    from opentrain import scope

    with scope.everyone():  # whoever scored on them, the rows are fixed
        return any(e["split"] != "train" for e in list_evals(state, dataset))


def _content_of(state: Path, dataset: str) -> str | None:
    """``Datasets.heldout_content`` of ``dataset``, as its seal recorded it when it did (the rows are fixed since)."""
    p = _seal_file(state, dataset)
    try:
        rec = json.loads(p.read_text()) if p.exists() else {}
    except ValueError:
        rec = {}
    if rec.get("content"):
        return rec["content"]
    try:
        return Datasets(state).heldout_content(dataset)
    except (DatasetError, OSError, ValueError):
        return None


def twins(state: Path, dataset: str) -> list[str]:
    """The other datasets of the project whose held-out rows are these same rows (``Datasets.heldout_content``:
    the same inputs and references, whatever the names and ids) and have been scored. The seal is the rows', not
    the name's: their seal and eval history carry over to ``dataset``."""
    ds = Datasets(state)
    try:
        mine = ds.heldout_content(dataset)
    except (DatasetError, OSError, ValueError):
        return []
    if mine is None:
        return []
    return [n for n in ds.names() if n != dataset and _own_scored(state, n) and _content_of(state, n) == mine]


def heldout_evaluated(state: Path, dataset: str) -> bool:
    """Whether ``dataset``'s held-out rows are fixed, and so is its grader: sealed under this name (frozen, or held-out
    scored), or scored under another (``twins``). A copy of a frozen test no model was scored on is not fixed."""
    return _seal_file(state, dataset).exists() or _own_scored(state, dataset) or bool(twins(state, dataset))


def scored_before(state: Path, dataset: str) -> dict[str, Any]:
    """How often these held-out rows were scored, under every name they have (``twins``): held-out evals saved,
    by dataset, and each grader they were scored with."""
    from opentrain import scope
    from opentrain.evals.graders import describe

    names = [dataset, *twins(state, dataset)]
    with scope.everyone():
        every = [r for n in names for r in _records(state, n)]
    recs = [r for r in every if r.get("split") == "heldout" and not _cancelled(r)]
    own = [r for r in recs if scope.ours(r.get("session_id"))]  # another chat's count, never under which name or grader
    graders: list[str] = []
    for r in own:
        d = describe(r.get("grader") or {"type": "judge"})
        if d not in graders:
            graders.append(d)
    return {"evals": len(recs), "datasets": {n: k for n in names if (k := sum(1 for r in own if r["dataset"] == n)) or n == dataset},
            "graders": graders}


def scored_line(state: Path, dataset: str) -> str:
    """``scored_before`` in one plain sentence (empty when the rows were never scored)."""
    s = scored_before(state, dataset)
    if not s["evals"]:
        return ""
    where = ", ".join(f"{n} {k} times" for n, k in s["datasets"].items() if k)
    return (f"{dataset}'s held-out rows have been scored in {s['evals']} held-out evals" + (f" ({where})" if where else "")
            + (" under " + ("grader " if len(s["graders"]) == 1 else "graders ") + "; ".join(s["graders"]) if s["graders"] else "") + ".")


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
        from opentrain import scope

        with scope.everyone():  # naming the judge that is about to grade changes nobody's data
            ds.update_meta(dataset, grader={**spec, "model": judge_model or DEFAULT_JUDGE})


HELDOUT_EVALS = 3


def heldout_eval_cap() -> int:
    """Held-out evals one model may have on one dataset, whatever settings or system prompt each ran with: one
    cap per dataset, never a fresh one per setting (``OPENTRAIN_HELDOUT_EVALS``)."""
    import os

    return int(os.environ.get("OPENTRAIN_HELDOUT_EVALS", str(HELDOUT_EVALS)))


def sealed_scoring(state: Path, dataset: str) -> dict[str, Any] | None:
    """How held-out rows of ``dataset`` are answered since its seal (``{"inference": settings}``), or None:
    not sealed yet, or sealed by an older version that did not record it (the next held-out eval records it)."""
    p = _seal_file(state, dataset)
    return json.loads(p.read_text()).get("scoring") if p.exists() else None


def frozen_message(dataset: str, what: str, scoring: dict[str, Any] | None = None) -> str:
    """Why ``what`` (the inference settings, the system prompt) cannot change after the seal, and what to do."""
    was = f" ({_describe(settings(scoring['inference']))})" if scoring and scoring.get("inference") else ""
    return (f"{dataset}'s held-out rows have been scored, so how they are asked is fixed: the {what}{was} they were "
            "first scored with cannot change. A change would start a new eval set, and every change would give each "
            "model fresh looks at the same sealed rows. To ask another way, put new evaluation rows in a new dataset "
            "(a new name, heldout=1) with the settings you want and evaluate every model there.")


def _seal(state: Path, directory: Path, dataset: str, spec: dict[str, Any],
          inference: dict[str, Any] | None = None) -> None:
    """Record the grader and how rows are asked (``inference``) at the first held-out eval; after that a script
    grader must be the one recorded, sandbox or not: a script swapped in between evals could read held-out
    answers and leak them in its scores. And every held-out eval answers with the settings recorded then: a new
    setting would be a new eval set on the same sealed rows. (The agent's tools refuse either change by then;
    this also catches a meta.json edited by hand.)"""
    p = _seal_file(state, dataset)
    now = fingerprint(spec, directory)
    scoring = {"inference": settings(inference)} if inference is not None else None
    p.parent.mkdir(parents=True, exist_ok=True)
    try:  # made once: of two evals starting together, one seals and the other is checked against it
        try:
            content = Datasets(state).heldout_content(dataset)
        except (DatasetError, OSError, ValueError):  # the content is a record, never a reason to stop the seal
            content = None
        with open(p, "x") as f:
            f.write(json.dumps({"since": time.time(), "grader": now, **({"scoring": scoring} if scoring else {}),
                                **({"content": content} if content else {})}))
        return
    except FileExistsError:
        pass
    for _ in range(50):  # the other writer may be mid-write
        try:
            rec = json.loads(p.read_text())
            break
        except ValueError:
            time.sleep(0.01)
    else:
        rec = json.loads(p.read_text())
    if is_script(spec) and rec.get("grader") not in fingerprints(spec, directory):
        raise GraderChanged(f"the grader of {dataset} changed after its first held-out eval; a grader is fixed "
                            "once held-out rows have been scored. Ask the person to set or approve this grader in the "
                            "OpenTrain app.", kind="grader_changed", facts={"dataset": dataset})
    if scoring and rec.get("scoring") is None:  # sealed before this was recorded: from now on
        p.write_text(json.dumps({**rec, "scoring": scoring}))
    elif scoring and rec["scoring"].get("inference") != scoring["inference"]:
        raise DatasetError(frozen_message(dataset, "inference settings", rec["scoring"])
                           + f" This eval would have answered with {_describe(scoring['inference'])}; nothing ran.")


def concurrency(target: str, state: Path | None = None) -> int:
    """Rows asked at once when they go to a model one request each: ``OPENTRAIN_EVAL_CONCURRENCY``, else what
    the model's provider takes without throttling (``CONCURRENCY``)."""
    if os.environ.get("OPENTRAIN_EVAL_CONCURRENCY"):
        return max(1, int(os.environ["OPENTRAIN_EVAL_CONCURRENCY"]))
    who = _provider(target, state)
    if who == "local":
        from opentrain.serve import local

        with contextlib.suppress(local.LocalError):  # nothing here runs a model: starting it says so
            if local.default_runtime() == "mlx":
                return MLX_CONCURRENCY
    return CONCURRENCY.get(who, DEFAULT_CONCURRENCY)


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
            "system": meta.get("system"), "heldout_sha": ds.heldout_hash(dataset) if split != "train" else None}


def run(state: Path, directory: Path, dataset: str, target: str, *, split: str = "heldout", limit: int | None = None,
        judge_model: str | None = None, meter: Meter | None = None,
        progress: Callable[[int, int], None] | None = None, cancelled: Callable[[], bool] | None = None,
        ids: list[str] | None = None, batched: bool | None = None,
        admitted: dict[str, Any] | None = None, session_id: str | None = None,
        serve_gpus: list[str] | None = None) -> dict[str, Any]:
    """Answer and grade ``target`` on the dataset's rows and save the eval. An open model on Modal answers every
    row in one batch (``batched``: None picks that when it can, False sends rows to its server one request
    each); any other model gets ``concurrency`` requests at once. Either way the answers are graded here, and
    the eval stops early (nothing saved) when it is cancelled, its server is down or stops answering, or it runs
    past its deadline. It runs with ``admitted`` (``admit`` when it was started): a job that waited runs with what
    was admitted, and fails if the grader, system prompt or held-out rows changed while it waited. ``serve_gpus``:
    the chat's ``serve gpu``, which a batch on Modal starts on."""
    from opentrain.data.datasets import reference_hash

    ds = Datasets(state)
    now = admit(state, directory, dataset, split)
    changed = [what for key, what in (("grader_fp", "grader"), ("system", "system prompt"),
                                      ("heldout_sha", "held-out rows")) if admitted and admitted[key] != now[key]]
    if changed:
        raise DatasetError(f"{dataset} changed after this eval was admitted (its {', '.join(changed)}); start it "
                           "again so it runs on the dataset as it is now")
    conf = admitted or now
    rows = ds.heldout_rows(dataset) if split != "train" else ds.rows(dataset)
    test = None
    if split in ("practice", "final"):  # a frozen test's slice (``evals.frozen``): its rows, its hash checked
        from opentrain.evals import frozen

        test = frozen.check_unchanged(state, directory, dataset)
        want = set(frozen.slice_ids(state, dataset, split))
        rows = [r for r in rows if r["id"] in want]
    sealed = split in ("heldout", "final")  # practice answers are the agent's to read; final ones stay sealed
    stored = "heldout" if split == "final" else split  # the gate reads a final eval as a held-out one
    if ids:
        want = set(ids)
        rows = [r for r in rows if r["id"] in want]
    of = len(rows)
    if limit and split == "train" and not ids and int(limit) < len(rows):
        step = len(rows) / int(limit)  # a look at training rows: spread across the set, not its head
        rows = [rows[int(i * step)] for i in range(int(limit))]
    elif limit and int(limit) < len(rows):
        # held-out: the rows first in a fixed hash order of their ids, so every model gets the same rows (and a
        # larger limit keeps them) spread across the file rather than its head, which may be sorted by label
        keep = set(sorted((r["id"] for r in rows), key=lambda i: hashlib.sha256(i.encode()).hexdigest())[: int(limit)])
        rows = [r for r in rows if r["id"] in keep]
    if not rows:
        raise DatasetError(no_rows_said(state, dataset, split))
    spec, held_sha, inference = conf["grader"], conf["heldout_sha"], conf["inference"]
    from opentrain.kernel.complete import thinking_mismatch

    why = thinking_mismatch(state, target, inference.get("thinking"))  # scored as it was trained and is served
    if why:
        raise DatasetError(why)
    plan = batch_target(target, state) if batched is not False else None
    if batched and plan is None:
        raise DatasetError(f"{target} cannot be answered in one batch: that is for open models on Modal (modal/<id>, "
                           "a version trained there or registered with `ship register`); leave batched unset")
    if split != "train":
        _seal(state, directory, dataset, spec, inference)
    max_tokens = int(inference.get("max_tokens") or 2048)
    from opentrain.kernel.complete import open_base
    from opentrain.recipes.models import sampling_for

    # greedy unless the dataset samples (thinking models loop under greedy decoding): recorded with the eval
    decoding = sampling_for(open_base(target, state), inference.get("decoding"))
    eid = "eval_" + time.strftime("%Y%m%d%H%M%S") + "_" + uuid.uuid4().hex[:6]
    lock = threading.Lock()
    st: dict[str, Any] = {"done": 0, "streak": 0, "answered": None, "over": False, "gpu_usd": 0.0}
    down: list[str] = []  # the model's server is down or stopped answering: every row stops, none waits on its own

    def one(row: dict[str, Any], answer: Callable[[dict[str, Any]], Completion]) -> dict[str, Any]:
        if cancelled and cancelled():
            return {"id": row["id"], "score": None, "passed": None, "error": "cancelled"}
        if down:
            return {"id": row["id"], "score": None, "passed": None, "error": "not run: the server is down"}
        rid = meter.hold() if meter is not None else None
        out: dict[str, Any] = {"id": row["id"]}
        try:
            c = answer(row)
            with lock:
                st["streak"], st["answered"] = 0, time.time()
            out.update(seconds=round(c.seconds, 3), tokens=c.output_tokens, cost=c.cost, answer=c.text)
            g: Grade = grade(spec, prompt_text(row), c.text, reference_of(row), directory=directory,
                             default_model=judge_model,
                             heldout_state=state if split != "train" else None)  # practice in the final's wall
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
        except JudgeUnavailable as exc:  # the judge could not be reached or gave no score: left out of both
            out.update(score=None, passed=None, error=str(exc)[:300])
        except GraderError as exc:  # the grader failed on this answer: no verdict, counted apart, error kept
            out.update(score=None, passed=None, error=str(exc)[:300], grader_error=True)
        except CompletionError as exc:  # no answer from the model: ungraded, never a 0
            out.update(score=None, passed=None, error=str(exc)[:300])
        finally:
            if rid is not None:  # what the row cost is recorded whatever happened after it was paid for
                meter.settle(rid, out.get("cost", 0.0))
        with lock:
            st["done"] += 1
            n_done = st["done"]
        if progress and not st["over"]:
            progress(n_done, len(rows))
        return out

    def ask(row: dict[str, Any]) -> Completion:
        return complete(target, prompt_of(with_system(row, conf["system"])), state=state, max_tokens=max_tokens,
                        thinking=inference.get("thinking"), probe=False, sampling=decoding["params"])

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
    from opentrain.kernel.progress import Cancelled
    from opentrain.serve import local

    here = contextlib.ExitStack()
    why: str | None = None
    try:
        if plan:
            convs = [prompt_of(with_system(r, conf["system"])) for r in rows]
            for p in plan["prompts"]:
                convs = [with_prompt(p, c) for c in convs]
            deadline = t0 + deadline_seconds(len(rows), BATCH_ROWS, max_tokens)
            futs, why = _batched(target, plan, rows, convs, inference, pool, one, st, meter,
                                 deadline=deadline, why_stop=why_stop, sampling=decoding["params"], gpus=serve_gpus)
        else:
            try:
                here.enter_context(local.scoring(state, target, inference.get("thinking"), cancelled))
            except local.LocalError as exc:
                if cancelled and cancelled():
                    raise Cancelled(f"the eval of {target} on {dataset} was cancelled before it started") from None
                raise CompletionError(f"{target} did not start on this machine: {exc}") from None
            deadline = time.time() + deadline_seconds(len(rows), workers, max_tokens)  # its rows, not a download
            try:
                prepare(target, state)  # once for the job: a hung server is found here, not by every row
            except ServerDown as exc:
                down.append(str(exc))
            st["answered"] = time.time()
            futs = [] if down else [pool.submit(carry(one), r, ask) for r in rows]
        why = why or watch(futs, deadline, None if plan else stall_seconds(max_tokens))
    finally:
        with contextlib.suppress(local.LocalError):  # one that will not stop must not lose the answers it gave
            here.close()  # a server started here for this eval stops with it
        st["over"] = True  # rows still running when the eval stops are not waited for; their spend still settles
        pool.shutdown(wait=False, cancel_futures=True)
    if why == "cancelled" or (why is None and any(f.result().get("error") == "cancelled" for f in futs)):
        raise Cancelled(f"the eval of {target} on {dataset} was cancelled; a part-run is not kept as a result")
    if down:
        raise CompletionError(f"{down[0][:600]}. The eval stopped instead of waiting on every row; read the "
                              "server's log lines above, fix the cause and run it again.")
    if why:
        raise CompletionError(f"{why}. The eval stopped instead of waiting; nothing was saved. Read the run log (the "
                              "server's own lines), then run it again; OPENTRAIN_EVAL_STALL and OPENTRAIN_EVAL_DEADLINE "
                              "(seconds) give a slow model longer.")
    results = [f.result() for f in futs]
    with_groups(state, dataset, rows, results)
    errors = [r for r in results if r.get("error")]
    if errors and len(errors) == len(results):
        raise CompletionError(f"every row failed; first error: {errors[0]['error']}")
    graded = [r for r in results if not r.get("error")]
    secs = [r["seconds"] for r in results if "seconds" in r]
    summary = {"rows": len(results), "graded": len(graded), "passed": sum(1 for r in graded if r["passed"]),
               "mean_score": round(statistics.fmean(r["score"] for r in graded), 4),
               "errors": len(errors), "median_seconds": round(statistics.median(secs), 3) if secs else None,
               "cost_usd": round(sum(r.get("cost", 0.0) for r in results) + st["gpu_usd"], 4),
               "wall_seconds": round(time.time() - t0, 1), **({"of_rows": of} if len(rows) < of else {})}
    crashed = [r for r in errors if r.get("grader_error")]
    summary["grader_errors"] = len(crashed)
    summary["pass_rate"] = round(summary["passed"] / summary["graded"], 4)
    if errors:
        summary["errors_note"] = "; ".join(x for x in (
            f"{len(crashed)} rows the grader failed on, left out of both scores (first error: "
            f"{crashed[0]['error'][:160]})" if crashed else "",
            f"{len(errors) - len(crashed)} got no verdict (no answer from the model, or no judge), left out of both"
            if len(errors) > len(crashed) else "") if x)
    toks = [r["tokens"] for r in graded if r.get("tokens")]
    passed_toks = [r["tokens"] for r in results if r.get("tokens") and r.get("passed")]
    # what an answer costs in tokens (reasoning included): for goals like "same accuracy, fewer tokens"
    summary["mean_tokens"] = round(statistics.fmean(toks), 1) if toks else None
    summary["mean_tokens_passed"] = round(statistics.fmean(passed_toks), 1) if passed_toks else None
    if any(r.get("groups") for r in results):
        summary["groups"] = breakdown(results)
    if split != "train" and (before := scored_before(state, dataset))["evals"]:
        summary["scored_before"] = before  # these rows' looks so far, under every name they have
    if split == "train" and fingerprint(spec, directory) != conf["grader_fp"]:
        # the grader's code changed while rows were graded: which code gave which verdict is unknown, so none is saved
        raise DatasetError(f"{dataset}'s grader code changed while this eval ran; start it again so every verdict "
                           "comes from one version of the grader")
    record = {"id": eid, "dataset": dataset, "target": target, "split": stored, "grader": spec, "time": time.time(),
              **({"slice": split, "test": test["id"]} if test else {}),
              **({"untrained": not is_version(target)} if test else {}),
              **({"session_id": session_id} if session_id else {}),  # the chat it ran in: the gate's tries
              "inference": settings(inference), "decoding": decoding,
              "answered": "one batch on Modal" if plan else f"{workers} requests at a time",
              "summary": summary, **({"heldout_sha": held_sha} if held_sha else {}),
              # the grader's code as well as its spec: a reward file edited in place makes these verdicts stale
              **({"grader_fingerprint": conf["grader_fp"]} if split == "train" else {}),  # the code that graded
              "rows": [{k: r.get(k) for k in ("id", "score", "passed", "seconds", "tokens", "error")}
                       | ({"ref": r["ref"]} if "ref" in r else {})
                       | ({"groups": r["groups"]} if r.get("groups") else {})
                       | ({"reason": r.get("reason")} if not sealed else {}) for r in results]}
    save(state, record, results, sealed=sealed)
    return record


def group_fields(state: Path, dataset: str) -> list[str]:
    """The fields ``dataset`` breaks its scores down by (its ``group_by``), none when it names none."""
    try:
        return list(Datasets(state).meta(dataset).get("group_by") or [])
    except DatasetError:
        return []


def with_groups(state: Path, dataset: str, rows: list[dict[str, Any]], results: list[dict[str, Any]]) -> None:
    """Put each result's group values (``groups_of`` the dataset's ``group_by`` fields) on it, by row id."""
    fields = group_fields(state, dataset)
    if not fields:
        return
    by_id = {r["id"]: groups_of(r, fields) for r in rows}
    for res in results:
        if by_id.get(res["id"]):
            res["groups"] = by_id[res["id"]]


def breakdown(results: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    """Scores per group: for each field and each of its values, the rows with it, how many were graded, passed,
    the pass rate and the mean score (graded rows only, as for the whole set). Arithmetic on the rows' own values."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for r in results:
        for field, value in (r.get("groups") or {}).items():
            g = out.setdefault(field, {}).setdefault(value, {"rows": 0, "graded": 0, "passed": 0, "scores": []})
            g["rows"] += 1
            if not r.get("error") and r.get("score") is not None:
                g["graded"] += 1
                g["passed"] += int(bool(r.get("passed")))
                g["scores"].append(r["score"])
    for field in out.values():
        for g in field.values():
            xs = g.pop("scores")
            g["pass_rate"] = round(g["passed"] / g["graded"], 4) if g["graded"] else None
            g["mean_score"] = round(statistics.fmean(xs), 4) if xs else None
    return {f: dict(sorted(v.items())) for f, v in out.items()}


def groups_line(groups: dict[str, dict[str, dict[str, Any]]] | None) -> str:
    """``breakdown`` in one plain sentence (empty without one)."""
    parts = []
    for field, values in (groups or {}).items():
        each = [f"{v} {g['passed']}/{g['graded']} passed" + (f" (mean {g['mean_score']:.3f})"
                                                             if g.get("mean_score") is not None else "")
                for v, g in values.items()]
        parts.append(f"by {field}: " + ", ".join(each))
    return ("; ".join(parts) + ".") if parts else ""


def group_deltas(rec: dict[str, Any], prev: dict[str, Any], common: list[str]) -> str:
    """Per group, the mean of ``rec`` and of ``prev`` on the rows both graded, and the change: a whole-set mean that
    holds still can hide one group falling and another rising. Groups as ``rec``'s rows have them."""
    a, b = _graded(rec), _graded(prev)
    cells: dict[tuple[str, str], list[str]] = {}
    for i in common:
        for field, value in (a[i].get("groups") or b[i].get("groups") or {}).items():
            cells.setdefault((field, value), []).append(i)
    if not cells:
        return ""
    parts: dict[str, list[str]] = {}
    for (field, value), ids in sorted(cells.items()):
        ma = statistics.fmean(a[i]["score"] for i in ids)
        mb = statistics.fmean(b[i]["score"] for i in ids)
        parts.setdefault(field, []).append(f"{value} {mb:.3f} -> {ma:.3f} ({ma - mb:+.3f}, {len(ids)} rows)")
    return " By group, " + prev["target"] + " -> " + rec["target"] + ": " + "; ".join(
        f"{field}: " + ", ".join(each) for field, each in parts.items()) + "."


def save(state: Path, record: dict[str, Any], results: list[dict[str, Any]], *, sealed: bool) -> None:
    """Write an eval's record (ids and numbers) and its answers: sealed ones where only OpenTrain reads them. The
    record carries the version its target names (``version``, ``Registry.resolve``), whatever scored it: an eval
    OpenTrain answered, predictions a command wrote, or a scoring command's metric."""
    from opentrain.evals.registry import Registry, changed

    eid = record["id"]
    version = None
    if (state / "models" / "registry.json").exists() and not record.get("version"):
        version = Registry(state).resolve(str(record.get("target") or ""))
        if version:
            record["version"] = version
    _dir(state).mkdir(parents=True, exist_ok=True)
    (_dir(state) / f"{eid}.json").write_text(json.dumps(record, indent=1))
    answers_dir = _sealed(state) if sealed else _dir(state) / "answers"
    answers_dir.mkdir(parents=True, exist_ok=True)
    with open(answers_dir / f"{eid}.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps({"id": r["id"], "answer": r.get("answer"), "reason": r.get("reason"),
                                "error": r.get("error")}, ensure_ascii=False) + "\n")
    if record.get("version"):  # a version's recorded scores changed: its deliverable says so
        changed(state)


def annotate(state: Path, eval_id: str, **facts: Any) -> None:
    """Add what was worked out from a saved eval to its record."""
    p = _dir(state) / f"{eval_id}.json"
    if p.is_file():
        p.write_text(json.dumps({**json.loads(p.read_text()), **facts}, indent=1))


def _batched(target: str, plan: dict[str, Any], rows: list[dict[str, Any]], convs: list[list[dict[str, str]]],
             inference: dict[str, Any], pool: ThreadPoolExecutor, one: Callable[..., dict[str, Any]],
             st: dict[str, Any], meter: Meter | None, *, deadline: float,
             why_stop: Callable[[float, float | None], str | None],
             sampling: dict[str, Any] | None = None, gpus: list[str] | None = None) -> tuple[list[Any], str | None]:
    """Answer every row in one batch on Modal (``modal_backend.batch_generate``) and hand each part of answers to
    ``one`` to be graded here as it arrives. Returns the rows' futures and why it stopped early (None: every row
    was answered). Only prompts go to Modal; references and grading stay here. The GPU's time is recorded as
    running work before it starts and settled at what it ran. ``gpus``: the chat's ``serve gpu``, tried in order."""
    from opentrain.recipes.backends import modal_backend as mb
    from opentrain.recipes.models import look_up, serve_context, turn_end_ids

    look_up(plan["base"])  # its own context, read once from the Hub: vLLM refuses a longer one
    base, max_tokens = plan["base"], int(inference.get("max_tokens") or 2048)
    spec = {"base": base, "adapter": plan["adapter"], "max_tokens": max_tokens, "max_model_len": serve_context(base),
            "chat_template_kwargs": template_kwargs(base, inference.get("thinking")), "chunk": BATCH_ROWS,
            **({"sampling": sampling} if sampling else {}), **({"gpus": mb.serve_gpu(base, gpus)} if gpus else {}),
            **({"stop_token_ids": stops} if (stops := turn_end_ids(base)) else {})}
    rid = None
    if meter is not None:
        rid = meter.ledger.reserve(mb.eval_estimate(base, len(rows), max_tokens, spec.get("gpus")), f"{meter.what} (Modal GPU)",
                                   meter.run_id)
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
    per_s = mb.rate(mb.eval_gpus(base, gpus=spec.get("gpus")))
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
            meter.ledger.settle(rid, cost)
        if why and app:  # stopped early: stop the GPU now, not when Modal's time limit ends it
            ok, msg = mb.stop_app(app)
            say(msg if ok else f"{msg}. It may still be billing: `opentrain gpus --stop` stops it")
    return [f for f in futs if f is not None], why


def answers(state: Path, eval_id: str, *, sealed_ok: bool = False) -> list[dict[str, Any]]:
    rec = get(state, eval_id)
    if rec["split"] == "heldout" and not sealed_ok:
        raise DatasetError("answers on held-out rows are sealed")
    p = (_sealed(state) if rec["split"] == "heldout" else _dir(state) / "answers") / f"{eval_id}.jsonl"
    return jsonl.read(p)


def get(state: Path, eval_id: str) -> dict[str, Any]:
    p = _dir(state) / f"{eval_id}.json"
    if not p.exists() or "/" in eval_id:
        raise DatasetError(f"no eval {eval_id}")
    return json.loads(p.read_text())


def _records(state: Path, dataset: str | None = None, target: str | None = None) -> list[dict[str, Any]]:
    """Every saved eval (whole records), newest first: in a chat, its own and those made in no chat (``scope``)."""
    from opentrain import scope

    d = _dir(state)
    out = []
    for p in sorted(d.glob("eval_*.json"), reverse=True) if d.exists() else []:
        try:
            rec = json.loads(p.read_text())
        except ValueError:
            continue
        if (dataset and rec["dataset"] != dataset) or (target and rec["target"] != target) or not scope.ours(rec.get("session_id")):
            continue
        out.append(rec)
    return out


def _cancelled(rec: dict[str, Any]) -> bool:
    """A cancelled run (saved by older versions): not a result."""
    return any(x.get("error") == "cancelled" for x in rec.get("rows") or [])


def list_evals(state: Path, dataset: str | None = None, target: str | None = None) -> list[dict[str, Any]]:
    """Each eval's summary, newest first; ``cancelled`` marks one that is not a result."""
    return [{k: r[k] for k in ("id", "dataset", "target", "split", "time", "summary")}
            | ({"session_id": r["session_id"]} if r.get("session_id") else {})
            | ({"cancelled": True} if _cancelled(r) else {}) for r in _records(state, dataset, target)]


def settings(inference: dict[str, Any] | None) -> dict[str, Any]:
    """How a model answered: the same for every model an eval compares (older evals recorded none: the defaults).
    ``decoding`` only when it is not greedy (``sampled``: the model's own sampling settings with a fixed seed, or a
    dict of them), so evals from before it was recorded, all greedy, still compare."""
    inference = inference or {}
    out = {"max_tokens": int(inference.get("max_tokens") or 2048), "thinking": bool(inference.get("thinking"))}
    if inference.get("decoding") not in (None, "", "greedy"):
        out["decoding"] = inference["decoding"]
    return out


def _describe(s: dict[str, Any]) -> str:
    d = s.get("decoding")
    return (f"max_tokens {s['max_tokens']}, thinking {'on' if s['thinking'] else 'off'}"
            + (f", decoding {d if isinstance(d, str) else json.dumps(d, sort_keys=True)}" if d else ""))


class Scan:
    """One read of ``dataset``'s evals and of how it scores now, for a decision that asks several questions of
    them (``latest``, ``tries``) without reading every eval file each time."""

    def __init__(self, state: Path, dataset: str) -> None:
        self.state, self.dataset = state, dataset
        self.records = _records(state, dataset)
        ds, meta = Datasets(state), None
        try:
            meta = ds.meta(dataset)
            self.grader, self.rows_now = meta.get("grader") or {"type": "judge"}, ds.heldout_hash(dataset)
            self.settings = settings(meta.get("inference"))
        except DatasetError:
            self.grader, self.rows_now, self.settings = None, None, settings(None)
        self.asked = settings(meta.get("inference")) if meta is not None else None
        """How the dataset answers now, None when it cannot be read (``settings`` is the defaults then)."""
        from opentrain.evals.registry import Registry

        self.names = Registry(state).names_map() if (state / "models" / "registry.json").exists() else {}
        """Every name a version is recorded under, to its id (``Registry.names_map``)."""

    def who(self, name: str) -> str:
        """The identity ``name`` stands for: the version it names, else itself."""
        return self.names.get(name, name)

    def of(self, rec: dict[str, Any]) -> str:
        """Who an eval record is for: its version (``registry.version_of``), else its target."""
        from opentrain.evals.registry import version_of

        return version_of(rec, self.names) or rec["target"]

    def heldout(self, target: str | None = None) -> list[dict[str, Any]]:
        """Held-out evals, of ``target`` when given: every eval recorded for the version it names, under any name."""
        who = self.who(target) if target is not None else None
        return [r for r in self.records if r["split"] == "heldout" and (who is None or self.of(r) == who)]


def comparable(state: Path, dataset: str, target: str, path: str | None = None,
               scan: Scan | None = None) -> list[dict[str, Any]]:
    """``target``'s held-out evals on ``dataset`` as it is now, oldest first: the grader it has now, its
    held-out rows and system prompt now (older evals carry no hash) and its inference settings now. Any other
    eval measured something else. ``path`` (``batch``, ``served``): only evals answered that way (``path_of``)."""
    s = scan or Scan(state, dataset)
    recs = sorted(s.heldout(target), key=lambda r: r["time"])
    return [r for r in recs if (s.grader is None or _same_grader(r.get("grader"), s.grader))
            and r.get("heldout_sha") in (None, s.rows_now) and settings(r.get("inference")) == s.settings
            and not _cancelled(r) and (path is None or path_of(r) == path)]


def latest(state: Path, dataset: str, target: str, path: str | None = None,
           scan: Scan | None = None) -> dict[str, Any] | None:
    """The held-out eval that speaks for ``target``: the first of those grading the most rows. It is fixed
    once made: running the same eval again until a lucky draw never replaces it, and a quick eval on a few
    rows (or one where many rows errored) never stands in for a full one at the gate."""
    held = comparable(state, dataset, target, path, scan)
    if not held:
        return None
    n = lambda r: r["summary"].get("graded", r["summary"]["rows"])  # noqa: E731
    most = max(n(r) for r in held)
    return next(r for r in held if n(r) == most)


def with_heldout(state: Path, exclude: str | None = None) -> list[tuple[str, int]]:
    """The project's datasets that have held-out rows, with how many: where a model can be measured."""
    ds = Datasets(state)
    out = []
    for n in ds.mine():
        if n == exclude:
            continue
        try:
            k = len(ds.heldout_ids(n))
        except Exception:  # noqa: BLE001 - a dataset that cannot be read is not one to suggest
            continue
        if k:
            out.append((n, k))
    return out


def no_rows_said(state: Path, dataset: str, split: str) -> str:
    """Why an eval found nothing to score, and the ways on from here: the datasets that do have held-out rows,
    or giving this one some. A dead end names its exits."""
    if split != "heldout":
        return f"{dataset} has no {split} rows to evaluate"
    elsewhere = with_heldout(state, dataset)
    there = "; ".join(f"{n} ({k} held-out rows)" for n, k in elsewhere[:5])
    return (f"{dataset} has no held-out rows: every row is for training. "
            + (f"Evaluate on a dataset that has them: {there} (dataset_eval with that name; dataset_promote "
               f"with on=<that name> gates on it). " if elsewhere else "")
            + "Or import evaluation rows of your own as their own dataset with heldout=1, or evaluate on "
              "training rows with split=train (a look, not the gate's evidence).")


def _same_grader(a: dict[str, Any] | None, b: dict[str, Any]) -> bool:
    strip = lambda g: {k: v for k, v in (g or {"type": "judge"}).items() if k not in ("source", "modules")}  # noqa: E731
    return strip(a) == strip(b)


def _missing(scan: Scan, target: str, role: str) -> str:
    """Why ``target`` has no eval the gate can use, naming what differs when it was evaluated another way."""
    dataset, now = scan.dataset, scan.asked
    other = [settings(r.get("inference")) for r in scan.heldout(target)]
    if now is not None and other and now not in other:
        return (f"{role} {target} was evaluated on {dataset} with {_describe(other[0])}, and {dataset} now answers "
                f"with {_describe(now)}: scores under different settings do not compare. Re-evaluate {target} "
                "(dataset_eval) so both answer the same way.")
    said = (f"{role} {target} has no held-out eval on {dataset} under its current grader, rows and system prompt "
            "yet (re-evaluate it after any of those changed)")
    if is_version(scan.who(target)):
        others = sorted({r["target"] for r in scan.heldout() if not is_version(scan.of(r))})
        if others:
            said += (f". Held-out evals on {dataset} recorded under names that are no version's: {', '.join(others[:6])}; "
                     "an eval recorded under a name the version was given (version_register scored_as=[...]) is "
                     "the version's")
    return said


def contamination(state: Path, dataset: str, training_file: Path, extra_text: str = "",
                  split: str = "heldout") -> list[dict[str, Any]]:
    """Held-out rows whose prompt or reference appears (13-gram overlap >= 50%) in the training file, and
    held-out prompts that some training prompt equals, normalized, whatever their length. The n-grams come from
    each row's messages as text (``messages_text``), not its JSON. ``extra_text``: more that the model learned
    from beside the file (a prompt version's own system prompt, with its few-shot examples). The measure is
    ``integrity.Overlap``, the one the ``decontaminate`` step sheds to. ``split="train"``: the training rows instead
    (a look at training rows)."""
    return contaminations(state, [dataset], training_file, extra_text, split)


def contaminations(state: Path, names: list[str], training_file: Path, extra_text: str = "",
                   split: str = "heldout") -> list[dict[str, Any]]:
    """``contamination`` of one training file by each of these datasets, each judged on its own rows, with the file
    read once for all of them."""
    from opentrain.kernel.integrity import Overlap

    ds = Datasets(state)
    held = {n: ds.rows(n) if split == "train" else ds.heldout_rows(n) for n in names}
    held_rows = [r for rows in held.values() for r in rows]
    if not held_rows or not training_file.exists() and not extra_text:
        return []
    rows = []
    with training_file.open(errors="replace") if training_file.exists() else open(os.devnull) as lines:
        for line in lines:
            try:
                rows.append(json.loads(line).get("messages") or [])
            except (ValueError, AttributeError):
                continue
    seen = Overlap([(prompt_text(r), reference_of(r) or "") for r in held_rows], rows, extra_text)
    out, at = [], 0
    for own in held.values():
        rules: dict[tuple[int, str], str] = {}
        found = seen.leaks(list(range(at, at := at + len(own))), rules)
        out += [{"id": held_rows[k]["id"], "what": what, "rule": rules[(k, what)]} for k, what in found]
    return out


def leaked(state: Path, dataset: str, seen: dict[str, Any], split: str = "heldout") -> dict[str, str]:
    """{row id: the rule that found it} for ``dataset``'s held-out rows (training rows with ``split="train"``) that
    appear in what a model learned from (``seen``: ``kernel.tools.data.trained_on``'s training files and prompt
    text), by ``contamination``. The one count the gate and every eval's overlap fact read."""
    out: dict[str, str] = {}
    for f in seen.get("files") or []:
        for r in contamination(state, dataset, Path(f), split=split):
            out.setdefault(r["id"], r["rule"])
    if seen.get("text"):
        for r in contamination(state, dataset, Path("/nonexistent"), extra_text=seen["text"], split=split):
            out.setdefault(r["id"], r["rule"])
    return out


def path_of(rec: dict[str, Any]) -> str | None:
    """How an eval's answers were made: ``batch`` (every row in one offline batch on Modal), ``served`` (one
    request per row to the model's server or API), or None (an older eval that did not record it)."""
    how = rec.get("answered") or ""
    return "batch" if how.startswith("one batch") else "served" if how else None


_PATHS = {"batch": "in one batch on Modal (offline vLLM)", "served": "one request per row to its server or API"}


def mixed_paths(state: Path, a: dict[str, Any], b: dict[str, Any]) -> tuple[str | None, bool]:
    """(why two evals answered through different paths, in plain words; whether that refuses the comparison).
    A mix refuses when the one answered row by row could have been answered in one batch too: then the path,
    not the model, may be what changed (sampling, the chat template), and re-scoring it batched settles it. When it
    cannot be batched (an API model, an endpoint someone set) the mix is unavoidable and only noted."""
    pa, pb = path_of(a), path_of(b)
    if pa is None or pb is None or pa == pb:
        return None, False
    served = a if pa == "served" else b
    why = (f"{a['target']} was answered {_PATHS[pa]} and {b['target']} {_PATHS[pb]}")
    if batch_target(served["target"], state) is not None:
        return (why + f"; {served['target']} can be answered in one batch too, so a difference could be the path's, "
                f"not the model's. Re-evaluate {served['target']} with batched=true (dataset_eval) so both are "
                "scored the same way"), True
    return why + f"; {served['target']} cannot be answered in one batch, so this mix cannot be avoided", False


def tries(state: Path, dataset: str, baseline: str | None = None, scan: Scan | None = None,
          chat: str | None = None) -> list[str]:
    """The versions scored on ``dataset``'s held-out rows in chat ``chat`` (``baseline`` aside): each is one more
    look at the sealed rows in the same climb, so the gate splits its chance rate over them (``rule.Rule.bar``).
    Another chat is another climb and starts its own count, so the bar does not tighten forever. An eval from
    before chats were recorded, or with no chat, counts with every eval that has none."""
    s = scan or Scan(state, dataset)
    base = s.who(baseline) if baseline else None
    return sorted({s.of(r) for r in s.heldout()
                   if is_version(s.of(r)) and s.of(r) != base and r.get("session_id") == chat})


def decide(state: Path, dataset: str, candidate: str, baseline: str, *, min_rows: int | None = None,
           rule: Any = None, scan: Scan | None = None, exclude: Iterable[str] = ()) -> dict[str, Any]:
    """The dataset gate: is ``candidate`` better than ``baseline`` on the held-out rows both graded, by the bar
    ``rule`` sets (``opentrain.evals.rule``)? ``verdict`` says it in plain words. ``scan``: the dataset's evals
    read once for several decisions. ``exclude``: rows that never count (they appear in what the candidate
    learned from), left out of both sides; fewer than the minimum left refuses as any short set does."""
    from opentrain.evals.gate import noise_hint
    from opentrain.evals.harness.decisions.stats import paired_test
    from opentrain.evals.rule import Rule, luck
    from opentrain.kernel.integrity import min_heldout

    rule = rule or Rule()
    scan = scan or Scan(state, dataset)
    need = min_rows if min_rows is not None else min_heldout()
    cand, base = latest(state, dataset, candidate, scan=scan), latest(state, dataset, baseline, scan=scan)
    reasons: list[str] = []
    if cand is None:
        return {"promote": False, "reasons": [_missing(scan, candidate, "the candidate")]}
    if base is None:
        return {"promote": False, "reasons": [_missing(scan, baseline, "the baseline")]}
    if cand.get("heldout_sha") != base.get("heldout_sha"):
        return {"promote": False, "reasons": [f"{candidate} and {baseline} were evaluated on different held-out rows "
                                              f"or system prompts of {dataset}; re-evaluate both on what it has now"]}
    mixed, refuse = mixed_paths(state, cand, base)
    if mixed:  # each has an eval answered the other's way too: compare those
        for way in (path_of(base), path_of(cand)):
            c2, b2 = latest(state, dataset, candidate, way, scan), latest(state, dataset, baseline, way, scan)
            if c2 and b2 and c2.get("heldout_sha") == b2.get("heldout_sha"):
                cand, base, mixed, refuse = c2, b2, None, False
                break
    if refuse:
        return {"promote": False, "reasons": [mixed], "candidate": candidate, "baseline": baseline,
                "candidate_eval": cand["id"], "baseline_eval": base["id"]}
    out = set(exclude)
    c_rows = {r["id"]: r for r in cand["rows"] if r["id"] not in out}
    b_rows = {r["id"]: r for r in base["rows"] if r["id"] not in out}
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
    tried = tries(state, dataset, baseline, scan, chat=cand.get("session_id"))
    k = max(1, len(tried))
    bar = rule.bar(k)
    # paired, row by row: an exact sign test for pass/fail rows, a sign-flip permutation test for scores
    t = paired_test([c_rows[i]["score"] for i in common], [b_rows[i]["score"] for i in common], chance=bar)
    low, high = t["interval"]
    hint = noise_hint(len(common), b_mean, c_mean - b_mean, "held-out rows",
                      "add held-out rows (a new dataset with heldout=1; evaluate both there)", floor=need,
                      diffs=[c_rows[i]["score"] - b_rows[i]["score"] for i in common], usd_per_row=_per_row(cand, base))
    regressed = [i for i in common if b_rows[i]["passed"] and not c_rows[i]["passed"]]
    fixed = [i for i in common if c_rows[i]["passed"] and not b_rows[i]["passed"]]
    worse = "worse" if t["kind"] == "pass/fail" else "lower"
    counts = (f"{'better' if t['kind'] == 'pass/fail' else 'higher'} on {t['fixed']} rows, {worse} on "
              f"{t['regressed']} of {len(common)}")
    if len(common) < need:
        reasons.append(f"only {len(common)} held-out rows graded for both (need {need})"
                       + (f"; {len(errored)} more errored on one side, fix that and re-evaluate" if errored else "")
                       + f"; {hint}")
    scores = f"{candidate} scores {c_mean:.3f} against {baseline} at {b_mean:.3f}"
    if not rule.gained(c_mean - b_mean, b_mean):
        need = rule.floor(b_mean)
        reasons.append(f"{scores}: a gain under {need:.2f}" if need > 0 else f"{scores}: no gain")
    elif not t["better"] and len(common) >= need:
        reasons.append(f"{scores} ({counts}), but {luck(t['p'])}, and the bar is {rule.needs(k)}: it may be noise "
                       f"(the gain's {t['level']:.0%} interval is {low:+.3f} to {high:+.3f}); {hint}")
    if regressed and rule.regressions == "none":
        reasons.append(f"{len(regressed)} rows regressed, and the Trainfile says no row may regress")
    verdict = rule.verdict(counts, t, k)
    return {"promote": not reasons, "reasons": reasons, "rows": len(common), "errored": len(errored),
            **({"excluded": sum(1 for r in cand["rows"] if r["id"] in out)} if out else {}),
            "candidate": candidate,
            "baseline": baseline, "candidate_score": round(c_mean, 4), "baseline_score": round(b_mean, 4),
            "gain_interval": [low, high], "interval_level": t["level"], "p": t["p"], "chance_bar": round(bar, 5),
            "test": "exact sign test on the rows that changed" if t["kind"] == "pass/fail"
                    else "sign-flip permutation test of the mean difference",
            "versions_tried": len(tried), "bar": rule.describe(k, b_mean), "min_gain": rule.floor(b_mean),
            "verdict": verdict,
            **({"paths": mixed} if mixed else {}),
            "settings": settings(cand.get("inference")),
            "fixed": fixed, "regressed": regressed, "candidate_eval": cand["id"], "baseline_eval": base["id"]}


def _graded(rec: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {r["id"]: r for r in rec.get("rows") or [] if not r.get("error") and r.get("score") is not None}


COVERAGE = 0.9
"""Below this share of the rows either side attempted, a comparison says it covers only part of the set."""


NOISE_P = 0.05
"""The two-sided paired test's bar for "beyond noise" when one eval is compared with another (``compare_paired``,
``worklist.within_noise``): a stated parameter, shown with the outcome it decides."""


def compare_paired(rec: dict[str, Any], prev: dict[str, Any], label: str | None = None) -> str:
    """One eval against another on the same dataset and split, in one line: which conditions differ, or the paired
    result on the rows both graded with a two-sided test (so swapping the two keeps the strength of evidence and
    flips the sign), how much of the set that covers, and what more rows would take. Held-out evals say counts
    and the test, never which rows."""
    from opentrain.evals.gate import noise_hint
    from opentrain.evals.harness.decisions.stats import paired_test

    other = label or f"{prev['target']} ({prev['id']})"
    differ = [what for what, same in (
        ("grader", _same_grader(prev.get("grader"), rec.get("grader") or {"type": "judge"})),
        ("how the models answered (" + _describe(settings(prev.get("inference"))) + " vs "
         + _describe(settings(rec.get("inference"))) + ")",
         settings(prev.get("inference")) == settings(rec.get("inference"))),
        ("held-out rows", prev.get("heldout_sha") == rec.get("heldout_sha"))) if not same]
    a, b = _graded(rec), _graded(prev)
    common = sorted(set(a) & set(b))
    if not common:
        differ.append("rows (none graded in both)")
    if differ:
        return f"Against {other}: not comparable as they stand, they differ in " + "; ".join(differ) + "."
    ca, cb = [a[i]["score"] for i in common], [b[i]["score"] for i in common]
    up, down = paired_test(ca, cb), paired_test(cb, ca)
    p = min(1.0, 2 * min(up["p"], down["p"]))  # two-sided: a change either way is the claim
    base = statistics.fmean(cb)
    gain = statistics.fmean(ca) - base
    what = "held-out rows" if rec.get("split") == "heldout" else "rows"
    if p <= NOISE_P and abs(gain) > 1e-12:
        verdict = f"a {'gain' if gain > 0 else 'loss'} beyond noise"
    else:
        verdict = f"inconclusive: {len(common)} {what} cannot tell them apart (which is not evidence they are equal)"
    mixed = ""
    if up["fixed"] != up["regressed"] and abs(gain) > 1e-12 and (up["fixed"] > up["regressed"]) != (gain > 0):
        mixed = (f"; more rows {'better' if up['fixed'] > up['regressed'] else 'worse'}, yet the mean "
                 f"{'fell' if gain < 0 else 'rose'}: a few rows moved a lot")
    n_a, n_b = len(rec.get("rows") or []), len(prev.get("rows") or [])
    cover = ""
    if len(common) < COVERAGE * max(n_a, n_b, 1):
        cover = (f" It covers only {len(common)} of {max(n_a, n_b)} {what} ({rec['target']} graded {len(a)} of "
                 f"{n_a}, {prev['target']} {len(b)} of {n_b}; the rest errored or went ungraded): it speaks for "
                 "those rows, not the whole set.")
    return (f"Against {other} on the {len(common)} {what} both graded, with the same grader and settings: "
            f"{gain:+.3f} mean ({up['fixed']} rows better, {up['regressed']} worse{mixed}), two-sided p {p:.2f}: "
            f"{verdict}.{cover}{group_deltas(rec, prev, common)} " + noise_hint(len(common), base, abs(gain), what, "more rows, or a bigger check "
                                               "set built from the training data, would tell them apart",
                                               diffs=[x - y for x, y in zip(ca, cb)], usd_per_row=_per_row(rec, prev))
            + ".")


def _per_row(*recs: dict[str, Any]) -> float | None:
    """What one row cost to score, summed over the evals given (their recorded cost over their rows), or None."""
    total = 0.0
    for r in recs:
        s = (r or {}).get("summary") or {}
        rows = s.get("rows") or len((r or {}).get("rows") or [])
        if not rows or not isinstance(s.get("cost_usd"), (int, float)):
            return None
        total += float(s["cost_usd"]) / rows
    return total or None


def is_base(target: Any, base: str | None) -> bool:
    """Whether an eval's model is the base model ``base`` (as named, or called through a trainer: ``modal/<id>``)."""
    return bool(base) and isinstance(target, str) and (target == base or target.endswith("/" + str(base)))


def paired_with_others(state: Path, rec: dict[str, Any], base: str | None = None) -> dict[str, list[dict[str, Any]]]:
    """A finished eval against every other model scored on the same dataset and split (each one's newest eval):
    ``paired``, where the grader and the rows are the same, on the rows both graded (a row one side could not grade,
    a crashed grader or an endpoint error, is left out and counted: ``ungraded_here``, ``ungraded_there``), with the
    paired difference (this eval minus the other), its 95% interval, the rows each way (``stats.paired_test`` at a two-sided 95%) and the other's
    mean on those rows (``their_mean``), marked ``base`` when the other is the base model ``base``; else
    ``not_paired`` with what differs. Facts only: no verdict, no pick. Held-out evals give counts, never rows.
    Kept whole on the eval's own record (``compared``)."""
    from opentrain.evals.harness.decisions.stats import paired_test

    mine, seen = _graded(rec), set()
    out: dict[str, list[dict[str, Any]]] = {"paired": [], "not_paired": []}
    for other in _records(state, rec["dataset"]):
        if (other["id"] == rec["id"] or _cancelled(other) or other.get("split") != rec.get("split")
                or other.get("target") == rec.get("target") or other.get("target") in seen):
            continue
        seen.add(other.get("target"))
        theirs = _graded(other)
        differ = [what for what, same in (
            ("grader", _same_grader(other.get("grader"), rec.get("grader") or {"type": "judge"})),
            ("rows", other.get("heldout_sha") == rec.get("heldout_sha")
             and {r["id"] for r in other.get("rows") or []} == {r["id"] for r in rec.get("rows") or []}),
            ("rows graded", bool(set(theirs) & set(mine)))) if not same]
        about = {"against": other.get("target"), "eval": other["id"]}
        if differ or not mine:
            out["not_paired"].append({**about, "differs_in": [d if d != "rows graded" else "rows graded (none in common)"
                                                              for d in differ] or ["rows graded (none)"]})
            continue
        ids = sorted(set(mine) & set(theirs))
        a, b = [mine[i]["score"] for i in ids], [theirs[i]["score"] for i in ids]
        t, back = paired_test(a, b, chance=0.025), paired_test(b, a, chance=0.025)
        row = {**about, "rows": t["rows"], "difference": t["gain"], "interval_95": list(t["interval"]),
               "their_mean": round(sum(b) / len(b), 4), "rows_better": t["fixed"], "rows_worse": t["regressed"],
               "p_two_sided": round(min(1.0, 2 * min(t["p"], back["p"])), 4),
               "ungraded_here": len(set(theirs) - set(mine)), "ungraded_there": len(set(mine) - set(theirs)),
               "test": "exact sign test on the rows that changed" if t["kind"] == "pass/fail"
                       else "sign-flip permutation test of the mean difference"}
        if settings(other.get("inference")) != settings(rec.get("inference")):
            row["settings"] = f"{_describe(settings(rec.get('inference')))} vs {_describe(settings(other.get('inference')))}"
        if is_base(other.get("target"), base):
            row["base"] = True
        out["paired"].append(row)
    found = {k: v for k, v in out.items() if v}
    if found:  # the whole list stays on the eval's own record; the finish message shows two
        annotate(state, rec["id"], compared=found)
    return found


def _left_out(p: dict[str, Any]) -> str:
    """The rows a paired comparison left out because one side did not grade them, if any."""
    here, there = int(p.get("ungraded_here") or 0), int(p.get("ungraded_there") or 0)
    parts = [f"{n} row{'s' if n != 1 else ''} ungraded {where}" for n, where in
             ((here, "here"), (there, f"for {p['against']}")) if n]
    return f" ({', '.join(parts)}: left out)" if parts else ""


def paired_said(found: dict[str, list[dict[str, Any]]]) -> str:
    """``paired_with_others`` for the eval's finish message: against the base model, if it was paired, and against
    the other model with the highest mean, picked only among the models paired on every row this eval graded (so
    each mean in the pick is over the same rows: a mean over a pair's own smaller share of rows never outranks
    one over all of them); how many more comparisons the eval's record holds."""
    paired = found.get("paired") or []
    base = next((p for p in paired if p.get("base")), None)
    rest = [p for p in paired if p is not base and not p.get("ungraded_there")]
    top = max(rest, key=lambda p: p["their_mean"] if p.get("their_mean") is not None else float("-inf"), default=None)
    shown = [p for p in (base, top) if p is not None]

    def one(p: dict[str, Any], what: str) -> str:
        mean = f", mean {p['their_mean']:.3f}" if p.get("their_mean") is not None else ""
        return (f"against {what} {p['against']} ({p['eval']}{mean}) {p['difference']:+.3f} "
                f"[{p['interval_95'][0]:+.3f}, {p['interval_95'][1]:+.3f}] on {p['rows']} rows, {p['rows_better']} "
                f"better, {p['rows_worse']} worse, two-sided p {p['p_two_sided']:.2f}"
                + _left_out(p)
                + (f", answered with {p['settings']}" if p.get("settings") else ""))

    parts = []
    if shown:
        parts.append("Paired on these same rows and grader (this minus other, 95% interval): "
                     + "; ".join(one(p, "the base model" if p is base else "the highest-mean other model")
                                 for p in shown) + ".")
    more, unpaired = len(paired) - len(shown), len(found.get("not_paired") or [])
    counts = [x for x in (f"{more} more paired comparison{'s' if more != 1 else ''}" if more else "",
                          f"{unpaired} model{'s' if unpaired != 1 else ''} not paired (what differs is listed)"
                          if unpaired else "") if x]
    if counts:
        parts.append(", ".join(counts) + " in the eval's record (`eval results eval_id=` shows `compared`).")
    return " ".join(parts)
