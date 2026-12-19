"""A second look at the training data before paid training, by an agent that did not build it.

When the agent sets a plan with a paid training step and there is training data to look at (a dataset, tasks,
traces, or a data file a training step names), a review starts by itself: the ``review`` agent, in a session of
its own with fresh context, gets the recipe, where the training and eval data are, and how answers are graded,
decides what to measure (free checks only: ``data measure``, reading rows, grading a few answers) and files a
verdict: ready, not ready or can't tell, with its numbers and one line on what to change. With no data yet
(a script will build it), the review waits and starts when the first training step runs, with the files and
the command that step names, instead of reporting that there is nothing to see.

The verdict is put on the plan, beside each training step, and reaches the builder as a reminder when the
review ends. It never blocks anything: the plan's approval works as it always did, nobody waits for it, and a
review that fails or runs out of time leaves "review could not run: <why>" on the plan instead. The same data
is not reviewed twice; when the data changes and the plan is set again, a new review replaces the old verdict.

How long a review may take is ``review.minutes`` in ``opentrain.jsonc`` (0 turns reviews off); how many model
calls it may make and on which model are the ``review`` agent's ``steps`` and ``model``, overridable like any
agent's.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

AGENT = "review"
TRAINING_KINDS = ("train", "ladder", "prompt")
"""Plan steps that train on the data (weights or a prompt): the ones a review is for."""
MINUTES = 15.0
"""How long a review may run before it is stopped and the plan says it could not run."""
VERDICTS = {"ready": "ready", "not_ready": "not ready", "cant_tell": "can't tell"}
TITLE = "data review before training"

log = logging.getLogger("opentrain.review")


def minutes(project: Any) -> float:
    """``review.minutes`` from the project's config, else ``MINUTES``; 0 turns reviews off."""
    from opentrain.kernel import config

    try:
        got = (config.load(project.directory).get("review") or {}).get("minutes")
        return MINUTES if got is None else max(0.0, float(got))
    except Exception:  # noqa: BLE001 - a bad setting falls back to the default
        return MINUTES


SCRIPT_KIND = "command"
"""A plan step that runs a script: when it is paid and the chat's recipe trains a model, it trains on the data too."""


def training_steps(steps: list[dict[str, Any]], scripts_train: bool = False) -> list[dict[str, Any]]:
    """The plan's steps that train on the data; with ``scripts_train`` (the chat's recipe trains a model) also its
    paid script steps, the way a script that trains the recipe's model gets the same look as ``run dataset``."""
    return [s for s in steps or [] if not s.get("skipped") and (
        s.get("kind") in TRAINING_KINDS
        or (scripts_train and s.get("kind") == SCRIPT_KIND and float(s.get("estimate_usd") or 0) > 0))]


def recipe_trains(project: Any, root: str) -> bool:
    """The chat's filed recipe trains a model: its method is a training one (not ``prompt``, which trains no
    weights), a built-in one or its own script's."""
    from opentrain.recipes.defaults import METHODS

    try:
        design = (((project.session(root) or {}).get("metadata") or {}).get("recipe_design") or {}).get("recipe") or {}
    except Exception:  # noqa: BLE001 - no chat behind it: nothing filed
        return False
    method = str((design.get("training") or {}).get("method") or design.get("method") or "").lower()
    return bool(method) and method != "prompt" and (method in METHODS or method == "custom")


def reviewed_steps(project: Any, root: str, steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The steps a review is for in this chat."""
    return training_steps(steps, scripts_train=recipe_trains(project, root))


# ------------------------------------------------------------------ what data the plan trains on


def _file_sig(p: Path) -> list[Any]:
    try:
        st = p.stat()
        return [st.st_size, st.st_mtime_ns]
    except OSError:
        return []


def data_signature(project: Any, root: str, rec: dict[str, Any]) -> dict[str, Any]:
    """What the review looked at, as plain values: the datasets and tasks here (sizes and change times, never
    their content), how answers are graded, the data recipe, the method and its settings, and the base model.
    Changing any of these changes what a training step would get; a price, a label or a reworded line does not."""
    from opentrain.data.datasets import Datasets
    from opentrain.data.tasks import HeldoutStore, Store
    from opentrain.recipes.recipe import declared_data, get

    state = Path(project.state)
    ds = Datasets(state)
    sets = {}
    for n in ds.names():
        try:
            meta = ds.meta(n)
        except Exception:  # noqa: BLE001
            continue
        sets[n] = {"train": _file_sig(ds.root / n / "train.jsonl"), "sealed": _file_sig(ds.sealed / f"{n}.jsonl"),
                   "grader": meta.get("grader"), "system": meta.get("system") or ""}
    tasks: dict[str, Any] = {}
    for store in (Store(state), HeldoutStore(state)):
        if store.root.is_dir():
            tasks[store.subdir] = sorted([i, *_file_sig(store.folder(i) / "controls.json")] for i in store.ids())
    try:
        training = get(project, root).get("training") or {}
    except Exception:  # noqa: BLE001
        training = {}
    from opentrain.kernel.trainfile import chat_choice

    # the plan's own words about the data are left out: rewording them must not start a new review
    return {"datasets": sets, "tasks": tasks, "data_recipe": declared_data(project, root),
            "method": training.get("method"), "settings": training.get("settings") or {},
            "base_model": chat_choice(project, root).get("base_model") or "",
            "traces": _file_sig(state / "traces" / "examples.jsonl")}


def fingerprint(project: Any, root: str, rec: dict[str, Any]) -> str:
    sig = json.dumps(data_signature(project, root, rec), sort_keys=True, default=str)
    return hashlib.sha256(sig.encode()).hexdigest()[:16]


DATA_FILES = (".jsonl", ".json", ".csv", ".tsv", ".parquet", ".arrow", ".txt")
"""What a data file a training step names looks like: rows in a file, not the script that reads them."""


def named_files(project: Any, texts: list[str], cwd: Path | None = None) -> list[str]:
    """The data files in the project these texts name (a step's label or note, a command line), as paths
    relative to the project folder, read from where the text points (``cwd``, else the project folder). Sealed
    files and OpenTrain's own record are never among them."""
    import re

    from opentrain.kernel.tools.paths import sealed

    root = Path(project.directory).resolve()
    out = []
    for text in texts:
        for tok in re.findall(r"[\w~./-][\w~./=-]*", text or ""):
            tok = tok.split("=", 1)[-1].rstrip(".,;:")
            if Path(tok).suffix.lower() not in DATA_FILES:
                continue
            for base in dict.fromkeys([Path(cwd).resolve() if cwd else root, root]):
                p = (base / Path(tok).expanduser()).resolve()
                try:
                    rel = p.relative_to(root)
                except ValueError:
                    continue
                if p.is_file() and not sealed(project, p) and rel.parts[:1] != (Path(project.state).name,):
                    out.append(str(rel))
                    break
    return list(dict.fromkeys(out))


def step_files(project: Any, rec: dict[str, Any], steps: list[dict[str, Any]]) -> list[str]:
    """The data files the plan's training steps (their label and note) and its brief's data line name."""
    texts = [str(s.get(k) or "") for s in steps for k in ("label", "note")]
    texts.append(str((rec.get("brief") or {}).get("data") or ""))
    return named_files(project, texts)


def has_data(project: Any, root: str, rec: dict[str, Any]) -> bool:
    """There is training data to review: a dataset with rows, coding tasks, the person's traces, or a data file
    a training step names. A plan set before any of these exist has nothing a review could look at."""
    sig = data_signature(project, root, rec)
    if any((v.get("train") or [0])[0] for v in sig["datasets"].values()) or any(sig["tasks"].values()) \
            or (sig.get("traces") or [0])[0]:
        return True
    return bool(step_files(project, rec, reviewed_steps(project, root, rec.get("steps") or [])))


# ------------------------------------------------------------------ the record on the plan


def _plan(project: Any, root: str) -> dict[str, Any] | None:
    return next(iter(project.store.find("plan", session_id=root)), None)


def _put(project: Any, root: str, review: dict[str, Any], token: str | None = None) -> bool:
    """Make the plan's review exactly ``review``; with ``token``, only while that review is still the plan's
    (a review the data has since replaced writes nothing)."""
    from opentrain.kernel.store import exact, lock_for

    with lock_for(f"review:{root}"):
        rec = _plan(project, root)
        if rec is None:
            return False
        old = rec.get("review") or {}
        if token is not None and old.get("token") != token:
            return False
        project.store.update("plan", rec["id"], {"review": exact(old, review) if old else review})
        return True


def _patch(project: Any, root: str, token: str, fields: dict[str, Any], running: bool = False) -> bool:
    """Add ``fields`` to the plan's review, read and written under one lock, only while that review is still the
    plan's (``token``) and, with ``running``, still running: a filed verdict is never written over."""
    from opentrain.kernel.store import lock_for

    with lock_for(f"review:{root}"):
        old = (_plan(project, root) or {}).get("review") or {}
        if old.get("token") != token or (running and old.get("state") != "running"):
            return False
        return _put(project, root, {**old, **fields}, token)


def settle(project: Any, root: str, token: str, **fields: Any) -> bool:
    """End a running review with ``fields`` (a verdict, or ``state=failed`` and ``why``), unless it ended."""
    return _patch(project, root, token, {**fields, "ended": time.time()}, running=True)


def fail(project: Any, root: str, token: str, why: str) -> bool:
    return settle(project, root, token, state="failed", why=" ".join(str(why).split())[:240])


def shown(review: dict[str, Any] | None) -> dict[str, Any] | None:
    """The review as the plan shows it beside each training step."""
    if not review:
        return None
    out = {k: review[k] for k in ("state", "verdict", "numbers", "change", "why", "session_id", "job_id", "ended")
           if review.get(k) not in (None, "", [])}
    out["text"] = line(review)
    return out


def line(review: dict[str, Any] | None) -> str:
    """The review in one line of plain words."""
    if not review:
        return ""
    state = review.get("state")
    if state == "running":
        return "Data review running: a separate agent is checking the training data. Nothing waits for it."
    if state == "waiting":
        return ("Data review waits for the training data: none exists yet, so it starts by itself when the first "
                "training step runs, with the files that step names.")
    if state == "failed":
        return f"Review could not run: {review.get('why') or 'no reason recorded'}."
    verdict = VERDICTS.get(review.get("verdict") or "", "can't tell")
    nums = "; ".join(review.get("numbers") or [])
    change = review.get("change") or ""
    return f"Data review: {verdict}." + (f" {nums}." if nums else "") + (f" Change: {change}" if change else "")


def for_builder(review: dict[str, Any] | None) -> str:
    """What the builder reads when the review ends (the job's reminder) or in the plan's tool result."""
    text = line(review)
    if not review or review.get("state") in ("running", "waiting"):
        return text
    if review.get("state") == "failed":
        return text + " Nothing is blocked: the plan goes on as it is."
    if review.get("verdict") == "ready":
        return text + " Nothing to change before training."
    return (text + " This blocks nothing and the plan's approval is unchanged. If you agree, fix the data before "
            "the training step runs and set the plan again (a new review follows); if you disagree, say why in a "
            "line when you tell the person.")


# ------------------------------------------------------------------ starting one


def on_plan(project: Any, sid: str) -> str | None:
    """After the plan is set: start a review when it has a training step and its data was not reviewed yet.
    Returns a line for the builder's tool result, or None (no training step, or reviews are off). Never
    raises: a review that cannot start is recorded as one that could not run."""
    from opentrain.kernel.plan import root_session
    from opentrain.kernel.store import lock_for

    try:
        root = root_session(project, sid)
        with lock_for(f"review-start:{root}"):  # two plans set at once start one review
            return _on_plan(project, root)
    except Exception as exc:  # noqa: BLE001 - a review is never a reason a plan fails
        log.exception("data review did not start")
        try:
            _put(project, root_session(project, sid), {"state": "failed", "at": time.time(),
                                                        "why": f"{type(exc).__name__}: {exc}"[:240],
                                                        "token": f"err{time.time_ns()}"})
        except Exception:  # noqa: BLE001
            pass
        return f"Review could not run: {type(exc).__name__}: {exc}. Nothing is blocked."


def _on_plan(project: Any, root: str) -> str | None:
    """Under the start lock: the same data keeps its review; changed data replaces a running one."""
    rec = _plan(project, root)
    if rec is None or not reviewed_steps(project, root, rec.get("steps") or []):
        return None
    limit = minutes(project)
    if limit <= 0:
        return None
    old = rec.get("review") or {}
    if not has_data(project, root, rec):  # nothing to look at yet: the first training step starts it
        if old.get("state") in ("running", "done"):
            return for_builder(old)
        waiting = {"state": "waiting", "at": time.time(), "token": f"wt{time.time_ns()}",
                   "steps": [s["id"] for s in reviewed_steps(project, root, rec.get("steps") or [])]}
        _put(project, root, waiting)
        return for_builder(waiting)
    fp = fingerprint(project, root, rec)
    if old.get("fingerprint") == fp and old.get("state") in ("running", "done"):
        return ("Same data as the last review, so it was not reviewed again. " + for_builder(old))
    if old.get("state") == "running" and old.get("job_id"):  # the data changed under it: it is replaced
        try:
            project.services["jobs"].cancel(old["job_id"], by="a new data review", quiet=True)
        except Exception:  # noqa: BLE001 - the old review writes nothing once replaced
            pass
    return start(project, root, rec, fp, limit)


def on_step(project: Any, sid: str, step_id: str, command: str | None = None, cwd: Path | None = None) -> str | None:
    """A paid job is starting for plan step ``step_id``: when it trains and the plan's review waited for data
    (the plan was set before any existed), the review starts now, with the data files and the command this step
    names. Returns a line for the job's result, or None. Never raises, never waits."""
    from opentrain.kernel.plan import root_session
    from opentrain.kernel.store import lock_for

    try:
        root = root_session(project, sid)
        with lock_for(f"review-start:{root}"):
            rec = _plan(project, root)
            old = (rec or {}).get("review") or {}
            if rec is None or old.get("state") != "waiting":
                return None
            steps = reviewed_steps(project, root, rec.get("steps") or [])
            step = next((s for s in steps if s["id"] == step_id), None)
            if step is None:
                of = next((s for s in rec.get("steps") or [] if s["id"] == step_id), {})
                step = next((s for s in steps if s["id"] == of.get("of")), None)
            limit = minutes(project)
            if step is None or limit <= 0:
                return None
            files = named_files(project, [command or "", str(step.get("label") or ""), str(step.get("note") or "")],
                                cwd)
            at = {"label": step.get("label") or step["kind"], "command": (command or "")[:600], "files": files}
            return start(project, root, rec, fingerprint(project, root, rec), limit, at)
    except Exception as exc:  # noqa: BLE001 - a review is never a reason a job fails
        log.exception("data review did not start at the training step")
        return f"Review could not run: {type(exc).__name__}: {exc}. Nothing is blocked."


def start(project: Any, root: str, rec: dict[str, Any], fp: str, limit: float,
          at_step: dict[str, Any] | None = None) -> str:
    agents = project.services["agents"]
    a = agents.find(AGENT)
    if a is None:
        raise RuntimeError(f"no {AGENT} agent (it was disabled or removed)")
    parent = project.session(root)
    child = project.create_session(title=TITLE, agent=AGENT, model=parent.get("model") if not a.model else None,
                                   parent_id=root)
    token = f"rv{time.time_ns()}"
    review = {"state": "running", "fingerprint": fp, "token": token, "session_id": child["id"], "at": time.time(),
              "steps": [s["id"] for s in reviewed_steps(project, root, rec.get("steps") or [])], "minutes": limit}
    _put(project, root, review)
    text = brief(project, root, rec, at_step)

    def work(job: Any) -> dict[str, Any]:
        return follow(project, root, token, child["id"], text, limit, job)

    job = project.services["jobs"].start_local(root, "subagent", TITLE, work,
                                               summarize=lambda r: for_builder(r if isinstance(r, dict) else None))
    project.store.update("job", job["id"], {"subagent_session": child["id"], "data_review": token})
    _patch(project, root, token, {"job_id": job["id"]})
    return (f"A data review started by itself (job {job['id']}): a separate agent checks the training data with "
            "free checks. Nothing waits for it; its verdict reaches you as a reminder and shows on the plan beside "
            "the training step.")


def follow(project: Any, root: str, token: str, child: str, text: str, limit: float, job: Any) -> dict[str, Any]:
    """The review's job: prompt the reviewer, wait for it (up to ``limit`` minutes), and settle the verdict.
    Every way it can end leaves a verdict or a reason on the plan."""
    import asyncio

    from opentrain.kernel.jobs import JobCancelled
    from opentrain.kernel.tools.general import _report, _waiting

    runner = project.services["runner"]

    def stop_reviewer() -> None:
        if runner.loop is not None and runner.busy(child):
            try:
                asyncio.run_coroutine_threadsafe(runner.interrupt(child), runner.loop).result(timeout=60)
            except Exception:  # noqa: BLE001
                pass

    try:
        item = runner.prompt(child, text)
        deadline = time.time() + limit * 60
        while runner.busy(child) or _waiting(project, child, item):
            if job.cancel_event.is_set():
                stop_reviewer()
                fail(project, root, token, "it was stopped before it finished")
                raise JobCancelled()
            if time.time() > deadline:
                stop_reviewer()
                fail(project, root, token, f"it ran past its {limit:g} minutes (review.minutes in opentrain.jsonc)")
                break
            time.sleep(0.5)
        rec = _plan(project, root) or {}
        if (rec.get("review") or {}).get("state") == "running":
            report = _report(project, child)
            parsed = parse(report)
            if parsed:
                settle(project, root, token, state="done", **parsed)
            else:
                fail(project, root, token, "the reviewer gave no verdict: " + report.split("\n")[0][:160])
    except JobCancelled:
        raise
    except Exception as exc:  # noqa: BLE001 - whatever went wrong is the reason on the plan
        log.exception("data review failed")
        fail(project, root, token, f"{type(exc).__name__}: {exc}")
    return (_plan(project, root) or {}).get("review") or {}


def parse(report: str) -> dict[str, Any] | None:
    """A verdict from the reviewer's reply when it filed none: its first line says ready, not ready or can't
    tell; the lines after it are the numbers, and a line starting "change" is what to change."""
    lines = [ln.strip(" -*#>\t") for ln in (report or "").splitlines()]
    lines = [ln for ln in lines if ln and not ln.startswith("[subagent session")]
    if not lines:
        return None
    head = lines[0].lower().replace("’", "'")
    verdict = ("not_ready" if "not ready" in head else "cant_tell" if ("can't tell" in head or "cannot tell" in head)
               else "ready" if "ready" in head else None)
    if verdict is None:
        return None
    change = next((ln.split(":", 1)[-1].strip() for ln in lines[1:] if ln.lower().startswith("change")), "")
    numbers = [ln[:200] for ln in lines[1:] if not ln.lower().startswith("change")][:6]
    return {"verdict": verdict, "numbers": numbers, "change": change[:240]}


def file(project: Any, sid: str, verdict: str, numbers: list[str], change: str = "") -> dict[str, Any]:
    """The reviewer files its verdict: it lands on the plan of the chat it reviews."""
    rec = next((p for p in project.store.find("plan") if (p.get("review") or {}).get("session_id") == sid), None)
    if rec is None:
        raise ValueError("this session is not reviewing a plan's data")
    review = rec["review"]
    if review.get("state") != "running":
        raise ValueError(f"this review already ended ({line(review)})")
    v = str(verdict or "").strip().lower().replace(" ", "_").replace("'", "").replace("can_t", "cant")
    if v not in VERDICTS:
        raise ValueError("verdict is ready, not_ready or cant_tell")
    nums = [" ".join(str(n).split())[:200] for n in (numbers or []) if str(n).strip()][:8]
    settle(project, rec["session_id"], review["token"], state="done", verdict=v, numbers=nums,
           change=" ".join(str(change or "").split())[:240])
    return (_plan(project, rec["session_id"]) or {}).get("review") or {}


def cut_by_restart(project: Any, job: dict[str, Any]) -> None:
    """A review the server restart cut: the plan says it could not run (the builder may set the plan again)."""
    for rec in project.store.find("plan"):
        r = rec.get("review") or {}
        if r.get("token") == job.get("data_review"):
            fail(project, rec["session_id"], r["token"], "the server restarted during it")


# ------------------------------------------------------------------ the brief


def brief(project: Any, root: str, rec: dict[str, Any], at_step: dict[str, Any] | None = None) -> str:
    """What the reviewer starts from: the plan's training, the recipe and what it needs from the data, where
    the training and eval data are and how answers are graded. What to check is the reviewer's call."""
    from opentrain.data.datasets import Datasets
    from opentrain.data.tasks import HeldoutStore, Store
    from opentrain.kernel import trainfile
    from opentrain.recipes.recipe import declared_data, get

    state = Path(project.state)
    meta = (project.session(root) or {}).get("metadata") or {}
    design = (meta.get("recipe_design") or {}).get("recipe") or {}
    training = (get(project, root).get("training") or {})
    tf = trainfile.for_chat(project, root)
    steps = reviewed_steps(project, root, rec.get("steps") or [])
    lines = ["Data review brief. Training is planned; check the data it trains on, then file your verdict.", ""]
    if rec.get("goal"):
        lines.append(f"Goal: {rec['goal'][:500]}")
    lines.append("Training steps: " + "; ".join(
        f"{s['label']} ({s['kind']}, est. ${float(s.get('estimate_usd') or 0):.2f})" for s in steps))
    if (rec.get("brief") or {}).get("data"):
        lines.append(f"What the plan says it trains on: {rec['brief']['data']}")
    method = training.get("method") or design.get("method")
    if method:
        lines.append(f"Method: {method}; settings: {json.dumps(training.get('settings') or design.get('settings') or {}, default=str)[:400]}")
    if design.get("data_steps"):
        lines.append("What the recipe needs from the data: " + "; ".join(design["data_steps"])[:800])
    if design.get("eval"):
        lines.append(f"How the recipe says it is judged: {design['eval'][:300]}")
    lines.append(f"Base model: {tf.base_model if tf.chosen else 'not picked yet'}; trainer: {tf.trainer}")
    dr = declared_data(project, root)
    lines.append(f"Data recipe (filters): {json.dumps(dr, default=str)[:300] if dr else 'the default clean preset'}")
    ds = Datasets(state)
    for n in ds.names():
        try:
            m = ds.meta(n)
        except Exception:  # noqa: BLE001
            continue
        c = m.get("counts") or {}
        lines.append(f"Dataset {n}: {c.get('train', '?')} training rows ({c.get('labelled', '?')} with a reference "
                     f"answer), {c.get('heldout', '?')} sealed eval rows; grader: "
                     f"{(m.get('grader') or {}).get('type', 'judge')}")
    train, sealed = Store(state), HeldoutStore(state)
    if train.ids() or sealed.ids():
        lines.append(f"Coding tasks: {len(train.ids())} training tasks, {len(sealed.ids())} sealed; each is graded "
                     "by its tests")
    files = list(dict.fromkeys([*(at_step or {}).get("files", []), *step_files(project, rec, steps)]))
    if at_step:
        lines.append(f"The first training step is starting now: {at_step['label']}"
                     + (f"; it runs: {at_step['command']}" if at_step.get("command") else "")
                     + ". Its data is what this command reads: find it from the command and the scripts it runs.")
    if files:
        lines.append("Training data files the plan names (read them yourself: `read`, `grep`; `data measure` "
                     "covers imported datasets only): " + ", ".join(files))
    lines += ["", "Start with `data measure` (free) for imported data. File with `data review_file`, then reply in "
              "under 120 words."]
    return "\n".join(lines)
