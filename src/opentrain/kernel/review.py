"""A second look at the training data before training, by an agent that did not build it.

When the agent sets a plan with a step that trains on the data or builds it (``training_steps``: whatever the
step's price, a $0 or unpriced one too) and there is training data to look at (a dataset, tasks, traces, or a data file
a step names), a review starts by itself: the ``review`` agent, in a session of
its own with fresh context, gets the recipe, where the training and eval data are, and how answers are graded,
decides what to measure (free checks only: ``data measure``, reading rows, grading a few answers) and files a
verdict: ready, not ready or can't tell, with its numbers and one line on what to change. With no data yet
(a script will build it), the review waits and starts when the first such step runs, with the files and the
command that step names, instead of reporting that there is nothing to see. A step that starts after the data
changed since the last review (a teacher or a script built new rows) starts a new review of what it now uses.

The verdict is put on the plan, beside each training step, and reaches the builder as a reminder when the
review ends. A reviewer that ends without filing is asked once more to file; one that still files nothing leaves
"no verdict" on the plan and with the builder, never silence. A review that fails or runs out of time leaves "review
could not run: <why>" on the plan instead. The same data is not reviewed twice; when the data changes and the plan is
set again, a new review replaces the old verdict.

What a review looks at is what the step uses: the exact inputs a tool hands over (``on_step``'s ``inputs``: the
attempts an RL update learns from, so every round is new data), else what the plan's steps say they use (a step's
``data``), else what the project holds.

It decides nothing. A step that trains is held back once per data (``Held``), so that the verdict can be read before
the money is spent; the same call made again goes ahead, before the verdict or against it. The plan's approval works
as it always did.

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
"""Plan steps that train on the data (weights or a prompt)."""
BUILDS_DATA = ("teach",)
"""Plan steps that build training data (a teacher's passes become rows)."""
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
"""A plan step that runs a script: it may build the training data or train on it, so it is reviewed unless it says
it only measures a model (``about``: the base model or a trained version)."""


def training_steps(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The plan's steps that train on the data or build it: what each step does, never its price (a step the
    agent priced at $0, or under a name the plan did not read, gets the same look as a paid one)."""
    from opentrain.kernel.plan import measures

    return [s for s in steps or [] if not s.get("skipped") and (
        s.get("kind") in TRAINING_KINDS or s.get("kind") in BUILDS_DATA
        or (s.get("kind") == SCRIPT_KIND and not s.get("about") and not measures(s, steps)))]


def reviewed_steps(project: Any, root: str, steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The steps a review is for in this chat."""
    return training_steps(steps)


# ------------------------------------------------------------------ what data the plan trains on


def declared(steps: list[dict[str, Any]]) -> list[str]:
    """What the training steps say they use (a step's ``data``): dataset names, data files, task ids, or ``tasks`` and
    ``traces`` for all of those here. [] when none says."""
    return list(dict.fromkeys(str(d) for s in training_steps(steps) for d in s.get("data") or []))


def _file_sig(p: Path) -> list[Any]:
    try:
        st = p.stat()
        return [st.st_size, st.st_mtime_ns]
    except OSError:
        return []


def _here(project: Any, root: str, ds: Any, said: Any) -> list[str]:
    """The datasets a review is about: those the steps name, else this chat's own."""
    from opentrain import scope

    with scope.chat(project, root):
        return [n for n in ds.names() if n in said] if said else ds.mine()


def data_signature(project: Any, root: str, rec: dict[str, Any]) -> dict[str, Any]:
    """What the review looked at, as plain values: the datasets and tasks here (sizes and change times, never
    their content), how answers are graded, the data recipe, the method and its settings, and the base model.
    Changing any of these changes what a training step would get; a price, a label or a reworded line does not.
    Steps that say which data they use are reviewed on that data only: another project's dataset lying here is not
    theirs."""
    from opentrain.data.datasets import Datasets
    from opentrain.data.tasks import HeldoutStore, Store
    from opentrain.recipes.recipe import declared_data, get

    state = Path(project.state)
    ds = Datasets(state)
    said = declared(rec.get("steps") or [])
    sets = {}
    for n in _here(project, root, ds, said):
        try:
            meta = ds.meta(n)
        except Exception:  # noqa: BLE001
            continue
        sets[n] = {"train": _file_sig(ds.root / n / "train.jsonl"), "sealed": _file_sig(ds.sealed / f"{n}.jsonl"),
                   "grader": meta.get("grader"), "system": meta.get("system") or ""}
    tasks: dict[str, Any] = {}
    for store in (Store(state), HeldoutStore(state)):
        if store.root.is_dir():
            tasks[store.subdir] = sorted([i, *_file_sig(store.folder(i) / "controls.json")] for i in store.ids()
                                         if not said or "tasks" in said or i in said)
    try:
        training = get(project, root).get("training") or {}
    except Exception:  # noqa: BLE001
        training = {}
    from opentrain.kernel.trainfile import chat_choice

    # the plan's own words about the data are left out: rewording them must not start a new review
    return {"datasets": sets, "tasks": tasks, "data_recipe": declared_data(project, root),
            "method": training.get("method"), "settings": training.get("settings") or {},
            "base_model": chat_choice(project, root).get("base_model") or "",
            "traces": _file_sig(state / "traces" / "examples.jsonl") if not said or "traces" in said else []}


def fingerprint(project: Any, root: str, rec: dict[str, Any], files: list[str] | tuple[str, ...] = (),
                inputs: dict[str, Any] | None = None) -> str:
    """The data a review looks at, as one short hash: ``data_signature`` and the size and change time of each data
    file the steps name (``files``, relative to the project folder), or exactly the ``inputs`` a step was handed."""
    if inputs:
        return hashlib.sha256(json.dumps(inputs["key"], sort_keys=True, default=str).encode()).hexdigest()[:16]
    base = Path(project.directory)
    sig = json.dumps({**data_signature(project, root, rec),
                      **({"files": {f: _file_sig(base / f) for f in sorted(set(files))}} if files else {})},
                     sort_keys=True, default=str)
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
    texts = [str(s.get(k) or "") for s in steps for k in ("label", "note")] + [str(d) for s in steps
                                                                               for d in s.get("data") or []]
    texts.append(str((rec.get("brief") or {}).get("data") or ""))
    return named_files(project, texts)


COUNTED = (".jsonl", ".json", ".csv", ".tsv", ".ndjson")
"""Data files whose rows a review counts (the formats an import reads); others are named, not counted."""
COUNT_BYTES = 50 * 1024 * 1024
"""A bigger data file is named, not counted: reading it would hold the review up."""


def file_rows(project: Any, rel: str) -> dict[str, Any]:
    """What a data file in the project holds, read the way an import reads rows (``datasets.normalize``: chat
    turns, or a prompt and an answer under any of the names an import knows): its rows, how many have an answer
    to learn from (``datasets.answered``) and how many none, the fields read as the prompt and the answer, and
    rows no prompt could be found in. Never raises: a file it cannot read says why."""
    from collections import Counter

    from opentrain.data.datasets import DatasetError, answered, format_of, normalize, read_file

    path = Path(project.directory) / rel
    out: dict[str, Any] = {"file": rel}
    try:
        if path.suffix.lower() not in COUNTED:
            return {**out, "not_counted": f"{path.suffix} rows are not read here: read the file yourself"}
        if path.stat().st_size > COUNT_BYTES:
            return {**out, "not_counted": f"over {COUNT_BYTES >> 20} MB: read part of it yourself"}
        rows = read_file(path)
    except Exception as exc:  # noqa: BLE001 - a file that cannot be read is named with the reason
        return {**out, "not_counted": f"could not read it: {type(exc).__name__}: {exc}"[:200]}
    with_answer = unreadable = 0
    read_as: Counter[str] = Counter()
    for raw in rows:
        try:
            row = normalize(raw)
        except (DatasetError, TypeError, AttributeError):
            unreadable += 1
            continue
        with_answer += answered(row)
        cols = format_of(raw).get("columns")
        read_as[cols if isinstance(cols, str) else ", ".join(f"{k}={v}" for k, v in cols.items())] += 1
    first = next((r for r in rows if isinstance(r, dict)), {})
    return {**out, "rows": len(rows), "with_answer": with_answer, "without_answer": len(rows) - unreadable - with_answer,
            **({"no_prompt_found": unreadable} if unreadable else {}),
            "read_as": [k for k, _ in read_as.most_common(3)], "fields": sorted(first)[:12]}


def count_line(c: dict[str, Any]) -> str:
    """``file_rows`` in one line for the brief."""
    if "not_counted" in c:
        return f"{c['file']}: not counted ({c['not_counted']})"
    return (f"{c['file']}: {c['rows']} rows, {c['with_answer']} with an answer to learn from"
            + (f", {c['no_prompt_found']} with no prompt found" if c.get("no_prompt_found") else "")
            + (f" (read as {'; '.join(c['read_as'])})" if c.get("read_as") else "")
            + (f"; fields: {', '.join(c['fields'])}" if c.get("fields") else ""))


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
    out = {k: review[k] for k in ("state", "verdict", "numbers", "change", "reply", "why", "session_id", "job_id",
                                  "ended")
           if review.get(k) not in (None, "", [])}
    out["text"] = line(review)
    return out


def line(review: dict[str, Any] | None) -> str:
    """The review in one line of plain words."""
    if not review:
        return ""
    state = review.get("state")
    if state == "running":
        return "Data review running: a separate agent is checking the training data."
    if state == "waiting":
        return ("Data review waits for the training data: none exists yet, so it starts by itself when the first "
                "training step runs, with the files that step names.")
    if state == "failed":
        return f"Review could not run: {review.get('why') or 'no reason recorded'}."
    if review.get("verdict") not in VERDICTS:
        reply = review.get("reply") or ""
        return ("Data review: no verdict. The reviewer filed none" + (", even when asked again" if
                review.get("asked_again") else "") + "." + (f" Its reply: {reply}" if reply else ""))
    verdict = VERDICTS[review["verdict"]]
    nums = "; ".join(review.get("numbers") or [])
    change = review.get("change") or ""
    return f"Data review: {verdict}." + (f" {nums}." if nums else "") + (f" Change: {change}" if change else "")


def for_builder(review: dict[str, Any] | None) -> str:
    """What the builder reads when the review ends (the job's reminder) or in the plan's tool result."""
    text = line(review)
    if not review or review.get("state") in ("running", "waiting"):
        return text
    held = review.get("held")
    again = f" \"{held}\" was held back for this and has not started: run it when you are ready." if held else ""
    if review.get("state") == "failed":
        return text + " Nothing is blocked: the plan goes on as it is." + again
    if review.get("verdict") == "ready":
        return text + " Nothing to change before training." + again
    if review.get("verdict") not in VERDICTS:
        return text + " This blocks nothing and the plan's approval is unchanged." + again
    return (text + " This blocks nothing and the plan's approval is unchanged. If you agree, fix the data and set "
            "the plan again (a new review follows); if you disagree, say why when you tell the person." + again)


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
    fp = fingerprint(project, root, rec, step_files(project, rec, reviewed_steps(project, root, rec.get("steps") or [])))
    if old.get("fingerprint") == fp and old.get("state") in ("running", "done"):
        return ("Same data as the last review, so it was not reviewed again. " + for_builder(old))
    if old.get("state") == "running":  # the data changed under it: it is replaced
        _replace(project, old)
    return start(project, root, rec, fp, limit)


def _replace(project: Any, old: dict[str, Any]) -> None:
    try:
        project.services["jobs"].cancel(old["job_id"], by="a new data review", quiet=True)
    except Exception:  # noqa: BLE001 - the old review writes nothing once replaced
        pass


class Held(Exception):
    """A training step was held back, once, so its data review's verdict can come first."""


def trains(step: dict[str, Any]) -> bool:
    """The step changes a model or a prompt, as far as the plan says (a script says so by its method)."""
    return step.get("kind") in TRAINING_KINDS or bool(step.get("method")) or "method" in (step.get("implements") or [])


def _hold(project: Any, root: str, step: dict[str, Any]) -> None:
    """Hold ``step`` back for the running review, unless a step was already held for it: then the call was made again
    knowing that, and goes ahead."""
    r = (_plan(project, root) or {}).get("review") or {}
    if r.get("state") != "running" or r.get("held") or not trains(step):
        return
    label = str(step.get("label") or step["kind"])
    _patch(project, root, r["token"], {"held": label}, running=True)
    if r.get("job_id"):
        project.store.update("job", r["job_id"], {"holding": label})  # waited for: nobody is pushed to carry on
    raise Held(f"Not started yet, and nothing was spent: a separate agent is checking the data \"{label}\" would "
               f"learn from (run {r.get('job_id')}, up to {float(r.get('minutes') or MINUTES):g} min). Its verdict wakes "
               "you: end your turn, or do other work. Then run this again, or fix the data first. This happens once for "
               "the same data: making the same call again now starts it without the verdict, if you have a reason to.")


def on_step(project: Any, sid: str, step_id: str | None, command: str | None = None,
            cwd: Path | None = None, inputs: Any = None, may_hold: bool = False) -> str | None:
    """A job is starting for plan step ``step_id``. When that step trains on the data or builds it, a review starts now, with the data
    files and the command this step names: when the plan's review waited for data (the plan was set before any
    existed), when there is no review yet, or when the data changed since the last one ended. A running review is
    left to finish. ``inputs``: exactly what the step learns from, when its tool knows (``what`` in words, ``key``:
    what makes it this data, ``facts``: measured lines, ``look``: what to open), or a function that gives it, called here so that a
    fact it cannot read never stops the step; it is then the only data reviewed,
    and a review still running on other data is replaced. Returns a line for the job's result, or None. Never waits;
    raises only ``Held``, with ``may_hold``."""
    from opentrain.kernel.plan import root_session
    from opentrain.kernel.store import lock_for

    try:
        root = root_session(project, sid)
        with lock_for(f"review-start:{root}"):
            rec = _plan(project, root)
            if rec is None:
                return None
            old = rec.get("review") or {}
            steps = reviewed_steps(project, root, rec.get("steps") or [])
            step = next((s for s in steps if s["id"] == step_id), None) if step_id else None
            if step is None and step_id:
                of = next((s for s in rec.get("steps") or [] if s["id"] == step_id), {})
                step = next((s for s in steps if s["id"] == of.get("of")), None)
            limit = minutes(project)
            if step is None or limit <= 0:
                return None
            inputs = inputs() if callable(inputs) else inputs
            files = named_files(project, [command or "", str(step.get("label") or ""), str(step.get("note") or "")],
                                cwd)
            fp = fingerprint(project, root, rec, [*files, *step_files(project, rec, steps)], inputs)
            if old.get("state") == "running":
                if not inputs or old.get("fingerprint") == fp:
                    if may_hold:
                        _hold(project, root, step)
                    return None
                _replace(project, old)
            if old.get("state") in ("done", "failed") and old.get("fingerprint") == fp:
                return None  # this data was reviewed (or its review could not run) and has not changed since
            at = {"label": step.get("label") or step["kind"], "command": (command or "")[:600], "files": files,
                  **({"inputs": inputs} if inputs else {})}
            said = start(project, root, rec, fp, limit, at)
            if may_hold:
                _hold(project, root, step)
            return said
    except Held:
        raise
    except Exception as exc:  # noqa: BLE001 - a review is never a reason a job fails
        log.exception("data review did not start at the training step")
        return f"Review could not run: {type(exc).__name__}: {exc}. Nothing is blocked."


def start(project: Any, root: str, rec: dict[str, Any], fp: str, limit: float,
          at_step: dict[str, Any] | None = None) -> str:
    from opentrain.kernel import helpers

    agents = project.services["agents"]
    a = agents.find(AGENT)
    if a is None:
        raise RuntimeError(f"no {AGENT} agent (it was disabled or removed)")
    child = helpers.start(project, root, AGENT, TITLE, helpers.pick(project, root, a))
    token = f"rv{time.time_ns()}"
    steps = reviewed_steps(project, root, rec.get("steps") or [])
    files = list(dict.fromkeys([*(at_step or {}).get("files", []), *step_files(project, rec, steps)]))
    review = {"state": "running", "fingerprint": fp, "token": token, "session_id": child["id"], "at": time.time(),
              "steps": [s["id"] for s in steps], "minutes": limit, **({"files": files} if files else {})}
    _put(project, root, review)

    def work(job: Any) -> dict[str, Any]:
        try:  # here, not before the job: it may ask a CLI, and a reviewer that cannot run is said on the plan
            helpers.check(child["model"])
        except helpers.ToolError as exc:
            fail(project, root, token, str(exc))
            return (_plan(project, root) or {}).get("review") or {}
        try:  # the brief reads the data files to count their rows: in the job, so the step that started it never waits
            text = brief(project, root, rec, at_step)
        except Exception as exc:  # noqa: BLE001 - whatever went wrong is the reason on the plan
            log.exception("data review brief failed")
            fail(project, root, token, f"{type(exc).__name__}: {exc}")
            return (_plan(project, root) or {}).get("review") or {}
        verdict = follow(project, root, token, child["id"], text, limit, job)
        project.store.update("job", job.job_id, {"runs_on": helpers.ran_on(project, child)})
        return verdict

    job = project.services["jobs"].start_local(root, "subagent", TITLE, work,
                                               summarize=lambda r: for_builder(r if isinstance(r, dict) else None))
    project.store.update("job", job["id"], {"subagent_session": child["id"], "data_review": token,
                                             "runs_on": helpers.ran_on(project, child)})
    _patch(project, root, token, {"job_id": job["id"]})
    return (f"A data review started by itself (run {job['id']}): a separate agent checks the training data with "
            "free checks. Its verdict reaches you as a reminder and shows on the plan beside the training step.")


NUDGE = ("You ended without filing a verdict, so the builder has none. File it now with `data review_file` "
         "(ready, not_ready or cant_tell, with the numbers you have; cant_tell when you could not measure enough), "
         "then reply in under 120 words.")
"""What a reviewer that ended its turn without filing is told, once."""
NUDGE_MINUTES = 3.0
"""How long the reviewer has to file after being asked again, even when its own time is nearly up."""


def follow(project: Any, root: str, token: str, child: str, text: str, limit: float, job: Any) -> dict[str, Any]:
    """The review's job: prompt the reviewer, wait for it (up to ``limit`` minutes), and settle the verdict. A
    reviewer whose turn ends without a filed verdict is asked once more to file (``NUDGE``); one that still files
    none leaves "no verdict" with its reply. Every way it can end leaves a verdict or a reason on the plan."""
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

    def wait(item: Any, deadline: float) -> bool:
        """Until the reviewer's turn ends; False when it ran past ``deadline`` (then the review failed)."""
        while runner.busy(child) or _waiting(project, child, item):
            if job.cancel_event.is_set():
                stop_reviewer()
                fail(project, root, token, "it was stopped before it finished")
                raise JobCancelled()
            if time.time() > deadline:
                stop_reviewer()
                fail(project, root, token, f"it ran past its {limit:g} minutes (review.minutes in opentrain.jsonc)")
                return False
            time.sleep(0.5)
        return True

    def unfiled() -> bool:
        return ((_plan(project, root) or {}).get("review") or {}).get("state") == "running"

    try:
        deadline = time.time() + limit * 60
        if wait(runner.prompt(child, text, by_agent=True), deadline) and unfiled():
            # its turn ended with no verdict filed (it forgot, or its turn broke off): asked once more to file
            wait(runner.prompt(child, NUDGE, by_agent=True), max(deadline, time.time() + NUDGE_MINUTES * 60))
        if unfiled():
            # still no verdict filed with `data review_file`: none is read out of its words; its reply goes as it is
            settle(project, root, token, state="done", verdict=None, asked_again=True,
                   reply=_report(project, child).strip())
    except JobCancelled:
        raise
    except Exception as exc:  # noqa: BLE001 - whatever went wrong is the reason on the plan
        log.exception("data review failed")
        fail(project, root, token, f"{type(exc).__name__}: {exc}")
    return (_plan(project, root) or {}).get("review") or {}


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
    nums = [" ".join(str(n).split()) for n in (numbers or []) if str(n).strip()]
    settle(project, rec["session_id"], review["token"], state="done", verdict=v, numbers=nums,
           change=" ".join(str(change or "").split()))
    return (_plan(project, rec["session_id"]) or {}).get("review") or {}


def cut_by_restart(project: Any, job: dict[str, Any]) -> None:
    """A review the server restart cut: the plan says it could not run (the builder may set the plan again)."""
    for rec in project.store.find("plan"):
        r = rec.get("review") or {}
        if r.get("token") == job.get("data_review") and fail(project, rec["session_id"], r["token"],
                                                             "the server restarted during it") and r.get("held"):
            from opentrain.ot import speak

            # a step was held for its verdict: the chat is told, or it would wait for one that never comes
            project.store.create("inbox", {
                "session_id": rec["session_id"], "delivery": "queue", "status": "pending", "synthetic": True, "files": [],
                "time": {"created": time.time()},
                "text": speak(for_builder((_plan(project, rec["session_id"]) or {}).get("review")))})


# ------------------------------------------------------------------ the brief


def running_code() -> str:
    """Where the code that will run lives: a project folder can hold another copy of it, at another version."""
    import opentrain

    return (f"The code that runs these steps is OpenTrain {opentrain.__version__} at {Path(opentrain.__file__).parent}. A "
            "copy of it in the project folder may be another version: do not judge what a step will do from that copy.")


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
        lines.append(f"Goal: {rec['goal']}")
    from opentrain.kernel.requirements import beside_work

    if asked := beside_work(project, root)[1:]:
        lines += ["What the person asked for, in their words, with how the agents read it and what they said "
                  "they would check (their readings can be wrong):", *asked]
    lines.append("Training steps: " + "; ".join(
        f"{s['label']} ({s['kind']}, " + (f"est. ${float(s['estimate_usd']):.2f})" if s.get("estimate_usd") is not None
                                          else "no price yet)") for s in steps))
    if (rec.get("brief") or {}).get("data"):
        lines.append(f"What the plan says it trains on: {rec['brief']['data']}")
    method = training.get("method") or design.get("method")
    if method:
        lines.append(f"Method: {method}; settings: {json.dumps(training.get('settings') or design.get('settings') or {}, default=str)}")
    if design.get("data_steps"):
        lines.append("What the recipe needs from the data: " + "; ".join(design["data_steps"]))
    if design.get("eval"):
        lines.append(f"How the recipe says it is judged: {design['eval']}")
    lines.append(f"Base model: {tf.base_model if tf.chosen else 'not picked yet'}; trainer: {tf.trainer}")
    dr = declared_data(project, root)
    lines.append(f"Data recipe (filters): {json.dumps(dr, default=str) if dr else 'the default clean preset'}")
    lines.append(running_code())
    if given := (at_step or {}).get("inputs"):  # the step's own inputs are known: they are the data, nothing else is
        lines += ["", f"\"{at_step['label']}\" is about to start and learns from exactly this: {given['what']}. Measured "
                  "from its own record, and the settings it runs with (where the plan above says otherwise, these are "
                  "the ones in force):", *(f"  - {f}" for f in given.get("facts") or [])]
        if given.get("look"):
            lines.append("Open some of it yourself: " + ", ".join(given["look"]))
        lines += ["Other data in this project is not what this step uses.", "",
                  "File with `data review_file`, then reply in under 120 words."]
        return "\n".join(lines)
    ds = Datasets(state)
    said = declared(rec.get("steps") or [])
    if said:
        lines.append("What the steps say they use: " + ", ".join(said) + ". Other data in this project is not theirs.")
    for n in _here(project, root, ds, said):
        try:
            m = ds.meta(n)
        except Exception:  # noqa: BLE001
            continue
        c = m.get("counts") or {}
        lines.append(f"Dataset {n}: {c.get('train', '?')} training rows ({c.get('labelled', '?')} with a reference "
                     f"answer), {c.get('heldout', '?')} sealed eval rows; grader: "
                     f"{(m.get('grader') or {}).get('type', 'judge')}")
    train, sealed = Store(state), HeldoutStore(state)
    if (train.ids() or sealed.ids()) and (not said or "tasks" in said or any(i in said for i in train.ids())):
        lines.append(f"Coding tasks: {len(train.ids())} training tasks, {len(sealed.ids())} sealed; each is graded "
                     "by its tests")
    if not said and (_here(project, root, ds, said) or train.ids()):
        lines.append("No step says which of these it uses, and a project keeps data from other work: judge from the goal "
                     "and the steps which is theirs, and say so if none is.")
    files = list(dict.fromkeys([*(at_step or {}).get("files", []), *step_files(project, rec, steps)]))
    if at_step:
        lines.append(f"The first training step is starting now: {at_step['label']}"
                     + (f"; it runs: {at_step['command']}" if at_step.get("command") else "")
                     + ". Its data is what this command reads: find it from the command and the scripts it runs.")
    if files:
        lines.append("Training data files the plan names (read them yourself: `read`, `grep`; `data measure` with "
                     "a file's path counts its rows the same way): " + ", ".join(files))
        lines += ["  " + count_line(file_rows(project, f)) for f in files[:8]]
        if _here(project, root, ds, said):
            lines.append("When a step trains on these files, count its answers in the files it reads, not in an "
                         "imported dataset above it may not use.")
    lines += ["", "File with `data review_file`, then reply in "
              "under 120 words."]
    return "\n".join(lines)
