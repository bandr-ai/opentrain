"""Training runs: one attempt to make a model, from its first smoke run to the score of what it made.

A job is one process. A training run is what a person means by "that training": the smoke run, the crash, the
resume, the merge and the scoring are one run, made of several jobs. This module says which run each job of a chat
belongs to, for OpenTrain's own trainers and for a script the agent wrote alike.

A job is placed by what the records show, never by its title:

* it trains (``trains``): it opens a run, or carries one on. It carries one on when it reads what an unfinished
  training of that run wrote, repeats a training of the same plan step (or the same call) that did not succeed, is the
  full run after that step's smoke run, is the next update of an RL run, or runs inside a job (a ladder) of it.
  Going on from a *finished* run's model opens a new run, which says what it came from (``parent``).
* it does not train: it belongs to each run whose model, trainer job or output folder it names (as its model, in
  its inputs, by its id in its command, or by reading what the run is recorded as writing). While that record is not
  there or not whole (the run still goes, its files were not listed), a file in the folder it saves in counts as its own,
  unless the run was started on it. One job can score two runs' models: it belongs to both, and its cost is shared.
* nothing ties it to a run: it is the chat's other work, and is listed as that.

Every link keeps its reason (``why``). A job's links are written on it when it ends (``stamp``, ``job["run_links"]``),
so a plan that changes later does not move it; jobs without them (running now, or from before) are placed by the
same rules when they are read. A run's id comes from the first job that trained in it, so both agree.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

from opentrain.kernel.trained_with import by_script, by_trainer

log = logging.getLogger("opentrain.training_runs")

ENDED = ("succeeded", "failed", "cancelled")
TOKEN = re.compile(r"[\w.\-]+")
RULE = 3
"""How a job's kept links were worked out: by the records alone. Links kept by an older way are worked out again."""
OUTPUTS = "outputs.json"
"""A file a script may write in its output folder to say what it made (``declared``)."""
CODE = (".py", ".sh", ".yaml", ".yml", ".toml")
"""Inputs that are the script, not its data."""


def trains(job: dict[str, Any]) -> bool:
    """The job changes a model: a trainer's job, a ladder, or a script that says its method or whose loss was read
    more than once (one reading is a result). What it calls its phases decides nothing."""
    if job.get("kind") in ("train", "ladder"):
        return True
    return job.get("kind") == "command" and bool(
        job.get("method") or max(int(job.get("loss_readings") or 0), len(job.get("curve") or [])) > 1)


def _smoke(job: dict[str, Any]) -> bool:
    return bool(job.get("smoke") or (job.get("plan_work") or {}).get("smoke"))


def _at(job: dict[str, Any], key: str = "created") -> float:
    t = job.get("time") or {}
    return float(t.get(key) or t.get("created") or 0)


def _path(p: Any) -> str:
    """A path as text, with macOS's two names for one folder (/tmp and /private/tmp) made one."""
    s = str(p or "")
    return s.removeprefix("/private") if s.startswith(("/private/tmp/", "/private/var/")) else s


def _wrote(job: dict[str, Any]) -> set[str]:
    return {_path(f"{str(place.get('folder') or '').rstrip('/')}/{f.get('path')}")
            for place in (job.get("wrote") or {}).get("places") or [] for f in place.get("files") or [] if f.get("path")}


def _read(job: dict[str, Any]) -> list[str]:
    lin = job.get("lineage") or {}
    return [_path(p) for p in (lin.get("parent_checkpoint"), *(i.get("path") for i in lin.get("inputs") or [])) if p]


def _folder(job: dict[str, Any]) -> str:
    """The folder a job was told to save in, as a full path; "" when it was given none, or one that holds the folder it ran
    in, which other work's files are in too."""
    out, cwd = str(job.get("output_dir") or ""), str(job.get("workdir") or "")
    if not out or "://" in out or not (cwd or out.startswith(("/", "~"))):
        return ""
    out = _path(os.path.normpath(os.path.join(cwd, os.path.expanduser(out))))
    return "" if cwd and _inside(_path(os.path.normpath(cwd)), out) else out


def _inside(p: str, folder: str) -> bool:
    return p == folder or p.startswith(folder.rstrip("/") + "/")


def _listed(job: dict[str, Any], folder: str) -> bool:
    """Whether the job's record names every file it wrote in ``folder``: it has ended, and the whole folder was looked in."""
    return job.get("state") in ENDED and any(
        _inside(folder, _path(place.get("folder"))) and not place.get("cut_short_at") and not place.get("not_read")
        for place in (job.get("wrote") or {}).get("places") or [])


def _overlap(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return _at(a, "started") < _at(b, "ended") and _at(b, "started") < _at(a, "ended")


def _dict(x: Any) -> dict[str, Any]:
    return x if isinstance(x, dict) else {}


def _models_named(job: dict[str, Any]) -> set[str]:
    """The model the job itself was given to work on (never the one it made)."""
    r, s = _dict(job.get("result")), _dict(job.get("settings"))
    extra = _dict(_dict(job.get("shape")).get("extra"))
    own = {str(job.get("version") or ""), str(r.get("version") or "")} if trains(job) else set()
    said = [job.get("target"), s.get("from"), extra.get("init_from"), extra.get("resume_from")]
    if not trains(job):
        said += [job.get("version"), job.get("model"), r.get("version"), r.get("model")]
    return {re.sub(r"^(opentrain/|version:|modal://)", "", str(x)) for x in said if x} - own


def _differ(a: dict[str, Any], b: dict[str, Any]) -> int:
    """How many settings two jobs both name with different values."""
    x, y = ({**_dict(_dict(j.get("shape")).get("extra")), **_dict(j.get("settings"))} for j in (a, b))
    return sum(x[k] != y[k] for k in set(x) & set(y))


def own_cost(job: dict[str, Any], jobs: Any) -> float:
    """What the job itself cost. The figure of a job that starts others (a ladder, a comparison) is theirs again, and stays at
    their estimates when their bills come in: only what it noted as its own counts beside them."""
    return float(job.get("own_usd" if any(j.get("under") == job["id"] for j in jobs) else "cost_usd") or 0)


def _there(p: Path) -> bool:
    """Whether a path exists; one that may not be read, or is no path, is not there (``exists`` raises before 3.14)."""
    try:
        return p.exists()
    except (OSError, ValueError):
        return False


def _ids(job: dict[str, Any]) -> set[str]:
    """The ids OpenTrain or the trainer gave the job: each names one job and nothing else."""
    return {str(x) for x in (job.get("backend_job"), job.get("run_key"), job.get("id"), _dict(job.get("result")).get("job_id")) if x}


def names_of(job: dict[str, Any], versions: list[dict[str, Any]]) -> set[str]:
    """The names by which other work can call what a training job made: the trainer's id for it, its output folder's
    key, and the versions made from it."""
    r = _dict(job.get("result"))
    ids = _ids(job)
    made = {str(x) for x in (job.get("version"), r.get("version")) if x}
    for v in versions:
        if v.get("training_job_id") in ids or _dict(v.get("origin")).get("job_id") in ids or v.get("version") in made:
            made |= {v["version"], *(v.get("names") or [])}
    if d := _dict(job.get("declared")).get("model"):
        made.add(str(d))
    return ids | made


def group(jobs: list[dict[str, Any]], versions: list[dict[str, Any]] | None = None,
          root_of: Any = None) -> tuple[list[dict[str, Any]], list[str]]:
    """One chat's jobs as training runs: ``([{id, parent, jobs: [{id, trains, why}]}], [other job ids])``, oldest first.
    ``root_of``: a plan step's id to the planned step it is a repeat of."""
    versions, root_of = versions or [], root_of or (lambda s: s)
    runs: dict[str, dict[str, Any]] = {}
    by_job = {j["id"]: j for j in jobs}
    names: dict[str, str] = {}   # what a run made -> the run
    ids: dict[str, str] = {}     # the id of a training job -> its run
    files = {j["id"]: _wrote(j) for j in jobs}  # what changed where a job ran, while it ran
    wrote: dict[str, dict[str, Any]] = {}  # a file -> the training that wrote it last
    dirs: dict[str, str] = {}     # a folder where a run saved, or inside that -> the run that wrote a file there last
    folders: dict[str, str] = {}  # a folder -> the run whose training saved in it last
    unlisted: dict[str, str] = {}  # those of them whose run may have written more there than is recorded -> that run
    given: dict[str, list[str]] = {}  # a run -> what its first training was started on
    of_run: dict[str, str] = {}  # a training -> its run
    other: list[str] = []

    def add(run: str, j: dict[str, Any], why: str, parent: str | None = None) -> None:
        r = runs.setdefault(run, {"id": run, "parent": None, "jobs": []})
        if parent and parent != run:
            r["parent"] = r["parent"] or parent
        r["jobs"].append({"id": j["id"], "trains": trains(j), "why": why})
        if trains(j):
            names.update(dict.fromkeys(names_of(j, versions), run))
            ids.update(dict.fromkeys(_ids(j), run))
            of_run[j["id"]] = run
            given.setdefault(run, _read(j))
            f = _folder(j)
            # a file in the folder another training was given is that one's, whatever else ran where it changed, until a
            # training that was given none writes it again after that one ended
            wrote.update({p: j for p in files[j["id"]] if p not in wrote or (f and _inside(p, f))
                          or not ((g := _folder(wrote[p])) and _inside(p, g)) or not (f or _overlap(wrote[p], j))})
            if f:
                folders[f] = run
                if not _listed(j, f):
                    unlisted[f] = run
                for d in {p.rpartition("/")[0] for p in files[j["id"]]}:
                    while _inside(d, f):
                        dirs[d] = run
                        d = d.rpartition("/")[0]

    def writer(p: str) -> str | None:
        """The run that wrote a file. One that changed outside its folder while other jobs, whose records have it too, ran
        beside it is the training's that was given no folder, when there is one such: a job's record has all that changed
        where it ran. Otherwise nothing says which of them wrote it."""
        k = wrote.get(p)
        if k is None:
            return None
        if (f := _folder(k)) and _inside(p, f):
            return of_run[k["id"]]
        beside = [o for o in jobs if p in files[o["id"]] and o["id"] != k["id"] and k["id"] != o.get("under")
                  and o["id"] != k.get("under") and of_run.get(o["id"]) != of_run[k["id"]] and _overlap(o, k)]
        if not beside:
            return of_run[k["id"]]
        if any((f := _folder(o)) and _inside(p, f) for o in beside):
            return None
        free = {of_run.get(o["id"]) for o in (k, *beside) if trains(o) and not _folder(o)}
        return free.pop() if len(free) == 1 else None

    def may_have_saved(p: str) -> str | None:
        """The run that saves in the folder ``p`` is in, when its record cannot say whether it wrote ``p``."""
        f = max((f for f in folders if _inside(p, f)), key=len, default=None)
        run = unlisted.get(f) if f else None
        if run and not any(_inside(p, g) or (p != f and _inside(g, p)) for g in given[run] if not _inside(f, g)):
            return run
        return None

    def made(j: dict[str, Any], of: list[str]) -> None:
        """A merge or an export of one run: the model it says it made is that run's."""
        if len(of) == 1 and not trains(j) and (m := _dict(j.get("declared")).get("model")):
            names.setdefault(str(m), of[0])

    def last(run: str) -> dict[str, Any] | None:
        mine = [by_job[x["id"]] for x in runs[run]["jobs"] if x["trains"] and x["id"] in by_job]
        return mine[-1] if mine else None

    def unfinished(run: str, j: dict[str, Any]) -> bool:
        """The run's latest training is over and made nothing to go on from but what it saved on the way."""
        k = last(run)
        return bool(k) and k.get("state") in ("failed", "cancelled") and _at(k, "ended") <= _at(j) + 1

    def came_from(j: dict[str, Any]) -> tuple[str, str] | None:
        """The run whose model or saves this job works on, with what shows it: the first, by the strongest record."""
        found = uses(j)
        return found[0] if found else None

    def uses(j: dict[str, Any]) -> list[tuple[str, str]]:
        out: dict[str, str] = {}
        for m in sorted(_models_named(j)):
            if m in names:
                out.setdefault(names[m], f"works on {m}")
        for p in _read(j):
            hit = writer(p) or names.get(p) or next((ids[x] for x in Path(p).parts if x in ids), None) or dirs.get(p)
            if hit:
                out.setdefault(hit, f"reads {Path(p).name}, which this run wrote")
            elif held := may_have_saved(p):
                out.setdefault(held, f"reads {Path(p).name}, from the folder this run saves in")
        # a command is free text: only an id in it is a record of a run. A model's name there ("v1") may be anything
        for t in sorted({t.strip(".") for t in TOKEN.findall(str(j.get("command") or ""))} & set(ids)):
            out.setdefault(ids[t], f"its command uses {t}")
        return list(out.items())

    def place(j: dict[str, Any]) -> tuple[str, str, str | None]:
        under = next((r["id"] for r in runs.values() if any(x["id"] == j.get("under") for x in r["jobs"])), None)
        if under:
            return under, "started by work in this training run", None
        src = came_from(j)
        if src:
            run, why = src
            if unfinished(run, j):
                return run, f"carries on: {why}", None
            k = last(run) or {}
            if j.get("kind") == "train" and _dict(j.get("settings")).get("sample") and _dict(k.get("settings")).get("sample"):
                return run, f"the next update: {why}", None
        step, print_ = j.get("plan_step_id"), j.get("fingerprint")
        smokes: list[tuple[int, str]] = []
        for r in reversed(list(runs.values())):
            k = last(r["id"])
            if not k:
                continue
            same_step = bool(step) and k.get("plan_step_id") and root_of(k["plan_step_id"]) == root_of(step)
            same_call = bool(print_) and k.get("fingerprint") == print_
            if (same_step or same_call) and unfinished(r["id"], j):
                return r["id"], "tried again: the same " + ("plan step" if same_step else "call"), None
            # a script often names no model or data: two that say nothing are not alike
            alike = all(j.get(f) and k.get(f) == j.get(f) for f in ("method", "base_model", "dataset"))
            if _smoke(k) and not _smoke(j) and k.get("state") in ENDED and (same_step or alike):
                smokes.append((-_differ(k, j), r["id"]))
        if smokes:  # in a sweep, the smoke run with this run's own settings; the newest of equals
            return max(smokes, key=lambda x: x[0])[1], "the full run after its smoke run", None
        return f"run_{str(j['id']).removeprefix('job_')}", "started this run", src[0] if src else None

    for j in sorted(jobs, key=lambda j: (_at(j), j["id"])):
        if j.get("kind") == "subagent":
            continue  # the agent's own work (a review, a search): never a step of a run
        kept = [x for x in j.get("run_links") or [] if isinstance(x, dict) and x.get("run")] if j.get("links_rule") == RULE else []
        if kept:
            for x in kept:
                add(x["run"], j, x.get("why") or "", x.get("parent"))
            made(j, [x["run"] for x in kept])
        elif trains(j):
            add(*((p := place(j))[0], j, p[1], p[2]))
        elif links := uses(j):
            for run, why in links:
                add(run, j, why)
            made(j, [run for run, _ in links])
        else:
            other.append(j["id"])
    return list(runs.values()), other


# ---------------------------------------------------------------------------------------------- the project's records


def _versions(project: Any) -> list[dict[str, Any]]:
    try:
        from opentrain.evals.registry import Registry

        if not (project.state / "models" / "registry.json").exists():
            return []
        return [v.__dict__ for v in Registry(project.state).versions()]
    except Exception:  # noqa: BLE001 - no registry that reads: no versions
        log.exception("versions could not be read")
        return []


def _roots(project: Any) -> dict[str, str]:
    """Each chat's root chat (a subagent's jobs belong to the chat that started it)."""
    parent = {s["id"]: s.get("parent_id") for s in project.store.find("session")}

    def root(sid: str) -> str:
        seen: set[str] = set()
        while parent.get(sid) and sid not in seen:
            seen.add(sid)
            sid = parent[sid]
        return sid

    return {s: root(s) for s in parent}


def _root_of(project: Any, chat: str) -> Any:
    from opentrain.kernel.plan import _root

    steps = [s for p in project.store.find("plan", session_id=chat) for s in p.get("steps") or []]
    return lambda step: _root(steps, step)


def _chat_jobs(project: Any, chat: str, roots: dict[str, str]) -> list[dict[str, Any]]:
    return [j for s in {chat, *(s for s, r in roots.items() if r == chat)}
            for j in map(with_declared, project.store.find("job", session_id=s))]


def stamp(project: Any, job_id: str) -> None:
    """Write on an ended job which training runs it belongs to, once. A record beside the job: a failure here is
    logged and changes nothing else."""
    try:
        j = project.store.get("job", job_id)
        if not j or not j.get("session_id") or (j.get("run_links") and j.get("links_rule") == RULE) or j.get("kind") == "subagent":
            return
        roots = _roots(project)
        chat = roots.get(j["session_id"], j["session_id"])
        found, _ = group(_chat_jobs(project, chat, roots), _versions(project), _root_of(project, chat))
        links = [{"run": r["id"], "why": x["why"], **({"parent": r["parent"]} if r["parent"] and x["trains"] else {})}
                 for r in found for x in r["jobs"] if x["id"] == job_id]
        said = with_declared(j).get("declared")
        # what a script imports is read now: tomorrow the file may say something else
        used = by_script(j) if j.get("kind") == "command" and trains(j) else None
        if links or said or used:
            project.store.update("job", job_id, {**({"run_links": links, "links_rule": RULE} if links else {}),
                                                 **({"declared": said} if said else {}),
                                                 **({"trained_with": used} if used else {})})
    except Exception:  # noqa: BLE001
        log.exception("job %s could not be put in a training run", job_id)


def declared(folder: Path, cwd: Path | None = None) -> dict[str, Any] | None:
    """What a script says it made, from ``outputs.json`` in its output folder: ``{"model": .., "base_model": ..,
    "dataset": .., "scores": [{"metric": .., "value": .., "base": .., "higher_is_better": .., "rows": ..}]}``, each
    optional. A model or dataset is a path (from the output folder, else the folder it ran in) or an address
    (``tinker://..``, a repo, a hosted model's id). All of it is the script's word: ``missing`` lists the paths that
    are not there, and a score stays unchecked until OpenTrain scores the model itself. None with no such file."""
    f = Path(folder) / OUTPUTS
    if not _there(f):
        return None
    try:
        body = json.loads(f.read_text())
    except (OSError, ValueError):
        return {"problem": f"{OUTPUTS} is not JSON"}
    if not isinstance(body, dict):
        return {"problem": f"{OUTPUTS} is not one JSON object"}
    out: dict[str, Any] = {}
    missing = []
    for key in ("model", "base_model", "dataset"):
        v = body.get(key)
        if not isinstance(v, str) or not v.strip():
            continue
        v = v.strip()[:500]
        if key != "base_model" and "://" not in v:
            here = next((p for p in (Path(folder) / v, (cwd or Path(folder)) / v) if _there(p)), None)
            if here is not None:
                v = str(here.resolve())
            elif v.startswith(("/", ".", "~")) or Path(v).suffix:
                missing.append(key)
        out[key] = v
    scores = body.get("scores")
    good = [c for x in (scores if isinstance(scores, list) else [scores]) if (c := _score(x))]
    if good:
        out["scores"] = good[:20]
    return {**out, **({"missing": missing} if missing else {})} or None


def _score(x: Any) -> dict[str, Any] | None:
    x = _dict(x)

    def num(v: Any) -> float | None:
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None

    if not isinstance(x.get("metric"), str) or not x["metric"].strip() or num(x.get("value")) is None:
        return None
    higher = x.get("higher_is_better")
    return {"metric": x["metric"].strip()[:80], "value": num(x["value"]), "base": num(x.get("base")),
            "higher_is_better": higher if isinstance(higher, bool) else None, "rows": num(x.get("rows")),
            **({"model": x["model"].strip()[:500]} if isinstance(x.get("model"), str) and x["model"].strip() else {})}


def with_declared(job: dict[str, Any]) -> dict[str, Any]:
    """The job with what its ``outputs.json`` says now: a script may leave it, or it may be written after the job ended."""
    if job.get("kind") != "command" or not job.get("outputs"):
        return job
    said = declared(Path(job["outputs"]), Path(job["workdir"]) if job.get("workdir") else None)
    return {**job, "declared": said} if said else job


def unrecorded(job: dict[str, Any]) -> str:
    """For the news of a script that trained and ended well: what it did not record, and how to. Empty otherwise."""
    if job.get("kind") != "command" or not trains(job) or job.get("state") != "succeeded" or _smoke(job):
        return ""
    said = _dict(with_declared(job).get("declared"))
    if said.get("model") or not job.get("outputs"):
        return ""
    return (f"Its training run has no model on record. Write {job['outputs']}/{OUTPUTS} "
            '({"model": "<path or address>", "dataset": "<path>", "scores": [{"metric", "value", "base", '
            '"higher_is_better", "rows"}]}, what it really made; leave out what it did not) so the person sees it.')


# ---------------------------------------------------------------------------------------------------- what is shown


def _scores(project: Any) -> dict[str, Any]:
    """The project's eval records, read once for a whole list."""
    from opentrain.evals.datasets import _cancelled, _records

    try:
        recs = [r for r in _records(project.state) if not _cancelled(r)]
    except Exception:  # noqa: BLE001 - an unreadable record hides scores, never the runs
        log.exception("evals could not be read")
        recs = []
    return {"evals": recs, "own": _self_scored(project)}


def chats_own(project: Any, sid: str, roots: dict[str, str] | None = None) -> Any:
    """Whether an eval record is a chat's, as a test of the record: scored in it or by its subagents, or in no chat at all
    (from the command line). Another chat's score of the same model is never this chat's."""
    roots = _roots(project) if roots is None else roots
    chat = roots.get(sid, sid)
    return lambda rec: not (s := rec.get("session_id")) or roots.get(s, s) == chat


def _self_scored(project: Any) -> dict[str, list[dict[str, Any]]]:
    from opentrain.evals.frozen import self_scored

    out: dict[str, list[dict[str, Any]]] = {}
    try:
        for e in self_scored(project.state):
            out.setdefault(str(e.get("job")), []).extend(e.get("scores") or [])
    except Exception:  # noqa: BLE001
        log.exception("self-scored results could not be read")
    return out


def untrained_base(rec: dict[str, Any], base: str | None) -> bool:
    """The eval scored the model a run started from. A record's ``untrained`` is not enough: it is also set for a
    teacher, another base model or a script's own model."""
    from opentrain.kernel.plan import is_base

    t = str(rec.get("version") or rec.get("target") or "")
    return t == "base" or (bool(base) and (t == f"base:{base}" or is_base(t, base) or is_base(rec.get("target"), base)))


def _against_base(project: Any, rec: dict[str, Any], evals: list[dict[str, Any]], base: str | None) -> dict[str, Any]:
    """One recorded score of a run's model beside the untrained model's score on the same test: ``verdict`` is
    better, worse, unclear, or no_base (nothing to compare with). It is read on the rows both graded: unclear when the
    difference could be chance, when those rows are only part of the test (``both``), or when they and the two whole
    scores point different ways."""
    from opentrain.evals.datasets import COVERAGE, NOISE_P
    from opentrain.kernel import metric
    from opentrain.kernel.autonomy import _alike
    from opentrain.kernel.worklist import paired

    s = rec.get("summary") or {}
    same = [e for e in evals if e.get("slice") == rec.get("slice") and _alike(e, rec)]
    out = {"eval": rec["id"], "model": str(rec.get("version") or rec.get("target") or ""),
           "test": same[0]["id"] if same else rec["id"],  # the same for every score that can be ranked together
           "on": rec.get("dataset"), "metric": s.get("metric"), "value": metric.value(rec),
           "final": rec.get("slice") == "final", "split": "train" if rec.get("split") == "train" else rec.get("slice") or rec.get("split"), "at": rec.get("time"), "graded": s.get("graded"), "base": None,
           "higher_is_better": metric.higher_better(rec), "verdict": "no_base"}
    if out["split"] in ("train", "practice"):  # learned from, or used to choose between tries: better there is not yet better
        out["verdict"] = "practice"
    against = next((b for b in same if b["id"] != rec["id"] and untrained_base(b, base)), None)
    if against is None or metric.value(against) is None or out["value"] is None:
        return out
    out.update(base=metric.value(against), base_eval=against["id"])
    pair, higher, up = paired(project, rec["id"], against["id"]), out["higher_is_better"], out["value"] - out["base"]
    if out["verdict"] == "practice":
        return out
    out["verdict"] = "unclear"
    if pair and pair["rows"] < COVERAGE * pair["of"]:
        out["both"] = {"rows": pair["rows"], "of": pair["of"]}
    elif pair and pair["p"] <= NOISE_P and higher is not None and pair["gain"] * up > 0:
        out["verdict"] = "better" if (up > 0) == higher else "worse"
    return out


def _on_tasks(project: Any, chat: str, model: str) -> dict[str, Any] | None:
    """The same for the chat's sealed coding tasks (their own score files)."""
    from opentrain.web.api import chat_comparison, version_scores

    if not version_scores(project.state, model):
        return None
    c = chat_comparison(project, chat, None, model)
    if not c.get("available") or (c.get("candidate") or {}).get("name") != model:
        return None
    base = str((c.get("baseline") or {}).get("name") or "")
    rates = c.get("rates") or {}
    if not c.get("comparable") or not (base == "base" or base.startswith("base:")):
        return None
    return {"eval": None, "model": model, "test": f"tasks:{c['graded_both']}", "on": f"{c['graded_both']} coding tasks", "metric": "pass_rate", "value": rates["candidate"],
            "base": rates["baseline"], "final": False, "at": c["candidate"]["at"], "graded": c["graded_both"],
            "higher_is_better": True,
            "verdict": {"better": "better", "worse": "worse"}.get(c.get("verdict"), "unclear")}


def _state(train: list[dict[str, Any]], rest: list[dict[str, Any]], scored: bool) -> str:
    if any(j.get("state") not in ENDED for j in train):
        return "training"
    if any(j.get("state") not in ENDED for j in rest):
        return "scoring"
    end = train[-1].get("state") if train else None
    if end == "succeeded":
        return "scored" if scored else "trained"
    return "failed" if end == "failed" else "stopped"


def _title(j: dict[str, Any]) -> str:
    """What the run is, from the settings of its training: the script's own title, or the method, model and data."""
    if j.get("kind") == "command" or not j.get("base_model"):
        return str(j.get("title") or "Training run")
    model = str(j["base_model"]).split("/")[-1]
    return f"{model} on {j['dataset']}" if j.get("dataset") else str(j.get("title") or model)


def _record(project: Any, job: dict[str, Any]) -> dict[str, Any]:
    """The trainer's own file on a job it ran: what really happened there. Empty for a script, or with no such file."""
    from opentrain.recipes.backends import JobStore

    if job.get("kind") != "train" or not job.get("backend_job"):
        return {}
    try:
        return _dict(JobStore(project.state).load(str(job["backend_job"])))
    except (OSError, KeyError, ValueError):
        return {}


def _rows(path: Any) -> int | None:
    """How many examples a training file holds. A run's copy is never written again, so each is counted once."""
    f = Path(str(path or ""))
    if f.suffix != ".jsonl" or not _there(f):
        return None
    try:
        at = f.stat()
        return _count(str(f), at.st_mtime, at.st_size)
    except OSError:
        return None


@lru_cache(maxsize=1024)
def _count(path: str, changed: float, size: int) -> int:
    with open(path, "rb") as fh:
        return sum(1 for line in fh if line.strip())


def _steps(job: dict[str, Any], seen: dict[str, Any], part: dict[str, Any]) -> dict[str, Any] | None:
    """How far it trained. A trainer reports only some steps, so its last report can be short of a run that did finish."""
    if job.get("kind") != "train" and not (seen.get("declared") and re.search("train|tune", str(seen.get("phase") or ""))):
        return None  # a script's count is of training only when it said so: it may be rows prepared, or answers scored
    of = part.get("of") or seen.get("total")
    done = part.get("step") or (seen.get("last") or [0, None])[1]
    if job.get("kind") == "train" and job.get("state") == "succeeded" and not part:
        done = of or done
    return {"done": done, "of": of} if done or of else None


TREND = 40
"""Points of a run's small curve in a list."""


def _trend(job: dict[str, Any]) -> dict[str, Any] | None:
    """The run's main curve, small: its reward if it learns from one, else its loss. A step done twice (a resume)
    counts as it went the last time."""
    name = "reward" if job.get("reward_curve") else "loss"
    pts = job.get("reward_curve") or job.get("curve") or []
    kept: list[tuple[float, float]] = []
    steps = [_dict(p[2]).get("step") if len(p) > 2 else None for p in pts]
    by_step = all(x is not None for x in steps)  # one scale for the whole curve: steps, else the share of training done
    for p, step in zip(pts, steps, strict=True):
        try:
            x, y = float(step if by_step else p[0]), float(p[1])
        except (TypeError, ValueError, IndexError):
            continue
        if not math.isfinite(y):
            continue
        while kept and kept[-1][0] >= x:
            kept.pop()
        kept.append((x, y))
    if len(kept) < 2:
        return None
    ys = [y for _, y in kept]
    size = max(1.0, len(ys) / TREND)
    small = [part for i in range(min(TREND, len(ys))) if (part := ys[int(i * size):max(int(i * size) + 1, int((i + 1) * size))])]
    return {"of": name, "first": ys[0], "last": ys[-1], "points": [round(sum(b) / len(b), 5) for b in small]}


def _settings(main: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    """The settings it trained with. The recipe's resolved values (a rate or a rank the call left to the default) are
    under those the call named."""
    chosen, spec = _dict(main.get("recipe")), _dict(record.get("spec"))
    out = {k: v for k in ("learning_rate", "epochs", "batch_size", "lora_rank")
           if (v := chosen.get(k) if chosen.get(k) is not None else spec.get(k)) is not None}
    out |= {k: main[k] for k in ("epochs", "batch_size") if main.get(k) is not None}
    out |= {**_dict(_dict(main.get("shape")).get("extra")), **_dict(main.get("settings"))}
    ran = _dict(_dict(record.get("runtime")).get("settings"))
    out |= {k: ran[k] for k in ("optim", "packing", "gradient_checkpointing", "max_length") if ran.get(k) is not None}
    skip = ("framework", "spend_limit_usd", "gpu", "own_loop", "framework_default")
    return {k: v for k, v in out.items() if k not in skip and isinstance(v, (str, int, float, bool)) and v != ""}


def shown(project: Any, chat: str, raw: dict[str, Any], by_job: dict[str, dict[str, Any]], shares: dict[str, int],
          scores: dict[str, Any], versions: list[dict[str, Any]], candidates: list[dict[str, Any]], parent_base: str | None = None) -> dict[str, Any]:
    """One run as the app and the agent read it: every fact from a record. ``parent_base``: the base model of the run
    it continues, which is its own unless it says another."""
    mine = [(by_job[x["id"]], x) for x in raw["jobs"] if x["id"] in by_job]
    train = [j for j, x in mine if x["trains"]]
    rest = [j for j, x in mine if not x["trains"]]
    main = next((j for j in reversed(train) if not _smoke(j)), train[-1] if train else {})
    names = set().union(*(names_of(j, versions) for j in train)) if train else set()
    ids = {j["id"] for j, _ in mine}
    base = main.get("base_model") or _dict(main.get("declared")).get("base_model") or parent_base or main.get("design_base_model")

    models = [{"name": v["version"], "kind": "version", "decision": v.get("decision"),
               "partial": _dict(v.get("serving")).get("partial")} for v in versions if v["version"] in names]
    models += [{"name": c["where"], "kind": "script", "weights": c.get("kind")} for c in candidates
               if any(u.get("by") == "job" and u.get("job") in ids for u in c.get("used_by") or [])]
    models += [{"name": d["model"], "kind": "script", "said": True} for j, _ in mine
               if (d := _dict(j.get("declared"))).get("model") and "model" not in d.get("missing", [])]

    names |= {d for j in rest if shares.get(j["id"], 1) == 1 and (d := _dict(j.get("declared")).get("model"))}
    # an eval a scoring job points at is this run's when the job is on this run alone and the eval names no other model
    linked = {str(_dict(j.get("result")).get("eval")) for j in rest if shares.get(j["id"], 1) == 1}
    known = {v["version"] for v in versions}
    found = [r for r in scores["evals"] if (t := str(r.get("version") or r.get("target"))) in names
             or (r["id"] in linked and t not in known and not untrained_base(r, base))]
    checked = [_against_base(project, r, scores["evals"], base) for r in found]
    checked += [t for m in models if m["kind"] == "version" if (t := _on_tasks(project, chat, m["name"]))]
    checked.sort(key=lambda s: (s["verdict"] != "practice", s.get("split") != "train", s["verdict"] != "no_base", s["final"], float(s["at"] or 0)), reverse=True)
    own = [{**s, "job": j["id"]} for j, _ in mine
           for s in (_dict(j.get("declared")).get("scores") or scores["own"].get(j["id"], []))
           if (s.get("model") in names if s.get("model") else shares.get(j["id"], 1) == 1)]

    data = [{"name": n, "kind": "dataset"} for n in dict.fromkeys(j.get("dataset") for j in train) if n]
    data += [{"name": d["dataset"], "kind": "script"} for j in train
             if (d := _dict(j.get("declared"))).get("dataset") and "dataset" not in d.get("missing", [])]
    if not data:  # a script's: the files it was started with
        data = [{"name": i["path"], "kind": "file", "bytes": i.get("bytes")}
                for i in _dict(main.get("lineage")).get("inputs") or []
                if i.get("path") and Path(i["path"]).suffix not in CODE]

    costs = [(own_cost(j, by_job.values()) / max(1, shares.get(j["id"], 1)), j.get("cost_source")) for j, _ in mine]
    live = [j for j in train if j.get("state") not in ENDED]
    record = _record(project, main)
    part = _dict(record.get("partial"))
    seen = _dict(main.get("steps_seen"))
    state = _state(train, rest, bool(checked))
    return {
        "id": raw["id"], "chat": chat, "title": _title(main), "parent": raw["parent"], "state": state,
        "method": main.get("method"), "base_model": base, "script": main.get("kind") == "command",
        "where": main.get("backend") or main.get("provider"),
        "gpu": _dict(main.get("observed")).get("gpu") or main.get("metered_gpu") or main.get("gpu"),
        "progress": live[-1].get("progress") if live else None, "detail": live[-1].get("detail") if live else None,
        "error": str(main.get("error") or "")[:600] or None if state == "failed" else None,
        "started": min((_at(j, "started") for j, _ in mine), default=None),
        "ended": None if state in ("training", "scoring") else max((_at(j, "ended") for j, _ in mine), default=None),
        "cost_usd": round(sum(c for c, _ in costs), 4),
        "cost_estimated": any(c and s in (None, "estimate", "quote", "accrued", "metered") for c, s in costs),
        "models": models, "data": data, "score": checked[0] if checked else None, "scores": checked, "own_scores": own,
        "main_job": main.get("id"),
        "settings": _settings(main, record), "trend": _trend(main),
        "framework": by_trainer(record, main) if main.get("kind") == "train" else main.get("trained_with") or by_script(main),
        "steps": _steps(main, seen, part),
        "stopped_early": bool(part), "examples": _rows(_dict(record.get("spec")).get("data")),
        "jobs": [{"id": j["id"], "title": j.get("title"), "kind": j.get("kind"), "state": j.get("state"),
                  "trains": x["trains"], "smoke": _smoke(j), "why": x["why"], "time": j.get("time"),
                  "cost_usd": j.get("cost_usd"), "shared": shares.get(j["id"], 1) > 1} for j, x in mine],
    }


def said(r: dict[str, Any]) -> str:
    """One run in a line, for the agent: the same facts the person sees."""
    s, own = r["score"], r["own_scores"]
    words = {"better": "better than the base", "worse": "worse than the base", "unclear": "no clear difference from the base",
             "no_base": "no base score on the same test", "practice": "on practice or training rows, which does not say it got better"}
    if s:
        score = f"{s['metric'] or 'score'} {s['value']:.4g}" if s["value"] is not None else "scored"
        score += (f" (base {s['base']:.4g})" if s["base"] is not None else "") + f", {words[s['verdict']]}"
    elif own:
        score = ", ".join(f"{x['metric']} {x['value']:.4g}" for x in own[:3]) + ", not checked by OpenTrain"
    else:
        score = "not scored"
    f = r.get("framework") or {}
    how = {"opentrain": "with {}", "asked": "{} asked for", "script": "its script imports {}", "service": "on {}"}.get(
        f.get("by"), "with {}").format(f["name"]) if f.get("name") else ""
    steps = r.get("steps") or {}
    at = f" at step {steps['done']} of {steps['of']}" if steps.get("done") and steps.get("of") else ""
    state = f"stopped early{at}" if r.get("stopped_early") else r["state"]
    return (f"{r['id']} · {r['title']} · {state}{f' · {how}' if how else ''} · {score} · model: "
            f"{', '.join(m['name'] for m in r['models']) or 'none recorded'} · ${r['cost_usd']:.2f} · runs: "
            f"{', '.join(j['id'] for j in r['jobs'])}")


def runs(project: Any, sid: str | None = None) -> dict[str, Any]:
    """The project's training runs, newest first (``sid``: one chat's), and each chat's work that is in none:
    ``{"runs": [..], "other": [{id, title, kind, state, chat, time, cost_usd}]}``."""
    from opentrain.evals.candidates import listed

    roots, versions, scores = _roots(project), _versions(project), _scores(project)
    try:
        candidates = listed(project.state)
    except Exception:  # noqa: BLE001
        log.exception("model folders could not be read")
        candidates = []
    chats: dict[str, list[dict[str, Any]]] = {}
    for j in project.store.find("job"):
        s = j.get("session_id") or ""
        if not sid or roots.get(s, s) == roots.get(sid, sid):
            chats.setdefault(roots.get(s, s), []).append(with_declared(j))
    if sid:
        chats.setdefault(roots.get(sid, sid), [])
    out, other = [], []
    for chat, jobs in chats.items():
        found, rest = group(jobs, versions, _root_of(project, chat))
        own = {**scores, "evals": list(filter(chats_own(project, chat, roots), scores["evals"]))}
        by_job = {j["id"]: j for j in jobs}
        shares: dict[str, int] = {}
        for r in found:
            for x in r["jobs"]:
                shares[x["id"]] = shares.get(x["id"], 0) + 1
        bases: dict[str, str | None] = {}
        for r in found:  # oldest first, so the run one continues is known before it
            try:
                out.append(shown(project, chat, r, by_job, shares, own, versions, candidates, bases.get(r["parent"] or "")))
                bases[r["id"]] = out[-1]["base_model"]
            except Exception:  # noqa: BLE001 - one odd record never hides the others
                log.exception("training run %s could not be shown", r["id"])
        other += [{k: by_job[i].get(k) for k in ("id", "title", "kind", "state", "time", "cost_usd")} | {"chat": chat}
                  for i in rest]
    out.sort(key=lambda r: r["started"] or 0, reverse=True)
    other.sort(key=lambda j: _at(j), reverse=True)
    return {"runs": out, "other": other, "at": time.time()}
