"""A frozen test, locked before training: a dataset's held-out rows and its grader, checked and hashed, then split
into a practice slice and a final slice; or, for any metric that is not a per-row answer, a scorer-command test (data
files and a scoring script, hashed together; see "Scorer-command tests" below).

Order of work: the test rows and the grader; a setup check (a row's own reference passes, an empty answer and
another row's reference fail, and any known-right or known-wrong examples given score as expected); then the freeze,
which seals the dataset (``datasets._seal``: grader, system prompt, inference settings and held-out rows fixed) and
stores a content hash of all of them. A test that changed after its freeze no longer matches its hash, and no eval
runs on it. A different test is a new dataset frozen with ``replaces=<old test id>``, recorded on both.

The two slices, split by a fixed hash order of the row ids:

- practice: evals return each row's score, the grader's reason and the answer; compare candidates here. An
  untrained model scored here is the base screen (``base_screen``): its score and mistakes, the evidence the data
  recipe is aimed with.
- final: never shown, row by row. It is scored once, on the pick and the base(s), after the pick is named
  (``claim_final``); that is the reported number.

Every counted score is an eval OpenTrain ran with the frozen grader: on a model it answers, or on a predictions
file (``score_predictions``: JSONL lines ``{"id": ..., "answer": ...}``, any JSON answer). A prediction missing for
a row counts as wrong. On the final slice predictions come from a command OpenTrain runs on the sealed inputs in
the confined sandbox (``predict``): the agent never sees those rows.

Scorer-command tests (``kind: "scorer"``): data files plus a command that scores a candidate on them, for any metric
(an error rate, an environment's reward, a loss, a ranking metric). At freeze the command and every file it names or
is given (``files``: the held data the final runs on; ``practice_files``: optional) are hashed; a changed file or
command no longer matches, and nothing runs on it. The command runs in the sandbox (``sandbox.wrap``, away from the
OpenTrain server) with ``$OPENTRAIN_SLICE`` (practice or final), ``$OPENTRAIN_DATA`` (the slice's paths, joined by
``os.pathsep``), ``$OPENTRAIN_CANDIDATE`` (a model id) or ``$OPENTRAIN_CANDIDATE_COMMAND`` (a command), and
``{candidate}`` in the command filled with either. Its last stdout line is the metric, JSON
``{"metric": name, "value": x, "higher_is_better": bool}`` (the test's ``unit``, optional at the freeze, says what
the value is counted in: "fraction", "percent", "seconds"; it is shown, never converted), optionally with ``items`` (``{id: score}`` or
``[{id, score}]``) or per-item lines ``{id, score}`` in ``$OPENTRAIN_SCORES``. Practice runs on any data the agent
names (default the practice files); the final runs once on the frozen files, claimed like the per-row final.

Scores a ``run command`` job printed in the same JSON shape are kept as self-scored (``self_scored``): shown in the
report as "self-scored (not frozen)", never as a recorded score, until that script is frozen as a scorer test.

Files, all under the sealed folder the agent's shell cannot read:

    <state>/heldout/datasets/<name>.test.json   the frozen test: hash, slices, setup check, what it replaces
    <state>/heldout/datasets/<name>.final.json  the final scoring: picks, bases, their eval ids once scored
    <state>/heldout/self_scored.jsonl           scores own scripts printed, by job (not frozen)
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import statistics
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from opentrain import jsonl
from opentrain.data.datasets import Datasets, prompt_of, prompt_text, reference_of, with_system
from opentrain.kernel.failures import JobFailure


class FrozenError(ValueError):
    pass


class FrozenFailure(JobFailure, FrozenError):
    """A FrozenError whose kind OpenTrain knows where it raises it (a predict command that timed out or exited, a
    frozen test that changed): a job that dies of it is stored with that kind, never read back from text."""


_LOCK = threading.Lock()  # one final claim at a time in this process


def _test_file(state: Path, dataset: str) -> Path:
    return Datasets(state).sealed / f"{dataset}.test.json"


def _final_file(state: Path, dataset: str) -> Path:
    return Datasets(state).sealed / f"{dataset}.final.json"


def test_of(state: Path, dataset: str) -> dict[str, Any] | None:
    """The dataset's frozen test (whole record, final ids included: OpenTrain's own use), or None."""
    p = _test_file(state, dataset)
    try:
        return json.loads(p.read_text()) if p.is_file() else None
    except ValueError:
        return None


def tests(state: Path) -> list[dict[str, Any]]:
    """Every frozen test here, oldest first."""
    d = Datasets(state).sealed
    out = []
    for p in sorted(d.glob("*.test.json")) if d.is_dir() else []:
        try:
            out.append(json.loads(p.read_text()))
        except ValueError:
            continue
    return sorted(out, key=lambda t: t.get("since") or 0)


def test_by_id(state: Path, test_id: str) -> dict[str, Any] | None:
    return next((t for t in tests(state) if t["id"] == test_id), None)


def public(t: dict[str, Any]) -> dict[str, Any]:
    """What the agent may read of a test: no final row ids."""
    keep = ("id", "dataset", "kind", "scorer", "hash", "since", "grader", "final_share", "setup", "replaces",
            "replaced_by")
    return {**{k: t[k] for k in keep if k in t}, "practice_rows": len(t.get("practice") or []),
            "final_rows": len(t.get("final") or [])}


def content_hash(state: Path, directory: Path | None, dataset: str) -> str:
    """The test's content: its held-out rows, its grader (code included), its system prompt and how rows are asked."""
    return content_hashes(state, directory, dataset)[0]


def content_hashes(state: Path, directory: Path | None, dataset: str) -> list[str]:
    """``content_hash`` under each hash a stored record of its grader may hold (``graders.fingerprints``): a test
    frozen before a grader's hash covered its imported modules is unchanged while its rows and code are."""
    from opentrain.evals.datasets import settings
    from opentrain.evals.graders import fingerprints

    ds = Datasets(state)
    meta = ds.meta(dataset)
    spec = meta.get("grader") or {"type": "judge"}
    rows = ds.heldout_hash(dataset)
    return [hashlib.sha256(json.dumps({"rows": rows, "grader": fp, "system": meta.get("system"),
                                       "inference": settings(meta.get("inference"))}, sort_keys=True).encode()
                           ).hexdigest() for fp in fingerprints(spec, directory)]


def split_ids(dataset: str, ids: list[str], final_share: float) -> tuple[list[str], list[str]]:
    """(practice, final): the first ``final_share`` of the ids in a fixed hash order are final, at least one of each."""
    order = sorted(ids, key=lambda i: hashlib.sha256(f"{dataset}:{i}".encode()).hexdigest())
    k = min(len(ids) - 1, max(1, round(len(ids) * final_share)))
    final = set(order[:k])
    return [i for i in ids if i not in final], [i for i in ids if i in final]


def _answer_text(a: Any) -> str:
    """Any JSON answer as the text a grader reads: a string as it is, anything else as JSON."""
    return a if isinstance(a, str) else json.dumps(a, ensure_ascii=False, sort_keys=True)


def setup_check(state: Path, directory: Path | None, dataset: str, spec: dict[str, Any],
                known: list[dict[str, Any]] | None = None, judge_model: str | None = None,
                meter: Any = None) -> dict[str, Any]:
    """Known-right answers must pass and known-wrong ones fail: a few test rows' own references (right), an empty
    answer (unless the reference is empty too) and another row's reference (wrong), and ``known`` examples ``{answer, expect: right|wrong, prompt or
    row_id (a training row), reference}``. Every grader type is tried, a judge too (a few paid calls). Also tried, as
    facts in ``seen`` and never a problem (either verdict is right for some task): the prompt echoed back, and, when
    the dataset names ``group_by`` fields, the reference of a test row in another group. The test rows tried span
    the groups (one of each value first)."""
    from opentrain.data.datasets import groups_of
    from opentrain.evals.graders import GraderError, grade, uses_reference

    ds = Datasets(state)
    fields = ds.meta(dataset).get("group_by") or []
    rows = spanning([r for r in ds.heldout_rows(dataset) if reference_of(r) is not None], fields, 4)
    group = [", ".join(f"{k}={v}" for k, v in groups_of(r, fields).items()) or None for r in rows]
    scores: dict[str, list[float]] = {"right": [], "wrong": []}
    problems: list[str] = []
    seen: list[str] = []

    def fact(label: str, prompt: str, answer: str, ref: str | None) -> None:
        rid = meter.hold() if meter is not None else None
        cost = 0.0
        try:
            g = grade(spec, prompt, answer, ref, directory=directory, default_model=judge_model, heldout_state=state)
            cost = g.cost
            seen.append(f"{label}: {'passed' if g.passed else 'failed'} (score {g.score:.2f})")
        except GraderError as exc:
            seen.append(f"{label}: no verdict ({str(exc)[:160]})")
        finally:
            if rid is not None:
                meter.settle(rid, cost)

    def one(label: str, prompt: str, answer: str, ref: str | None, right: bool) -> None:
        # every case runs in the wall test rows are graded in (practice and final alike), known examples too
        rid = meter.hold() if meter is not None else None
        cost = 0.0
        try:
            g = grade(spec, prompt, answer, ref, directory=directory, default_model=judge_model,
                      heldout_state=state)
            cost = g.cost
        except GraderError as exc:
            problems.append(f"{label}: no verdict ({str(exc)[:160]})")
            return
        finally:
            if rid is not None:
                meter.settle(rid, cost)
        scores["right" if right else "wrong"].append(g.score)
        if g.passed != right:
            problems.append(f"{label}: {'failed' if right else 'passed'} (score {g.score:.2f})")

    refs = [reference_of(r) for r in rows]
    for i, r in enumerate(rows):
        ref = refs[i]
        one(f"test row {i + 1}'s own reference", prompt_text(r), ref, ref, True)
        if str(ref).strip():  # an empty reference makes the empty answer the right one: no "empty fails" check
            one(f"an empty answer on test row {i + 1}", prompt_text(r), "", ref, False)
        other = next((x for x in refs[i + 1:] + refs[:i] if x and x.strip() != ref.strip()), None)
        if other is not None and uses_reference(spec):
            one(f"another row's reference on test row {i + 1}", prompt_text(r), other, ref, False)
        if prompt_text(r).strip() and prompt_text(r).strip() != str(ref).strip():
            fact(f"the prompt echoed back on test row {i + 1}", prompt_text(r), prompt_text(r), ref)
        cross = next((j for j in range(len(rows)) if group[i] and group[j] and group[j] != group[i]
                      and refs[j] and refs[j].strip() != str(ref).strip()), None)
        if cross is not None:
            fact(f"the reference of a {group[cross]} row on test row {i + 1} ({group[i]})", prompt_text(r),
                 refs[cross], ref)
    train = {r["id"]: r for r in ds.rows(dataset)} if known and any(k.get("row_id") for k in known) else {}
    for j, k in enumerate(known or []):
        expect = str(k.get("expect") or "").lower()
        if expect not in ("right", "wrong") or "answer" not in k:
            raise FrozenError(f"known[{j}] needs answer and expect (right or wrong)")
        row = train.get(k.get("row_id")) if k.get("row_id") else None
        if k.get("row_id") and row is None:
            raise FrozenError(f"known[{j}]: no training row {k['row_id']} in {dataset}")
        prompt = prompt_text(row) if row else str(k.get("prompt") or "")
        ref = k.get("reference", reference_of(row) if row else None)
        one(f"known-{expect} example {j + 1}", prompt, _answer_text(k["answer"]), ref, expect == "right")
    if not scores["right"] or not scores["wrong"]:
        problems.append("nothing showed the grader telling right from wrong: no test row has a reference; give "
                        "known examples (known=[{prompt, answer, expect: right}, {..., expect: wrong}])")
    mean = lambda xs: round(statistics.fmean(xs), 3) if xs else None  # noqa: E731
    return {"passed": not problems, "right": {"n": len(scores["right"]), "mean": mean(scores["right"])},
            "wrong": {"n": len(scores["wrong"]), "mean": mean(scores["wrong"])}, "problems": problems,
            **({"seen": seen} if seen else {})}


def spanning(rows: list[dict[str, Any]], fields: list[str], n: int) -> list[dict[str, Any]]:
    """``n`` of ``rows`` for a control: the first row of each group value of ``fields`` first (so every group is
    tried when there are no more values than ``n``), then the rest in order."""
    from opentrain.data.datasets import groups_of

    first, seen = [], set()
    for r in rows:
        for k, v in groups_of(r, fields).items():
            if (k, v) not in seen:
                seen.add((k, v))
                if r not in first:
                    first.append(r)
    return (first + [r for r in rows if r not in first])[:n]


def freeze(state: Path, directory: Path | None, dataset: str, *, final_share: float = 0.5,
           known: list[dict[str, Any]] | None = None, replaces: str | None = None, judge_model: str | None = None,
           meter: Any = None, session_id: str | None = None, scorer: dict[str, Any] | None = None) -> dict[str, Any]:
    """Check the dataset's grader on known answers, seal the dataset and store the test's hash and slices. With
    ``scorer`` ({command, files, practice_files?}): a scorer-command test named ``dataset`` instead."""
    from opentrain.evals.datasets import _seal, pin_judge
    from opentrain.evals.graders import describe

    if scorer:
        return freeze_scorer(state, directory, dataset, scorer, replaces=replaces, session_id=session_id)
    ds = Datasets(state)
    meta = ds.meta(dataset)
    have = test_of(state, dataset)
    if have:
        raise FrozenError(f"{dataset} is already frozen as {have['id']}. A different test is a new dataset, frozen "
                          f"with replaces={have['id']}")
    if not 0 < float(final_share) < 1:
        raise FrozenError("final_share is a fraction between 0 and 1 (the share of test rows kept for the final)")
    ids = ds.heldout_ids(dataset)
    if len(ids) < 2:
        raise FrozenError(f"{dataset} has {len(ids)} held-out rows; a test needs at least 2 (one practice, one "
                          "final). Add evaluation rows with heldout=1")
    old = None
    if replaces:
        old = test_by_id(state, replaces)
        if old is None:
            raise FrozenError(f"no frozen test {replaces} (see eval tests)")
    pin_judge(state, dataset, judge_model)  # a judge is part of the grader from here on
    spec = ds.meta(dataset).get("grader") or {"type": "judge"}
    check = setup_check(state, directory, dataset, spec, known, judge_model, meter)
    if not check["passed"]:
        raise FrozenError(f"not frozen: the setup check found {'; '.join(check['problems'])}. A grader has to pass "
                          "right answers and fail wrong ones; change the grader or the references and freeze again")
    _seal(state, directory, dataset, spec, meta.get("inference"))
    h = content_hash(state, directory, dataset)
    practice, final = split_ids(dataset, ids, float(final_share))
    rec = {"id": f"test_{h[:12]}", "dataset": dataset, "hash": h, "since": time.time(), "grader": describe(spec),
           "final_share": float(final_share), "practice": practice, "final": final, "setup": check,
           **({"session_id": session_id} if session_id else {}), **({"replaces": replaces} if replaces else {})}
    p = _test_file(state, dataset)
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(p, "x") as f:
            f.write(json.dumps(rec))
    except FileExistsError:
        raise FrozenError(f"{dataset} was frozen meanwhile ({(test_of(state, dataset) or {}).get('id')})") from None
    if old is not None:  # the change is recorded on the test it replaces too
        q = _test_file(state, old["dataset"])
        q.write_text(json.dumps({**old, "replaced_by": rec["id"]}))
    return public(rec)


def check_unchanged(state: Path, directory: Path | None, dataset: str) -> dict[str, Any]:
    """The dataset's frozen test, its content still matching its hash; else FrozenError and nothing runs."""
    t = test_of(state, dataset)
    if t is None:
        raise FrozenError(f"{dataset} is not frozen yet: practice and final slices come from `eval freeze`")
    if t.get("kind") == SCORER:
        try:
            same = scorer_hash(directory, t["scorer"]) == t["hash"]
        except FrozenError:
            same = False
        if not same:
            raise FrozenError(f"{dataset} changed since it was frozen as {t['id']} (its scoring command or a file "
                              "it was frozen with no longer matches the hash, or is gone), so scores on it would "
                              f"measure something else. A changed test is frozen anew with replaces={t['id']}")
        return t
    if t["hash"] not in content_hashes(state, directory, dataset):
        raise FrozenFailure(f"{dataset} changed since it was frozen as {t['id']} (its rows, grader, system prompt or "
                            "settings no longer match the hash), so scores on it would measure something else. A "
                            f"changed test is a new dataset frozen with replaces={t['id']}",
                            kind="sealed_changed", facts={"dataset": dataset, "test": t["id"]})
    return t


def slice_ids(state: Path, dataset: str, which: str) -> list[str]:
    t = test_of(state, dataset)
    if t is None:
        raise FrozenError(f"{dataset} is not frozen")
    return list(t["practice"] if which == "practice" else t["final"])


def practice_rows(state: Path, dataset: str, offset: int = 0, limit: int = 20) -> list[dict[str, Any]]:
    """The practice slice's rows, the agent's to read (the final slice is never shown)."""
    want = set(slice_ids(state, dataset, "practice"))
    rows = [r for r in Datasets(state).heldout_rows(dataset) if r["id"] in want]
    return rows[offset: offset + limit]


# ---------------------------------------------------------------------- the final slice, once


def final_of(state: Path, dataset: str) -> dict[str, Any] | None:
    p = _final_file(state, dataset)
    try:
        return json.loads(p.read_text()) if p.is_file() else None
    except ValueError:
        return None


def picks_of(f: dict[str, Any]) -> list[str]:
    """The pick(s) a final scoring names (several when compared together, e.g. a small one and an accurate one)."""
    return list(f.get("picks") or ([f["pick"]] if f.get("pick") else []))


def claim_final(state: Path, dataset: str, pick: str, bases: list[str], job_alive: Any = None,
                picks: list[str] | None = None) -> dict[str, Any]:
    """Name the pick(s) and claim the final scoring. Refused once a pick was scored there: it is scored once, all
    picks together. A scoring that died before any pick's score was saved can be claimed again for any pick; one that
    died after can only be finished, for the same picks. Every eval already saved is kept."""
    t = test_of(state, dataset)
    if t is None:
        raise FrozenError(f"{dataset} is not frozen: there is no final slice yet (`eval freeze` first)")
    with _LOCK:
        f = final_of(state, dataset) or {}
        if f.get("scored"):
            raise FrozenError(f"the final slice of {t['id']} was scored on {', '.join(picks_of(f))} (evals "
                              f"{', '.join(f['evals'].values())}); that is the reported result. Practice results "
                              "stay open; another final needs a new test (freeze with replaces=)")
        if f.get("job") and job_alive is not None and job_alive(f["job"]):
            raise FrozenError(f"the final slice is being scored now (job {f['job']})")
        chosen = list(dict.fromkeys([pick, *(picks or [])]))
        evals = {k: v for k, v in (f.get("evals") or {}).items() if k in [*bases, *chosen]}
        if (spent := [p for p in picks_of(f) if p in (f.get("evals") or {})]) and set(chosen) != set(picks_of(f)):
            raise FrozenError(f"the final slice of {t['id']} was already scored on {', '.join(spent)} before that job "
                              f"died: only the same pick(s) can be finished ({', '.join(picks_of(f))})")
        rec = {"test": t["id"], "pick": pick, "picks": chosen, "bases": list(bases), "evals": evals,
               "claimed": time.time()}
        p = _final_file(state, dataset)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rec))
        return rec


def note_final(state: Path, dataset: str, **fields: Any) -> dict[str, Any]:
    with _LOCK:
        f = final_of(state, dataset) or {}
        for k, v in fields.items():
            f[k] = {**(f.get(k) or {}), **v} if k == "evals" else v
        _final_file(state, dataset).write_text(json.dumps(f))
        return f


# ---------------------------------------------------------------------- predictions


def read_predictions(path: Path) -> dict[str, Any]:
    """``{"id": ..., "answer": ...}`` lines as {id: answer} (``prediction`` is read as ``answer`` too); a line
    without an id is an error, not a guess."""
    out: dict[str, Any] = {}
    for n, row in enumerate(jsonl.read(path), 1):
        if not isinstance(row, dict) or "id" not in row:
            raise FrozenError(f"{path.name} line {n}: each line is {{\"id\": <row id>, \"answer\": <any JSON>}}")
        out[str(row["id"])] = row["answer"] if "answer" in row else row.get("prediction")
    return out


def _wall_said(wall: bool) -> str:
    from opentrain.evals.graders import WALL

    return f". It ran in OpenTrain's eval sandbox: {WALL}" if wall else ""


def predict(state: Path, directory: Path | None, dataset: str, which: str, command: str,
            timeout: float = 1800) -> tuple[dict[str, Any], str]:
    """Run ``command`` on a slice's inputs: ``$OPENTRAIN_INPUTS`` (JSONL: id, prompt, messages) in,
    ``$OPENTRAIN_PREDICTIONS`` (JSONL: id, answer) out. On either slice it runs in the confined sandbox (no
    network, writes only to its own scratch folder); on the final nothing it prints comes back. Returns (answers, sha of
    the command)."""
    from opentrain.kernel.sandbox import confine, wrap

    ds = Datasets(state)
    system = ds.meta(dataset).get("system")
    want = set(slice_ids(state, dataset, which))
    rows = [r for r in ds.heldout_rows(dataset) if r["id"] in want]
    sealed = which == "final"
    scratch = (state / "evaluator" if sealed else state / "tmp") / f"predict-{uuid.uuid4().hex[:8]}"
    scratch.mkdir(parents=True, exist_ok=True)
    inputs, out = scratch / "inputs.jsonl", scratch / "predictions.jsonl"
    with open(inputs, "w") as f:
        for r in rows:
            f.write(json.dumps({"id": r["id"], "prompt": prompt_text(r), "messages": prompt_of(with_system(r, system))},
                               ensure_ascii=False) + "\n")
    argv = ["/bin/sh", "-c", command]
    try:
        # practice runs in the final's wall too (no network, writes only to its scratch folder), so a command
        # that needs what the wall stops fails on the free, readable practice slice, not first on the final
        walled = confine(argv, scratch)
        if walled is None and sealed:
            raise FrozenError("the final slice runs a command only inside the OS sandbox, and there is none "
                              "here; score the final on a model OpenTrain answers instead")
        wall = walled is not None
        walled = walled or wrap(argv, server=False)
        env = {**os.environ, "OPENTRAIN_INPUTS": str(inputs), "OPENTRAIN_PREDICTIONS": str(out),
               "TMPDIR": str(scratch), "HF_HUB_OFFLINE": "1" if sealed else os.environ.get("HF_HUB_OFFLINE", "0")}
        from opentrain.kernel import procs
        from opentrain.kernel.progress import current_job, current_session

        # its own session, recorded as OpenTrain's: a restart stops it instead of leaving it running unseen
        p = subprocess.Popen(walled, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
                             cwd=str(directory) if directory else None, start_new_session=True)
        with procs.owned(state, p, owner=current_job() or current_session(), what=f"predict: {command}"):
            try:
                stdout, stderr = p.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                procs.stop_group(p.pid)
                p.communicate()
                raise FrozenFailure(f"the predict command ran past {int(timeout)}s" + _wall_said(wall),
                                    kind="predict_timeout", facts={"timeout_s": timeout, "slice": which}) from None
        if p.returncode != 0 or not out.is_file():
            printed = "" if sealed else (stderr or stdout).strip()
            tail = f": {printed[-600:]}" if printed else ""
            raise FrozenFailure(f"the predict command exited {p.returncode}"
                                + ("" if out.is_file() else " without writing $OPENTRAIN_PREDICTIONS") + tail
                                + _wall_said(wall),
                                kind="predict_exit",
                                facts={"exit": p.returncode, "wrote_predictions": out.is_file(), "slice": which},
                                output=printed.splitlines()[-60:])
        return read_predictions(out), hashlib.sha256(command.encode()).hexdigest()[:12]
    finally:
        import shutil

        shutil.rmtree(scratch, ignore_errors=True)


def score_predictions(state: Path, directory: Path | None, dataset: str, answers: dict[str, Any], *, which: str,
                      label: str, untrained: bool = False, source: dict[str, Any] | None = None,
                      judge_model: str | None = None, meter: Any = None,
                      session_id: str | None = None) -> dict[str, Any]:
    """Grade ``answers`` ({row id: answer}) on a slice with the frozen grader and save the eval, as ``datasets.run``
    saves one. A row with no prediction scores 0 (counted wrong); ids outside the slice are ignored and counted."""
    from opentrain.evals.datasets import breakdown, save, settings, with_groups
    from opentrain.evals.graders import GraderError, JudgeUnavailable, grade

    ds = Datasets(state)
    meta = ds.meta(dataset)
    spec = meta.get("grader") or {"type": "judge"}
    if which == "train":
        t, rows = None, ds.rows(dataset)
    else:
        t = check_unchanged(state, directory, dataset)
        want = set(t[which])
        rows = [r for r in ds.heldout_rows(dataset) if r["id"] in want]
    sealed = which == "final"
    results = []
    for row in rows:
        if row["id"] not in answers:
            results.append({"id": row["id"], "score": 0.0, "passed": False, "missing": True,
                            "reason": "no prediction for this row: counted as wrong"})
            continue
        text = _answer_text(answers[row["id"]])
        rid = meter.hold() if meter is not None else None
        out: dict[str, Any] = {"id": row["id"], "answer": text}
        try:
            g = grade(spec, prompt_text(row), text, reference_of(row), directory=directory,
                      default_model=judge_model, heldout_state=state if which != "train" else None)
            out.update(score=round(g.score, 4), passed=g.passed, reason=g.reason, cost=g.cost)
        except JudgeUnavailable as exc:  # the judge could not be reached: no verdict on the answer, left out
            out.update(score=None, passed=None, error=str(exc)[:300])
        except GraderError as exc:  # the grader failed on this answer: no verdict, counted apart, error kept
            out.update(score=None, passed=None, error=str(exc)[:300], grader_error=True)
        finally:
            if rid is not None:
                meter.settle(rid, out.get("cost", 0.0))
        results.append(out)
    with_groups(state, dataset, rows, results)
    graded = [r for r in results if not r.get("error")]
    if not graded:
        raise FrozenError("no row got a verdict from the grader" + (f": {results[0]['error']}" if results else ""))
    known = {r["id"] for r in rows}
    summary = {"rows": len(results), "graded": len(graded), "passed": sum(1 for r in graded if r["passed"]),
               "mean_score": round(statistics.fmean(r["score"] for r in graded), 4),
               "errors": len(results) - len(graded), "missing": sum(1 for r in results if r.get("missing")),
               "extra_ids": sum(1 for i in answers if i not in known),
               "cost_usd": round(sum(r.get("cost", 0.0) for r in results), 4), "median_seconds": None}
    summary["grader_errors"] = sum(1 for r in results if r.get("grader_error"))
    summary["pass_rate"] = round(summary["passed"] / summary["graded"], 4)
    if any(r.get("groups") for r in results):
        summary["groups"] = breakdown(results)
    eid = "eval_" + time.strftime("%Y%m%d%H%M%S") + "_" + uuid.uuid4().hex[:6]
    record = {"id": eid, "dataset": dataset, "target": label, "split": "heldout" if sealed else which,
              **({"slice": which, "test": t["id"]} if t else {}), "untrained": bool(untrained),
              "grader": spec, "time": time.time(), **({"session_id": session_id} if session_id else {}),
              "inference": settings(meta.get("inference")), "answered": "predictions",
              "source": source or {"predictions": True}, "summary": summary,
              **({"heldout_sha": ds.heldout_hash(dataset)} if t else {}),
              "rows": [{k: r.get(k) for k in ("id", "score", "passed", "error", "missing")}
                       | ({"groups": r["groups"]} if r.get("groups") else {})
                       | ({"reason": r.get("reason")} if not sealed else {}) for r in results]}
    save(state, record, results, sealed=sealed)
    return record


# ---------------------------------------------------------------------- scorer-command tests


SCORER = "scorer"
"""A test's ``kind`` when it is data files plus a scoring command, not per-row answers and a grader."""
_SKIP = frozenset({".git", "__pycache__", ".venv", "node_modules", ".ipynb_checkpoints"})


def _resolve(directory: Path | None, p: str | Path) -> Path:
    q = Path(p).expanduser()
    return q if q.is_absolute() else (Path(directory) if directory else Path.cwd()) / q


def _manifest(directory: Path | None, paths: list[str]) -> dict[str, str]:
    """Each file under ``paths`` (a folder: every file in it) with its sha256; a path that is gone is an error."""
    out: dict[str, str] = {}
    for p in paths:
        root = _resolve(directory, p)
        if not root.exists():
            raise FrozenError(f"no file or folder {p}")
        files = [root] if root.is_file() else sorted(
            f for f in root.rglob("*") if f.is_file() and not _SKIP & set(f.relative_to(root).parts))
        for f in files:
            h = hashlib.sha256()
            with open(f, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            key = str(f.relative_to(directory)) if directory and f.is_relative_to(directory) else str(f)
            out[key] = h.hexdigest()
    return out


def command_files(directory: Path | None, command: str) -> list[str]:
    """The files a command names that exist (its script, a config): hashed with it, so the script is frozen too."""
    try:
        words = shlex.split(command)
    except ValueError:
        words = command.split()
    out = []
    for w in words:
        w = w.split("=", 1)[1] if w.startswith("--") and "=" in w else w
        if w and not w.startswith("-") and "{" not in w and _resolve(directory, w).is_file():
            out.append(w)
    return list(dict.fromkeys(out))


def scorer_hash(directory: Path | None, spec: dict[str, Any]) -> str:
    """The scorer test's content: its command, the files it names, and its final and practice files."""
    body = {"command": spec["command"],
            "script": _manifest(directory, command_files(directory, spec["command"]) + list(spec.get("code") or [])),
            "files": _manifest(directory, list(spec.get("files") or [])),
            "practice": _manifest(directory, list(spec.get("practice_files") or []))}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def freeze_scorer(state: Path, directory: Path | None, name: str, scorer: dict[str, Any], *,
                  replaces: str | None = None, session_id: str | None = None) -> dict[str, Any]:
    """Freeze a scorer-command test: the command and every file it names or is given, hashed."""
    have = test_of(state, name)
    if have:
        raise FrozenError(f"{name} is already frozen as {have['id']}. A different test is frozen under a new name "
                          f"with replaces={have['id']}")
    if Datasets(state).exists(name):
        raise FrozenError(f"{name} is a dataset: a scorer test takes a name of its own (e.g. {name}-score)")
    cmd = str(scorer.get("command") or "").strip()
    if not cmd:
        raise FrozenError("scorer.command: the command that scores a candidate and prints, last, "
                          '{"metric": <name>, "value": <number>, "higher_is_better": <true|false>}')
    metric = " ".join(str(scorer.get("metric") or "").split())[:80]
    hib = scorer.get("higher_is_better")
    if not metric or not isinstance(hib, bool):
        raise FrozenError("scorer.metric and scorer.higher_is_better: the metric's name as the command prints it "
                          "and its direction (true or false), fixed at the freeze so every run is compared the "
                          "same way")
    as_list = lambda v: [str(x) for x in ([v] if isinstance(v, str) else v or [])]  # noqa: E731
    spec = {"command": cmd, "files": as_list(scorer.get("files")), "practice_files": as_list(scorer.get("practice_files"))}
    if code := as_list(scorer.get("code")):
        spec["code"] = code
    if not command_files(directory, cmd) and not code:
        raise FrozenError("scorer.code: the command names no file that exists here (e.g. `python -m score`, "
                          "`bash -c ...`), so its scoring script would not be frozen: list the script and the "
                          "modules it imports in scorer.code")
    unit = " ".join(str(scorer.get("unit") or "").split())[:40]
    if not spec["files"]:
        raise FrozenError("scorer.files: the data the final is scored on (files or folders), hashed at the freeze")
    old = None
    if replaces:
        old = test_by_id(state, replaces)
        if old is None:
            raise FrozenError(f"no frozen test {replaces} (see eval tests)")
    h = scorer_hash(directory, spec)
    n = len(_manifest(directory, spec["files"]))
    rec = {"id": f"test_{h[:12]}", "dataset": name, "kind": SCORER, "hash": h, "since": time.time(),
           "grader": f"scoring command: {cmd[:200]}", "scorer": spec, "metric": metric, "higher_is_better": hib,
           **({"unit": unit} if unit else {}), "final_share": None, "practice": [],
           "final": [], "setup": {"passed": True, "final_files": n,
                                  "script": command_files(directory, cmd)},
           **({"session_id": session_id} if session_id else {}), **({"replaces": replaces} if replaces else {})}
    p = _test_file(state, name)
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(p, "x") as f:
            f.write(json.dumps(rec))
    except FileExistsError:
        raise FrozenError(f"{name} was frozen meanwhile ({(test_of(state, name) or {}).get('id')})") from None
    if old is not None:
        _test_file(state, old["dataset"]).write_text(json.dumps({**old, "replaced_by": rec["id"]}))
    return public(rec)


def metric_of(line: str) -> dict[str, Any] | None:
    """A metric line, ``{"metric": name, "value": number, "higher_is_better": bool}`` (``items`` optional), or
    None. Anything else on the line is ignored."""
    text = line.strip()
    i = text.find("{")
    if i < 0 or not text.endswith("}"):
        return None
    try:
        d = json.loads(text[i:])
    except ValueError:
        return None
    if not isinstance(d, dict) or not isinstance(d.get("metric"), str) or not d["metric"].strip():
        return None
    v = d.get("value")
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    hib = d.get("higher_is_better")
    return {"metric": d["metric"].strip()[:80], "value": float(v),
            "higher_is_better": hib if isinstance(hib, bool) else None, "items": d.get("items")}


def _items(raw: Any) -> list[dict[str, Any]]:
    """Per-item scores, from ``{id: score}`` or ``[{id, score}]``; anything without a number is left out."""
    pairs = raw.items() if isinstance(raw, dict) else (
        (r.get("id"), r.get("score")) for r in raw or [] if isinstance(r, dict))
    return [{"id": str(i), "score": float(v)} for i, v in pairs
            if i is not None and isinstance(v, (int, float)) and not isinstance(v, bool)]


def score_command(state: Path, directory: Path | None, name: str, which: str, *, label: str,
                  candidate: str | None = None, command: str | None = None, data: list[str] | None = None,
                  untrained: bool = False, source: dict[str, Any] | None = None, session_id: str | None = None,
                  timeout: float = 3600) -> dict[str, Any]:
    """Run a scorer test's frozen command on a candidate (a model id, or a command) and save the eval. Practice:
    on ``data`` (any paths) or the practice files; final: on the frozen files."""
    from opentrain.evals.datasets import save
    from opentrain.kernel.sandbox import wrap

    t = check_unchanged(state, directory, name)
    if t.get("kind") != SCORER:
        raise FrozenError(f"{name} is a per-row test: its slices are scored with its grader")
    spec = t["scorer"]
    paths = list(spec["files"]) if which == "final" else list(data or spec.get("practice_files") or [])
    if which != "final" and (shared := set(_manifest(directory, paths)) & set(_manifest(directory, spec["files"]))):
        raise FrozenError(f"practice data includes the final's frozen files ({', '.join(sorted(shared)[:3])}): the "
                          "final runs once, on `split=final`")
    scratch = state / "tmp" / f"score-{uuid.uuid4().hex[:8]}"
    scratch.mkdir(parents=True, exist_ok=True)
    per_item = scratch / "scores.jsonl"
    who = command or candidate or ""
    cmd = spec["command"].replace("{candidate}", shlex.quote(who))
    env = {**os.environ, "OPENTRAIN_SLICE": which,
           "OPENTRAIN_DATA": os.pathsep.join(str(_resolve(directory, p)) for p in paths),
           "OPENTRAIN_CANDIDATE": candidate or "", "OPENTRAIN_CANDIDATE_COMMAND": command or "",
           "OPENTRAIN_SCORES": str(per_item), "TMPDIR": str(scratch)}
    try:
        try:
            p = subprocess.run(wrap(["/bin/sh", "-c", cmd], server=False), capture_output=True, text=True,
                               timeout=timeout, cwd=str(directory) if directory else None, env=env)
        except subprocess.TimeoutExpired:
            raise FrozenError(f"the scoring command ran past {int(timeout)}s") from None
        lines = [x for x in (p.stdout or "").splitlines() if x.strip()]
        got = metric_of(lines[-1]) if lines else None
        if p.returncode != 0 or got is None:
            tail = (p.stderr or p.stdout or "").strip()[-600:]
            raise FrozenError(f"the scoring command exited {p.returncode}"
                              + ("" if got else ' and its last line was not {"metric": ..., "value": ..., '
                                 '"higher_is_better": ...}') + (f": {tail}" if tail else ""))
        items = _items(got.get("items"))
        if per_item.is_file():
            items += _items(jsonl.read(per_item))
    finally:
        import shutil

        shutil.rmtree(scratch, ignore_errors=True)
    sealed = which == "final"
    want, hib = t.get("metric"), t.get("higher_is_better")
    differs = [f"{k} {said!r} where the test froze {froze!r}" for k, said, froze in
               (("metric", got["metric"], want), ("higher_is_better", got["higher_is_better"], hib))
               if froze is not None and said is not None and said != froze]
    if not isinstance(hib, bool):  # a test frozen before its direction was fixed: the line says it
        hib = got["higher_is_better"]
    # a run that printed another metric or direction is kept, and marked: no score of it is compared with others
    summary = {"metric": got["metric"], "value": got["value"], "higher_is_better": None if differs else hib,
               **({"unit": t["unit"]} if t.get("unit") else {}),
               "mean_score": None if differs else got["value"],
               **({"comparable": False, "mismatch": "; ".join(differs)} if differs else {}), "rows": len(items), "graded": len(items), "passed": None,
               "pass_rate": None, "errors": 0, "missing": 0, "cost_usd": 0.0, "median_seconds": None}
    eid = "eval_" + time.strftime("%Y%m%d%H%M%S") + "_" + uuid.uuid4().hex[:6]
    record = {"id": eid, "dataset": name, "target": label, "split": "heldout" if sealed else which,
              "slice": which, "test": t["id"], "untrained": bool(untrained), "grader": {"type": SCORER},
              "time": time.time(), **({"session_id": session_id} if session_id else {}), "answered": SCORER,
              "source": source or ({"command": hashlib.sha256(command.encode()).hexdigest()[:12]} if command
                                   else {"candidate": candidate}),
              "data": paths, "summary": summary, "rows": [{**r, "passed": None} for r in items]}
    save(state, record, [], sealed=sealed)
    return record


def better(a: float, b: float, higher_is_better: bool | None) -> bool | None:
    """Whether ``a`` beats ``b`` in the metric's direction; None when the direction was not given."""
    if higher_is_better is None:
        return None
    return a > b if higher_is_better else a < b


# ---------------------------------------------------------------------- self-scored (not frozen)


def _self_file(state: Path) -> Path:
    return state / "heldout" / "self_scored.jsonl"


def self_scored(state: Path, session_id: str | None = None) -> list[dict[str, Any]]:
    """Scores a ``run command`` job printed itself, oldest first: notes, never recorded scores."""
    p = _self_file(state)
    rows = jsonl.read(p) if p.is_file() else []
    return [r for r in rows if not session_id or r.get("session_id") == session_id]


def record_self_scored(state: Path, job_id: str, lines: list[str], *, command: str | None = None,
                       files: list[str] | None = None, outputs: Path | None = None, directory: Path | None = None,
                       session_id: str | None = None) -> dict[str, Any] | None:
    """The metric lines a job printed (the last per metric) and a scores file it wrote (``scores.json`` or
    ``scores.jsonl`` in its output folder, the same shape), kept against the job as self-scored. Returns the entry,
    and ``offer``: a call that freezes the job's command with its files as a scorer test, once per script (None
    when it was offered before or is frozen already)."""
    found: dict[str, dict[str, Any]] = {}
    for ln in lines:
        if m := metric_of(ln):
            found[m["metric"]] = m
    for fname in ("scores.json", "scores.jsonl"):
        f = Path(outputs) / fname if outputs else None
        if f is None or not f.is_file():
            continue
        try:
            rows = [json.loads(f.read_text())] if fname.endswith(".json") else jsonl.read(f)
        except ValueError:
            continue
        for r in rows if isinstance(rows, list) else []:
            if isinstance(r, dict) and (m := metric_of(json.dumps(r))):
                found[m["metric"]] = m
    if not found:
        return None
    script = hashlib.sha256((command or job_id).encode()).hexdigest()[:12]
    earlier = self_scored(state)
    frozen_cmds = {(t.get("scorer") or {}).get("command") for t in tests(state) if t.get("kind") == SCORER}
    offer = None
    if command and script not in {r.get("script") for r in earlier} and command not in frozen_cmds:
        names = list(dict.fromkeys([*(files or []), *command_files(directory, command)]))
        offer = {"command": command, "files": names or ["<the data it scores on>"]}
    entry = {"job": job_id, "time": time.time(), "script": script, "command": command,
             "scores": [{k: m[k] for k in ("metric", "value", "higher_is_better")} for m in found.values()],
             **({"session_id": session_id} if session_id else {})}
    p = _self_file(state)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as fh:
        fh.write(json.dumps(entry) + "\n")
    return {**entry, "offer": offer}


def self_scored_line(entry: dict[str, Any] | None, name: str = "") -> str:
    """The job result's line for what it scored itself, and once per script the one call that freezes it."""
    if not entry:
        return ""
    said = ", ".join(f"{s['metric']} {s['value']:.4g}" for s in entry["scores"])
    line = f"Self-scored (not frozen): {said}; the report shows it as a note, not a recorded score."
    if o := entry.get("offer"):
        line += (f" To make it count, freeze this script and its data before training: `eval freeze name="
                 f"{name or 'my-score'} scorer={json.dumps({'command': o['command'], 'files': o['files']})}` (a "
                 "candidate reaches it as {candidate} or $OPENTRAIN_CANDIDATE).")
    return line


# ---------------------------------------------------------------------- the record, read back


def _evals(state: Path, dataset: str | None = None) -> list[dict[str, Any]]:
    from opentrain.evals.datasets import _records

    return _records(state, dataset)


def base_screen(state: Path, dataset: str | None = None, limit: int = 5) -> list[dict[str, Any]]:
    """Each untrained model scored on a frozen test's practice slice, newest per model: its score and its
    mistakes in numbers (no row text): rows failed, empty answers, answers at the token limit, errors, and the
    grader's commonest reasons on failed rows."""
    from collections import Counter

    from opentrain.evals.datasets import answers as read_answers

    out, seen = [], set()
    for rec in _evals(state, dataset):
        if rec.get("slice") != "practice" or not rec.get("untrained"):
            continue
        key = (rec["dataset"], rec["target"])
        if key in seen:
            continue
        seen.add(key)
        rows = rec.get("rows") or []
        failed = [r for r in rows if r.get("passed") is False]
        try:
            said = {a["id"]: a.get("answer") for a in read_answers(state, rec["id"])}
        except Exception:  # noqa: BLE001 - numbers without the answers
            said = {}
        cap = int((rec.get("inference") or {}).get("max_tokens") or 0)
        reasons = Counter(" ".join(str(r.get("reason") or "").split())[:100] for r in failed if r.get("reason"))
        out.append({"dataset": rec["dataset"], "test": rec.get("test"), "model": rec["target"], "eval": rec["id"],
                    "score": rec["summary"]["mean_score"], "passed": rec["summary"]["passed"],
                    "graded": rec["summary"]["graded"], "failed": len(failed), "errors": rec["summary"]["errors"],
                    "empty_answers": sum(1 for r in failed if not str(said.get(r["id"]) or "").strip()),
                    "at_token_limit": sum(1 for r in failed if cap and (r.get("tokens") or 0) >= cap - 1),
                    "top_reasons": [f"{n}x {why}" for why, n in reasons.most_common(limit)]})
    return out


def practice_command(state: Path, dataset: str, label: str) -> str | None:
    """The command that last scored ``label`` on the test's practice slice, when one did: the final scores that
    model the same way (any model kind, no publishing needed)."""
    for rec in _evals(state, dataset):
        if rec["target"] == label and rec.get("slice") == "practice" and (run := (rec.get("source") or {}).get("run")):
            return str(run)
    return None


def screen_lines(state: Path) -> list[str]:
    """The base screen as lines for a brief: evidence for where the data should aim."""
    lines = []
    for s in base_screen(state):
        lines.append(f"- {s['model']} on {s['dataset']} practice ({s['eval']}): score {s['score']:.3f}, "
                     f"{s['failed']}/{s['graded']} rows failed ({s['empty_answers']} empty, {s['at_token_limit']} at "
                     f"the token limit, {s['errors']} ungraded)"
                     + (f"; commonest grader reasons: {' | '.join(s['top_reasons'])}" if s["top_reasons"] else ""))
    return lines


def recorded_score(state: Path, eval_id: str) -> dict[str, Any] | None:
    """An eval OpenTrain ran, as evidence another record (a work item) can point at: what it scored, where, and
    whether it is the reported final. None when there is no such eval."""
    from opentrain.evals.datasets import DatasetError, get

    try:
        rec = get(state, eval_id)
    except DatasetError:
        return None
    s = rec["summary"]
    return {"eval": rec["id"], "dataset": rec["dataset"], "model": rec["target"], "split": rec["split"],
            "slice": rec.get("slice"), "test": rec.get("test"), "mean_score": s["mean_score"],
            "pass_rate": s.get("pass_rate"), "graded": s.get("graded"), "final": rec.get("slice") == "final",
            **({"metric": s["metric"], "value": s["value"], "higher_is_better": s.get("higher_is_better"),
                **({"unit": s["unit"]} if s.get("unit") else {})} if "metric" in s else {}), **({"mismatch": s["mismatch"]} if s.get("mismatch") else {})}


def said(s: dict[str, Any]) -> str:
    """A recorded score in words: its metric and value for a scorer test, else the mean score."""
    if s.get("metric"):
        way = {True: ", higher is better", False: ", lower is better"}.get(s.get("higher_is_better"), "")
        off = f" (not comparable: {s['mismatch']})" if s.get("mismatch") else ""
        unit = f" {s['unit']}" if s.get("unit") else ""
        return f"{s['metric']} {s['value']:.4g}{unit}{way}{off}"
    return f"{s['mean_score']:.3f}"


def own_records(state: Path, session_id: str | None) -> dict[str, list[dict[str, Any]]]:
    """OpenTrain's own scores in this chat that no frozen test covers: held-out evals it ran with the dataset's
    sealed grader, the coding tasks it scored, and the gate's decisions on those versions. Recorded, so they count;
    they are not a frozen test's final."""
    if not session_id:
        return {"evals": [], "tasks": [], "gates": []}
    frozen_names = {t["dataset"] for t in tests(state)}
    evs = [r for r in _evals(state) if r.get("session_id") == session_id and r.get("split") == "heldout"
           and not r.get("slice") and r["dataset"] not in frozen_names]
    task_scores = []
    from opentrain.evals.scores import file_stem

    d = state / "heldout" / "scores" / "by-chat" / file_stem(session_id)
    for f in sorted(d.glob("*.json")) if d.is_dir() else []:
        try:
            b = json.loads(f.read_text())
        except ValueError:
            continue
        if b.get("pass_rate") is not None:
            task_scores.append({"model": b.get("name") or f.stem, "pass_rate": b["pass_rate"],
                                "passed": b.get("passed"), "tasks": b.get("tasks")})
    gates = []
    try:
        from opentrain.recipes.ledger import rows_of

        mine = {(r["dataset"], r["target"]) for r in evs}
        gates = [r for r in rows_of(state) if r.get("split") != "dev" and (r.get("dataset"), r.get("version")) in mine]
    except Exception:  # noqa: BLE001 - the scores stand without the gate's rows
        gates = []
    return {"evals": [{"eval": r["id"], "dataset": r["dataset"], "model": r["target"],
                       "mean_score": r["summary"]["mean_score"], "graded": r["summary"].get("graded")} for r in evs],
            "tasks": task_scores, "gates": gates}


def report(state: Path, session_id: str | None = None) -> dict[str, Any]:
    """The scores a final report may state, all from the record: each frozen test (per-row or scorer), its base
    screen, its final result (with ``session_id``, only the tests this chat froze); OpenTrain's own held-out and
    task evals and gate decisions in this chat; scores own
    scripts printed (self-scored, not counted); and the data checks. ``verified`` is False (UNVERIFIED) when no
    final slice was scored and OpenTrain recorded no score of its own here."""
    from opentrain.evals import datacheck

    ts = tests(state)
    mine = [t for t in ts if t.get("session_id") == session_id] if session_id else []
    out: dict[str, Any] = {"tests": [], "data_checks": datacheck.summaries(state, session_id),
                           "recorded": own_records(state, session_id), "self_scored": self_scored(state, session_id)}
    for t in (mine if session_id else ts):  # a chat's report counts its own tests only, never another chat's
        f = final_of(state, t["dataset"]) or {}
        final = {}
        for target, eid in (f.get("evals") or {}).items():
            s = recorded_score(state, eid)
            if s:
                final[target] = s
        out["tests"].append({**public(t), "base_screen": base_screen(state, t["dataset"]),
                             "final": {"pick": f.get("pick"), "picks": picks_of(f), "scored": bool(f.get("scored")),
                                       "scores": final}})
    rec = out["recorded"]
    out["verified"] = (any(x["final"]["scored"] for x in out["tests"])
                       or bool(rec["evals"] or rec["tasks"] or rec["gates"]))
    return out


def report_line(state: Path, session_id: str | None = None) -> str:
    """One line of scores for the final report, from the record; UNVERIFIED where the evidence is missing."""
    r = report(state, session_id)
    rec = r["recorded"]
    parts = []
    for t in r["tests"]:
        f = t["final"]
        if f["scored"]:
            sc = "; ".join(f"{m}{' (pick)' if m in f['picks'] else ''} {said(s)} ({s['eval']})"
                           for m, s in f["scores"].items())
            rows = f", {t['final_rows']} final rows" if t.get("kind") != SCORER else ", scoring command"
            parts.append(f"{t['id']} ({t['dataset']}{rows}): {sc}")
        else:
            base = "; ".join(f"{s['model']} "
                             + (f"{s['score']:.3f}" if isinstance(s.get("score"), (int, float)) else "not comparable")
                             + f" on practice ({s['eval']})" for s in t["base_screen"])
            parts.append(f"{t['id']} ({t['dataset']}): UNVERIFIED, the final slice was not scored"
                         + (f"; base {base}" if base else ""))
    for e in rec["evals"]:
        parts.append(f"recorded held-out eval (no frozen test) {e['model']} on {e['dataset']} {e['mean_score']:.3f} "
                     f"({e['eval']})")
    for k in rec["tasks"]:
        parts.append(f"recorded task eval {k['model']}: {k['passed']}/{k['tasks']} tasks passed")
    for g in rec["gates"]:
        d = g.get("delta")
        parts.append(f"gate: {g.get('version')} against {g.get('baseline')} on {g.get('dataset')}"
                     + (f" {d:+.3f}" if isinstance(d, (int, float)) else "")
                     + (f" (interval {g['ci'][0]:+.3f} to {g['ci'][1]:+.3f})" if len(g.get("ci") or []) == 2 else ""))
    if not parts:
        parts.append("UNVERIFIED: no frozen test and no score OpenTrain recorded itself, so no score here comes "
                     "from OpenTrain's record. Numbers the scripts printed are notes, not results")
    for e in r["self_scored"]:
        parts.append(f"self-scored (not frozen) by job {e['job']}: "
                     + ", ".join(f"{s['metric']} {s['value']:.4g}" for s in e["scores"]))
    for c in r["data_checks"]:
        parts.append(f"data check {c['id']} on {c['source']}: {c['wrong']} of {c['checked']} sampled rows judged "
                     f"wrong, {c['unsure']} unsure ({c['model']})")
    return " · ".join(parts)
