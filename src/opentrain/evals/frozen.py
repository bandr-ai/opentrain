"""A frozen test: a dataset's held-out rows and its grader, checked and hashed before training, then split into a
practice slice and a final slice.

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

Files, all under the sealed folder the agent's shell cannot read:

    <state>/heldout/datasets/<name>.test.json   the frozen test: hash, slices, setup check, what it replaces
    <state>/heldout/datasets/<name>.final.json  the final scoring: pick, bases, their eval ids once scored
"""

from __future__ import annotations

import hashlib
import json
import os
import statistics
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from opentrain import jsonl
from opentrain.data.datasets import Datasets, prompt_of, prompt_text, reference_of, with_system


class FrozenError(ValueError):
    pass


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
    keep = ("id", "dataset", "hash", "since", "grader", "final_share", "setup", "replaces", "replaced_by")
    return {**{k: t[k] for k in keep if k in t}, "practice_rows": len(t.get("practice") or []),
            "final_rows": len(t.get("final") or [])}


def content_hash(state: Path, directory: Path | None, dataset: str) -> str:
    """The test's content: its held-out rows, its grader (code included), its system prompt and how rows are asked."""
    from opentrain.evals.datasets import settings
    from opentrain.evals.graders import fingerprint

    ds = Datasets(state)
    meta = ds.meta(dataset)
    spec = meta.get("grader") or {"type": "judge"}
    body = {"rows": ds.heldout_hash(dataset), "grader": fingerprint(spec, directory), "system": meta.get("system"),
            "inference": settings(meta.get("inference"))}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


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
    answer and another row's reference (wrong), and ``known`` examples ``{answer, expect: right|wrong, prompt or
    row_id (a training row), reference}``. Every grader type is tried, a judge too (a few paid calls)."""
    from opentrain.evals.graders import GraderError, grade, uses_reference

    ds = Datasets(state)
    rows = [r for r in ds.heldout_rows(dataset) if reference_of(r) is not None][:4]
    scores: dict[str, list[float]] = {"right": [], "wrong": []}
    problems: list[str] = []

    def one(label: str, prompt: str, answer: str, ref: str | None, right: bool, sealed: bool) -> None:
        rid = meter.hold() if meter is not None else None
        cost = 0.0
        try:
            g = grade(spec, prompt, answer, ref, directory=directory, default_model=judge_model,
                      heldout_state=state if sealed else None)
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
        one(f"test row {i + 1}'s own reference", prompt_text(r), ref, ref, True, True)
        one(f"an empty answer on test row {i + 1}", prompt_text(r), "", ref, False, True)
        other = next((x for x in refs[i + 1:] + refs[:i] if x and x.strip() != ref.strip()), None)
        if other is not None and uses_reference(spec):
            one(f"another row's reference on test row {i + 1}", prompt_text(r), other, ref, False, True)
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
        one(f"known-{expect} example {j + 1}", prompt, _answer_text(k["answer"]), ref, expect == "right", False)
    if not scores["right"] or not scores["wrong"]:
        problems.append("nothing showed the grader telling right from wrong: no test row has a reference; give "
                        "known examples (known=[{prompt, answer, expect: right}, {..., expect: wrong}])")
    mean = lambda xs: round(statistics.fmean(xs), 3) if xs else None  # noqa: E731
    return {"passed": not problems, "right": {"n": len(scores["right"]), "mean": mean(scores["right"])},
            "wrong": {"n": len(scores["wrong"]), "mean": mean(scores["wrong"])}, "problems": problems}


def freeze(state: Path, directory: Path | None, dataset: str, *, final_share: float = 0.5,
           known: list[dict[str, Any]] | None = None, replaces: str | None = None, judge_model: str | None = None,
           meter: Any = None, session_id: str | None = None) -> dict[str, Any]:
    """Check the dataset's grader on known answers, seal the dataset and store the test's hash and slices."""
    from opentrain.evals.datasets import _seal, pin_judge
    from opentrain.evals.graders import describe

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
    if content_hash(state, directory, dataset) != t["hash"]:
        raise FrozenError(f"{dataset} changed since it was frozen as {t['id']} (its rows, grader, system prompt or "
                          "settings no longer match the hash), so scores on it would measure something else. A "
                          f"changed test is a new dataset frozen with replaces={t['id']}")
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


def claim_final(state: Path, dataset: str, pick: str, bases: list[str], job_alive: Any = None) -> dict[str, Any]:
    """Name the pick and claim the final scoring. Refused once the pick was scored there: it is scored once. A
    scoring that failed before the pick's score was saved can be claimed again (a base already scored keeps its
    eval)."""
    t = test_of(state, dataset)
    if t is None:
        raise FrozenError(f"{dataset} is not frozen: there is no final slice yet (`eval freeze` first)")
    with _LOCK:
        f = final_of(state, dataset) or {}
        if f.get("scored"):
            raise FrozenError(f"the final slice of {t['id']} was scored on {f['pick']} (evals "
                              f"{', '.join(f['evals'].values())}); that is the reported result. Practice results "
                              "stay open; another final needs a new test (freeze with replaces=)")
        if f.get("job") and job_alive is not None and job_alive(f["job"]):
            raise FrozenError(f"the final slice is being scored now (job {f['job']})")
        evals = {k: v for k, v in (f.get("evals") or {}).items() if k in bases and k != pick}
        rec = {"test": t["id"], "pick": pick, "bases": list(bases), "evals": evals, "claimed": time.time()}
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
    """``{"id": ..., "answer": ...}`` lines as {id: answer}; a line without an id is an error, not a guess."""
    out: dict[str, Any] = {}
    for n, row in enumerate(jsonl.read(path), 1):
        if not isinstance(row, dict) or "id" not in row:
            raise FrozenError(f"{path.name} line {n}: each line is {{\"id\": <row id>, \"answer\": <any JSON>}}")
        out[str(row["id"])] = row["answer"] if "answer" in row else row.get("prediction")
    return out


def predict(state: Path, directory: Path | None, dataset: str, which: str, command: str,
            timeout: float = 1800) -> tuple[dict[str, Any], str]:
    """Run ``command`` on a slice's inputs: ``$OPENTRAIN_INPUTS`` (JSONL: id, prompt, messages) in,
    ``$OPENTRAIN_PREDICTIONS`` (JSONL: id, answer) out. On the final slice it runs in the confined sandbox (no
    network, writes only to its own scratch folder) and nothing it prints comes back. Returns (answers, sha of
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
        if sealed:
            walled = confine(argv, scratch)
            if walled is None:
                raise FrozenError("the final slice runs a command only inside the OS sandbox, and there is none "
                                  "here; score the final on a model OpenTrain answers instead")
        else:
            walled = wrap(argv, server=False)
        env = {**os.environ, "OPENTRAIN_INPUTS": str(inputs), "OPENTRAIN_PREDICTIONS": str(out),
               "TMPDIR": str(scratch), "HF_HUB_OFFLINE": "1" if sealed else os.environ.get("HF_HUB_OFFLINE", "0")}
        try:
            p = subprocess.run(walled, capture_output=True, text=True, timeout=timeout,
                               cwd=str(directory) if directory else None, env=env)
        except subprocess.TimeoutExpired:
            raise FrozenError(f"the predict command ran past {int(timeout)}s") from None
        if p.returncode != 0 or not out.is_file():
            tail = "" if sealed else f": {(p.stderr or p.stdout).strip()[-600:]}"
            raise FrozenError(f"the predict command exited {p.returncode}"
                              + ("" if out.is_file() else " without writing $OPENTRAIN_PREDICTIONS") + tail)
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
    from opentrain.evals.datasets import save, settings
    from opentrain.evals.graders import GraderError, grade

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
                      default_model=judge_model, heldout_state=state if sealed else None)
            out.update(score=round(g.score, 4), passed=g.passed, reason=g.reason, cost=g.cost)
        except GraderError as exc:
            out.update(score=None, passed=None, error=str(exc)[:300])
        finally:
            if rid is not None:
                meter.settle(rid, out.get("cost", 0.0))
        results.append(out)
    graded = [r for r in results if not r.get("error")]
    if not graded:
        raise FrozenError("no row got a verdict from the grader" + (f": {results[0]['error']}" if results else ""))
    known = {r["id"] for r in rows}
    summary = {"rows": len(results), "graded": len(graded), "passed": sum(1 for r in graded if r["passed"]),
               "mean_score": round(statistics.fmean(r["score"] for r in graded), 4),
               "errors": len(results) - len(graded), "missing": sum(1 for r in results if r.get("missing")),
               "extra_ids": sum(1 for i in answers if i not in known),
               "cost_usd": round(sum(r.get("cost", 0.0) for r in results), 4), "median_seconds": None}
    summary["pass_rate"] = round(summary["passed"] / summary["graded"], 4)
    eid = "eval_" + time.strftime("%Y%m%d%H%M%S") + "_" + uuid.uuid4().hex[:6]
    record = {"id": eid, "dataset": dataset, "target": label, "split": "heldout" if sealed else which,
              **({"slice": which, "test": t["id"]} if t else {}), "untrained": bool(untrained),
              "grader": spec, "time": time.time(), **({"session_id": session_id} if session_id else {}),
              "inference": settings(meta.get("inference")), "answered": "predictions",
              "source": source or {"predictions": True}, "summary": summary,
              **({"heldout_sha": ds.heldout_hash(dataset)} if t else {}),
              "rows": [{k: r.get(k) for k in ("id", "score", "passed", "error", "missing")}
                       | ({"reason": r.get("reason")} if not sealed else {}) for r in results]}
    save(state, record, results, sealed=sealed)
    return record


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
    return {"eval": rec["id"], "dataset": rec["dataset"], "model": rec["target"], "split": rec["split"],
            "slice": rec.get("slice"), "test": rec.get("test"), "mean_score": rec["summary"]["mean_score"],
            "pass_rate": rec["summary"].get("pass_rate"), "graded": rec["summary"].get("graded"),
            "final": rec.get("slice") == "final"}


def report(state: Path, session_id: str | None = None) -> dict[str, Any]:
    """The scores a final report may state, all from the record: each frozen test, its base screen, its final
    result; and the data checks. ``verified`` is False (UNVERIFIED) when no final slice was scored."""
    from opentrain.evals import datacheck

    ts = tests(state)
    mine = [t for t in ts if t.get("session_id") == session_id] if session_id else []
    out: dict[str, Any] = {"tests": [], "data_checks": datacheck.summaries(state, session_id)}
    for t in mine or ts:
        f = final_of(state, t["dataset"]) or {}
        final = {}
        for target, eid in (f.get("evals") or {}).items():
            s = recorded_score(state, eid)
            if s:
                final[target] = s
        out["tests"].append({**public(t), "base_screen": base_screen(state, t["dataset"]),
                             "final": {"pick": f.get("pick"), "scored": bool(f.get("scored")), "scores": final}})
    out["verified"] = any(x["final"]["scored"] for x in out["tests"])
    return out


def report_line(state: Path, session_id: str | None = None) -> str:
    """One line of scores for the final report, from the record; UNVERIFIED where the evidence is missing."""
    r = report(state, session_id)
    parts = [] if r["tests"] else ["UNVERIFIED: no frozen test, so no score here comes from a frozen grader on a "
                                   "final slice. Numbers the scripts printed are notes, not results"]
    for t in r["tests"]:
        f = t["final"]
        if f["scored"]:
            sc = "; ".join(f"{m}{' (pick)' if m == f['pick'] else ''} {s['mean_score']:.3f} ({s['eval']})"
                           for m, s in f["scores"].items())
            parts.append(f"{t['id']} ({t['dataset']}, {t['final_rows']} final rows): {sc}")
        else:
            base = "; ".join(f"{s['model']} {s['score']:.3f} on practice ({s['eval']})" for s in t["base_screen"])
            parts.append(f"{t['id']} ({t['dataset']}): UNVERIFIED, the final slice was not scored"
                         + (f"; base {base}" if base else ""))
    for c in r["data_checks"]:
        parts.append(f"data check {c['id']} on {c['source']}: {c['wrong']} of {c['checked']} sampled rows judged "
                     f"wrong, {c['unsure']} unsure ({c['model']})")
    return " · ".join(parts)
