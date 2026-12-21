"""The data review's tools: ``data measure``, free numbers about a dataset or the coding tasks before training on
them, and ``data review_file``, where the review agent files its verdict (``kernel.review``)."""

from __future__ import annotations

import json
import statistics
import tempfile
from pathlib import Path
from typing import Any

from opentrain.kernel.tool import Tool, ToolContext, ToolError, schema

STUBS = ("", "TODO")
"""Answers that know nothing: a grader that passes one of them passes a stub. An abstain answer ("I don't know.") is
not one: declining can be the right answer, so it is never counted as a stub."""
SAMPLE = 40
MAX_SAMPLE = 200
"""Rows graded at most per control: enough to see a rate, cheap with any local grader."""
GRADING_STEPS = ("grader", "teacher", "rejection")
"""Data recipe steps that grade answers: in a dry run they need the dataset's grader to be free to run."""
GRADE_SECONDS = 60.0
"""Time all of ``data measure``'s grading may take on one dataset; what it did not reach is said."""
CHARS_PER_TOKEN = 4
"""Lengths are counted in characters and shown as about a quarter as many tokens: no tokenizer is loaded."""


def _tokens(text: str) -> int:
    return (len(text or "") + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN


def _spread(xs: list[int]) -> dict[str, int] | None:
    if not xs:
        return None
    xs = sorted(xs)
    return {"median": int(statistics.median(xs)), "p90": xs[min(len(xs) - 1, int(len(xs) * 0.9))], "max": xs[-1]}


def _row_tokens(row: dict[str, Any]) -> int:
    from opentrain.data.datasets import messages_text

    return _tokens(messages_text(row.get("messages")))


def _limit(ctx: ToolContext, max_tokens: int | None) -> tuple[int | None, str]:
    """The token limit training cuts rows at: given, else the chat's recipe's setting, else unknown."""
    if max_tokens:
        return int(max_tokens), "given"
    from opentrain.kernel.tools.data import chat_training, filed_design
    from opentrain.recipes.fit import canon, number

    for where, settings in (("the chat's recipe", (chat_training(ctx) or {}).get("settings")),
                            ("the designed recipe", (filed_design(ctx) or {}).get("settings"))):
        for k, v in (settings or {}).items():
            if canon(k) == "max_tokens" and (n := number("max_tokens", v)):
                return int(n), where
    return None, "not set in the recipe: pass max_tokens"


def _grader(ctx: ToolContext, spec: dict[str, Any]):
    """The dataset's grader when it is free to run here (no model call), else None."""
    from opentrain.data.datasets import LOCAL_GRADERS, prompt_text
    from opentrain.evals.graders import GraderError, grade

    if spec.get("type") not in LOCAL_GRADERS:
        return None

    def one(row: dict[str, Any], answer: str, reference: str | None) -> bool | None:
        try:
            return grade(spec, prompt_text(row), answer, reference, directory=ctx.project.directory).passed
        except GraderError:
            return None
    return one


def _rate(results: list[bool | None]) -> str:
    graded = [r for r in results if r is not None]
    if not graded:
        return "no verdict on any row"
    return f"{sum(graded)} of {len(graded)}" + (f" ({len(results) - len(graded)} gave no verdict)"
                                                if len(graded) < len(results) else "")


def _base_scores(ctx: ToolContext, name: str) -> list[dict[str, Any]]:
    """Recorded scores on this dataset's training rows (``eval dataset split=train``), the chat's base first."""
    from opentrain.evals.datasets import list_evals
    from opentrain.kernel import trainfile

    base = trainfile.for_chat(ctx.project, ctx.session_id).base_model
    out = []
    for e in list_evals(ctx.project.state, name):
        if e.get("split") != "train" or e.get("cancelled"):
            continue
        s = e.get("summary") or {}
        out.append({"model": e.get("target"), "is_base": e.get("target") == base, "passed": s.get("passed"),
                    "graded": s.get("graded"), "mean_score": s.get("mean_score"), "eval": e.get("id")})
    return sorted(out, key=lambda x: not x["is_base"])


def measure_dataset(ctx: ToolContext, name: str, max_tokens: int | None = None, sample: int = SAMPLE) -> dict[str, Any]:
    from opentrain.data.datasets import DatasetError, Datasets, prompt_text, reference_of
    from opentrain.recipes.data.recipe import _decontaminate_rows

    ds = Datasets(ctx.project.state)
    try:
        meta = ds.meta(name)
    except DatasetError as exc:
        raise ToolError(str(exc)) from None
    rows, sealed = ds.rows(name), ds.heldout_rows(name)
    spec = meta.get("grader") or {"type": "judge"}
    labelled = [r for r in rows if reference_of(r) is not None]
    out: dict[str, Any] = {"dataset": name, "training_rows": len(rows), "with_reference": len(labelled),
                           "sealed_eval_rows": len(sealed), "grader": spec.get("type")}
    who: dict[str, int] = {}
    for r in labelled:
        how = ((r.get("labels") or [{}])[-1] or {}).get("how") or "imported"
        who[how] = who.get(how, 0) + 1
    out["references_from"] = who
    train_len = [_row_tokens(r) for r in rows]
    out["length_tokens_about"] = {"training": _spread(train_len), "sealed_eval": _spread([_row_tokens(r) for r in sealed])}
    limit, where = _limit(ctx, max_tokens)
    if limit:
        over = sum(n > limit for n in train_len)
        out["token_limit"] = {"limit": limit, "from": where, "rows_over": over,
                              "share_over": round(over / len(rows), 3) if rows else 0.0}
    else:
        out["token_limit"] = {"limit": None, "from": where}
    # near-copies of eval rows: the same 13-gram check the training build runs, as a count only
    pairs = [(prompt_text(r), reference_of(r) or "") for r in sealed]
    if pairs and rows:
        kept = _decontaminate_rows([(name, r) for r in rows], pairs)
        keys = {" ".join(p.lower().split()) for p, _ in pairs}
        out["near_copies_of_eval_rows"] = len(rows) - len(kept)
        out["same_prompt_as_an_eval_row"] = sum(" ".join(prompt_text(r).lower().split()) in keys for r in rows)
    one = _bounded(_grader(ctx, spec), GRADE_SECONDS)
    picked = labelled[:max(1, min(int(sample), MAX_SAMPLE))]
    if one is None:
        out["controls"] = (f"not run: the {spec.get('type')} grader calls a model, so each grade costs; grade a few "
                           "answers by hand with data grade if it matters")
    elif not picked:
        out["controls"] = "no row has a reference answer to check against"
    else:
        ctrl = {"rows": len(picked), "reference_passes": _rate([one(r, reference_of(r) or "", reference_of(r))
                                                                 for r in picked])}
        for stub in STUBS:
            ctrl[f"stub {stub!r} passes"] = _rate([one(r, stub, reference_of(r)) for r in picked])
        refs = [reference_of(r) or "" for r in picked]
        if len(set(refs)) > 1:  # another row's answer is a wrong answer here
            ctrl["another_rows_answer_passes"] = _rate([one(r, refs[(i + 1) % len(refs)], refs[i])
                                                       for i, r in enumerate(picked) if refs[(i + 1) % len(refs)] != refs[i]])
        out["controls"] = ctrl
    out["recorded_scores_on_training_rows"] = _base_scores(ctx, name) or "none recorded"
    out["data_recipe_dry_run"] = _dry_build(ctx, name, spec, one)
    if one is not None and one.skipped:
        out["not_graded"] = (f"{one.skipped} grades not run: the {GRADE_SECONDS:g} s grading budget ran out "
                             "(counted as no verdict above)")
    return out


class _bounded:
    """A grader that stops grading once ``seconds`` have gone by: each grade after that is skipped (None) and
    counted, so a slow script grader cannot hold the review."""

    def __new__(cls, one: Any, seconds: float):
        if one is None:
            return None
        return super().__new__(cls)

    def __init__(self, one: Any, seconds: float) -> None:
        import time

        self.one, self.until, self.skipped, self._time = one, time.monotonic() + seconds, 0, time.monotonic

    def __call__(self, row: dict[str, Any], answer: str, reference: str | None) -> bool | None:
        if self._time() > self.until:
            self.skipped += 1
            return None
        return self.one(row, answer, reference)


def _dry_build(ctx: ToolContext, name: str, spec: dict[str, Any], one: Any = None) -> Any:
    """What the run's data recipe would drop, step by step, built into a scratch file (nothing the run uses)."""
    from opentrain.data.datasets import Datasets
    from opentrain.kernel.tools.data import data_recipe_for

    try:
        recipe, origin = data_recipe_for(ctx)
    except ToolError as exc:
        return f"not built: {exc}"
    import dataclasses

    skipped: list[str] = []
    if one is None or one.skipped:  # a paid grader (or no time left): grading steps are left out, never counted as drops
        skipped = [f for f in recipe.filters if f.split(":")[0] in GRADING_STEPS]
        recipe = dataclasses.replace(recipe, filters=[f for f in recipe.filters if f not in skipped])
    with tempfile.TemporaryDirectory() as d:
        try:
            m = Datasets(ctx.project.state).training_file(
                name, Path(d) / "train.jsonl", recipe, directory=ctx.project.directory,
                grade=(lambda row, answer, ref: one(row, answer, ref)) if one else None)
        except Exception as exc:  # noqa: BLE001 - a dry run that cannot build says why
            return f"not built: {exc}"
    return {"recipe_from": origin,
            **({"not_graded": [f"{f}: not graded in the dry run (its grader calls a model, or the grading time ran out)" for f in skipped]}
               if skipped else {}), "rows_in": sum((m.get("sources") or {}).values()) if isinstance(m.get("sources"), dict) else None,
            "examples_out": m.get("examples"),
            "dropped": [{"step": s["step"], "dropped": s["dropped"], "why": s.get("why")}
                        for s in m.get("recipe_steps") or [] if s.get("dropped")],
            "warnings": m.get("warnings") or []}


def measure_tasks(ctx: ToolContext) -> dict[str, Any]:
    """The coding tasks: how many, what their recorded controls say (weak tests, inconclusive no-change runs),
    and recorded attempts on training tasks by model (the chat's base first)."""
    from opentrain.data.tasks import HeldoutStore, Store
    from opentrain.evals.sample import attempts_dir
    from opentrain.kernel import trainfile

    state = ctx.project.state
    train, sealed = Store(state), HeldoutStore(state)
    ids = train.ids()
    weak, unsure, no_controls = [], [], 0
    for i in ids:
        c = train.controls(i)
        if c is None:
            no_controls += 1
            continue
        if c.weak:
            weak.append(f"{i}: {c.weak[:120]}")
        if c.noop is None:
            unsure.append(i)
    base = trainfile.for_chat(ctx.project, ctx.session_id).base_model
    by: dict[str, list[int]] = {}
    for i in ids:
        for f in (attempts_dir(state) / i).glob("*.json"):
            try:
                a = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            if a.get("passed") is None:
                continue
            got = by.setdefault(str(a.get("model") or "?"), [0, 0])
            got[0] += bool(a["passed"])
            got[1] += 1
    attempts = sorted(({"model": m, "is_base": m == base, "passed": p, "graded": n} for m, (p, n) in by.items()),
                      key=lambda x: not x["is_base"])
    return {"training_tasks": len(ids), "sealed_tasks": len(sealed.ids()),
            "weak_tests": {"count": len(weak), "examples": weak[:5],
                           "means": "a fail-to-pass test fails with no change only because a name it imports is "
                                    "missing: a stub that defines the name may pass"},
            "no_change_run_inconclusive": len(unsure), "without_recorded_controls": no_controls,
            "attempts_on_training_tasks": attempts or "none recorded",
            "to_recheck": "tasks prove re-runs the controls in Docker (free, slow); tasks attempt shows one attempt"}


def _reviewed_files(ctx: ToolContext) -> list[str]:
    """The data files the review this session runs was given (the ones its plan's steps name)."""
    rec = next((p for p in ctx.project.store.find("plan")
                if (p.get("review") or {}).get("session_id") == ctx.session_id), None)
    return list(((rec or {}).get("review") or {}).get("files") or [])


def data_measure(ctx: ToolContext, dataset: str | None = None, max_tokens: int | None = None,
                 sample: int = SAMPLE) -> Any:
    """Free numbers before training: no model is called and nothing is changed. ``dataset`` may also be a data
    file in the project (its rows counted the way an import reads them, ``review.file_rows``)."""
    from opentrain.data.datasets import Datasets
    from opentrain.data.tasks import Store
    from opentrain.kernel import review

    if dataset == "tasks":
        return measure_tasks(ctx)
    names = Datasets(ctx.project.state).names()
    if dataset and dataset not in names and Path(dataset).suffix.lower() in review.DATA_FILES:
        found = review.named_files(ctx.project, [dataset])
        if not found:
            raise ToolError(f"no data file {dataset} in this project (sealed files are never read)")
        return review.file_rows(ctx.project, found[0])
    if dataset:
        return measure_dataset(ctx, dataset, max_tokens, sample)
    out: dict[str, Any] = {"datasets": [measure_dataset(ctx, n, max_tokens, sample) for n in names[:4]]}
    if len(names) > 4:
        out["more_datasets"] = names[4:]
    if Store(ctx.project.state).ids():
        out["tasks"] = measure_tasks(ctx)
    files = _reviewed_files(ctx)
    if files:
        out["files"] = [review.file_rows(ctx.project, f) for f in files[:8]]
    if not names and "tasks" not in out and not files:
        out["note"] = "no datasets or coding tasks in this project yet"
    return out


def review_file(ctx: ToolContext, verdict: str, numbers: list[str], change: str = "") -> Any:
    from opentrain.kernel import review

    if getattr(getattr(ctx, "agent", None), "name", "") != review.AGENT:
        raise ToolError("only the review agent files a data review; the plan shows its verdict")
    try:
        filed = review.file(ctx.project, ctx.session_id, verdict, numbers, change)
    except ValueError as exc:
        raise ToolError(str(exc)) from None
    return {"filed": review.line(filed), "next": "Reply with the same verdict and numbers in under 120 words; stop."}


def tools() -> list[Tool]:
    T = lambda *a, **k: Tool(*a, group="data", **k)  # noqa: E731
    return [
        T("data_measure", "Free numbers about training data before training on it, with no model called. Rows, who wrote "
          "the reference answers, lengths (about-tokens) of training rows next to the sealed eval rows, rows over "
          "the token limit, near-copies of eval rows (a count), whether the reference, an empty answer, a stub "
          "answer or another row's answer passes the grader (local graders), recorded scores on training rows "
          "(the base model first), and what each step of the data recipe would drop. `dataset`: one dataset, "
          "`tasks` for the coding tasks (weak tests, recorded attempts by model), a data file's path (its rows, how "
          "many have an answer to learn from, the fields read as prompt and answer), or none for everything "
          "(with the data files the review was given).",
          schema({"dataset": {"type": "string"}, "max_tokens": {"type": "integer"},
                  "sample": {"type": "integer", "description": f"rows graded per control (default {SAMPLE})"}}),
          data_measure),
        T("review_file", "File the data review's verdict (the review agent only). Verdict ready | not_ready | "
          "cant_tell, numbers (each a short line with a number and where it came from) and change (one line: what "
          "to change, or empty when ready). It goes on the plan beside the training step and to the builder.",
          schema({"verdict": {"type": "string", "enum": ["ready", "not_ready", "cant_tell"]},
                  "numbers": {"type": "array", "items": {"type": "string"}}, "change": {"type": "string"}},
                 ["verdict", "numbers"]), review_file, changes_state=True),
    ]
