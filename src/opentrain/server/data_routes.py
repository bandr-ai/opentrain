"""Data routes: datasets, evals, the playground and versions, for the web app and any client.

Held-out rows stay sealed here too: a client can count them and read per-row scores by id, never
their content or a model's answers to them. The one exception is the person's own browser
(``/api/board/grid?reveal=1``, see ``server/sealed_routes.py``).
"""

from __future__ import annotations

import asyncio
from typing import Any

from aiohttp import web

from opentrain.server.app import MAX_UPLOAD, ApiError, approver_only, body_of, ok, person_only, project_of

routes = web.RouteTableDef()
HF_MAX_ROWS = 50_000
"""The most rows one Hugging Face import from the web app reads."""


def _guard(fn, *a, **kw):
    from opentrain.app.artifacts import ArtifactError
    from opentrain.data.datasets import DatasetError
    from opentrain.evals.graders import GraderError
    from opentrain.evals.registry import RegistryError
    from opentrain.kernel.complete import CompletionError
    from opentrain.kernel.tool import ToolError

    try:
        return fn(*a, **kw)
    except (DatasetError, GraderError, CompletionError, RegistryError, ToolError, ArtifactError) as exc:
        raise ApiError(400, str(exc)) from None


async def _run(fn, *a, **kw):
    return await asyncio.to_thread(_guard, fn, *a, **kw)


def _datasets(request):
    from opentrain.data.datasets import Datasets

    return Datasets(project_of(request).state)


def _heldout(request) -> float:
    from opentrain.kernel import trainfile

    return trainfile.for_project(project_of(request).directory).heldout_fraction


@routes.get("/api/dataset")
async def list_datasets(request: web.Request):
    from opentrain.kernel.tools.data import summarize

    p = project_of(request)
    ds = _datasets(request)
    return ok([{**summarize(p.state, n), "updated": ds.meta(n).get("updated")} for n in ds.names()])


@routes.get("/api/dataset/{name}")
async def get_dataset(request: web.Request):
    from opentrain.evals.datasets import list_evals
    from opentrain.kernel.tools.data import summarize

    p, name = project_of(request), request.match_info["name"]
    ds = _datasets(request)
    meta = await _run(ds.meta, name)
    rows = await _run(ds.rows, name)
    q = request.query.get("q", "").lower().strip()
    if q:
        rows = [r for r in rows if q in r["id"].lower() or any(q in m["content"].lower() for m in r["messages"])]
    offset = max(0, int(request.query.get("offset", 0)))
    limit = max(1, min(int(request.query.get("limit", 50)), 500))
    return ok({**summarize(p.state, name), "grader_spec": meta.get("grader"), "system": meta.get("system") or "",
               "sources": meta.get("sources", []), "total": len(rows), "offset": offset,
               "rows": rows[offset: offset + limit], "evals": list_evals(p.state, name)[:50]})


@routes.post("/api/dataset/{name}/upload")
async def upload(request: web.Request):
    """Body: {filename, content (text), input_key?, output_key?, description?, system?}."""
    from opentrain.data.datasets import parse_bytes

    b = await body_of(request)
    content = b.get("content") or ""
    if not content or len(content) > MAX_UPLOAD:
        raise ApiError(400, "content is empty or larger than 30 MB")
    raws = await _run(parse_bytes, content.encode(), str(b.get("filename") or "upload.jsonl"))
    r = await _run(_datasets(request).add, request.match_info["name"], raws, description=b.get("description"),
                   source={"upload": b.get("filename") or "upload"}, input_key=b.get("input_key") or None,
                   output_key=b.get("output_key") or None, system=b.get("system") or None,
                   heldout=_heldout(request))
    return ok(r, 201)


@routes.post("/api/dataset/{name}/hf")
async def import_hf(request: web.Request):
    from opentrain.data.datasets import read_hf

    b = await body_of(request)
    if not b.get("hf"):
        raise ApiError(400, "hf (a dataset id like openai/gsm8k) is required")
    asked = max(1, int(b.get("limit") or 2000))
    limit = min(asked, HF_MAX_ROWS)  # rows are read into memory here: bigger sets go through the agent's import
    raws, src = await _run(read_hf, b["hf"], split=b.get("split") or None, config=b.get("config") or None, limit=limit)
    r = await _run(_datasets(request).add, request.match_info["name"], raws, description=b.get("description"),
                   source=src, input_key=b.get("input_key") or None, output_key=b.get("output_key") or None,
                   system=b.get("system") or None, heldout=_heldout(request))
    # said, never silent: the person asked for more rows than one import reads
    return ok({**r, "columns_seen": sorted(raws[0].keys())[:30] if raws else [],
               **({"limited_to": limit} if asked > limit else {})}, 201)


@routes.post("/api/dataset/{name}/rows")
async def add_rows(request: web.Request):
    b = await body_of(request)
    rows = b.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ApiError(400, "rows must be a non-empty list")
    return ok(await _run(_datasets(request).add, request.match_info["name"], rows, description=b.get("description"),
                         source={"web": "added by hand"}, heldout=_heldout(request)), 201)


@routes.patch("/api/dataset/{name}")
async def patch_dataset(request: web.Request):
    from opentrain.evals.graders import check

    b = await body_of(request)
    ds, name = _datasets(request), request.match_info["name"]
    if b.get("grader") is not None:
        b["grader"] = {k: v for k, v in b["grader"].items() if k not in ("source", "modules")} if isinstance(b["grader"], dict) \
            else b["grader"]
        await _run(check, b["grader"], project_of(request).directory)
    await _run(ds.update_meta, name, description=b.get("description"), system=b.get("system"), grader=b.get("grader"))
    if isinstance(b.get("grader"), dict):  # the person set it: it is the grader held-out evals may use
        from opentrain.evals.datasets import approve_grader

        await _run(approve_grader, ds.state, name, b["grader"], project_of(request).directory)
    for rid, answer in (b.get("label") or {}).items():
        await _run(ds.label, name, rid, answer, by="person")
    return ok(await _run(ds.meta, name))


@routes.post("/api/dataset/{name}/rows/delete")
async def delete_rows(request: web.Request):
    b = await body_of(request)
    return ok({"removed": await _run(_datasets(request).remove_rows, request.match_info["name"], b.get("ids") or [])})


@routes.delete("/api/dataset/{name}")
async def delete_dataset(request: web.Request):
    await _run(_datasets(request).delete, request.match_info["name"])
    return ok({"deleted": request.match_info["name"]})


@routes.post("/api/dataset/{name}/eval")
async def start_eval(request: web.Request):
    """Start an eval job: {model, split?, limit?}. Free with Claude Code; metered otherwise."""
    from opentrain.evals.datasets import admit, run
    from opentrain.kernel.engines import default_model
    from opentrain.kernel.spend import API, Ledger, Meter, chat_run_id

    b = await body_of(request)
    p, name = project_of(request), request.match_info["name"]
    model = (b.get("model") or "").strip()
    if not model:
        raise ApiError(400, "model is required (provider/model, or a version like v3)")
    split = b.get("split") or "heldout"
    if split not in ("heldout", "train"):
        raise ApiError(400, "split is heldout or train")
    admitted = await _run(admit, p.state, p.directory, name, split)  # what the job runs with, however long it waits
    # each row is recorded before it runs and settled after it: a stop part-way still records what was spent
    meter = Meter(Ledger(p.state), f"eval {model} on {name}", chat_run_id(p, b.get("session_id")), kind=API)

    def work(job):
        job.progress(0.0, f"running {model} on {split} rows")
        rec = run(p.state, p.directory, name, model, split=split, limit=b.get("limit"), judge_model=default_model(),
                  admitted=admitted, meter=meter, progress=lambda d, n: job.progress(d / n, f"{d}/{n} rows"),
                  cancelled=lambda: job.cancel_event.is_set(), session_id=b.get("session_id"))
        return {"eval": rec["id"], "model": model, "dataset": name, "split": split, **rec["summary"]}

    job = p.services["jobs"].start_local(b.get("session_id"), "eval", f"eval {model} on {name}", work)
    job = p.store.update("job", job["id"], {"dataset": name, "target": model, "split": split}) or job
    return ok(job, 202)


@routes.get("/api/eval")
async def list_all_evals(request: web.Request):
    from opentrain.evals.datasets import list_evals

    return ok(list_evals(project_of(request).state, request.query.get("dataset") or None))


@routes.get("/api/eval/{eid}")
async def get_eval(request: web.Request):
    from opentrain.data.datasets import Datasets, prompt_text, reference_of
    from opentrain.evals.datasets import answers, get

    p = project_of(request)
    rec = await _run(get, p.state, request.match_info["eid"])
    if rec["split"] == "train":  # training rows and answers to them may be shown
        ans = {a["id"]: a for a in await _run(answers, p.state, rec["id"])}
        rows = {r["id"]: r for r in Datasets(p.state).rows(rec["dataset"])}
        for r in rec["rows"]:
            src = rows.get(r["id"])
            r["prompt"] = prompt_text(src)[:4000] if src else None
            r["reference"] = (reference_of(src) or "")[:4000] if src else None
            r["answer"] = (ans.get(r["id"], {}).get("answer") or "")[:4000]
            r["reason"] = ans.get(r["id"], {}).get("reason")
    return ok(rec)


@routes.get("/api/gate")
async def gate_preview(request: web.Request):
    from opentrain.evals.datasets import decide
    from opentrain.kernel import trainfile

    p = project_of(request)
    q = request.query
    if not (q.get("dataset") and q.get("candidate") and q.get("baseline")):
        raise ApiError(400, "dataset, candidate and baseline are required")
    tf = trainfile.for_project(p.directory)
    return ok(await _run(decide, p.state, q["dataset"], q["candidate"], q["baseline"], rule=tf.gate))


@routes.post("/api/try")
async def try_model(request: web.Request):
    """One prompt, one answer: {model, prompt, system?}."""
    from opentrain.kernel.complete import complete

    b = await body_of(request)
    if not b.get("model") or not b.get("prompt"):
        raise ApiError(400, "model and prompt are required")
    msgs: list[dict[str, Any]] = ([{"role": "system", "content": b["system"]}] if b.get("system") else [])
    msgs.append({"role": "user", "content": b["prompt"]})
    c = await _run(complete, b["model"], msgs, state=project_of(request).state)
    return ok({"model": b["model"], "answer": c.text, "seconds": round(c.seconds, 2), "cost_usd": round(c.cost, 5),
               "tokens": c.output_tokens})


@routes.get("/api/version")
async def versions(request: web.Request):
    from opentrain.evals.registry import Registry
    from opentrain.serve.serving import live_version

    p = project_of(request)
    reg = Registry(p.state)
    cur = reg.current()
    return ok({"current": cur.version if cur else None, "pinned": live_version(p.state),
               "versions": [v.__dict__ for v in reversed(reg.versions())]})


@routes.post("/api/version/{v}/promote")
async def promote(request: web.Request):
    """Run the dataset gate for a version: {baseline, on}. Only a passing version goes live. ``on``: the dataset
    whose held-out rows judge it, as the agent's ``dataset_promote`` picks it when not given."""
    from opentrain.evals.registry import Registry
    from opentrain.kernel import trainfile
    from opentrain.kernel.tool import ToolError
    from opentrain.kernel.tools.data import gate_and_promote, judging_set

    b = await body_of(request)
    p, version = project_of(request), request.match_info["v"]
    reg = Registry(p.state)
    v = await _run(reg.get, version)
    if not v.dataset:
        raise ApiError(400, f"{version} was trained on coding tasks: ship it from its chat, where the gate scores it on the sealed coding tasks")
    tf = trainfile.for_project(p.directory)
    try:
        on, note = await _run(judging_set, p.state, v, b.get("on"))
    except ToolError as exc:
        raise ApiError(400, str(exc)) from None
    d = await _run(gate_and_promote, p.state, v, b.get("baseline"), rule=tf.gate, where=" (web)", on=on)
    if d is not None and note:
        d = {**d, "note": note}
    if d is None:
        raise ApiError(400, "name a baseline model you evaluated on the same dataset")
    return ok(d)


# ---------------------------------------------------------------------- the board


@routes.get("/api/board")
async def board_view(request: web.Request):
    from opentrain.app.board import board
    from opentrain.kernel.spend import chat_run_id

    p = project_of(request)
    jobs = p.services["jobs"].list() if "jobs" in p.services else []
    props = p.services["proposals"].pending() if "proposals" in p.services else []
    return ok(await asyncio.to_thread(board, p.state, p.directory, dataset=request.query.get("dataset"), jobs=jobs,
                                      proposals=props, run_id=chat_run_id(p, request.query.get("session_id"))))


@routes.get("/api/board/grid")
async def board_grid(request: web.Request):
    from opentrain.app.board import grid
    from opentrain.data.datasets import DatasetError

    p = project_of(request)
    name = request.query.get("dataset")
    if not name:
        raise ApiError(400, "dataset is required")
    reveal = request.query.get("reveal") == "1"
    if reveal:  # the rows' text and the answers to them: the person's own browser only
        person_only(request)
    try:
        return ok(await asyncio.to_thread(grid, p.state, name, reveal=reveal))
    except DatasetError as exc:
        raise ApiError(404, str(exc)) from None


# ------------------------------------------------------------------ coding-agent traces


def _trace_ctx(request, session_id: str | None = None):
    from types import SimpleNamespace

    return SimpleNamespace(project=project_of(request), session_id=session_id)


@routes.get("/api/traces")
async def traces_view(request: web.Request):
    """What the web app's traces panel shows: every agent's logs found here, what was imported, themes."""
    from opentrain.kernel.tools import coding

    ctx = _trace_ctx(request)
    scan = await _run(coding.traces_scan, ctx)
    d = ctx.project.state / "traces"
    index = coding._read_jsonl(d / "index.jsonl")
    coding_rows = [r for r in index if r.get("edits")]
    repos: dict[str, int] = {}
    for r in coding_rows:
        if r.get("repo"):
            repos[r["repo"]] = repos.get(r["repo"], 0) + 1
    moments: dict[str, int] = {}
    for r in index:
        for k, v in (r.get("moments") or {}).items():
            moments[k] = moments.get(k, 0) + v
    return ok({"sources": scan["sources"], "imported": len(index), "coding": len(coding_rows),
               "examples": sum(r.get("examples", 0) for r in index),
               "repos": sorted(({"repo": k, "traces": v} for k, v in repos.items()), key=lambda x: -x["traces"])[:12],
               "moments": moments, "themes": coding.themes(ctx)["themes"]})


@routes.post("/api/traces/import")
async def traces_import_route(request: web.Request):
    from opentrain.kernel.tools import coding

    b = await body_of(request)
    res = await _run(coding.traces_import, _trace_ctx(request, b.get("session_id")), b.get("sources"), b.get("since"))
    return ok({"job_id": res.metadata.get("job_id")})


@routes.post("/api/traces/themes")
async def traces_themes_route(request: web.Request):
    from opentrain.kernel.tools import coding

    b = await body_of(request)
    return ok(await _run(coding.themes_choose, _trace_ctx(request), [str(n) for n in b.get("chosen") or []]))


# ---------------------------------------------------------------------------- artifacts


@routes.get("/api/artifacts")
async def list_artifacts(request: web.Request):
    from opentrain.app import artifacts

    return ok(artifacts.list_all(project_of(request).state))


@routes.get("/api/artifacts/{id}")
async def get_artifact(request: web.Request):
    from opentrain.app import artifacts

    v = request.query.get("version")
    return ok(await _run(artifacts.get, project_of(request).state, request.match_info["id"],
                         int(v) if v and v.isdigit() else None))


@routes.get("/api/artifacts/{id}/html")
async def artifact_html(request: web.Request):
    from opentrain.app import artifacts

    q = request.query
    version = int(q["version"]) if q.get("version", "").isdigit() else None
    a = await _run(artifacts.get, project_of(request).state, request.match_info["id"], version)
    embed = q.get("embed") == "1"
    # A static page: no scripts, nothing from outside (fonts only from this server), framed only by the app.
    return web.Response(text=artifacts.to_html(a, embed=embed, theme=q.get("theme")), content_type="text/html",
                        headers={"Content-Disposition": f'inline; filename="{a["id"]}-v{a["version"]}.html"',
                                 "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; "
                                 "img-src data:; font-src 'self'; base-uri 'none'; form-action 'none'; "
                                 "frame-ancestors 'self'",
                                 "X-Frame-Options": "SAMEORIGIN", "X-Content-Type-Options": "nosniff",
                                 "Referrer-Policy": "no-referrer", "Cache-Control": "no-cache"})


@routes.post("/api/artifacts/{id}/decide")
async def decide_artifact(request: web.Request):
    from opentrain.app import artifacts

    approver_only(request)  # a page's go-ahead can approve a whole plan's spend: the person's alone
    b = await body_of(request)
    p = project_of(request)
    v = b.get("version")
    if v is not None and (isinstance(v, bool) or not isinstance(v, int)):
        raise ApiError(400, "version is the page version the decision was made on (an integer)")
    try:  # with the version on screen: a page that changed since is never decided blind
        a = await asyncio.to_thread(artifacts.decide, p.state, request.match_info["id"], str(b.get("option") or ""),
                                    str(b.get("note") or ""), version=v)
    except artifacts.StaleVersion as exc:
        raise ApiError(409, str(exc), "stale_version") from None
    except artifacts.ArtifactError as exc:
        raise ApiError(400, str(exc)) from None
    ap = artifacts.approval(a)
    props = p.services.get("proposals")
    if ap and a.get("session_id") and props is not None:  # the go-ahead on a plan: the whole run is approved
        from opentrain.kernel.proposals import PLAN_GRANT_SECONDS

        props.grant(a["session_id"], ap["needs"], ap["cost_usd"], source=a["id"], seconds=PLAN_GRANT_SECONDS)
    return ok(a)


@routes.post("/api/artifacts/data-card")
async def make_data_card(request: web.Request):
    from opentrain.app import artifacts

    return ok(await _run(artifacts.data_card, project_of(request).state))


@routes.get("/api/traces/examples")
async def trace_examples_route(request: web.Request):
    """Every imported trace example with its quality score and evidence, and whether it trains (the Data tab)."""
    from opentrain.app import views

    ms = request.query.get("min_score")
    try:
        floor = float(ms) if ms else None
    except ValueError:
        raise ApiError(400, "min_score is a number between 0 and 1") from None
    return ok(await asyncio.to_thread(views.trace_review, project_of(request), floor))


@routes.get("/api/traces/examples/{key}")
async def trace_example_route(request: web.Request):
    from opentrain.app import views

    try:
        return ok(await asyncio.to_thread(views.trace_example, project_of(request), request.match_info["key"]))
    except KeyError as exc:
        raise ApiError(404, str(exc)) from None
    except PermissionError as exc:
        raise ApiError(403, str(exc)) from None


@routes.post("/api/traces/override")
async def trace_override_route(request: web.Request):
    """The person's choice for one trace example: "in" (train on it whatever its score), "out", or null (go by
    the score). An example tied to a sealed task cannot be brought in."""
    from opentrain.app import views
    from opentrain.data.traces.quality import set_override

    p = project_of(request)
    b = await body_of(request)
    k, choice = str(b.get("key") or ""), b.get("choice")
    if choice not in ("in", "out", None):
        raise ApiError(400, 'choice is "in", "out" or null')
    review = await asyncio.to_thread(views.trace_review, p)
    row = next((r for r in review["rows"] if r["key"] == k), None)
    if row is None:
        raise ApiError(404, f"no trace example {k}")
    if row["sealed"] and choice == "in":
        raise ApiError(400, "a sealed task came from this work; it cannot be trained on")
    await asyncio.to_thread(set_override, p.state, k, choice)
    p.store.publish("traces.updated", {"key": k, "choice": choice}, durable=False)
    return ok({"key": k, "choice": choice})
