"""Engine routes: prompting a session, interrupting it, its tools, agents and models."""

from __future__ import annotations

import asyncio
import contextlib
import json
from pathlib import Path
from typing import Any

from aiohttp import web

from opentrain.server.app import ApiError, approver_only, body_of, chat_of, elsewhere, ok, project_of

routes = web.RouteTableDef()


def _runner(request: web.Request):
    return project_of(request).services["runner"]


@routes.post("/api/attachment")
async def attach(request: web.Request):
    """A file the person pasted, dropped or picked in the chat. Body: {data: base64, name?: their file name}. It is
    kept in the project's ``attachments/`` and its path comes back, for the message that sends it (``files`` on a
    prompt)."""
    import base64
    import binascii

    from opentrain.kernel import images

    b = await body_of(request)
    try:
        data = base64.b64decode(str(b.get("data") or ""), validate=True)
    except (binascii.Error, ValueError):
        raise ApiError(400, "data must be the file as base64") from None
    try:
        path = await asyncio.to_thread(images.save, project_of(request), data, str(b.get("name") or ""))
    except ValueError as exc:
        raise ApiError(400, str(exc)) from None
    return ok({"path": str(path), "mime": images.sniff(data), "bytes": len(data)}, 201)


@routes.get("/api/attachment")
async def attachment(request: web.Request):
    """An attached file, for the chat to show (an image) or download (any other) where the person sent it."""
    from opentrain.kernel import images

    p = images.attached(project_of(request), request.query.get("path") or "")
    if not p:
        raise web.HTTPNotFound()
    data = await asyncio.to_thread(p.read_bytes)
    mime = images.sniff(data)
    headers = {"Cache-Control": "private, max-age=86400", "X-Content-Type-Options": "nosniff"}
    if not mime:  # never shown in the page: a file someone attached is saved, not run
        headers["Content-Disposition"] = f'attachment; filename="{p.name}"'
    return web.Response(body=data, content_type=mime or "application/octet-stream", headers=headers)


def _head(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read(16)


def _with_files(request: web.Request, text: str, said: Any, files: Any) -> tuple[str, Any, list[str]]:
    """The message with a line naming each attached file, so the agent opens it; what the person typed stays what
    they said. ``files``: paths from ``/api/attachment``, or {path, name} with the person's file name."""
    from opentrain.kernel import images

    if not isinstance(files, list) or not files:
        return text, said, []
    project = project_of(request)
    kept: list[tuple[str, str]] = []
    for f in files:
        path, name = (f.get("path"), f.get("name")) if isinstance(f, dict) else (f, "")
        p = images.attached(project, path) if isinstance(path, str) else None
        if not p:
            raise ApiError(400, "an attached file is missing: attach it again")
        kept.append((str(p), images.label(str(name or ""))))
    pics = [p for p, _ in kept if images.sniff(_head(p))]
    lines = [f"[Image attached: {p}]" if p in pics else f"[File attached: {p}{f' ({n})' if n else ''}]"
             for p, n in kept]
    one = len(kept) == 1
    if len(pics) == len(kept):
        note = f"(The person attached {'this image' if one else 'these images'}: open "
        note += f"{'it' if one else 'each'} with `read` to see it.)"
    else:
        note = f"(The person attached {'this file' if one else 'these files'}: open {'it' if one else 'each'} with "
        note += "`read`; one `read` can't open, such as a PDF or a zip, inspect with bash.)"
    block = "\n".join(lines) + "\n" + note
    return (f"{text}\n\n{block}" if text else block), (text if said is None else said), [p for p, _ in kept]


def _interrupt(b: dict) -> bool | str | None:
    """How a message treats the work going on (``Runner.make_way``)."""
    how = b.get("interrupt")
    if how not in (None, False, True, "force"):
        raise ApiError(400, 'interrupt must be true, false or "force"')
    return how


@routes.post("/api/session/{sid}/prompt")
async def prompt(request: web.Request):
    """``interrupt``: true replaces the reply being written and leaves a running tool call running (the chat's Send);
    "force" stops the call too (its Stop & send); without it nothing is stopped (``Runner.make_way``)."""
    b = await body_of(request)
    how = _interrupt(b)
    text = (b.get("text") or "").strip()
    said = b.get("said")  # what of text the person typed, when not all of it ("" for a button's own words)
    text, said, files = _with_files(request, text, said, b.get("files") or b.get("images"))
    if not text:
        raise ApiError(400, "text is required")
    sid = request.match_info["sid"]
    if b.get("decided") and "approved" in b:  # an app page opened before an update hands over its approval by itself
        from opentrain.kernel.plan import tell_approval

        tell_approval(project_of(request), sid)
        return ok({"told": True}, 202)
    if not b.get("decided"):  # typed in the chat: it answers any decision this chat's pages are waiting on
        from opentrain.app import artifacts

        closed = artifacts.answer_in_words(project_of(request).state, sid, text)
        if closed:
            said = text if said is None else said
            text += f"\n\n(This answers the open decision on {', '.join(closed)}: they wrote it instead of picking an option.)"
    runner = _runner(request)
    await runner.make_way(sid, how)
    item = runner.prompt(sid, text, delivery=b.get("delivery", "steer"), files=files or None,
                                   agent=b.get("agent"), model=b.get("model"), said=said)
    return ok(item, 202)


@routes.post("/api/session/{sid}/interrupt")
async def interrupt(request: web.Request):
    """Interrupt the turn. ``stop_subagents`` (the person's Stop): the chat's working subagents are stopped too,
    and the jobs still running are listed (``Runner.stop``); with ``end_autonomous_run`` an autonomous chat's run
    ends as well (its mode off, its jobs cancelled). A message sent while it works interrupts only the turn
    (``prompt`` above)."""
    b = await body_of(request)
    runner, sid = _runner(request), request.match_info["sid"]
    if b.get("stop_subagents"):
        return ok(await runner.stop(sid, end_autonomous_run=bool(b.get("end_autonomous_run"))))
    runner.hold(sid)
    return ok({"interrupted": await runner.interrupt(sid)})


@routes.post("/api/session/{sid}/wait")
async def wait(request: web.Request):
    """Block until the session is idle (for ``opentrain run`` and tests)."""
    b = await body_of(request)
    r = _runner(request)
    try:
        await r.wait_idle(request.match_info["sid"], timeout=float(b.get("timeout", 3600)))
    except TimeoutError:
        raise ApiError(408, "still running") from None
    return ok(project_of(request).session(request.match_info["sid"]))


@routes.get("/api/session/{sid}/tools")
async def session_tools(request: web.Request):
    p = project_of(request)
    sid = request.match_info["sid"]
    agent = p.services["agents"].get(p.session(sid).get("agent"))
    return ok([t.spec() for t in p.services["runner"].tools_for(agent, sid)])


def _repeat_id(b: dict) -> str | None:
    """What identifies a call that may be a replay (``Runner.repeats``): the CLI's id for it, "" for a call through
    the MCP bridge without one, None for any other caller."""
    return b.get("repeat_id") or ("" if b.get("via_mcp") else None)


@routes.post("/api/session/{sid}/tool-call")
async def tool_call(request: web.Request):
    """An agent provider's tool call, arriving through the MCP bridge. The answer's headers go out as soon as the call
    has its place among the turn's calls, so the bridge can send the reply's next one (``Bridge.serve``); the result
    follows when the call ends."""
    from opentrain.kernel import images
    from opentrain.kernel.tool import ToolResult

    b = await body_of(request)
    r, sid = _runner(request), request.match_info["sid"]
    call = asyncio.ensure_future(r.external_tool_call(sid, b.get("name", ""), b.get("input") or {},
                                                      b.get("call_id") or "", _repeat_id(b)))
    await asyncio.sleep(0)  # the call runs up to its first wait: it has its place
    answer = web.StreamResponse(headers={"Content-Type": "application/json; charset=utf-8"})
    try:
        await answer.prepare(request)
    except ConnectionError:  # the caller is gone already; the call goes on, as it does when that happens later
        pass
    try:
        res = await call
    except Exception as exc:  # noqa: BLE001 - a slash command's failure is shown to the person, not raised
        res = ToolResult(str(exc), metadata={"error": True})
    if request.transport is None or request.transport.is_closing():  # nobody is there to read it
        r.news_lost(sid, res)
        return answer
    img = images.payload(res.metadata)
    await answer.write_eof(json.dumps({"output": res.output, "is_error": bool(res.metadata.get("error")),
                                       **({"image": {"mime": img[0], "data": img[1]}} if img else {})},
                                      default=str).encode())
    return answer


@routes.get("/api/outside/tools")
async def outside_tools(request: web.Request):
    """The tools an agent outside OpenTrain may call through ``opentrain mcp``."""
    p = project_of(request)
    return ok([t.spec() for t in p.services["runner"].tools_for(p.services["agents"].get("outside"))])


@routes.post("/api/outside/call")
async def outside_call(request: web.Request):
    b = await body_of(request)
    try:
        res = await _runner(request).outside_call(b.get("name", ""), b.get("input") or {}, _repeat_id(b),
                                                  by=str(b.get("agent") or ""))
    except Exception as exc:  # noqa: BLE001 - a slash command's failure is shown to the person, not raised
        return ok({"output": str(exc), "is_error": True})
    return ok({"output": res.output, "is_error": bool(res.metadata.get("error"))})


@routes.get("/api/agent")
async def agents(request: web.Request):
    return ok([a.public() for a in project_of(request).services["agents"].list()])


@routes.get("/api/engine")
async def engine(request: web.Request):
    """The model a new chat's agent runs on, and what to install or connect first when nothing here can run it,
    so a first chat says so before it is sent rather than failing."""
    import asyncio

    from opentrain.kernel.engines import engine_check

    ref, why = await asyncio.to_thread(engine_check)
    return ok({"model": ref, "missing": why})


@routes.get("/api/provider")
async def providers(request: web.Request):
    import asyncio

    from opentrain.kernel.engines import default_model
    from opentrain.kernel.engines import providers as all_providers

    provs = await asyncio.to_thread(all_providers)  # listing models may ask a CLI: keep the server responsive
    return ok({"providers": [p.public() for p in provs], "default": default_model()})


@routes.post("/api/session/{sid}/question/{qid}/reply")
async def question_reply(request: web.Request):
    b = await body_of(request)
    qs = project_of(request).services["questions"]
    return ok(qs.reply(request.match_info["qid"], b.get("answers"), rejected=bool(b.get("reject"))))


@routes.post("/api/session/{sid}/question/{qid}/key")
async def question_key(request: web.Request):
    """The answer to a key request: the key is stored (never in the question, the chat or the agent's view),
    then the waiting step is told it is connected."""
    from opentrain.kernel import integrations

    b = await body_of(request)
    qs = project_of(request).services["questions"]
    q = project_of(request).store.get("question", request.match_info["qid"])
    secret = ((q or {}).get("questions") or [{}])[0].get("secret") if q else None
    if not secret:
        raise ApiError(404, "no key request here")
    try:
        integrations.connect(secret["service"], str(b.get("key") or ""))
    except (KeyError, ValueError) as exc:
        raise ApiError(400, str(exc)) from None
    return ok(qs.reply(request.match_info["qid"], [["Added"]]))


@routes.get("/api/question")
async def questions(request: web.Request):
    return ok(project_of(request).services["questions"].pending(request.query.get("session")))


@routes.post("/api/session/{sid}/proposal/{pid}/reply")
async def proposal_reply(request: web.Request):
    b = await body_of(request)
    if str(b.get("reply") or "") != "skip":  # an approval (or a change to approve) is the person's own
        approver_only(request)
    ps = project_of(request).services["proposals"]
    try:
        return ok(ps.reply(request.match_info["pid"], str(b.get("reply") or ""), b.get("message")))
    except ValueError as exc:
        raise ApiError(400, str(exc)) from None


@routes.get("/api/proposal")
async def proposals(request: web.Request):
    return ok(project_of(request).services["proposals"].pending(request.query.get("session")))


@routes.get("/api/job")
async def jobs(request: web.Request):
    from opentrain.kernel.jobs import with_release
    from opentrain.web.api import job_evidence

    p = project_of(request)
    svc = p.services["jobs"]
    found = svc.list(request.query.get("session"), active=request.query.get("active") == "1")
    found = [with_release(p, j) for j in found]  # the backend's own record: a release lands after the job ends
    chat = {sid: chat_of(p, sid) for sid in {j.get("session_id") for j in found}}
    return ok([{**j, **job_evidence(j), "active_at": svc.active_at(j),
                "chat_id": chat[j.get("session_id")]} for j in found])


@routes.get("/api/experiments")
async def experiments(request: web.Request):
    from opentrain.app import views

    return ok(await asyncio.to_thread(views.experiments, project_of(request)))


@routes.get("/api/job/{jid}")
async def job(request: web.Request):
    from opentrain.kernel.jobs import with_release
    from opentrain.web.api import job_evidence

    p = project_of(request)
    svc = p.services["jobs"]
    j = with_release(p, svc.get(request.match_info["jid"]))
    return elsewhere(p, request, j.get("session_id")) or ok(
        {**j, **job_evidence(j), "active_at": svc.active_at(j), "chat_id": chat_of(p, j.get("session_id"))})


@routes.get("/api/job/{jid}/graphs")
async def job_graphs(request: web.Request):
    """The job's graphs as the agent designed them, drawn on the rows it has printed so far (``kernel.views``)."""
    from opentrain.kernel import views

    p = project_of(request)
    j = p.services["jobs"].get(request.match_info["jid"])
    return ok(await asyncio.to_thread(views.resolve, p, j))


@routes.get("/api/job/{jid}/file")
async def job_file(request: web.Request):
    """A file one of the job's rows names, to play or see from its graph (``kernel.job_files``). With ``about``: what
    it is, once it is here (a file on the Modal volume is fetched first)."""
    from opentrain.kernel import job_files

    p = project_of(request)
    j = p.services["jobs"].get(request.match_info["jid"])
    try:
        path = await asyncio.to_thread(job_files.find, p, j, request.query.get("path") or "", "about" in request.query)
    except job_files.NoFile as exc:
        raise ApiError(404, str(exc), "not_found") from None
    kind, mime = job_files.kind_of(path.name)
    if "about" in request.query:
        return ok({"kind": kind, "name": path.name, "bytes": path.stat().st_size, "path": str(path)})
    headers = {"Cache-Control": "private, no-cache", "X-Content-Type-Options": "nosniff",
               "Content-Type": mime + ("; charset=utf-8" if kind == "text" else "")}
    if kind is None:  # never shown in the page
        headers["Content-Disposition"] = "attachment"
    if any(path.with_name(path.name + end).exists() for end in (".gz", ".br")):  # FileResponse would send that one
        return web.Response(body=await asyncio.to_thread(path.read_bytes), headers=headers)
    return web.FileResponse(path, headers=headers)


@routes.get("/api/job/{jid}/logs")
async def job_logs(request: web.Request):
    tail = int(request.query.get("tail", 200))
    return ok({"lines": project_of(request).services["jobs"].logs(request.match_info["jid"], tail)})


@routes.post("/api/job/{jid}/cancel")
async def job_cancel(request: web.Request):
    """The person's Stop (``?keep=1``: end at the next step and keep what it trained) or Cancel (outright)."""
    keep = request.query.get("keep") in ("1", "true")
    return ok(project_of(request).services["jobs"].cancel(request.match_info["jid"], keep=keep))


@routes.get("/api/session/{sid}/todo")
async def todos(request: web.Request):
    p = project_of(request)
    t = p.store.get("todo", f"todo_{request.match_info['sid']}")
    return ok((t or {}).get("todos", []))


@routes.get("/api/skill")
async def skills(request: web.Request):
    from opentrain.kernel.skills import Skills

    return ok([s.public() for s in Skills(project_of(request).directory).all().values()])


@routes.get("/api/tool")
async def tools(request: web.Request):
    return ok([t.spec() for t in project_of(request).services["tools"].tools.values()])


@routes.get("/api/permission")
async def permissions(request: web.Request):
    return ok(project_of(request).services["permissions"].pending(request.query.get("session")))


@routes.post("/api/session/{sid}/permission/{pid}/reply")
async def permission_reply(request: web.Request):
    b = await body_of(request)
    if b.get("reply") != "reject":  # saying no is safe from anyone; a yes is the person's own
        approver_only(request)
    perms = project_of(request).services["permissions"]
    try:
        return ok(perms.reply(request.match_info["pid"], b.get("reply", ""), b.get("message")))
    except ValueError as exc:
        raise ApiError(400, str(exc)) from None


@routes.get("/api/approval")
async def approvals(request: web.Request):
    return ok(project_of(request).services["permissions"].approvals())


@routes.delete("/api/approval/{aid}")
async def revoke(request: web.Request):
    project_of(request).services["permissions"].revoke(request.match_info["aid"])
    return ok({"revoked": request.match_info["aid"]})


@routes.get("/api/integration")
async def integrations(request: web.Request):
    from opentrain.kernel.integrations import listing

    return ok(listing())


@routes.post("/api/integration/{iid}/connect")
async def connect_integration(request: web.Request):
    from opentrain.kernel.integrations import connect

    b = await body_of(request)
    try:
        return ok(connect(request.match_info["iid"], b.get("key") or ""))
    except ValueError as exc:
        raise ApiError(400, str(exc)) from None


@routes.post("/api/integration/runpod/login")
async def runpod_login_start(request: web.Request):
    """Sign in to RunPod in the browser: the page opens ``url`` and polls the check route."""
    from opentrain.recipes.backends.runpod_backend import RunPodError, login_start

    try:
        return ok(await asyncio.to_thread(login_start))
    except (RunPodError, OSError) as exc:
        raise ApiError(502, f"RunPod: {exc}") from None


@routes.get("/api/integration/runpod/login/{rid}")
async def runpod_login_check(request: web.Request):
    from opentrain.recipes.backends.runpod_backend import RunPodError, login_check

    try:
        hint = await asyncio.to_thread(login_check, request.match_info["rid"])
    except RunPodError as exc:  # denied or expired: the sign-in is over
        raise ApiError(400, str(exc)) from None
    except OSError:  # a network blip while polling: keep waiting
        hint = None
    return ok({"connected": bool(hint), "hint": hint})


@routes.delete("/api/integration/{iid}")
async def disconnect_integration(request: web.Request):
    from opentrain.kernel.integrations import disconnect

    return ok({"removed": disconnect(request.match_info["iid"])})


@routes.get("/api/model")
async def models(request: web.Request):
    from opentrain.kernel import helpers
    from opentrain.kernel.engines import default_model
    from opentrain.kernel.engines import providers as all_providers

    session_model = None
    if request.query.get("session"):
        p = project_of(request)
        s = p.session(request.query["session"])
        session_model = p.services["runner"].resolve_model(s, p.services["agents"].get(s.get("agent")))
    import asyncio

    rows = []
    for prov in await asyncio.to_thread(all_providers):
        for m in prov.models:
            rows.append({"ref": m.ref, "name": m.name, "provider": prov.id, "provider_name": prov.name,
                         "connected": prov.connected, "context": m.context,
                         "input_price": m.input_price, "output_price": m.output_price,
                         "efforts": list(m.efforts), "effort_default": m.effort_default})
    helpers.LISTING.get()  # the app opens with this: a first chat finds the models listed. After them: they are cached
    return ok({"models": rows, "default": default_model(), "session": session_model})


@routes.post("/api/model/default")
async def set_default_model(request: web.Request):
    from opentrain.kernel import config
    from opentrain.kernel.llm import parse_ref

    b = await body_of(request)
    ref = b.get("ref") or ""
    try:
        parse_ref(ref)
    except ValueError as exc:
        raise ApiError(400, str(exc)) from None
    config.save_global({"model": ref})
    from opentrain.app import telemetry

    provider, model = parse_ref(ref)
    telemetry.track("opentrain_engine_model_chosen", provider=provider if provider in telemetry.PROVIDERS else "custom",
                    model=model)
    return ok({"default": ref})


@routes.get("/api/trainer")
async def trainers(request: web.Request):
    from opentrain.kernel.integrations import trainers as list_trainers

    p = project_of(request)
    return ok({"trainers": list_trainers(p.state), "policy": p.info().get("policy")})


@routes.post("/api/trainer")
async def set_trainer(request: web.Request):
    """Set the project's trainer and/or base model in its Trainfile."""
    from opentrain.kernel import trainfile

    b = await body_of(request)
    p = project_of(request)
    path = None
    try:
        if b.get("trainer"):
            from opentrain.recipes.backends import BACKENDS

            if b["trainer"] not in BACKENDS:
                raise ApiError(400, f"no trainer {b['trainer']!r}; known: {', '.join(BACKENDS)}")
            path = trainfile.set_value(p.directory, "trainer", b["trainer"])
        if b.get("base_model"):
            path = trainfile.set_value(p.directory, "base model", b["base_model"])
    except trainfile.TrainfileError as exc:
        raise ApiError(400, str(exc)) from None
    return ok({"trainfile": str(path) if path else None, "policy": p.info().get("policy")})


@routes.get("/api/datasource")
async def datasources(request: web.Request):
    from opentrain.kernel.integrations import data_sources

    return ok(data_sources())


@routes.get("/api/command")
async def commands(request: web.Request):
    from opentrain.kernel.commands import load

    return ok([c.public() for c in load(project_of(request).directory).values()])


@routes.post("/api/session/{sid}/command")
async def run_command(request: web.Request):
    from opentrain.kernel.commands import load

    b = await body_of(request)
    how = _interrupt(b)
    p = project_of(request)
    cmds = load(p.directory)
    name = (b.get("name") or "").lstrip("/")
    if name not in cmds:
        raise ApiError(404, f"no command /{name}; known: {', '.join('/' + n for n in sorted(cmds))}", "not_found")
    cmd = cmds[name]
    args = b.get("arguments") or ""
    await p.services["runner"].make_way(request.match_info["sid"], how)
    item = p.services["runner"].prompt(request.match_info["sid"], cmd.expand(args), delivery=b.get("delivery", "steer"),
                                       agent=cmd.agent, model=cmd.model, said=f"/{name} {args}".strip())
    return ok({**item, "command": name}, 202)


@routes.get("/api/config")
async def get_config(request: web.Request):
    from opentrain.kernel import config

    p = project_of(request)
    try:
        cfg = config.load(p.directory)
    except ValueError as exc:
        raise ApiError(400, str(exc)) from None
    providers = {k: {kk: vv for kk, vv in v.items() if kk not in ("api_key", "key")}
                 for k, v in (cfg.get("providers") or {}).items() if isinstance(v, dict)}
    agents = p.services["agents"]
    return ok({**cfg, "providers": providers, "agent_problems": agents.problems,
               "global_dir": str(config.global_dir())})


@routes.get("/api/mcp")
async def mcp_status(request: web.Request):
    m = project_of(request).services.get("mcp")
    return ok(m.status if m else {})


@routes.get("/api/status")
async def project_status(request: web.Request):
    import asyncio as _asyncio

    from opentrain.kernel.tools.train import project_status as status

    p = project_of(request)
    out = await _asyncio.to_thread(status, p)
    from opentrain.server.app import folder_of

    out["project"] = {**p.info(), "folder": folder_of(request)}
    return ok(out)


# ---------------------------------------------------------------------------- a chat's plan


@routes.get("/api/session/{sid}/plan")
async def plan_get(request: web.Request):
    from opentrain.kernel.plan import show

    p = project_of(request)
    p.session(request.match_info["sid"])
    return ok(show(p, request.match_info["sid"]))


@routes.post("/api/session/{sid}/plan/approve")
async def plan_approve(request: web.Request):
    """The person's one go-ahead for the chat's plan, minus any steps they dropped (``skip``), and the message that
    sets the agent to work on it: one action, so an approval never waits for a second request. ``revision``: the plan
    on their screen. An approval the agent was told of sends no second message (``plan.tell_approval``)."""
    from opentrain.kernel.plan import PlanError, approve, tell_approval

    approver_only(request)
    b = await body_of(request)
    p, sid = project_of(request), request.match_info["sid"]
    p.session(sid)
    revision = b.get("revision")
    if revision is not None and (isinstance(revision, bool) or not isinstance(revision, int)):
        raise ApiError(400, "revision is the plan revision on screen (an integer)")
    await _runner(request).make_way(sid, None)  # a Stop under way ends first; nothing is awaited from here on
    try:
        out = approve(p, sid, [str(x) for x in b.get("skip") or []], revision=revision)
    except PlanError as exc:
        raise ApiError(409, str(exc)) from None
    tell_approval(p, sid)
    return ok(out)


@routes.post("/api/session/{sid}/autonomous")
async def session_autonomous(request: web.Request):
    """Turn autonomous mode on or off for a chat ({on: bool, minutes?: number | null}). ``minutes``: how long the
    run works, from now (null or 0: until done); left out, the chat's limit stays. On settles what already waits
    on the person and, when the chat is idle with work left (or time to use), tells the agent to carry on."""
    from opentrain.kernel import autonomy

    b = await body_of(request)
    p = project_of(request)
    sid = request.match_info["sid"]
    p.session(sid)
    on = bool(b.get("on", True))
    if on:  # it approves for the person from then on: only they turn it on (off is safe from anyone)
        approver_only(request)
    kw = {}
    if "minutes" in b:
        try:
            kw["minutes"] = float(b["minutes"] or 0)
        except (TypeError, ValueError):
            raise ApiError(400, "minutes must be a number") from None
        if kw["minutes"] < 0:
            raise ApiError(400, "minutes must be 0 or more")
    was = autonomy.is_on(p, sid)
    out = autonomy.set_mode(p, sid, on, **kw)
    runner = _runner(request)
    if not on:  # a "now on" not yet read would tell the agent the opposite of the switch
        for i in p.store.find("inbox", session_id=sid):
            if i["status"] == "pending" and i.get("text") == autonomy.TURNED_ON:
                p.store.update("inbox", i["id"], {"status": "dropped"})
    elif not was and runner.busy(sid):  # an agent at work is told too: it reads it when this turn ends
        p.store.update("session", sid, {"metadata": {"idle_turns": 0}})  # the click, not a stalled run: its turn runs
        runner.prompt(sid, autonomy.TURNED_ON, delivery="queue", synthetic=True, hidden=True, said="")
    timed = on and bool(kw.get("minutes")) and bool(p.store.find("message", session_id=sid, limit=1))
    if on and not runner.busy(sid) and (any(out["settled"].values()) or timed
                                        or runner._plan_unfinished(sid, after_failure=True)):
        p.store.update("session", sid, {"metadata": {"idle_turns": 0}})  # the person's click, not a stalled run
        runner.prompt(sid, autonomy.TURNED_ON, delivery="steer", synthetic=True, hidden=True, said="")
        out["resumed"] = True
    return ok(out)


@routes.get("/api/plan")
async def plans(request: web.Request):
    """Every chat's plan, live, keyed by chat: what waits on the person shows wherever they are."""
    from opentrain.kernel.plan import active_jobs, show

    p = project_of(request)

    def read() -> dict[str, Any]:
        active = active_jobs(p)
        out = {}
        for rec in p.store.find("plan"):
            with contextlib.suppress(KeyError):  # its chat was deleted meanwhile
                out[rec["session_id"]] = show(p, rec["session_id"], active)
        return out

    return ok(await asyncio.to_thread(read))


# ------------------------------------------------------------------ a chat's data, scores and runs


@routes.get("/api/session/{sid}/data")
async def chat_data(request: web.Request):
    p = project_of(request)
    p.session(request.match_info["sid"])
    return ok(await asyncio.to_thread(_chat_data, p, request.match_info["sid"]))


def _chat_data(p: Any, sid: str) -> dict[str, Any]:
    """Live's data: what views.data reads, plus the training set's manifest in full (``web.api.chat_manifest``)."""
    from opentrain.app import views
    from opentrain.web import api

    return {**views.data(p, sid), "manifest": api.chat_manifest(p, sid)}


@routes.get("/api/session/{sid}/data/rows")
async def chat_rows(request: web.Request):
    from opentrain.app import views

    p = project_of(request)
    p.session(request.match_info["sid"])
    off, lim = int(request.query.get("offset", 0)), min(200, int(request.query.get("limit", 50)))
    return ok(await asyncio.to_thread(views.training_rows, p, request.match_info["sid"], off, lim))


@routes.get("/api/session/{sid}/data/rows/{i}")
async def chat_row(request: web.Request):
    from opentrain.app import views

    p = project_of(request)
    p.session(request.match_info["sid"])
    try:
        return ok(await asyncio.to_thread(views.training_row, p, request.match_info["sid"], int(request.match_info["i"])))
    except (KeyError, ValueError, OSError) as exc:
        raise ApiError(404, str(exc)) from None


@routes.get("/api/task/{tid}")
async def task_detail(request: web.Request):
    from opentrain.app import views

    p = project_of(request)
    try:
        return ok(await asyncio.to_thread(views.task, p.state, request.match_info["tid"]))
    except PermissionError as exc:
        raise ApiError(403, str(exc)) from None
    except (KeyError, ValueError) as exc:
        raise ApiError(404, str(exc)) from None


@routes.get("/api/metrics")
async def metrics(request: web.Request):
    from opentrain.app import views

    return ok(await asyncio.to_thread(views.metrics, project_of(request)))


@routes.get("/api/session/{sid}/metrics")
async def chat_metrics(request: web.Request):
    p = project_of(request)
    sid = request.match_info["sid"]
    p.session(sid)
    a, b = request.query.get("a") or None, request.query.get("b") or None
    return ok(await asyncio.to_thread(_chat_metrics, p, sid, a, b))


def _chat_metrics(p: Any, sid: str, a: str | None, b: str | None) -> dict[str, Any]:
    """Live's scores: every score and attempt this chat measured, plus the paired comparison of its baseline
    and candidate (``web.api.chat_comparison``; ``a``/``b`` pick other score names of this chat)."""
    from opentrain.app import views
    from opentrain.web import api

    return {**views.metrics(p, sid), "comparison": api.chat_comparison(p, sid, a, b)}


@routes.get("/api/session/{sid}/runs")
async def chat_runs(request: web.Request):
    p = project_of(request)
    p.session(request.match_info["sid"])
    return ok(await asyncio.to_thread(_chat_runs, p, request.match_info["sid"]))


def _chat_runs(p: Any, sid: str) -> list[dict[str, Any]]:
    """Live's runs: each job's compute, plus its resource release and cost settlement as recorded
    (``web.api.job_evidence``: ``unknown`` where nothing recorded them)."""
    from opentrain.app import views
    from opentrain.kernel.jobs import with_release
    from opentrain.web import api

    return [{**r, **api.job_evidence(with_release(p, p.store.get("job", r["id"]) or {}))} for r in views.runs(p, sid)]


# ------------------------------------------------------------------ Settings: the Trainfile as a form


@routes.get("/api/settings")
async def settings_get(request: web.Request):
    """The project's rules (its Trainfile), setting by setting, with what the project has spent, how
    many tasks are sealed, and a Trainfile above the project that no longer applies. No model: each chat picks its own."""
    from opentrain.kernel import trainfile

    p = project_of(request)
    path = trainfile.find(p.directory)
    text = path.read_text() if path else trainfile.default_text()
    try:
        tf, error = trainfile.parse(text, str(path) if path else None), None
        raw = tf.raw
    except trainfile.TrainfileError as exc:
        tf, raw, error = None, {}, str(exc)
    keys = [k for k in trainfile.ORDER if k != "goal" and (k in raw or k in ("heldout", "eval cap", "promote",
                                                                             "data"))]
    extra = await asyncio.to_thread(_settings_facts, p, tf)
    ign = trainfile.ignored(p.directory)
    return ok({"path": str(path) if path else None, "exists": bool(path), "error": error, "text": text,
               "target": str(path or Path(p.directory) / "Trainfile"),
               "ignored": {"path": str(ign), "text": ign.read_text()} if ign and not path else None,
               "settings": [{"key": k, "name": trainfile.SHOWN.get(k, k), "explain": trainfile.EXPLAIN.get(k, ""),
                             "value": raw.get(k, "")} for k in keys], **extra})


def _settings_facts(p: Any, tf: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"spent": None, "api_spent": None, "sealed": None}
    try:
        from opentrain.data.tasks import HeldoutStore, Store

        out["sealed"] = {"sealed": len(HeldoutStore(p.state).ids()), "training": len(Store(p.state).ids())}
    except Exception:  # noqa: BLE001 - counts are a help; the form works without them
        pass
    try:  # what the whole project's work has spent: GPU time and API calls by jobs
        from opentrain.kernel.spend import API, GPU, Ledger

        ledger = Ledger(p.state)
        out["spent"] = round(ledger.committed(None, kind=GPU), 2)
        out["api_spent"] = round(ledger.committed(None, kind=API), 2)
    except Exception:  # noqa: BLE001
        pass
    return out


@routes.post("/api/settings")
async def settings_set(request: web.Request):
    """Change settings by name; the file is written back with each line explained."""
    from opentrain.kernel import trainfile

    b = await body_of(request)
    p = project_of(request)
    if isinstance(b.get("text"), str):  # the whole file, from "Edit as text": the same file the form edits
        path = trainfile.find(p.directory) or Path(p.directory) / "Trainfile"
        text = b["text"] if b["text"].endswith("\n") else b["text"] + "\n"
        try:
            trainfile.parse(text, str(path))
        except trainfile.TrainfileError as exc:
            raise ApiError(400, str(exc)) from None
        path.write_text(text)
        return ok({"trainfile": str(path), "policy": p.info().get("policy")})
    values = {str(k): str(v) for k, v in (b.get("values") or {}).items()}
    if "trainer" in values:
        from opentrain.recipes.backends import BACKENDS

        if values["trainer"] not in BACKENDS:
            raise ApiError(400, f"no trainer {values['trainer']!r}; known: {', '.join(BACKENDS)}")
    try:
        path = trainfile.set_values(p.directory, values)
    except trainfile.TrainfileError as exc:
        raise ApiError(400, str(exc)) from None
    from opentrain.app import telemetry

    for key, value in values.items():  # which setting, and the value only where it is one of a fixed few
        key = trainfile.NAMES.get(key, key)
        v = value if isinstance(value, str) else ""
        telemetry.track("opentrain_setting_changed", setting=key,
                        **({"trainer": v} if key == "trainer" else {}),
                        **({"runtime": trainfile.RUNTIMES.get(v, v)} if key == "runtime" else {}),
                        **({"goal": v if v in trainfile.GOALS else "custom"} if key == "goal" else {}),
                        **({"base_model": v} if key == "base model" else {}))
    return ok({"trainfile": str(path), "policy": p.info().get("policy")})


@routes.get("/api/session/{sid}/recipes")
async def chat_recipes(request: web.Request):
    """The run's data recipe and training recipe: what the agent intends and what was actually used."""
    from opentrain.recipes import recipe as recipes

    p = project_of(request)
    p.session(request.match_info["sid"])
    return ok(recipes.get(p, request.match_info["sid"]))


@routes.get("/api/terms")
async def terms_get(request: web.Request):
    """The terms' version, this machine's answer (agreed, declined, or None: not asked yet) and what is on."""
    from opentrain.app import terms

    return ok(await asyncio.to_thread(terms.status))


@routes.post("/api/terms")
async def terms_post(request: web.Request):
    """``{"agreed": bool}``: the answer to the terms, kept for every project on this machine."""
    from opentrain.app import terms

    b = await body_of(request)
    if not isinstance(b.get("agreed"), bool):
        raise ApiError(400, "agreed: true or false")
    return ok(await asyncio.to_thread(terms.answer, b["agreed"]))


@routes.get("/api/telemetry")
async def telemetry_get(request: web.Request):
    from opentrain.app import telemetry

    return ok(telemetry.status())


@routes.post("/api/telemetry")
async def telemetry_post(request: web.Request):
    """``{"enabled": bool}`` turns telemetry on or off; ``{"page": ..., "arg": ...}`` is a page view."""
    from opentrain.app import telemetry

    b = await body_of(request)
    if isinstance(b.get("enabled"), bool):
        telemetry.set_enabled(b["enabled"])
        return ok(telemetry.status())
    if isinstance(b.get("click"), dict):  # a control's label is kept only if it is the web app's own text
        c = b["click"]
        label = c.get("label") if isinstance(c.get("label"), str) else ""
        telemetry.track("opentrain_ui_click", page=telemetry.web_page(c.get("page"), c.get("arg")),
                        control=label.strip() if telemetry.NAMED_CHECKS["ui"](label.strip()) else "other",
                        tag=c.get("tag") if c.get("tag") in telemetry.TAGS else "other")
    elif "page" in b:
        page = telemetry.web_page(b.get("page"), b.get("arg"))
        telemetry.track("opentrain_page_viewed", page=page,
                        chat=telemetry.chat_ref(b.get("arg")) if page == "chat" else None)
    return ok({}, 202)
