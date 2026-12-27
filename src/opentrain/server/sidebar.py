"""What the web app's sidebar shows: every project with its newest chats and where each chat stands, the order
the person put the projects in, the ones they hid, and the search over all of them.

Listing a project never opens it. What a chat has come to (its last reply, a turn that ended with an error, a job
that still runs, a plan or page that waits on the person) is read from the project's own files; who is working and
what is being asked right now is only known for a project this server has open.
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any

from aiohttp import web

from opentrain.kernel import home
from opentrain.kernel.project import Project
from opentrain.server.app import HUB, ApiError, body_of, folder_of, ok, project_of

routes = web.RouteTableDef()

EVENTS = frozenset({"session", "question", "permission", "proposal", "plan", "job", "artifact"})
"""Kinds of event that can change what the sidebar says about a chat."""

JOB_SHOWN = ("state", "kind", "title", "progress")
"""What the sidebar says of a chat's job (``home.open_work``): that it runs, what it is, how far it is. A job writes
much else as it prints (rows, series, forecasts, warnings), none of which the sidebar shows."""


def glimpse(event: dict[str, Any]) -> dict[str, Any] | None:
    """An event of a project the tab is not on, as its sidebar needs it: that something changed there, never what
    was said. A job's change names which of ``JOB_SHOWN`` it changed, not to what. None when the sidebar does not
    show it."""
    kind, _, what = event["type"].partition(".")
    if kind not in EVENTS:
        return None
    data: dict[str, Any] = {}
    if kind == "job" and what not in ("created", "deleted"):  # only an update's fields are the job's own
        data = {k: True for k in JOB_SHOWN if k in (event.get("data") or {})} if what == "updated" else {}
        if not data:
            return None
    return {"type": event["type"], "time": event["time"], "data": data, "elsewhere": True}


# ------------------------------------------------------------------ the order and what is hidden

_GUARD = threading.Lock()


def _file() -> Path:
    return home.home() / "sidebar.json"


def _read() -> dict[str, Any] | None:
    """What the person saved; empty when they saved nothing yet, None when it is there but cannot be read."""
    try:
        got = json.loads(_file().read_text())
    except FileNotFoundError:
        got = {}
    except (OSError, ValueError):
        return None
    got = got if isinstance(got, dict) else {}
    order, hidden = got.get("order"), got.get("hidden")
    return {"order": [r for r in order if isinstance(r, str)] if isinstance(order, list) else [],
            "hidden": hidden if isinstance(hidden, dict) else {}}


def _write(data: dict[str, Any]) -> None:
    f = _file()
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f"{f.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(f)


def _temporary(root: str) -> bool:
    """A folder in the system's temporary place: listed under "hidden projects" until the person says otherwise."""
    places = {Path(p).resolve() for p in (tempfile.gettempdir(), "/tmp", "/var/tmp")}
    return any(p in Path(root).resolve().parents for p in places)


def arrange(listed: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The projects in the person's order, which opening one never changes. One not placed yet goes on top and is
    remembered there, so it stays where it was first seen."""
    with _GUARD:
        read = _read()
        saved = read or {"order": [], "hidden": {}}
        place = {r: i for i, r in enumerate(saved["order"])}
        new = [p["root"] for p in listed if p["root"] not in place]
        if new and read is None:  # what was saved could not be read: shown in this order, the file left as it is
            place = {r: i for i, r in enumerate(new)}
        elif new:
            saved["order"] = [*new, *saved["order"]]
            place = {r: i for i, r in enumerate(saved["order"])}
            try:
                _write(saved)
            except OSError:
                pass  # shown in this order now, worked out again next time
    for p in listed:
        p["hidden"] = bool(saved["hidden"].get(p["root"], _temporary(p["root"])))
    return sorted(listed, key=lambda p: place[p["root"]])


def tell_apart(listed: list[dict[str, Any]]) -> None:
    """Two different folders can have the same name. One keeps the plain name (the first one made, of those not
    hidden); each other one says which folder it is in (``where``), as far up as it takes to differ."""
    by_name: dict[str, list[dict[str, Any]]] = {}
    for p in listed:
        by_name.setdefault(p["name"], []).append(p)
    for same in by_name.values():
        same.sort(key=lambda p: (p["hidden"], p["created"]))
        ups = {p["root"]: list(Path(p["root"]).parent.parts) for p in same}
        for p in same[1:]:
            mine = ups[p["root"]]
            others = [ups[o["root"]] for o in same if o is not p]
            n = next((n for n in range(1, len(mine)) if all(o[-n:] != mine[-n:] for o in others)), len(mine))
            p["where"] = "/".join(mine[-n:])


# ------------------------------------------------------------------ where each chat stands


def _live(p: Project) -> tuple[set[str], set[str]]:
    """In a project this server has open: the chats working now, and the chats asking the person something."""
    from opentrain.kernel.plan import root_session

    def chat(sid: str) -> str:
        try:
            return root_session(p, sid)  # a subagent's question is asked in the chat that started it
        except KeyError:
            return sid

    runner = p.services.get("runner")
    working = {sid for sid in list(getattr(runner, "tasks", {})) if runner.busy(sid)}
    asking = {chat(x["session_id"]) for name in ("questions", "permissions", "proposals") if name in p.services
              for x in p.services[name].pending() if x.get("session_id")}
    return working, asking


def _undecided(state: Path) -> set[str]:
    """Chats with a page whose decision is still the person's to make."""
    from opentrain.app import artifacts

    old = {"recipe_plan", "run_page"}  # pages from before plans were live data: no longer asked
    return {a["session_id"] for a in artifacts.list_all(state)
            if a.get("session_id") and a["kind"] not in old and a["decision"] and not a["decision"].get("chosen")}


def chats(state: Path, opened: Project | None, *, limit: int | None = home.RECENT, find: str = "") -> tuple[int, list[dict[str, Any]]]:
    """A project's chats, newest first, each with where it stands. A chat that waits on the person or has work going
    is always among them, however old."""
    working, asking = _live(opened) if opened else (set(), set())
    found = home.open_work(state, followed=opened is not None)
    waiting = asking | found["plans"] | _undecided(state)
    n, rows = home.recent_chats(state, limit, find=find, also=waiting | working | set(found["jobs"]))
    for r in rows:
        r.update(waiting=r["id"] in waiting, working=r["id"] in working, job=found["jobs"].get(r["id"]))
    return n, rows


# ------------------------------------------------------------------ routes


def _projects(here: Path, folder: Path) -> list[dict[str, Any]]:
    """Every project worth listing: its folder is there, and it was chatted in or set up. ``here`` and ``folder`` are
    the state and the folder of the one the request is for."""
    out = []
    for pj in home.projects():
        root, current = pj.get("root") or "", pj["state"] == str(here)
        if not current and not Path(root or "/nonexistent").is_dir():
            continue  # its folder is gone (deleted, moved, a test's temporary folder): nothing to open there
        out.append({"name": pj.get("name") or Path(root).name, "root": root, "state": pj["state"],
                    "created": pj.get("created") or 0, "current": current})
    if not any(p["current"] for p in out):  # opened just now: project.json may not be listed yet
        out.insert(0, {"name": folder.name, "root": str(folder), "state": str(here), "created": 0,
                       "current": True})
    return out


@routes.get("/api/projects")
async def projects_list(request: web.Request):
    """Every project in the OpenTrain home in the person's order, each with its chat count and newest chats (read
    only: listing a project does not open it). ``current`` is the one this request is for, and ``folder`` the folder
    it opened: a worktree of a project is listed under the project's own folder, and a tab stays in the worktree."""
    hub, here, folder = request.app[HUB], project_of(request), folder_of(request)

    def build() -> dict[str, Any]:
        out = []
        for pj in _projects(here.state, here.directory):
            state = pj.pop("state")
            n, recent = chats(Path(state), hub.by_state.get(state))
            if not n and not pj["current"] and not (Path(pj["root"]) / "Trainfile").is_file():
                continue  # a folder that was only looked at, never chatted in (one `opentrain web` set up stays)
            out.append({**pj, "chats": n, "recent": recent})
        out = arrange(out)
        tell_apart(out)
        return {"projects": out, "folder": folder}

    return ok(await asyncio.to_thread(build))


@routes.get("/api/chats")
async def chats_list(request: web.Request):
    """Chats beyond the newest few: all of one project's (``root``), or every project's that says ``q``. The
    sidebar asks this about a project the tab is not on, so the folder the request names is only read: opening it would
    mark its running jobs failed, start its MCP servers and move it up as the one used last."""
    hub, folder = request.app[HUB], Path(folder_of(request))
    root, q = request.query.get("root"), (request.query.get("q") or "").strip()
    if not root and not q:
        raise ApiError(400, "name a project (root) or what to look for (q)")

    def read() -> list[dict[str, Any]]:
        out, opened = [], hub.projects.get(str(folder))
        here = opened.state if opened else home.project_state(folder, create=False)
        for pj in _projects(here, opened.directory if opened else folder):
            if root and pj["root"] != root:
                continue
            _, rows = chats(Path(pj["state"]), hub.by_state.get(pj["state"]), limit=None if root else 20, find=q)
            out += [{**r, "root": pj["root"], "project": pj["name"]} for r in rows]
        return sorted(out, key=lambda r: -(r["updated"] or 0))

    return ok({"chats": await asyncio.to_thread(read)})


@routes.post("/api/projects/arrange")
async def projects_arrange(request: web.Request):
    """``order``: the project folders, top first. ``hidden``: {folder: true or false}. Nothing in a project changes."""
    b = await body_of(request)
    order, hidden = b.get("order"), b.get("hidden")
    if order is not None and not (isinstance(order, list) and all(isinstance(r, str) for r in order)):
        raise ApiError(400, "order is a list of project folders")
    if hidden is not None and not (isinstance(hidden, dict) and all(isinstance(v, bool) for v in hidden.values())):
        raise ApiError(400, "hidden is {folder: true or false}")

    def save() -> None:
        with _GUARD:
            saved = _read() or {"order": [], "hidden": {}}
            if order is not None:  # folders the page did not name (another tab just added one) keep their place after
                saved["order"] = [*dict.fromkeys(order), *(r for r in saved["order"] if r not in set(order))]
            saved["hidden"].update(hidden or {})
            _write(saved)

    await asyncio.to_thread(save)
    return ok({"ok": True})
