"""The OpenTrain server: one process per user, every client talks to it.

HTTP under ``/api``, one SSE stream at ``/api/event`` carrying every event of every project, HTTP
Basic auth with the service password (``opentrain:<password>``), and one-time pairing links that
give a browser a signed cookie instead. Every request but the page itself needs one of them, on this machine
too: any local process (a candidate model's shell among them) could otherwise drive the agent's tools.
Sealed content (what a sealed task asks, a held-out row's text) is served only to the person's own browser:
a second cookie, set only by a link ``opentrain web`` signs with the cookie key on disk, which the agent's
sandbox cannot read (``person_only``). Approvals take the same cookie, or a header the person's terminal
signs with that key (``approver_only``): the agent holds the password, so it must not answer its own cards. Requests name
their project with ``?directory=`` (or the ``x-opentrain-directory`` header); the server keeps one
:class:`Project` per repository, whichever worktree names it (docs/STORAGE.md). One server per OpenTrain home: it holds the home's lock from start.

Route handlers stay thin: each calls a service on the project. Services are attached by
``attachers`` when a project is first opened, so the engine, permissions, jobs and so on each
live in their own module.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from aiohttp import web

from opentrain import __version__
from opentrain.kernel.project import Project, default_directory

Attacher = Callable[["Hub", Project], None]
QUEUE_SIZE = 4096
HEARTBEAT = 15.0
GPU_RECONCILE_EVERY = 600.0  # seconds between passes that stop training GPUs whose job is over
PAIR_TTL = 24 * 3600.0
"""A sign-in link works once, within a day (links are only needed when the server is shared)."""
PART_OUTPUT_MAX = 2_000_000  # characters of a saved tool output the chat shows; the file has the rest
COOKIE = "opentrain_session"
COOKIE_TTL = 30 * 24 * 3600
PERSON_COOKIE = "opentrain_person"
PERSON_LINK_TTL = 600.0
"""The person's own sign-in link works once, within ten minutes."""
PERSON_HEADER = "X-OpenTrain-Person"
TERMINAL_TTL = 300.0
"""The person's terminal (``opentrain run``) signs each request it answers a card with: good for five minutes."""
LOCAL_HOSTS = {"127.0.0.1", "localhost", "[::1]", "::1"}
MAX_UPLOAD = 30 * 1024 * 1024
"""The largest file the web app uploads (Data.tsx says the same)."""
MAX_BODY = 2 * MAX_UPLOAD + 1024 * 1024
"""A request body's limit: an upload travels as a JSON string, and escaping (quotes, newlines, tabs) can nearly
double its size, so a file under MAX_UPLOAD must never be refused for its JSON."""


class ApiError(Exception):
    def __init__(self, status: int, message: str, kind: str = "invalid_request"):
        super().__init__(message)
        self.status, self.message, self.kind = status, message, kind


def too_broad(folder: str | Path) -> bool:
    """The home folder or the root: never a project (everything on the machine would be in it)."""
    f = Path(folder).expanduser().resolve()
    return f == Path.home().resolve() or f == Path(f.anchor)


class Hub:
    """Projects by directory, and the fan-out of their events to SSE subscribers."""

    def __init__(self, default: Path | None = None):
        self.default = Path(default or default_directory())
        self.projects: dict[str, Project] = {}  # by the folder a client named
        self.by_state: dict[str, Project] = {}  # by state folder: one per repository
        self.attachers: list[Attacher] = []
        self.loop: asyncio.AbstractEventLoop | None = None
        self.subscribers: set[asyncio.Queue] = set()
        self.url = ""  # set once the server is listening (agent providers call back here)
        self.password = ""
        self.service_mode = False  # the registered background server (``--service``): only it can restart itself
        self.stop_event: asyncio.Event | None = None  # set: the server shuts down
        self.restart_requested = ""  # why, once a restart is asked for: a successor starts after shutdown
        # handlers open projects from worker threads too: two at once must not make two Projects for one state
        self._opening = threading.RLock()

    def fallback(self) -> Path:
        """The folder a tab that names none opens: the folder the server was started in, unless that is the
        home folder or the root (a service starts there, and neither is a project), in which case the
        project opened last, from the folder it was last opened from."""
        if not too_broad(self.default):
            return self.default
        from opentrain.kernel.home import projects

        for p in projects():
            for f in [*p.get("folders", []), p.get("root")]:
                if f and Path(f).is_dir() and not too_broad(f):
                    return Path(f)
        return self.default

    def project(self, directory: str | Path | None = None) -> Project:
        key = str(Path(directory or self.fallback()).expanduser().resolve())
        if key in self.projects:
            return self.projects[key]
        with self._opening:
            return self._open(key)

    def _open(self, key: str) -> Project:
        if key not in self.projects:
            if not Path(key).is_dir():
                raise ApiError(404, f"no such directory: {key}", "not_found")
            from opentrain.kernel.home import project_state, touch

            state = project_state(key)
            p = self.by_state.get(str(state))
            if p is None:
                p = Project(key)
                p.services["hub"] = self
                p.store.subscribe(self.broadcast)
                self.by_state[str(state)] = p
                for attach in self.attachers:
                    attach(self, p)
            touch(state, key)
            self.projects[key] = p
        return self.projects[key]

    def broadcast(self, event: dict[str, Any]) -> None:
        if self.loop is None or self.loop.is_closed():
            return
        try:
            self.loop.call_soon_threadsafe(self._fanout, event)
        except RuntimeError:  # loop shutting down
            pass

    def _fanout(self, event: dict[str, Any]) -> None:
        for q in list(self.subscribers):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:  # a stalled client is dropped, never the server
                self.subscribers.discard(q)  # its stream notices at the next heartbeat and ends

    def local_jobs(self) -> list[dict[str, Any]]:
        """Jobs running inside this process. They end with it: a restart marks them failed (backend jobs and
        command jobs whose processes outlive the server are followed again by the next one)."""
        out = []
        for p in self.by_state.values():
            jobs = p.services.get("jobs")
            for jid in list(getattr(jobs, "contexts", {}) or {}):
                j = p.store.get("job", jid) or {}
                if j.get("backend_job") or (j.get("kind") == "command" and j.get("pid")):
                    continue
                out.append({"id": jid, "kind": j.get("kind"), "title": j.get("title"), "project": str(p.directory)})
        return out

    def request_restart(self, why: str, *, after: asyncio.Task | None = None) -> None:
        """Restart this server: once ``after`` (the chat turn that asked) has ended, or two minutes have
        passed, shut down cleanly and start a successor from the same Python and code. Other chats' turns
        still running end as at any shutdown. Called from any thread."""
        if self.loop is None or self.stop_event is None:
            raise RuntimeError("the server is not running")
        loop = self.loop

        async def when_idle() -> None:
            if after is not None and not after.done():
                await asyncio.wait([after], timeout=120)
            self.restart_requested = why
            assert self.stop_event is not None
            self.stop_event.set()

        loop.call_soon_threadsafe(lambda: loop.create_task(when_idle(), name="restart"))

    async def end_turns(self, timeout: float = 15.0) -> None:
        """Cancel every chat turn still running, then the calls that messages left running, and wait for each to
        record how it ended: done before the project stores close, or a turn ending during shutdown writes to a
        closed database."""
        tasks = [t for p in self.by_state.values()
                 for t in getattr(p.services.get("runner"), "tasks", {}).values() if not t.done()]
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.wait(tasks, timeout=timeout)
        await asyncio.gather(*(p.services["runner"].cut_left(timeout) for p in self.by_state.values()
                               if p.services.get("runner")))

    def close(self) -> None:
        for p in self.by_state.values():
            for name, svc in p.services.items():
                if name != "hub" and hasattr(svc, "close"):
                    try:
                        svc.close()
                    except Exception:  # noqa: BLE001 - closing a project is best effort
                        pass
            p.store.close()


# ---------------------------------------------------------------------- auth


def key_on_disk() -> bytes | None:
    """The random key in the cookie key file (0600), made on first use. Kept on disk so a browser stays signed in
    across server restarts (the service password is new on every start). None when the file cannot be read or
    written: then the person's own sign-in is off, because the only other key is one worked out from the password."""
    from opentrain.server.service import cookie_key_path

    path = cookie_key_path()
    try:
        if path.exists() and len(path.read_bytes()) >= 32:
            return path.read_bytes()[:32]
        path.parent.mkdir(parents=True, exist_ok=True)
        key = secrets.token_bytes(32)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(key)
        return key
    except OSError:
        return None


def _sign(key: bytes, message: str) -> str:
    return hmac.new(key, message.encode(), hashlib.sha256).hexdigest()


def terminal_token(key: bytes) -> str:
    """What the person's own terminal sends (``PERSON_HEADER``) when it answers a card: signed with the cookie key on
    disk, which the agent's sandbox cannot read, so the agent cannot answer its own cards with the password alone."""
    exp = str(int(time.time() + TERMINAL_TTL))
    return f"{exp}.{_sign(key, 'terminal:' + exp)}"


def person_link_code(key: bytes) -> str:
    """A one-time code that signs a browser in as the person, made by ``opentrain web`` from the cookie key on
    disk. No route hands one out: the agent, whose shell cannot read that key, cannot make one."""
    exp = str(int(time.time() + PERSON_LINK_TTL))
    nonce = secrets.token_urlsafe(12)
    return f"p.{exp}.{nonce}.{_sign(key, f'person-link:{exp}.{nonce}')}"


class Auth:
    def __init__(self, password: str):
        self.password = password
        # the person's cookie and links are signed only with the random key on disk, never one worked out from the
        # password: the agent holds the password, so it could sign itself in as the person. No key, no person sign-in.
        self.person_key = key_on_disk()
        # session cookies only stand in for the password, so they may fall back to a key worked out from it
        self.key = self.person_key or hashlib.sha256(b"opentrain-cookie:" + password.encode()).digest()
        self.codes: dict[str, float] = {}
        self.used: dict[str, float] = {}  # person-link nonces already redeemed, until they expire

    def basic_ok(self, header: str | None) -> bool:
        if not header or not header.startswith("Basic "):
            return False
        try:
            user, _, pw = base64.b64decode(header[6:]).decode().partition(":")
        except ValueError:
            return False
        return user == "opentrain" and hmac.compare_digest(pw, self.password)

    def token(self) -> str:
        exp = str(int(time.time() + COOKIE_TTL))
        return f"{exp}.{_sign(self.key, exp)}"

    def token_ok(self, token: str | None, scope: str = "", key: bytes | None = None) -> bool:
        if not token or "." not in token:
            return False
        exp, sig = token.split(".", 1)
        return hmac.compare_digest(sig, _sign(key or self.key, scope + exp)) and exp.isdigit() and int(exp) > time.time()

    def person_token(self) -> str:
        """The person's own cookie: signed for another scope, so no other token stands in for it."""
        assert self.person_key, "no person sign-in without the cookie key on disk"
        exp = str(int(time.time() + COOKIE_TTL))
        return f"{exp}.{_sign(self.person_key, 'person:' + exp)}"

    def person_ok(self, token: str | None) -> bool:
        return bool(self.person_key) and self.token_ok(token, "person:", self.person_key)

    def terminal_ok(self, token: str | None) -> bool:
        if not self.person_key or not token or "." not in token:
            return False
        exp = token.split(".", 1)[0]
        # short-lived: a header seen once is no standing credential
        return exp.isdigit() and int(exp) <= time.time() + TERMINAL_TTL + 60 and \
            self.token_ok(token, "terminal:", self.person_key)

    def redeem_person(self, code: str) -> bool:
        """A link made by :func:`person_link_code`: signed with the cookie key on disk, unexpired, and used once."""
        parts = code.split(".")
        if not self.person_key or len(parts) != 4 or parts[0] != "p" or not parts[1].isdigit():
            return False
        _, exp, nonce, sig = parts
        now = time.time()
        if not now < int(exp) <= now + PERSON_LINK_TTL + 60 or nonce in self.used:
            return False
        if not hmac.compare_digest(sig, _sign(self.person_key, f"person-link:{exp}.{nonce}")):
            return False
        self.used = {n: t for n, t in self.used.items() if t > now}
        self.used[nonce] = float(exp)
        return True

    def pair(self) -> str:
        now = time.time()
        self.codes = {c: t for c, t in self.codes.items() if t > now}
        code = secrets.token_urlsafe(18)
        self.codes[code] = now + PAIR_TTL
        return code

    def redeem(self, code: str) -> bool:
        exp = self.codes.pop(code, None)
        return bool(exp and exp > time.time())


# ---------------------------------------------------------------------- app


def _directory(request: web.Request) -> str | None:
    """The project the request is for. The header is URL-encoded by the web app (a raw non-ASCII path
    cannot be sent as a header), so it is decoded here; a plain ASCII path decodes to itself."""
    import urllib.parse

    header = request.headers.get("x-opentrain-directory")
    named = request.query.get("directory") or (urllib.parse.unquote(header) if header else None)
    if not named:
        # the cookie only remembers the last project a link opened; once that folder is gone (moved,
        # deleted, or a path from another machine) it must not break every request: no folder named
        remembered = request.cookies.get("opentrain_dir")
        named = remembered if remembered and Path(remembered).expanduser().is_dir() else None
    return None if named and too_broad(named) else named  # the home folder means "no folder": the last project


def sign_in_required(app: web.Application) -> bool:
    """Always: on this machine too. Other websites are kept out by the host and cross-site checks, but any
    process here (a candidate model's shell, another user's program) could call the API, start a command job
    and read the keys back from its log. The browser signs in once with the link ``opentrain web`` prints; the
    CLI, the agent's engines and ``ot`` send the server password."""
    return True


def cross_site(request: web.Request) -> bool:
    """A request a page on another origin made from the person's browser: any Origin but this server's own
    address (another port on localhost is another site, a dev server or a page a candidate model started), and
    any fetch the browser itself marks as not same-origin."""
    import urllib.parse

    if request.headers.get("Sec-Fetch-Site") not in (None, "same-origin", "none"):
        return True
    origin = request.headers.get("Origin")
    if not origin:
        return False  # not a browser's cross-origin request (the CLI, curl): sign-in decides
    return urllib.parse.urlsplit(origin).netloc.lower() != (request.host or "").lower()


def folder_of(request: web.Request) -> str:
    """The folder this request names, as a full path (``~`` expanded): the project's checkout, or a worktree."""
    return str(Path(_directory(request) or request.app[HUB].fallback()).expanduser().resolve())


def project_of(request: web.Request) -> Project:
    return request.app[HUB].project(_directory(request))


SEALED_REFUSED = ("Sealed items open only in the person's own browser, signed in from their terminal with `opentrain "
                  "web`. The server password and the agent's tools never read them, so a score on them stays a real "
                  "score. To measure a model on them, run an eval: it reports pass or fail per item.")


def is_person(request: web.Request) -> bool:
    """The person's own browser: their cookie, and no password alongside it (the agent's tools send one)."""
    return not request.headers.get("Authorization") and request.app[AUTH].person_ok(request.cookies.get(PERSON_COOKIE))


APPROVER_REFUSED = ("Only the person answers this: approving a card, a step or a plan, a page's go-ahead, and turning on "
                    "autonomous mode are theirs, from their own browser (signed in with the link `opentrain web` "
                    "prints) or `opentrain run` in their terminal. The server password the agent's tools use is not "
                    "enough, so an agent can never approve its own request. Ask the person and wait for their answer.")


def is_approver(request: web.Request) -> bool:
    """The person, in their browser (their own cookie) or their terminal (a header signed with the cookie key)."""
    return is_person(request) or request.app[AUTH].terminal_ok(request.headers.get(PERSON_HEADER))


def approver_only(request: web.Request) -> None:
    """Refuse anything but the person: what only they may decide never comes from the agent's own tools."""
    if not request.app[AUTH].person_key:
        raise ApiError(403, no_key_on_disk(), "forbidden")
    if not is_approver(request):
        raise ApiError(403, APPROVER_REFUSED, "forbidden")


APPROVAL_KEYS = ("autonomous", "auto_approve")
"""Session metadata that makes OpenTrain approve for the person: set only by them (``unattended`` alone approves
nothing: it denies what would wait)."""


def approvals_in(metadata: Any) -> bool:
    return isinstance(metadata, dict) and any(metadata.get(k) for k in APPROVAL_KEYS)


def allows_gated(rules: list[dict[str, Any]]) -> bool:
    """Whether a chat's rules let through an action that otherwise waits for the person (``plan.GATED``): they are
    read after the floor that makes the base and agent rules ask, so an allow here is the person's yes."""
    from fnmatch import fnmatchcase

    from opentrain.kernel.plan import GATED

    return any(r["effect"] == "allow" and fnmatchcase(a, str(r.get("action", "*"))) for r in rules for a in GATED)


def no_key_on_disk() -> str:
    from opentrain.server.service import cookie_key_path

    path = cookie_key_path()
    return (f"Sealed items cannot open: the server could not read or create its cookie key at {path}, so it has no "
            "secret of its own to sign the person's sign-in with (one worked out from the server password would let "
            f"the agent sign in as the person). Fix it in a terminal: make {path.parent} yours and writable "
            f"(chmod 700) and the file yours and readable (chmod 600), or delete it so it is made again, or set "
            "OPENTRAIN_COOKIE_KEY_FILE to a path you own; then `opentrain restart` and open `opentrain web` again.")


def person_only(request: web.Request) -> None:
    """Refuse anything but the person's own browser: what a sealed item says never reaches the agent."""
    if not request.app[AUTH].person_key:
        raise ApiError(403, no_key_on_disk(), "forbidden")
    if not is_person(request):
        raise ApiError(403, SEALED_REFUSED, "forbidden")


async def body_of(request: web.Request) -> dict[str, Any]:
    if not request.can_read_body:
        return {}
    try:
        data = await request.json()
    except (ValueError, UnicodeDecodeError):
        raise ApiError(400, "body must be JSON") from None
    if not isinstance(data, dict):
        raise ApiError(400, "body must be a JSON object")
    return data


def ok(data: Any, status: int = 200) -> web.Response:
    return web.json_response(data, status=status, dumps=lambda o: json.dumps(o, default=str))


@web.middleware
async def guard(request: web.Request, handler: Callable[[web.Request], Awaitable[web.StreamResponse]]):
    app = request.app
    host = (request.host or "").rsplit(":", 1)[0] if not (request.host or "").startswith("[") else request.host.split("]")[0] + "]"
    if app[LOCAL_ONLY] and host not in LOCAL_HOSTS:  # DNS rebinding: a page on evil.com resolving to us
        return ok({"error": {"type": "forbidden", "message": f"host {request.host!r} not allowed"}}, 403)
    open_paths = (request.path.startswith(("/auth/connect/", "/assets/", "/sounds/"))
                  or request.path in ("/", "/favicon.ico", "/app.js", "/app.css"))
    auth: Auth = app[AUTH]
    if app[LOCAL_ONLY] and cross_site(request):  # a page on another site, using the person's browser
        return ok({"error": {"type": "forbidden", "message": "requests from other websites are not allowed"}}, 403)
    given = request.headers.get("Authorization")
    signed_in = (auth.basic_ok(given) or auth.token_ok(request.cookies.get(COOKIE))
                 or auth.person_ok(request.cookies.get(PERSON_COOKIE)))
    if not open_paths and not signed_in:
        return ok({"error": {"type": "unauthorized", "message": "not signed in: open a new sign-in link (`opentrain web` prints one) or send the server password"}}, 401)
    if request.method in ("POST", "PUT", "PATCH", "DELETE") and request.can_read_body \
            and not request.content_type.startswith("application/json"):
        return ok({"error": {"type": "invalid_request", "message": "POST bodies must be application/json"}}, 415)
    try:
        return await handler(request)
    except ApiError as exc:
        return ok({"error": {"type": exc.kind, "message": exc.message}}, exc.status)
    except KeyError as exc:
        return ok({"error": {"type": "not_found", "message": str(exc).strip("'\"")}}, 404)
    except web.HTTPException:
        raise
    except Exception as exc:  # never a stack trace to the client; the log has it
        app.logger.exception("handler failed")
        from opentrain.app import telemetry

        telemetry.exception("server", exc)
        return ok({"error": {"type": "server_error", "message": f"{type(exc).__name__}: {exc}"}}, 500)


HUB = web.AppKey("hub", Hub)
AUTH = web.AppKey("auth", Auth)
LOCAL_ONLY = web.AppKey("local_only", bool)
PID = web.AppKey("pid", int)
DEFAULT_AGENT = web.AppKey("default_agent", object)

routes = web.RouteTableDef()


@routes.get("/api/health")
async def health(request: web.Request):
    return ok({"ok": True, "version": __version__, "pid": request.app[PID],
               "projects": sorted(request.app[HUB].projects), "sign_in": sign_in_required(request.app)})


@routes.get("/api/project")
async def project_info(request: web.Request):
    asked = request.query.get("directory")
    if asked and too_broad(asked):  # Add folder asks here first; the home folder is no project
        raise ApiError(400, "Pick a folder inside your home folder, not the home folder itself", "bad_request")
    return ok({**project_of(request).info(), "folder": folder_of(request)})


@routes.get("/api/folders")
async def folder_suggestions(request: web.Request):
    """Folders that start with what was typed, so a path can be picked without the system's dialog."""
    from opentrain.kernel.home import folders

    return ok({"folders": await asyncio.to_thread(folders, request.query.get("prefix", ""))})


@routes.post("/api/folders/pick")
async def pick_folder(request: web.Request):
    """Open the system's folder dialog on this machine and return the folder chosen (null: cancelled)."""
    from opentrain.kernel.home import pick_folder as pick

    if request.remote not in ("127.0.0.1", "::1"):
        raise ApiError(400, "The folder dialog opens on the machine running OpenTrain; type the path instead")
    chosen = await asyncio.to_thread(pick)
    if chosen is False:
        raise ApiError(501, "This machine has no folder dialog; type the path instead")
    return ok({"path": chosen})


@routes.get("/api/event")
async def events(request: web.Request):
    from opentrain.server.sidebar import glimpse

    hub: Hub = request.app[HUB]
    only = set(filter(None, request.query.get("types", "").split(",")))
    # events are tagged with the project's main checkout, whichever worktree or subfolder this tab was opened from
    others = request.query.get("others") == "1"  # the web app: its sidebar shows every project, not just this one
    location = str(project_of(request).directory) if others or _directory(request) else None
    resp = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache",
                                       "X-Accel-Buffering": "no"})
    await resp.prepare(request)
    q: asyncio.Queue = asyncio.Queue(maxsize=QUEUE_SIZE)
    hub.subscribers.add(q)

    async def send(ev: dict[str, Any]) -> None:
        await resp.write(f"event: {ev['type']}\ndata: {json.dumps(ev, default=str)}\n\n".encode())

    try:
        await send({"type": "server.connected", "data": {"version": __version__}, "time": time.time()})
        while True:
            try:
                ev = await asyncio.wait_for(q.get(), HEARTBEAT)
            except TimeoutError:
                if q not in hub.subscribers:
                    break
                # a named event, not an SSE comment: browsers hide comments from the page, and the app needs
                # to see the stream is alive to notice a connection that died without closing
                await send({"type": "server.heartbeat", "data": {}, "time": time.time()})
                continue
            if ev is None:  # server shutting down
                break
            if only and ev["type"] not in only:
                continue
            if location and ev.get("location") not in (None, location):
                ev = glimpse(ev) if others else None
            if ev:
                await send(ev)
    except (ConnectionResetError, asyncio.CancelledError):
        pass
    finally:
        hub.subscribers.discard(q)
    return resp


@routes.get("/api/event/log")
async def event_log(request: web.Request):
    """Durable events after ``after`` (a seq): replay what a client missed while disconnected."""
    p = project_of(request)
    after = int(request.query.get("after", 0))
    return ok({"events": p.store.events(after=after, aggregate=request.query.get("aggregate"),
                                        limit=min(int(request.query.get("limit", 500)), 5000)),
               "verified": p.store.verify()[0]})


@routes.get("/api/session")
async def list_sessions(request: web.Request):
    return ok(project_of(request).sessions(include_children=request.query.get("children") == "1"))


@routes.post("/api/session")
async def create_session(request: web.Request):
    b = await body_of(request)
    p = project_of(request)
    agent = b.get("agent") or request.app[DEFAULT_AGENT](p)
    if "agents" in p.services and p.services["agents"].find(agent) is None:
        raise ApiError(400, f"no agent {agent!r}")
    perms = b.get("permissions")
    if perms is not None and not (isinstance(perms, list) and all(
            isinstance(r, dict) and r.get("effect") in ("allow", "ask", "deny") for r in perms)):
        raise ApiError(400, "permissions must be a list of {action, resource, effect} rules")
    # a chat that approves for the person, by its mode or by its rules: only they start one
    if approvals_in(b.get("metadata")) or allows_gated(perms or []):
        approver_only(request)
    s = p.create_session(title=b.get("title"), agent=agent, model=b.get("model"), parent_id=b.get("parent_id"),
                         metadata=b.get("metadata"), folder=_directory(request), effort=_effort(b))
    if perms:
        s = p.store.update("session", s["id"], {"permissions": perms})
    return ok(s, 201)


def chat_of(p: Any, sid: Any) -> Any:
    """The chat a session's work shows in: itself, or the chat that started this subagent."""
    from opentrain.kernel.plan import root_session

    try:
        return root_session(p, sid) if sid else sid
    except KeyError:
        return sid


def elsewhere(p: Any, request: web.Request, owner: Any) -> web.Response | None:
    """The answer when a chat (``?session=``) opens a record of another one: whose it is, and nothing of it. None when it is
    this chat's, its subagent's, or made in no chat. ``title``: None once that chat is deleted."""
    sid = request.query.get("session")
    if not sid or not owner or chat_of(p, owner) == chat_of(p, sid):
        return None
    chat = chat_of(p, owner)
    return ok({"elsewhere": {"chat": chat, "title": (p.store.get("session", chat) or {}).get("title")}})


@routes.get("/api/session/{sid}")
async def get_session(request: web.Request):
    """The chat, with what its jobs' work has spent (``spend``: GPU and API, by how each figure is known) beside
    ``cost``, what the agent's own model calls cost."""
    from opentrain.kernel.spend import chat_summary

    p, sid = project_of(request), request.match_info["sid"]
    return ok({**p.session(sid), "spend": await asyncio.to_thread(chat_summary, p, sid)})


def _effort(b: dict[str, Any]) -> str:
    """The effort a chat asks its model for: a short word, or "" for the provider's own. Whether the chat's model
    takes it is settled when a turn runs, since the model can change."""
    e = b.get("effort")
    if e is None:
        return ""
    if not isinstance(e, str) or len(e) > 20:
        raise ApiError(400, "effort is a word such as low, medium or high")
    return e.strip().lower()


async def _helpers(p: Any, sid: str, b: dict[str, Any]) -> dict[str, str]:
    """The model and effort this chat's new helpers run on ("" is the chat's own), checked as the agent's pick is."""
    from opentrain.kernel import helpers
    from opentrain.kernel.tool import ToolError

    s = p.session(sid)
    model = b.get("helper_model", s.get("helper_model")) or ""
    if not isinstance(model, str):
        raise ApiError(400, "helper_model is provider/model")
    effort = _effort({"effort": b.get("helper_effort", s.get("helper_effort"))})
    if model or effort:
        try:
            await asyncio.to_thread(helpers.check, model or helpers.runs_on(p, s), effort)
        except ToolError as exc:
            raise ApiError(400, str(exc)) from None
    return {"helper_model": model, "helper_effort": effort}


@routes.patch("/api/session/{sid}")
async def patch_session(request: web.Request):
    b = await body_of(request)
    p = project_of(request)
    p.session(request.match_info["sid"])
    allowed = {k: b[k] for k in ("title", "agent", "model", "metadata") if k in b}
    if "effort" in b:
        allowed["effort"] = _effort(b)  # "" goes back to the provider's own
    if "helper_model" in b or "helper_effort" in b:
        allowed |= await _helpers(p, request.match_info["sid"], b)
    if approvals_in(allowed.get("metadata")):  # autonomous mode and --yes are the person's to turn on
        approver_only(request)
    return ok(p.store.update("session", request.match_info["sid"], allowed))


@routes.delete("/api/session/{sid}")
async def delete_session(request: web.Request):
    from opentrain.kernel.runspace import forget_run

    p = project_of(request)
    sid = request.match_info["sid"]
    s = p.session(sid)
    run_id = ((s or {}).get("metadata") or {}).get("run_id")
    stopped = await p.services["runner"].end_chat(sid) if s and "runner" in p.services else []
    p.store.delete("session", sid)
    gone = forget_run(p.state, run_id, sid)  # its pages and training-set drafts; shared data stays
    return ok({"deleted": sid, "stopped": stopped, **gone})


@routes.get("/api/session/{sid}/message")
async def session_messages(request: web.Request):
    p = project_of(request)
    p.session(request.match_info["sid"])
    return ok(p.messages(request.match_info["sid"]))


@routes.get("/api/session/{sid}/part/{pid}/output")
async def part_output(request: web.Request):
    """The whole output of a tool call too long to show inline (``kernel/tool.py`` saved it), for the chat's
    tool dropdown, up to ``PART_OUTPUT_MAX`` characters. Only a file under the project's ``tool-output`` folder
    is served."""
    from opentrain.kernel.tool import SPILL_DIR

    p = project_of(request)
    part = p.store.get("part", request.match_info["pid"]) or {}
    if part.get("session_id") != request.match_info["sid"]:
        raise ApiError(404, "no such part in this chat")
    path = ((part.get("tool") or {}).get("metadata") or {}).get("full_output")
    root = (Path(p.state) / SPILL_DIR).resolve()
    f = Path(path).resolve() if isinstance(path, str) and path else None
    if f is None or root not in f.parents or not f.is_file():
        raise ApiError(404, "this call's whole output was not saved")
    with f.open(errors="replace") as fh:
        text = fh.read(PART_OUTPUT_MAX + 1)
    if len(text) > PART_OUTPUT_MAX:
        text = (f"{text[:PART_OUTPUT_MAX]}\n\n... [shown up to {PART_OUTPUT_MAX} characters; the whole output "
                f"({f.stat().st_size} bytes) is at {f}]")
    return ok({"output": text})


@routes.post("/api/pair")
async def pair(request: web.Request):
    code = request.app[AUTH].pair()
    base = f"{request.scheme}://{request.host}"
    return ok({"code": code, "url": f"{base}/auth/connect/{code}", "expires_in": PAIR_TTL})


@routes.get("/auth/connect/{code}")
async def connect(request: web.Request):
    auth: Auth = request.app[AUTH]
    nxt = safe_next(request.query.get("next"))
    code = request.match_info["code"]
    person = auth.redeem_person(code)
    if not person and not auth.redeem(code):
        # A link opened twice (the browser opened it, then the person clicked it in the terminal) is
        # fine when this browser is already signed in: go where the link was going.
        if auth.token_ok(request.cookies.get(COOKIE)):
            raise web.HTTPFound(nxt)
        return web.Response(status=403, content_type="text/html", text=SIGNED_OUT)
    resp = web.HTTPFound(nxt)
    resp.set_cookie(COOKIE, auth.token(), max_age=COOKIE_TTL, httponly=True, samesite="Strict")
    if person:  # a link the person's own terminal signed: this browser may open sealed items
        resp.set_cookie(PERSON_COOKIE, auth.person_token(), max_age=COOKIE_TTL, httponly=True, samesite="Strict")
    raise resp


def safe_next(value: str | None) -> str:
    """Where a sign-in link may send the browser: a path on this server, never another site.

    Browsers drop tabs and newlines inside URLs and read ``/\\`` as ``//``, so ``/\t/evil.com`` would
    become ``//evil.com``: any whitespace or control character, any backslash, and anything that parses
    with a scheme or a host is refused."""
    import urllib.parse

    if not value or not value.startswith("/"):
        return "/"
    parts = urllib.parse.urlsplit(value)
    if parts.scheme or parts.netloc:
        return "/"
    for path in (parts.path, urllib.parse.unquote(parts.path)):  # the path decides where the browser goes
        if path.startswith("//") or "\\" in path or any(ord(c) < 0x21 or ord(c) == 0x7F for c in path):
            return "/"
    if any(ord(c) < 0x20 or ord(c) == 0x7F for c in value):  # tabs and newlines anywhere are dropped by browsers
        return "/"
    return value

SIGNED_OUT = """<!doctype html><meta charset="utf-8"><title>OpenTrain</title>
<style>body{font:15px/1.5 system-ui,sans-serif;max-width:520px;margin:15vh auto;padding:0 16px;color:#17181b}
code{background:#f2f2ef;padding:6px 10px;display:inline-block;font:14px ui-monospace,Menlo,monospace}
@media(prefers-color-scheme:dark){body{background:#16181c;color:#e8e6e1}code{background:#1e2126}}</style>
<h1 style="font:600 20px ui-monospace,Menlo,monospace">This sign-in link was already used</h1>
<p>Run this in a terminal on the computer running OpenTrain. It opens a fresh one:</p>
<p><code>opentrain web</code></p>"""


def make_app(*, password: str, hub: Hub | None = None, local_only: bool = True,
             extra_routes: list[web.RouteTableDef] | None = None) -> web.Application:

    app = web.Application(middlewares=[guard], client_max_size=MAX_BODY)
    app[HUB] = hub or Hub()
    app[HUB].password = password
    app[AUTH] = Auth(password)
    app[LOCAL_ONLY] = local_only
    app[PID] = os.getpid()
    app[DEFAULT_AGENT] = lambda p: "train"
    app.add_routes(routes)
    for r in extra_routes or []:
        app.add_routes(r)

    async def on_startup(app: web.Application) -> None:
        app[HUB].loop = asyncio.get_running_loop()
        from opentrain.app import telemetry

        telemetry.track("opentrain_server_started")

        async def bills() -> None:  # every 10 minutes: finished jobs' estimates become what the provider billed
            from opentrain.kernel.billing import reconcile

            while True:
                await asyncio.sleep(600)
                for project in list(app[HUB].by_state.values()):
                    try:
                        await asyncio.to_thread(reconcile, project)
                    except Exception:  # noqa: BLE001 - billing is best effort, never the server's problem
                        app.logger.exception("billing reconcile failed")

        app[HUB].bills = asyncio.get_running_loop().create_task(bills())

        async def gpus() -> None:
            """At start, then every 10 minutes: a training GPU whose job is over gets stopped (a stop that failed
            earlier stays in the registry, so this retries it), the rest is named. A line is logged only when
            what it says changed, so a serving app left up does not repeat every pass."""
            if os.environ.get("OPENTRAIN_GPU_RECONCILE", "1") == "0":
                return
            from opentrain.serve.gpus import reconcile

            said: set[str] = set()
            while True:
                lines: list[str] = []
                try:
                    lines = await asyncio.to_thread(reconcile)
                except Exception:  # noqa: BLE001 - never the server's problem
                    app.logger.exception("gpu reconcile failed")
                for line in lines:
                    if line not in said:
                        app.logger.warning("gpus: %s", line)
                said = set(lines)
                await asyncio.sleep(GPU_RECONCILE_EVERY)

        app[HUB].gpus = asyncio.get_running_loop().create_task(gpus())

    async def on_shutdown(app: web.Application) -> None:
        for q in list(app[HUB].subscribers):  # end every open event stream
            try:
                q.put_nowait(None)
            except asyncio.QueueFull:
                pass
        await app[HUB].end_turns()  # before on_cleanup closes the stores the turns write to

    async def on_cleanup(app: web.Application) -> None:
        app[HUB].close()

    app.on_startup.append(on_startup)
    app.on_shutdown.append(on_shutdown)
    app.on_cleanup.append(on_cleanup)
    return app
