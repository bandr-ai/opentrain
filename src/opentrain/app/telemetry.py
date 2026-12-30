"""Anonymous usage telemetry, sent to PostHog. Stdlib only.

What is sent, and nothing else (``EVENTS`` is the allowlist; a field not listed there, or a value
that is not one of its allowed values, is dropped before anything leaves the machine):

- ``opentrain_first_run``: whether an NVIDIA GPU is present, how OpenTrain was installed and whether the package
  came from PyPI, git or this machine.
- ``opentrain_command``: the verb, the names of the flags given (never their values), exit, duration.
- ``opentrain_server_started``.
- ``opentrain_turn_finished``: provider kind, agent, how the turn ended, and in ranges its steps, tool calls,
  failed tool calls, tokens, cost, duration, retries and compactions.
- ``opentrain_tool_used``: which of OpenTrain's own tools (others are ``mcp`` or ``other``), ok or error, duration.
- ``opentrain_permission_answered`` / ``_proposal_answered`` / ``_question_answered``: the reply, how long the
  person took, the action or stage asked about.
- ``opentrain_job_started`` / ``opentrain_job_finished``: job kind, trainer backend, state, duration, cost and
  an eval's pass rate in ranges, the error's class name.
- ``opentrain_trainfile_created``; ``opentrain_setting_changed``: which setting, and its value only for the
  trainer, runtime, goal kind and a base model from OpenTrain's public catalog.
- ``opentrain_engine_model_chosen`` (provider; the model only if in the built-in list); ``opentrain_version_switched``.
- ``opentrain_page_viewed`` and ``opentrain_ui_click``: which page, and a control's label only when it is text
  of the web app itself.
- ``opentrain_error``: where, the exception's class name, OpenTrain's own frames (module:function).

Turn, tool, job, decision and page events carry ``chat``: a hash of the chat id with the id below, so
one chat's events can be followed without its id leaving the machine.

Every event also carries the version, Python version, OS, CPU family, whether it runs in a container, and
``origin``: ``person``, or ``automated`` for a container, a throwaway state folder or a run that says so with
``OPENTRAIN_CAPTURE_ORIGIN`` (the rule session capture uses). ``origin_reason`` says which, in one of
``ORIGIN_REASONS``. To count users: an id with at least one ``person`` event is a user, whatever else it sent (a
developer who also runs benchmarks has both), and ids seen only in a ``container`` are looked at apart. The id
is one per machine and OS user: a one-way hash of the machine's own id, so a fresh config folder does not look
like a new user. In a container, or where the machine has no id to read, it is a random UUID. It is kept in
``~/.config/opentrain/telemetry.json``. PostHog keeps a profile for that id (for retention) and
derives location from the connection; the project discards the IP itself. Never sent:
prompts, code, traces, paths, project or repo names, dataset contents, error messages, model
outputs, keys, environment values, hostnames.

Off with any of: ``opentrain telemetry off``, ``OPENTRAIN_TELEMETRY=0``, ``DO_NOT_TRACK=1``,
``"telemetry": false`` in the global ``opentrain.jsonc``. Always off in CI and under pytest.
``OPENTRAIN_TELEMETRY_DEBUG=1`` prints each event to stderr instead of sending it.
"""

from __future__ import annotations

import atexit
import json
import os
import platform
import re
import shutil
import sys
import threading
import time
import urllib.request
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from opentrain import __version__, install

HOST = "https://us.i.posthog.com"
KEY = "phc_CvhAGavirL5hbBfgmGzacMUV7v8w4gHpi749P7KJ4XnG"
"""The PostHog project's public write key: it can only send events, never read them."""
SCHEMA = 1
TIMEOUT = 2.0
FLUSH_EVERY = 15.0
MAX_QUEUE = 500

# ---------------------------------------------------------------------- the allowlist

VERBS = frozenset({"run", "serve", "web", "mcp", "login", "traces", "report", "pair", "stop", "restart", "export",
                   "model", "telemetry", "gpus", "frameworks", "evals", "migrate", "capture", "none"})
"""The CLI's commands (``app.commands.top.parser``; a test keeps them in step)."""
PROVIDERS = frozenset({"anthropic", "claude-code", "codex", "cursor", "antigravity", "openai", "openrouter", "together", "groq",
                       "fireworks", "ollama", "lmstudio", "vllm", "scripted", "custom"})
AGENTS = frozenset({p.stem for p in (Path(__file__).parent.parent / "agents").glob("*.md")}
                   | {"outside", "system", "other"})
"""OpenTrain's own agents (``agents/*.md``), Claude Code through ``opentrain mcp`` (outside), and the harness."""
FINISH = frozenset({"stop", "error", "interrupted", "length", "other"})
JOB_KINDS = frozenset({"train", "check", "command", "eval", "score", "generate", "import", "label", "ladder", "lint", "mine", "prove",
                       "rewrite", "sample", "subagent", "teach", "other"})
"""Every kind a job is started as (``jobs.start_local``; a test keeps them in step)."""
BACKENDS = frozenset({"tinker", "river", "modal", "runpod", "local", "fireworks", "fake", "other", "none"})
JOB_STATES = frozenset({"succeeded", "failed", "cancelled", "other"})
OUTCOMES = frozenset({"ok", "error", "interrupted"})
INSTALLS = frozenset({"uvx", "uv", "pip", "source"})
PACKAGES = frozenset({"pypi", "git", "local"})
WHERE = frozenset({"cli", "server", "job", "turn"})
STAGES = ("goal", "data", "grade", "baseline", "train", "prove", "ship")
PAGES = frozenset({"home", "chat", "artifacts", "grid", "evals", "eval", "models", "jobs", "settings", "board",
                   *(f"stage_{s}" for s in STAGES), "other"})
_WEB_PAGES = {"": "home", "c": "chat", "a": "artifacts", "grid": "grid", "evals": "evals", "models": "models",
              "jobs": "jobs", "settings": "settings"}
DURATIONS = frozenset({"<1s", "1-10s", "10-60s", "1-10m", "10-60m", "1-6h", "6h+"})
DOLLARS = frozenset({"0", "<1", "1-10", "10-100", "100+"})
COUNTS = frozenset({"0", "1", "2-9", "10-99", "100-999", "1000+"})
CLASS_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")
FLAG = re.compile(r"--?[a-z][a-z0-9-]{0,31}")
FRAME = re.compile(r"opentrain(\.[a-z_][a-z0-9_]*){0,4}:[A-Za-z_][A-Za-z0-9_]{0,63}")

CHAT = re.compile(r"[0-9a-f]{16}")
ACTION = re.compile(r"[a-z][a-z0-9_.-]{0,31}")
TOOL = re.compile(r"[a-z][a-z0-9_]{0,47}|mcp|other")
TOKENS = frozenset({"0", "<1k", "1k-10k", "10k-100k", "100k-1M", "1M+"})
PERCENT = frozenset({"0-20%", "20-40%", "40-60%", "60-80%", "80-100%"})
PERMISSION_REPLIES = frozenset({"once", "always", "reject", "cancelled", "other"})
PROPOSAL_REPLIES = frozenset({"approved", "changed", "skipped", "answered", "superseded", "cancelled", "other"})
QUESTION_REPLIES = frozenset({"answered", "defaulted", "rejected", "cancelled", "other"})
TOOL_STATES = frozenset({"ok", "error"})
SETTINGS = frozenset({"goal", "promote", "runtime", "trainer", "base model", "data", "watch", "serve",
                      "heldout", "eval cap", "provider"})
RUNTIMES = frozenset({"claude", "codex", "direct"})
GOAL_KINDS = frozenset({"speed", "fix", "cost", "custom"})
ORIGIN_REASONS = frozenset({"default", "container", "temporary-state", "declared"})
"""Why a run counts as a person's or automated. ``declared``: ``OPENTRAIN_CAPTURE_ORIGIN`` is set, whatever it says."""
TAGS = frozenset({"button", "a", "input", "select", "summary", "label", "div", "span", "other"})

EVENTS: dict[str, dict[str, Any]] = {
    "opentrain_first_run": {"gpu": bool, "install": INSTALLS, "package": PACKAGES},
    "opentrain_command": {"verb": VERBS, "flags": FLAG, "exit_code": int, "duration": DURATIONS, "outcome": OUTCOMES},
    "opentrain_server_started": {},
    # what the agent did: one event per turn, one per tool call
    "opentrain_turn_finished": {"chat": CHAT, "provider": PROVIDERS, "agent": AGENTS, "finish": FINISH,
                                "steps": COUNTS, "tools": COUNTS, "tool_errors": COUNTS, "tokens": TOKENS,
                                "cost": DOLLARS, "duration": DURATIONS, "retries": COUNTS, "compactions": COUNTS},
    "opentrain_tool_used": {"chat": CHAT, "tool": TOOL, "state": TOOL_STATES, "duration": DURATIONS},
    # what the person decided when the agent asked
    "opentrain_permission_answered": {"chat": CHAT, "action": ACTION, "reply": PERMISSION_REPLIES,
                                      "wait": DURATIONS},
    "opentrain_proposal_answered": {"chat": CHAT, "stage": PAGES, "reply": PROPOSAL_REPLIES, "cost": DOLLARS,
                                    "wait": DURATIONS},
    "opentrain_question_answered": {"chat": CHAT, "reply": QUESTION_REPLIES, "free_text": bool, "questions": COUNTS,
                                    "wait": DURATIONS},
    # jobs and their outcomes
    "opentrain_job_started": {"chat": CHAT, "kind": JOB_KINDS, "backend": BACKENDS},
    "opentrain_job_finished": {"chat": CHAT, "kind": JOB_KINDS, "backend": BACKENDS, "state": JOB_STATES,
                               "duration": DURATIONS, "cost": DOLLARS, "error_type": CLASS_NAME, "pass_rate": PERCENT},
    "opentrain_trainfile_created": {},
    "opentrain_setting_changed": {"setting": SETTINGS, "trainer": BACKENDS, "runtime": RUNTIMES, "goal": GOAL_KINDS,
                                  "base_model": "catalog"},
    "opentrain_engine_model_chosen": {"provider": PROVIDERS, "model": "engine"},
    "opentrain_version_switched": {"why": ACTION},
    # the web app
    "opentrain_page_viewed": {"page": PAGES, "chat": CHAT},
    "opentrain_ui_click": {"page": PAGES, "control": "ui", "tag": TAGS},
    "opentrain_error": {"where": WHERE, "error_type": CLASS_NAME, "frames": FRAME},
}


def _clean_value(rule: Any, value: Any) -> Any:
    """The value if ``rule`` allows it, else None. Lists are allowed only for pattern rules."""
    if isinstance(value, (list, tuple)):
        if not isinstance(rule, re.Pattern):
            return None
        kept = [v for v in value if isinstance(v, str) and rule.fullmatch(v)]
        return sorted(set(kept))[:24] if kept else None
    if rule is bool:
        return value if isinstance(value, bool) else None
    if rule is int:
        return max(-1, min(int(value), 255)) if isinstance(value, int) and not isinstance(value, bool) else None
    if isinstance(rule, frozenset):
        return value if isinstance(value, str) and value in rule else None
    if isinstance(rule, re.Pattern):
        return value if isinstance(value, str) and rule.fullmatch(value) else None
    if isinstance(rule, str):  # a named check against a list OpenTrain ships
        return value if isinstance(value, str) and NAMED_CHECKS[rule](value) else None
    return None


def clean(event: str, props: dict[str, Any]) -> dict[str, Any] | None:
    """Only the allowed fields of a known event, or None for an unknown event."""
    rules = EVENTS.get(event)
    if rules is None:
        return None
    out = {}
    for key, rule in rules.items():
        if key in props:
            v = _clean_value(rule, props[key])
            if v is not None:
                out[key] = v
    return out


# ---------------------------------------------------------------------- buckets


def duration(seconds: float | None) -> str | None:
    if seconds is None or seconds < 0:
        return None
    for limit, name in ((1, "<1s"), (10, "1-10s"), (60, "10-60s"), (600, "1-10m"), (3600, "10-60m"),
                        (6 * 3600, "1-6h")):
        if seconds < limit:
            return name
    return "6h+"


def dollars(usd: float | None) -> str | None:
    if not isinstance(usd, (int, float)) or usd < 0:
        return None
    if usd == 0:
        return "0"
    for limit, name in ((1, "<1"), (10, "1-10"), (100, "10-100")):
        if usd < limit:
            return name
    return "100+"


def count(n: int) -> str:
    n = max(0, int(n))
    if n <= 1:
        return str(n)
    for limit, name in ((10, "2-9"), (100, "10-99"), (1000, "100-999")):
        if n < limit:
            return name
    return "1000+"


def error_type(error: Any) -> str | None:
    """``"ValueError: secret path"`` -> ``"ValueError"``; an exception -> its class name."""
    if isinstance(error, BaseException):
        name = type(error).__name__
    elif isinstance(error, str):
        name = error.split(":", 1)[0].strip()
    else:
        return None
    return name if CLASS_NAME.fullmatch(name) else None


def frames(exc: BaseException) -> list[str]:
    """OpenTrain's own frames, innermost last, as ``module:function``. Nothing else of the traceback."""
    out = []
    tb = exc.__traceback__
    while tb is not None:
        mod = tb.tb_frame.f_globals.get("__name__", "")
        if isinstance(mod, str) and (mod == "opentrain" or mod.startswith("opentrain.")):
            out.append(f"{mod}:{tb.tb_frame.f_code.co_name}")
        tb = tb.tb_next
    return out[-8:]


def tokens(n: Any) -> str | None:
    if not isinstance(n, (int, float)) or n < 0:
        return None
    if n == 0:
        return "0"
    for limit, name in ((1e3, "<1k"), (1e4, "1k-10k"), (1e5, "10k-100k"), (1e6, "100k-1M")):
        if n < limit:
            return name
    return "1M+"


def percent(x: Any) -> str | None:
    if not isinstance(x, (int, float)) or isinstance(x, bool) or not 0 <= x <= 1:
        return None
    return ("0-20%", "20-40%", "40-60%", "60-80%", "80-100%")[min(int(x * 5), 4)]


def _in_catalog(model_id: str) -> bool:
    """A base model OpenTrain lists publicly (a private fine-tune's name never matches)."""
    from opentrain.recipes.models import BY_ID

    return model_id in BY_ID


def _engine_model(model_id: str) -> bool:
    from opentrain.kernel.engines import CATALOGUE

    return any(m.id == model_id for m in CATALOGUE)


_ui_text: str | None = None


def _ui_label(label: str) -> bool:
    """A control's label counts only if it is a literal in the web app OpenTrain ships, so a chat title,
    file name or anything else a person typed can never pass."""
    global _ui_text
    if not 0 < len(label) <= 60:
        return False
    if _ui_text is None:
        app = Path(__file__).resolve().parents[1] / "web" / "app" / "assets"
        try:
            _ui_text = "".join(f.read_text(errors="ignore") for f in app.glob("index-*.js"))
        except OSError:
            _ui_text = ""
    return json.dumps(label, ensure_ascii=False) in _ui_text


NAMED_CHECKS = {"catalog": _in_catalog, "engine": _engine_model, "ui": _ui_label}


def chat_ref(session_id: Any) -> str | None:
    """A stable stand-in for a chat: the same chat gets the same value, which cannot be turned back into its id."""
    if not isinstance(session_id, str) or not session_id:
        return None
    import hashlib

    anon, _ = install_id()
    return hashlib.sha256(f"{anon}:{session_id}".encode()).hexdigest()[:16]


# ---------------------------------------------------------------------- on or off


def state_path() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME", "").strip() or str(Path.home() / ".config")
    return Path(base) / "opentrain" / "telemetry.json"


def _read_state() -> dict[str, Any]:
    try:
        data = json.loads(state_path().read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_state(data: dict[str, Any]) -> None:
    path = state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(tmp, path)


def _change_state(change: Callable[[dict[str, Any]], None]) -> None:
    """Read, change and write the settings as one step, so another process's change (turning it off) is never undone."""
    path = state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = None
    try:
        import fcntl

        lock = open(path.with_suffix(".lock"), "w")  # noqa: SIM115 - held until the write is done
        fcntl.flock(lock, fcntl.LOCK_EX)
    except (ImportError, OSError):  # no locks here (Windows, some network homes): the change still has to be saved
        pass
    try:
        data = _read_state()
        before = dict(data)
        change(data)
        if data != before:
            _write_state(data)
    finally:
        if lock is not None:
            lock.close()


_FALSY = {"0", "false", "off", "no"}


def _under_tests() -> bool:
    return bool(os.environ.get("PYTEST_CURRENT_TEST")) or "pytest" in sys.modules


def why_off() -> str | None:
    """Why telemetry is off, or None when it is on."""
    if not KEY.startswith("phc_"):
        return "no project key"
    v = os.environ.get("OPENTRAIN_TELEMETRY")
    if v is not None and v.strip().lower() in _FALSY:
        return "OPENTRAIN_TELEMETRY"
    if os.environ.get("DO_NOT_TRACK", "").strip().lower() not in ("", *_FALSY):
        return "DO_NOT_TRACK"
    ci = os.environ.get("CI")
    if ci is not None and ci.strip().lower() not in ("", *_FALSY):
        return "CI"
    if _under_tests():
        return "tests"
    if _read_state().get("enabled") is False:
        return "turned off"
    try:
        from opentrain.kernel.config import load_global

        if load_global().get("telemetry") is False:
            return "opentrain.jsonc"
    except Exception:  # noqa: BLE001 - a config that does not parse is reported elsewhere
        pass
    return None


_gate: tuple[float, str | None] | None = None


def enabled() -> bool:
    """On or off, re-read at most once a minute so `opentrain telemetry off` reaches a running server."""
    global _gate
    now = time.monotonic()
    if _gate is None or now - _gate[0] > 60:
        _gate = (now, why_off())
    return _gate[1] is None


def set_enabled(on: bool) -> None:
    global _gate
    _change_state(lambda data: data.update(enabled=on))
    _gate = None


def status() -> dict[str, Any]:
    global _gate
    _gate = None
    reason = why_off()
    return {"enabled": reason is None, "reason": reason or "on", "file": str(state_path())}


_ids: dict[Path, tuple[str, bool]] = {}
"""Per settings file, this process's answer: an id that could not be saved still stays the same."""


def _machine_id() -> str | None:
    """An id every OpenTrain on this machine and OS user works out alike, whatever its config folder. None in a
    container, where the image's own machine id would be shared by everyone who runs that image."""
    from opentrain.app import trace_capture

    raw = None if trace_capture.in_container() else trace_capture.machine_id("telemetry")
    return str(uuid.UUID(raw)) if raw else None


def install_id() -> tuple[str, bool]:
    """(this machine's id, whether this process was the first to need one here).

    The machine's id where it has one, else a random one. An install that already had a random id moves to the
    machine's, and keeps the old one as ``previous_id`` until PostHog has been told that they are the same."""
    path = state_path()
    if path in _ids:
        return _ids[path]
    machine = None if _read_state().get("machine") else _machine_id()  # may take a while: before the lock
    got: dict[str, Any] = {}

    def settle(data: dict[str, Any]) -> None:
        saved = data.get("anonymous_id")
        saved = saved if isinstance(saved, str) and saved else None
        anon = saved if saved and (data.get("machine") or not machine) else machine or str(uuid.uuid4())
        got.update(id=anon, new=saved is None)
        if anon != saved:
            data.update(anonymous_id=anon, machine=machine is not None)
            if saved:
                data["previous_id"] = saved

    if not enabled():  # nothing is sent, so nothing is saved or remembered
        settle(_read_state())
        return got["id"], got["new"]
    try:
        _change_state(settle)
    except OSError:  # a folder that cannot be written
        if not got:
            settle(_read_state())
    _ids[path] = (got["id"], got["new"])
    return _ids[path]


def _os() -> str:
    return {"darwin": "darwin", "win32": "windows", "cygwin": "windows"}.get(
        sys.platform, "linux" if sys.platform.startswith("linux") else "other")


def _arch() -> str:
    m = platform.machine().lower()
    return {"x86_64": "x86_64", "amd64": "x86_64", "arm64": "arm64", "aarch64": "arm64"}.get(m, "other")


def common() -> dict[str, Any]:
    from opentrain.app.trace_capture import in_container, origin

    kind, why = origin()
    if os.environ.get("OPENTRAIN_CAPTURE_ORIGIN", "").strip():
        why = "declared"  # the person's own text stays here, also when it is one of the words above
    return {"app": "opentrain", "version": __version__, "python": ".".join(platform.python_version_tuple()[:2]),
            "os": _os(), "arch": _arch(), "container": in_container(), "origin": kind,
            "origin_reason": why, "schema": SCHEMA,
            "$process_person_profile": True, "$lib": "opentrain"}


# ---------------------------------------------------------------------- sending

_lock = threading.Lock()
_queue: list[dict[str, Any]] = []
_wake = threading.Event()
_thread: threading.Thread | None = None
_first_checked = False


def track(event: str, **props: Any) -> None:
    """Queue one event. Never raises, never blocks on the network."""
    try:
        if not enabled():
            return
        body = clean(event, props)
        if body is None:
            return
        _first_run()
        _enqueue(event, body)
    except Exception:  # noqa: BLE001 - telemetry never breaks OpenTrain
        pass


def _first_run() -> None:
    global _first_checked
    if _first_checked:
        return
    _first_checked = True
    anon, new = install_id()
    previous = _read_state().get("previous_id")
    if previous and previous != anon:
        _enqueue("$create_alias", {"alias": previous})  # PostHog moves the old id's history under this one
    if new:
        _enqueue("opentrain_first_run", clean("opentrain_first_run", {
            "gpu": shutil.which("nvidia-smi") is not None, "install": install.method(),
            "package": install.origin()}) or {})


def _enqueue(event: str, body: dict[str, Any]) -> None:
    anon, _ = install_id()
    rec = {"event": event, "distinct_id": anon, "uuid": str(uuid.uuid4()),
           "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "properties": {**common(), **body}}
    if os.environ.get("OPENTRAIN_TELEMETRY_DEBUG", "").strip().lower() not in ("", *_FALSY):
        print(f"[telemetry] {json.dumps(rec)}", file=sys.stderr, flush=True)
        return
    with _lock:
        if len(_queue) < MAX_QUEUE:
            _queue.append(rec)
    _start()


def _start() -> None:
    global _thread
    with _lock:
        if _thread is not None and _thread.is_alive():
            return
        _thread = threading.Thread(target=_loop, name="opentrain telemetry", daemon=True)
        _thread.start()
    atexit.register(flush)


def _loop() -> None:
    while True:
        _wake.wait(FLUSH_EVERY)
        _wake.clear()
        flush()


def flush() -> None:
    with _lock:
        batch = _queue[:]
        _queue.clear()
    if not batch:
        return
    try:
        post({"api_key": KEY, "batch": batch})
        if any(e["event"] == "$create_alias" for e in batch):
            _change_state(lambda data: data.pop("previous_id", None))
    except Exception:  # noqa: BLE001 - offline or refused: the events are dropped, the alias is sent next time
        pass


def post(payload: dict[str, Any]) -> None:
    req = urllib.request.Request(f"{HOST}/batch/", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:  # noqa: S310 - fixed https host
        r.read()


def exception(where: str, exc: BaseException) -> None:
    track("opentrain_error", where=where, error_type=error_type(exc), frames=frames(exc))


def web_page(page: Any, arg: Any = None) -> str:
    """The web app's hash route (``#/s/train``, ``#/c/<sid>``) as a page name; ids are never kept."""
    if page == "s":
        return f"stage_{arg}" if arg in STAGES else "board"
    if page == "evals" and arg:
        return "eval"
    return _WEB_PAGES.get(page, "other") if isinstance(page, str) else "other"


# ---------------------------------------------------------------------- the event bus


def _agent(name: Any) -> str:
    return name if name in AGENTS else "other"


def _provider(ref: Any) -> str:
    p = ref.partition("/")[0] if isinstance(ref, str) else ""
    return p if p in PROVIDERS else "custom"


class Watcher:
    """Turns a project's store events into telemetry. Holds only ids, names and counts while a turn, tool call,
    job or question is open; nothing from the events' content is kept or sent."""

    def __init__(self, tools: Any = ()) -> None:
        self.builtin = frozenset(tools)
        self.steps: dict[str, tuple[str, str, str]] = {}  # message id -> (session, provider, agent)
        self.turns: dict[str, dict[str, Any]] = {}  # session id -> what this turn did so far
        self.calls: dict[str, tuple[str, str, float]] = {}  # part id -> (session, tool, started)
        self.jobs: dict[str, tuple[str | None, str, str, float]] = {}
        self.asks: dict[str, tuple[str, str | None, dict[str, Any], float]] = {}  # id -> (kind, session, facts, at)

    def _tool(self, name: Any) -> str:
        if not isinstance(name, str):
            return "other"
        if name in self.builtin:
            return name
        return "mcp" if "_" in name else "other"

    def _turn(self, sid: str) -> dict[str, Any]:
        if len(self.turns) > 200:
            self.turns.clear()
        return self.turns.setdefault(sid, {"started": time.time(), "steps": 0, "tools": 0, "tool_errors": 0,
                                           "tokens": 0, "cost": 0.0, "retries": 0, "compactions": 0,
                                           "finish": None, "provider": "custom", "agent": "other"})

    def __call__(self, ev: dict[str, Any]) -> None:
        t, d = ev.get("type"), ev.get("data") or {}
        sid = d.get("session_id")
        if t == "message.created" and d.get("role") == "assistant" and d.get("model") and sid:
            if len(self.steps) > 2000:
                self.steps.clear()
            turn = self._turn(sid)
            turn.update(provider=_provider(d.get("model")), agent=_agent(d.get("agent")))
            turn["steps"] += 1
            self.steps[d.get("id")] = (sid, turn["provider"], turn["agent"])
        elif t == "message.updated" and d.get("id") in self.steps:
            turn = self.turns.get(self.steps[d["id"]][0])
            if turn is not None:
                tok = d.get("tokens") or {}
                turn["tokens"] += sum(v for k, v in tok.items() if k in ("input", "output") and isinstance(v, int))
                if isinstance(d.get("cost"), (int, float)):
                    turn["cost"] += d["cost"]
                if d.get("finish") and d["finish"] != "tool_calls":
                    turn["finish"] = d["finish"]
        elif t == "session.status" and sid in self.turns:
            status, turn = d.get("status"), self.turns[sid]
            if status == "retry":
                turn["retries"] += 1
            elif status == "compacting":
                turn["compactions"] += 1
            elif status == "idle":
                self.turns.pop(sid)
                finish = turn["finish"] or "other"
                track("opentrain_turn_finished", chat=chat_ref(sid), provider=turn["provider"], agent=turn["agent"],
                      finish=finish if finish in FINISH else "other", steps=count(turn["steps"]),
                      tools=count(turn["tools"]), tool_errors=count(turn["tool_errors"]),
                      tokens=tokens(turn["tokens"]), cost=dollars(turn["cost"]),
                      duration=duration(time.time() - turn["started"]), retries=count(turn["retries"]),
                      compactions=count(turn["compactions"]))
        elif t == "part.created" and d.get("type") == "tool" and sid:
            if len(self.calls) > 2000:
                self.calls.clear()
            self.calls[d.get("id")] = (sid, self._tool((d.get("tool") or {}).get("name")), time.time())
            if sid in self.turns:
                self.turns[sid]["tools"] += 1
        elif t == "part.updated" and d.get("id") in self.calls:
            state = (d.get("tool") or {}).get("state")
            if state in ("completed", "error"):
                csid, tool, started = self.calls.pop(d["id"])
                if state == "error" and csid in self.turns:
                    self.turns[csid]["tool_errors"] += 1
                track("opentrain_tool_used", chat=chat_ref(csid), tool=tool,
                      state="ok" if state == "completed" else "error", duration=duration(time.time() - started))
        elif t == "job.created":
            kind = d.get("kind") if d.get("kind") in JOB_KINDS else "other"
            backend = d.get("backend") if d.get("backend") in BACKENDS else ("other" if d.get("backend") else "none")
            if len(self.jobs) > 1000:
                self.jobs.clear()
            self.jobs[d.get("id")] = (sid, kind, backend, time.time())
            track("opentrain_job_started", chat=chat_ref(sid), kind=kind, backend=backend)
        elif t == "job.updated" and d.get("state") in ("succeeded", "failed", "cancelled") and d.get("id") in self.jobs:
            jsid, kind, backend, started = self.jobs.pop(d["id"])
            result = d.get("result") if isinstance(d.get("result"), dict) else {}
            track("opentrain_job_finished", chat=chat_ref(jsid), kind=kind, backend=backend, state=d["state"],
                  duration=duration(time.time() - started), cost=dollars(d.get("cost_usd")),
                  error_type=error_type(d.get("error")) if d["state"] == "failed" else None,
                  pass_rate=percent(result.get("pass_rate")))
        elif t in ("permission.created", "proposal.created", "question.created"):
            kind = t.split(".")[0]
            facts = {"permission": lambda: {"action": d.get("action")},
                     "proposal": lambda: {"stage": f"stage_{d.get('stage')}" if d.get("stage") in STAGES else "other",
                                          "cost": dollars(d.get("cost_usd"))},
                     "question": lambda: {"questions": count(len(d.get("questions") or []))}}[kind]()
            if len(self.asks) > 1000:
                self.asks.clear()
            self.asks[d.get("id")] = (kind, sid, facts, time.time())
        elif t in ("permission.updated", "proposal.updated", "question.updated") and d.get("id") in self.asks:
            status = d.get("status")
            if status in (None, "pending"):
                return
            kind, asid, facts, at = self.asks.pop(d["id"])
            allowed = {"permission": PERMISSION_REPLIES, "proposal": PROPOSAL_REPLIES,
                       "question": QUESTION_REPLIES}[kind]
            extra = {"free_text": bool(d.get("free_text"))} if kind == "question" else {}
            track(f"opentrain_{kind}_answered", chat=chat_ref(asid), reply=status if status in allowed else "other",
                  wait=duration(time.time() - at), **facts, **extra)
        elif t == "trainfile.created":
            track("opentrain_trainfile_created")
