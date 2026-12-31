"""General tools: shell, read, write, edit, glob, grep, todo, question, skill, subagent, webfetch."""

from __future__ import annotations

import asyncio
import fnmatch
import functools
import logging
import os
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path
from typing import Any

from opentrain.kernel.plan import KINDS as PLAN_KINDS
from opentrain.kernel.proposals import GRANTABLE, propose_tool
from opentrain.kernel.tool import Tool, ToolContext, ToolError, ToolResult, schema
from opentrain.kernel.tools.paths import guard, hidden, rel, resolve, sealed
from opentrain.kernel.tools.research import page_read

MAX_READ_LINES = 2000
MAX_LINE = 2000


# ---------------------------------------------------------------------- shell


async def _shell(ctx: ToolContext, command: str, timeout: float = 120, description: str = "",
                 workdir: str | None = None) -> ToolResult:
    cwd = resolve(ctx.project, workdir) if workdir else ctx.project.directory
    if not cwd.is_dir():
        raise ToolError(f"no such directory: {workdir}")
    if any(f"{d}/{s}" in command for d in (ctx.project.state.name, ".opentrain") for s in ("heldout", "opentrain.db")) \
            or reaches_sealed(ctx.project, command, cwd):
        raise ToolError("held-out tasks and the run record are sealed so scores stay honest; read results with `eval results` "
                        "and `ship history` instead")
    from opentrain.kernel.tools.ops import refused

    if why := refused(command):
        raise ToolError(why)
    from opentrain.kernel.tools.command import paid_launch

    if launch := paid_launch(command):  # billed work runs, but where it is priced, approved and counted
        raise ToolError(f"`{launch}` starts work a provider bills, so nothing in this call ran. Run it with `run "
                        "command` (cost_usd and expected_minutes, or cost_command), so it is a plan step the person "
                        "approved, its spend is counted and it can be stopped; the shell is for free work. Give it "
                        "this whole command as it is: the steps before and after the launch (a cd, an eval) run in "
                        "the same run, in order")
    timeout = max(1.0, min(float(timeout), 3600.0))
    from opentrain.kernel.sandbox import wrap
    from opentrain.kernel.tools.paths import is_opentrain

    # OpenTrain's running code is read-only by the OS sandbox (a write fails with EPERM), never by reading the command
    argv = wrap(["bash", "-lc", "set -o pipefail\n" + command], own_code=is_opentrain(ctx.project))
    proc = await asyncio.create_subprocess_exec(*argv, cwd=str(cwd),
                                                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
                                                stdin=asyncio.subprocess.DEVNULL, start_new_session=True,
                                                env={**os.environ, "OPENTRAIN_AGENT": ctx.agent.name})
    from opentrain.kernel import procs

    # recorded as OpenTrain's own while the call runs: a restart that cuts the call stops it (``procs.sweep``)
    owned = procs.record(ctx.project.state, proc.pid, owner=ctx.session_id, what=f"shell: {command}")
    chunks: list[bytes] = []
    last = 0.0
    timed_out = False

    async def pump() -> None:
        nonlocal last
        assert proc.stdout is not None
        async for line in proc.stdout:
            chunks.append(line)
            now = time.monotonic()
            if now - last > 0.5:
                last = now
                ctx.progress(output=b"".join(chunks)[-4000:].decode(errors="replace"))

    try:
        await asyncio.wait_for(pump(), timeout)
        await proc.wait()
    except TimeoutError:
        timed_out = True
    except asyncio.CancelledError:
        _kill(proc)
        raise
    finally:
        if proc.returncode is None:
            _kill(proc)
            await proc.wait()
        procs.forget(owned)
    out = hide_secrets(b"".join(chunks).decode(errors="replace"))
    if timed_out:
        out += f"\n[timed out after {timeout:.0f}s and was killed]"
    code = proc.returncode
    left = None
    if not timed_out:
        from opentrain.kernel.tools.command import follow_leftovers

        left = follow_leftovers(ctx, proc.pid, command, cwd)
    if left:
        out += (f"\n[this command left processes running in the background; OpenTrain follows them as run {left}: "
                "it shows in Live and Runs, `jobs stop` ends them, and you are told when they finish.]")
    from opentrain.kernel.walls import shell_wall

    # a refused or missing key, or a missing command, in the output of a command that failed is a wall like a
    # tool's: the loop gives the other routes (``walls.shell_wall``). A refused key counts whatever the exit code
    # (a pipe into `tail` can hide it); a warning in the output of a command that exited 0 is not a failure.
    wall = shell_wall(command, out, failed=bool(code or timed_out))
    return ToolResult(out + (f"\n[exit code {code}]" if code else ""), title=description or command[:80],
                      metadata={"exit": code, "timed_out": timed_out, **({"job_id": left} if left else {}),
                                **({"wall": wall} if wall else {})})


def reaches_sealed(project: Any, command: str, cwd: Path) -> bool:
    """Whether the command starts in, or names, a sealed path: an argument that resolves into one, or the
    project's state folder named in a command that also says heldout, opentrain.db or evaluator
    (``cd <state> && cat heldout/...``). A text check only; the sandbox is the wall."""
    import shlex

    states = [Path(s).resolve() for s in (project.state, Path(project.directory) / ".opentrain")]
    mentions = re.search(r"heldout|opentrain\.db|evaluator", command) is not None

    def hits(p: Path) -> bool:
        if sealed(project, p):
            return True
        return mentions and any(p == s or s in p.parents for s in states)

    if hits(cwd):
        return True
    try:
        words = shlex.split(command, comments=True)
    except ValueError:
        words = command.split()
    for word in words:
        for part in re.split(r"[=:;&|<>()]", word):
            if not part or len(part) > 4096 or "\0" in part:
                continue
            p = Path(os.path.expandvars(os.path.expanduser(part)))
            try:
                if hits((p if p.is_absolute() else cwd / p).resolve()):
                    return True
            except (OSError, ValueError, RuntimeError):
                continue
    return False


_SECRET_NAME = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL", re.I)


def hide_secrets(text: str) -> str:
    """``text`` without credentials: the values of this process's secret environment variables (the shell
    inherits them) and anything that looks like a key or token. What the agent reads goes to its model."""
    from opentrain.data.traces.scrub import scrub

    for name, value in os.environ.items():
        if len(value) >= 12 and _SECRET_NAME.search(name) and value in text:
            text = text.replace(value, f"[{name}]")
    return scrub(text)


def _kill(proc: Any) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


# ---------------------------------------------------------------------- files


def _read(ctx: ToolContext, path: str, offset: int = 1, limit: int = MAX_READ_LINES) -> ToolResult:
    p = resolve(ctx.project, path)
    guard(ctx.project, p)
    if p.is_dir():
        entries = sorted(os.listdir(p))
        return ToolResult("\n".join(e + ("/" if (p / e).is_dir() else "") for e in entries[:500]),
                          title=rel(ctx.project, p))
    if not p.exists():
        raise ToolError(f"no such file: {path}")
    data = p.read_bytes()
    from opentrain.kernel import images

    mime = images.sniff(data)
    if mime:  # a picture (one the person attached, a chart, a screenshot): shown to an engine that can see it
        if len(data) > images.MAX_BYTES:
            raise ToolError(f"{path} is an image larger than {images.MAX_BYTES // (1024 * 1024)} MB")
        return ToolResult(images.describe(p, data, mime), title=rel(ctx.project, p),
                          metadata={"image": {"path": str(p), "mime": mime, "bytes": len(data)}})
    if data.startswith(b"%PDF-"):
        raise ToolError(f"{path} is a PDF ({len(data)} bytes): `read` opens text and images, so extract its text "
                        "with bash (`pdftotext`, or Python with pypdf)")
    if b"\0" in data[:8000]:
        raise ToolError(f"{path} is a binary file ({len(data)} bytes)")
    lines = data.decode(errors="replace").splitlines()
    offset = max(1, int(offset))
    chunk = lines[offset - 1: offset - 1 + int(limit)]
    body = hide_secrets("\n".join(f"{i:>6}\t{(ln if len(ln) <= MAX_LINE else ln[:MAX_LINE] + '…')}"
                                  for i, ln in enumerate(chunk, start=offset)))
    more = len(lines) - (offset - 1 + len(chunk))
    if more > 0:
        body += f"\n\n[{more} more lines; read again with offset={offset + len(chunk)}]"
    ctx.project.services.setdefault("read_files", {}).setdefault(ctx.session_id, set()).add(str(p))
    return ToolResult(body or "(empty file)", title=rel(ctx.project, p), metadata={"lines": len(lines)})


def _must_have_read(ctx: ToolContext, p: Path) -> None:
    seen = ctx.project.services.get("read_files", {}).get(ctx.session_id, set())
    if p.exists() and str(p) not in seen:
        raise ToolError(f"read {rel(ctx.project, p)} before changing it")


def _write(ctx: ToolContext, path: str, content: str) -> ToolResult:
    p = resolve(ctx.project, path)
    guard(ctx.project, p, write=True)
    _must_have_read(ctx, p)
    existed = p.exists()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
    ctx.project.services.setdefault("read_files", {}).setdefault(ctx.session_id, set()).add(str(p))
    return ToolResult(f"{'Overwrote' if existed else 'Created'} {rel(ctx.project, p)} ({len(content)} chars)",
                      title=rel(ctx.project, p))


def _edit(ctx: ToolContext, path: str, old: str, new: str, replace_all: bool = False) -> ToolResult:
    p = resolve(ctx.project, path)
    guard(ctx.project, p, write=True)
    if not p.exists():
        raise ToolError(f"no such file: {path}")
    _must_have_read(ctx, p)
    text = p.read_text()
    n = text.count(old)
    if old == new:
        raise ToolError("old and new are the same")
    if n == 0:
        raise ToolError("old text not found; copy it exactly from a fresh read")
    if n > 1 and not replace_all:
        raise ToolError(f"old text occurs {n} times; add surrounding lines or set replace_all")
    p.write_text(text.replace(old, new) if replace_all else text.replace(old, new, 1))
    return ToolResult(f"Edited {rel(ctx.project, p)} ({n if replace_all else 1} replacement)", title=rel(ctx.project, p))


SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", ".opentrain", ".mypy_cache", ".pytest_cache",
             "dist", "build", ".next", "target"}


def _walk(root: Path):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for f in filenames:
            yield Path(dirpath) / f


def _shown(ctx: ToolContext, root: Path):
    """What a search from ``root`` lists: never a sealed file; OpenTrain's own code only when the search starts in
    it (asked for), not when it sits in the project's .venv."""
    from opentrain.kernel.tools.paths import reads_own_source

    if reads_own_source(ctx.project, str(Path(root).resolve())):
        return lambda f: not sealed(ctx.project, Path(f))
    return lambda f: not hidden(ctx.project, Path(f))


def _glob(ctx: ToolContext, pattern: str, path: str | None = None) -> ToolResult:
    root = resolve(ctx.project, path) if path else ctx.project.directory
    guard(ctx.project, root)
    out = []
    shown = _shown(ctx, root)
    for f in _walk(root):
        r = str(f.relative_to(root))
        if (fnmatch.fnmatch(r, pattern) or fnmatch.fnmatch(f.name, pattern)) and shown(f):
            out.append(f)
    out.sort(key=lambda f: f.stat().st_mtime, reverse=True)
    lines = [rel(ctx.project, f) for f in out[:300]]
    return ToolResult("\n".join(lines) + (f"\n[{len(out) - 300} more]" if len(out) > 300 else "") or "no matches",
                      title=pattern, metadata={"count": len(out)})


def _grep(ctx: ToolContext, pattern: str, path: str | None = None, include: str | None = None) -> ToolResult:
    root = resolve(ctx.project, path) if path else ctx.project.directory
    guard(ctx.project, root)
    rg = shutil.which("rg")
    if rg:
        cmd = [rg, "-n", "--no-heading", "--max-columns", "300", "--glob", "!.opentrain", pattern, str(root)]
        if include:
            cmd[1:1] = ["--glob", include]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if r.returncode not in (0, 1):
            raise ToolError(r.stderr.strip() or "grep failed")
        lines = r.stdout.splitlines()
    else:
        try:
            rx = re.compile(pattern)
        except re.error as exc:
            raise ToolError(f"bad pattern: {exc}") from None
        lines = []
        for f in _walk(root):
            if include and not fnmatch.fnmatch(f.name, include):
                continue
            try:
                for i, ln in enumerate(f.read_text(errors="strict").splitlines(), 1):
                    if rx.search(ln):
                        lines.append(f"{f}:{i}:{ln[:300]}")
            except (UnicodeDecodeError, OSError):
                continue
    base = str(ctx.project.directory) + os.sep
    shown = _shown(ctx, root)
    lines = [ln.replace(base, "", 1) for ln in lines if shown(Path(ln.split(":", 1)[0]))]
    return ToolResult("\n".join(lines[:400]) + (f"\n[{len(lines) - 400} more]" if len(lines) > 400 else "")
                      or "no matches", title=pattern, metadata={"count": len(lines)})


# ---------------------------------------------------------------------- todo, question


def _todo(ctx: ToolContext, todos: list[dict[str, Any]]) -> ToolResult:
    clean = []
    for t in todos:
        if not isinstance(t, dict) or not t.get("content"):
            raise ToolError("each todo needs content and status")
        status = t.get("status", "pending")
        if status not in ("pending", "in_progress", "completed", "cancelled"):
            raise ToolError(f"bad status {status!r}")
        clean.append({"content": str(t["content"]), "status": status})
    store = ctx.project.store
    tid = f"todo_{ctx.session_id}"
    if store.get("todo", tid):
        store.publish("todo.updated", {"id": tid, "session_id": ctx.session_id, "todos": clean})
    else:
        store.create("todo", {"id": tid, "session_id": ctx.session_id, "todos": clean})
    left = sum(t["status"] in ("pending", "in_progress") for t in clean)
    return ToolResult("\n".join(f"[{'x' if t['status'] == 'completed' else ' '}] {t['content']}" for t in clean),
                      title=f"{left} to do", metadata={"todos": clean})


async def _key_request(ctx: ToolContext, service: str, why: str) -> ToolResult:
    """A secure field in the chat for one service's key. The key goes from the person's browser into
    OpenTrain's key store; it is never in the conversation and never reaches the agent."""
    from opentrain.kernel.integrations import INTEGRATIONS, status

    if service not in INTEGRATIONS:
        raise ToolError(f"no service {service!r}; one of: {', '.join(INTEGRATIONS)}")
    if status(service)["connected"]:
        return ToolResult(f"{INTEGRATIONS[service][0]} is already connected.", title=f"{service} connected")
    from opentrain.kernel.integrations import HINTS

    name, _, env, url = INTEGRATIONS[service]
    label = name.split(" (")[0]
    why = " ".join(str(why).split())[:300] + (f" {HINTS[service]}" if service in HINTS else "")
    q = {"question": f"Add your {label}" + ("" if label.endswith(("token", "key")) else " key"), "options": ["Added"],
         "recommended": "Added", "secret": {"service": service, "why": why.strip(), "env": env, "url": url}}
    from opentrain.kernel.questions import InTheirWords

    try:
        answers, _ = await ctx.project.services["questions"].ask(ctx, [q])
    except InTheirWords as w:
        return ToolResult(f"The person wrote instead of adding the key: {w.text}\nAnswer that first.",
                          title="answered in their words")
    except ToolError:
        raise
    if not status(service)["connected"]:
        return ToolResult(f"The person did not add a {name} key. Go on without it if you can, or say what "
                          "it would unlock.", title="no key")
    return ToolResult(f"{name} is connected. The key is stored on this machine; you never see it.",
                      title=f"{service} connected")


async def _question(ctx: ToolContext, questions: list[dict[str, Any]]) -> ToolResult:
    from opentrain.kernel.questions import InTheirWords, TimedOut, answer_window

    qs = ctx.project.services["questions"]
    try:
        answers, decided = await qs.ask(ctx, questions)
    except InTheirWords as w:
        return ToolResult(f"The person answered in their own words instead of picking an option:\n\n{w.text}\n\n"
                          "That is their answer. If it is a question or asks for something else, do that first; "
                          "if it means 'not now', stop that line of work and say what you will do instead.",
                          title="answered in their words", metadata={"answers": [[w.text]], "free_text": True})
    except TimedOut as t:
        it = iter(t.answers)
        answers = [[q["default"]] if q.get("default") else next(it, []) for q in questions]
        lines = [f"Q: {q.get('question')}\nA: {', '.join(a)}" for q, a in zip(questions, answers)]
        mins = round(answer_window() / 60) or 1
        if t.autonomous:
            lines.append("Autonomous mode is on, so your recommended answer was taken at once: nobody will answer "
                         "questions in this chat. Go on with it, say in one line what you chose, and make calls "
                         "like this yourself from now on instead of asking.")
        else:
            lines.append(f"Nobody answered within {mins} minute{'s' * (mins != 1)}, so your recommended answer was "
                         "taken. Go on with it, say in one line that you did, and change course if the person later "
                         "says otherwise. Do not ask the same thing again.")
        return ToolResult("\n\n".join(lines), title="decided (autonomous)" if t.autonomous else "went with the recommendation",
                          metadata={"answers": answers, "timed_out": True})
    lines = []
    for q, a, d in zip(questions, answers, decided):
        lines.append(f"Q: {q.get('question')}\nA: {', '.join(a) if a else '(no answer)'}"
                     + (" (your default: decided without asking)" if d else ""))
    if any(decided):
        lines.append("A question with a default is one you can decide, so it was not shown to the person. Go on "
                     "with it and say what you chose in a line. A question you can give a default to is one you can decide "
                     "yourself without asking.")
    asked = not all(decided)
    return ToolResult("\n\n".join(lines), title="asked the user" if asked else "decided",
                      metadata={"answers": answers, "decided": decided})


# ---------------------------------------------------------------------- skill, subagent, webfetch


def _skill(ctx: ToolContext, name: str) -> ToolResult:
    from opentrain.kernel.skills import Skills

    sk = Skills(ctx.project.directory).get(name)
    note = ""
    refs = sorted((Path(sk.path).parent / "references").glob("*.md"))
    if refs:  # reference files beside the SKILL.md: read on demand, by these paths
        note += "\n\nReference files (read when the skill says): " + ", ".join(str(r) for r in refs) + "."
    from opentrain.ot import speak

    return ToolResult(speak(f"# Skill {sk.name}\n(from {sk.path})\n\n{sk.body}{note}"), title=sk.name)


async def _child(ctx: ToolContext, agent: str, prompt: str, description: str, session_id: str | None,
                 model: str = "", effort: str = "") -> dict[str, Any]:
    """The subagent's session: a new child of this chat, or the one ``session_id`` names (a follow-up)."""
    from opentrain.kernel import helpers

    effort = effort.strip().lower()
    agents = ctx.project.services["agents"]
    a = agents.find(agent)
    if a is None or not a.subagent:
        names = ", ".join(x.name for x in agents.subagents())
        raise ToolError(f"no subagent {agent!r}; available: {names}")
    if not getattr(ctx.agent, "primary", True) or ctx.project.session(ctx.session_id).get("parent_id"):
        raise ToolError("subagents cannot start subagents")
    if session_id:
        child = ctx.project.session(session_id)
        if child.get("parent_id") != ctx.session_id:
            raise ToolError("that session is not a subagent of this one")
        on = helpers.runs_on(ctx.project, child)
        if (model and model != on) or (effort and effort != child.get("effort")):
            at = f" at {child['effort']} effort" if child.get("effort") else ""
            raise ToolError(f"subagent {session_id} keeps the model and effort it started with ({on}{at}): send the "
                            "follow-up without them, or start a new subagent")
        return child
    picked = helpers.pick(ctx.project, ctx.session_id, a, model, effort)
    if effort or picked["model"] != helpers.runs_on(ctx.project, ctx.project.session(ctx.session_id)):
        # off the loop: it may ask a CLI which models it has. Only an effort this call names is refused
        await asyncio.to_thread(helpers.check, picked["model"], effort)
    return helpers.start(ctx.project, ctx.session_id, agent, description or f"{agent}: {prompt[:40]}", picked)


LIMIT_HANDBACK = ("It stopped at its limit of model calls for one turn, before it said it was done. Its work so far "
                  "is kept. To let it carry on, call subagent with session_id={sid} and what is left; or take it "
                  "from here.")


def _report(project: Any, sid: str) -> str:
    """What a subagent hands back: the text of its last reply after its last tool call (its report, not every
    progress line it wrote on the way), and the error that ended it, if one did."""
    msgs = [m for m in project.messages(sid) if m["role"] == "assistant"]
    parts = msgs[-1]["parts"] if msgs else []
    last_tool = max((i for i, p in enumerate(parts) if p["type"] == "tool"), default=-1)
    text = "\n".join(p.get("text", "") for p in parts[last_tool + 1:] if p["type"] == "text").strip()
    if not text:  # it ended on a tool call: what it last said
        text = "\n".join(p.get("text", "") for p in parts if p["type"] == "text").strip().rsplit("\n\n", 1)[-1]
    err = msgs[-1].get("error") if msgs else None
    out = text or "(the subagent returned no text)"
    if err:
        out += f"\n\nErrors: {err}"
        if "model calls in one turn" in err or "step limit" in err:
            out += "\n" + LIMIT_HANDBACK.format(sid=sid)
    last = next((m for m in reversed(msgs) if m.get("model")), None)
    ran = ""
    if last:
        said = last.get("ran_model")  # "default" and "opus" do not say which model that was
        ran = f", ran on {last['model']}" + (f" ({said})" if said and said != last["model"].partition("/")[2] else "")
    return out + f"\n\n[subagent session {sid}{ran}]"


async def _subagent(ctx: ToolContext, agent: str, prompt: str, description: str = "",
                    session_id: str | None = None, model: str = "", effort: str = "") -> ToolResult:
    """Run a subagent and wait for its report (``recipe design``'s job and ``framework`` need the result in the
    same call). Interrupting the parent's turn stops only the parent: the subagent goes on as a background job and
    its report reaches the parent when it ends. The person's Stop stops both (``Runner.stop``). A caller that is
    itself a background job (a recipe design) says when that job is stopped (``ctx.cancelled()``): then the
    subagent stops with it, is never left as a job of its own, and no further one starts."""
    runner = ctx.project.services["runner"]
    cancelled = getattr(ctx, "cancelled", None)
    if cancelled and cancelled():
        raise asyncio.CancelledError()
    child = await _child(ctx, agent, prompt, description, session_id, model, effort)
    if cancelled and cancelled():  # while its model was checked
        raise asyncio.CancelledError()
    ctx.progress(session_id=child["id"], agent=agent, description=description)
    item = runner.prompt(child["id"], prompt, by_agent=True)
    await asyncio.sleep(0)
    try:
        await runner.wait_idle(child["id"])
        while runner.busy(child["id"]) or _waiting(ctx.project, child["id"], item):
            await asyncio.sleep(0.2)
            await runner.wait_idle(child["id"])
        if cancelled and cancelled():  # Stop interrupted it while its job was being stopped: no report to use
            raise asyncio.CancelledError()
    except asyncio.CancelledError:  # the parent was stopped, not the subagent: follow it as a job
        if cancelled:  # the job that ran it was stopped: so is the subagent
            await runner.interrupt(child["id"])
            raise
        if _stopped(ctx.project, child["id"]):
            raise  # the person's Stop stopped it too (``Runner.stop``): there is no report to follow
        try:
            job, _ = _follow(ctx, child, agent, description, item)
            ctx.progress(job_id=job["id"])
        except Exception:  # noqa: BLE001 - a job that cannot start must not turn the stop into a tool error
            logging.getLogger("opentrain.subagent").exception("could not follow subagent %s", child["id"])
        raise
    return ToolResult(_report(ctx.project, child["id"]), title=description or agent,
                      metadata={"session_id": child["id"], "agent": agent})


def _stopped(project: Any, sid: str) -> bool:
    """The subagent is not working, and its last turn was interrupted rather than ended with a report."""
    msgs = [m for m in project.store.find("message", session_id=sid) if m["role"] == "assistant"]
    return not project.services["runner"].busy(sid) and bool(msgs) and msgs[-1].get("finish") == "interrupted"


def _waiting(project: Any, sid: str, item: dict[str, Any] | None) -> bool:
    """The subagent's turn for ``item`` has not run yet (the prompt is still in its inbox)."""
    if not item:
        return False
    got = project.store.get("inbox", item["id"]) or {}
    return got.get("status") == "pending"


FOLLOW_START = 60.0
"""Seconds a subagent's job waits for its prompt to be sent before it fails: a job with nothing to follow would
otherwise succeed at once with an empty report."""


def _follow(ctx: ToolContext, child: dict[str, Any], agent: str, description: str,
            item: dict[str, Any] | None = None) -> tuple[dict[str, Any], Any]:
    """Start a job that follows the subagent's session until it is idle, logs what it does, and hands its report
    to this chat as a reminder (which wakes the chat). Stopping the job stops the subagent. Returns the job and
    ``send(text)``, which prompts the subagent once the job exists (so a job that cannot start sends nothing)."""
    import threading

    from opentrain.kernel.helpers import ran_on
    from opentrain.kernel.jobs import JobCancelled

    project, runner, sid = ctx.project, ctx.project.services["runner"], child["id"]
    loop = runner.loop
    sent: dict[str, Any] = {"item": item}
    ready = threading.Event()
    if item is not None:
        ready.set()

    def follow(job: Any) -> str:
        if not ready.wait(FOLLOW_START):
            raise RuntimeError(f"nothing was sent to subagent {sid} within {FOLLOW_START:.0f} s, so there was no "
                               "work to follow and no report; call subagent again")
        seen = {p["id"] for p in project.store.find("part", session_id=sid)}
        while runner.busy(sid) or _waiting(project, sid, sent["item"]):
            if job.cancel_event.is_set():
                if loop is not None:
                    asyncio.run_coroutine_threadsafe(runner.interrupt(sid), loop).result(timeout=60)
                raise JobCancelled()
            for p in project.store.find("part", session_id=sid):
                if p["id"] not in seen and p.get("type") == "tool":
                    seen.add(p["id"])
                    t = p.get("tool") or {}
                    did = f"{t.get('name')}: {t.get('title') or ''}".rstrip(": ")
                    job.log(did)
                    job.progress(detail=did[:120])
            time.sleep(1.0)
        project.store.update("job", job.job_id, {"runs_on": ran_on(project, child)})
        return _report(project, sid)

    job = project.services["jobs"].start_local(ctx.session_id, "subagent", description or f"subagent {agent}",
                                               follow, summarize=lambda r: f"Its report:\n{r}")
    project.store.update("job", job["id"], {"subagent_session": sid, "runs_on": ran_on(project, child)})

    def send(text: str) -> None:
        sent["item"] = runner.prompt(sid, text, by_agent=True)
        ready.set()

    return job, send


MANY_SUBAGENTS = 4
"""Subagents running in one chat, counting the new one, from which it is still started but with a question whether
it is needed."""


def _running_siblings(ctx: ToolContext) -> list[str]:
    jobs = ctx.project.services["jobs"].list(ctx.session_id, active=True)
    return [j.get("title") or "" for j in jobs if j.get("kind") == "subagent" and not j.get("data_review")]


async def _subagent_model(ctx: ToolContext, model: str, effort: str = "") -> ToolResult:
    """The ``subagent_model`` tool: the chat's setting that ``helpers.pick`` reads."""
    from opentrain.kernel import helpers

    session = ctx.project.session(ctx.session_id)
    if session.get("parent_id"):
        raise ToolError("subagents cannot start subagents, so there is no model to set")
    own, effort = model == "chat", effort.strip().lower()
    ref = helpers.runs_on(ctx.project, session) if own else model
    if effort or not own:
        await asyncio.to_thread(helpers.check, ref, effort)
    ctx.project.store.update("session", ctx.session_id, {"helper_model": "" if own else model, "helper_effort": effort})
    return ToolResult(f"New subagents of this chat run on {ref}{f' at {effort} effort' if effort else ''}"
                      f"{', its own model, unless their agent file names one' if own else ''}. Those already started keep theirs.", title=ref)


async def _subagent_tool(ctx: ToolContext, agent: str, prompt: str, description: str = "",
                         session_id: str | None = None, wait: bool = False, model: str = "",
                         effort: str = "") -> ToolResult:
    """The ``subagent`` tool: starts the subagent as a background job and returns at once (``wait``: block until
    its report, for a short job whose answer the next step needs)."""
    if wait:
        return await _subagent(ctx, agent, prompt, description, session_id, model, effort)
    from opentrain.kernel.helpers import runs_on

    runner = ctx.project.services["runner"]
    child = await _child(ctx, agent, prompt, description, session_id, model, effort)
    sid = child["id"]
    if session_id and runner.busy(sid):  # still working: the follow-up reaches it at its next step
        jobs = ctx.project.services["jobs"].list(ctx.session_id, active=True)
        if any(j.get("subagent_session") == sid for j in jobs):
            runner.prompt(sid, prompt, by_agent=True)
            return ToolResult(f"Sent to subagent {sid}, which is still working: it reads this at its next step. Its "
                              "report reaches you when it ends.", title=description or agent,
                              metadata={"session_id": sid, "agent": agent})
        # no job follows it (the server restarted, or the person prompted it in the app): one does now, or its
        # report would never reach this chat
        job, send = _follow(ctx, child, agent, description)
        send(prompt)
        from opentrain.ot import speak

        return ToolResult(speak(f"Sent to subagent {sid}, which is still working: it reads this at its next step. No "
                                f"run was following it, so run {job['id']} now does: its report reaches you as a "
                                f"reminder when it ends; job_stop {job['id']} stops it."), title=description or agent,
                          metadata={"session_id": sid, "agent": agent, "job_id": job["id"]})
    siblings = _running_siblings(ctx)
    if siblings:
        prompt += ("\n\n(Other subagents of the same chat are working at the same time on: "
                   + "; ".join(siblings) + ".)")
    ctx.progress(session_id=sid, agent=agent)
    job, send = _follow(ctx, child, agent, description)
    send(prompt)
    from opentrain.ot import speak

    many = ""
    if len(siblings) + 1 >= MANY_SUBAGENTS:  # never refused: the model decides, with the cost in front of it
        calls = max((a.steps for a in ctx.project.services["agents"].subagents()), default=0)
        many = (f"\n\n{len(siblings) + 1} subagents are now running in this chat (each can make up to {calls} model "
                "calls).")
    return ToolResult(speak(f"Started subagent {sid} on {runs_on(ctx.project, child)} as run {job['id']}; it "
                            "works in the background. Its report "
                            "reaches you as a reminder when it ends. Meanwhile do anything else, or end your turn; do "
                            f"not poll or wait on it. To add to its task while it runs, call subagent with "
                            f"session_id={sid}; job_stop {job['id']} stops it.{many}"), title=description or agent,
                      metadata={"session_id": sid, "agent": agent, "job_id": job["id"]})


def _path_perm(action: str):
    def perm(args: dict[str, Any]) -> list[tuple[str, str]]:
        return [(action, args.get("path") or args.get("pattern") or "*")]
    return perm


def tools() -> list[Tool]:
    return [
        Tool("shell", "Run a bash command and wait for it (up to `timeout`). Use for git, tests, inspecting repos and "
             "logs. Anything long or paid (a rollout, an eval harness, a training script) goes through `run command` "
             "instead, so it is a tracked run; processes a command leaves in the background are followed too. A reply's "
             "calls run together, but one written after a call that can change something (any shell) waits for it to end.",
             schema({"command": {"type": "string"}, "timeout": {"type": "number", "description": "seconds, default 120"},
                     "description": {"type": "string", "description": "5-10 words on what it does"},
                     "workdir": {"type": "string"}}, ["command"]),
             _shell, permission=lambda a: [("shell", a["command"])], title=lambda a: a.get("description") or a["command"][:80],
             verbatim=True),
        Tool("read", "Read a file (line-numbered) or list a directory. Paths are relative to the project.",
             schema({"path": {"type": "string"}, "offset": {"type": "integer"}, "limit": {"type": "integer"}}, ["path"]),
             _read, permission=_path_perm("read"), title=lambda a: a["path"], verbatim=True),
        Tool("write", "Create or overwrite a file. Read an existing file first.",
             schema({"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"]),
             _write, permission=_path_perm("write"), title=lambda a: a["path"], verbatim=True, changes_state=True),
        Tool("edit", "Replace exact text in a file. old must match exactly once unless replace_all.",
             schema({"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"},
                     "replace_all": {"type": "boolean"}}, ["path", "old", "new"]),
             _edit, permission=_path_perm("edit"), title=lambda a: a["path"], verbatim=True, changes_state=True),
        Tool("glob", "Find files by name pattern (e.g. **/*.py), newest first.",
             schema({"pattern": {"type": "string"}, "path": {"type": "string"}}, ["pattern"]),
             _glob, permission=lambda a: [("glob", a.get("path") or "*")], title=lambda a: a["pattern"], verbatim=True),
        Tool("grep", "Search file contents with a regular expression.",
             schema({"pattern": {"type": "string"}, "path": {"type": "string"}, "include": {"type": "string"}}, ["pattern"]),
             _grep, permission=lambda a: [("grep", a.get("path") or "*")], title=lambda a: a["pattern"], verbatim=True),
        Tool("todo", "Keep a short checklist for multi-step work. Send the whole list each time.",
             schema({"todos": {"type": "array", "items": {"type": "object", "properties": {
                 "content": {"type": "string"}, "status": {"type": "string",
                                                           "enum": ["pending", "in_progress", "completed", "cancelled"]}},
                 "required": ["content", "status"]}}}, ["todos"]),
             _todo),
        Tool("key_request", "Ask the person for one service's API key with a secure field in the chat (like a "
             "password box). The key goes straight into OpenTrain's key store and never into the conversation, and you "
             "never see it. Use it whenever a key is missing (a trainer, a model provider, Hugging Face). Never ask "
             "for a key in a message, and never send the person to Settings for one.",
             schema({"service": {"type": "string", "description": "anthropic, openai, openrouter, together, groq, "
                                                                  "fireworks, tinker, modal, runpod, huggingface, kaggle, "
                                                                  "prime, or claude_subscription (a Claude "
                                                                  "subscription token from `claude setup-token`, "
                                                                  "for the Claude Code teacher)"},
                     "why": {"type": "string", "description": "one line: what the key unlocks for them now"}},
                    ["service", "why"]),
             _key_request, title=lambda a: f"key for {a.get('service', '?')}"),
        Tool("question", "Ask the person something only they can answer. Rare: a missing account or key, a goal you "
             "cannot tell from what they said. Never ask what they already told you, what you can find out, what "
             "you can decide and undo, or anything about OpenTrain itself. A question given a default is decided by "
             "that default at once and never shown. Every other question names the option you recommend "
             "(`recommended`). Set `auto_ok` true only when going with it is safe if nobody is there (no account, "
             "key, money, deletion or anything live): then it is taken after a few minutes without an answer. "
             "Otherwise the question waits for the person. Keep "
             "the question one short sentence and each option a few words.",
             schema({"questions": {"type": "array", "items": {"type": "object", "properties": {
                 "question": {"type": "string"}, "options": {"type": "array", "items": {"type": "string"}},
                 "multiple": {"type": "boolean"},
                 "default": {"type": "string", "description": "one of options: decides it without asking"},
                 "recommended": {"type": "string", "description": "one of options: what you would pick"},
                 "auto_ok": {"type": "boolean", "description": "true: safe to take the recommendation if nobody "
                                                               "answers in a few minutes"}},
                 "required": ["question", "options"]}}}, ["questions"]),
             _question),
        Tool("propose", "Propose one paid or gated step that no plan covers, and wait for the person to approve, "
             "change or skip it. Use it when the chat has no plan, or its plan finished and the person asks for one "
             "more thing; say what it is, why, the cost and how long. A run's paid work goes in the plan instead (plan set), "
             "approved once. Approving grants the gated actions listed in needs for this step, up to its cost, so "
             "the user is not asked again for each of them; each approved step keeps its own grant. Never for "
             "free steps (just do them), and never for a step the plan holds.",
             schema({"title": {"type": "string", "description": "the step, imperative and short: 'Evaluate v2 on "
                                                                   "the 24 held-out rows'"},
                     "why": {"type": "string", "description": "one or two sentences: why this is the next step"},
                     "cost_usd": {"type": "number", "description": "estimated spend in dollars (0 if free)"},
                     "minutes": {"type": "number", "description": "rough wall time"},
                     "needs": {"type": "array", "items": {"type": "string", "enum": list(GRANTABLE)},
                               "description": "gated actions this step will take"},
                     "stage": {"type": "string", "enum": ["goal", "data", "grade", "baseline", "train", "prove",
                                                          "ship"]},
                     "kind": {"type": "string", "enum": list(PLAN_KINDS),
                              "description": "the kind of work this step does; the approval covers that kind only"},
                     "dataset": {"type": "string"}}, ["title"]),
             propose_tool, title=lambda a: a["title"], changes_state=True),
        Tool("skill", "Load a playbook (skill) by name, e.g. goal/coding, data/explain, data/find, data/tasks, "
             "train/post-train (the method for any training run; its reference files sit beside its SKILL.md).",
             schema({"name": {"type": "string"}}, ["name"]), _skill, title=lambda a: a["name"]),
        Tool("subagent", "Hand a self-contained task to a subagent. It runs in its own session in the background and returns at once; its final report reaches you as "
             "a reminder when it ends, so you can start several and keep working meanwhile. Pass session_id to "
             "follow up (a running one reads it at its next step). wait=true blocks until the report instead. It runs "
             "on this chat's model unless `model` names another connected one: that is how to run a task on Claude, "
             "Codex or any other model (never their CLI in the shell, which has none of OpenTrain's tools or records). "
             "When the person wants every subagent on a model, call subagent_model first.",
             schema({"agent": {"type": "string"}, "prompt": {"type": "string"}, "description": {"type": "string"},
                     "session_id": {"type": "string"},
                     "model": {"type": "string", "description": "provider/model, when the person asked for one: "
                               "claude-code/opus is the newest Opus on their Claude login (also sonnet, haiku); a "
                               "wrong one is refused with the list of those connected"},
                     "effort": {"type": "string", "description": "how hard it thinks (low, medium, high…); this "
                                                                 "chat's own by default"},
                     "wait": {"type": "boolean", "description": "block until its report (default false)"}},
                    ["agent", "prompt"]),
             _subagent_tool, title=lambda a: a.get("description") or a["agent"]),
        Tool("subagent_model", "Set the model every new subagent of this chat runs on, when the person asks for one "
             "('use Opus for the subagents'). It also covers the ones OpenTrain starts itself: recipe and framework "
             "research, and the data review. Subagents already started keep theirs.",
             schema({"model": {"type": "string", "description": "provider/model, e.g. claude-code/opus; `chat` ends "
                                                                "the setting (this chat's own model again)"},
                     "effort": {"type": "string", "description": "how hard they think; this chat's own by default"}},
                    ["model"]),
             _subagent_model, title=lambda a: a["model"]),
        Tool("webfetch", "Read one web page as text, the same way as `research page`: docs, a README or a file in a "
             "repository, a model card, a post on X or Reddit, or a page this machine serves. A long page says "
             "`next_offset`: read on with `offset`, or jump to a part with `find`.",
             schema({"url": {"type": "string"}, "find": {"type": "string"}, "offset": {"type": "integer"}}, ["url"]),
             functools.partial(page_read, local=True),
             permission=lambda a: [("webfetch", a["url"])], title=lambda a: a["url"], verbatim=True),
    ]
