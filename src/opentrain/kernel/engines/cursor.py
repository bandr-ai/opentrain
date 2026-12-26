"""Cursor as the engine, under the user's own Cursor login (``cursor/<model>``).

The same shape as ``codex``: each turn runs the user's installed ``cursor-agent`` once
(``-p --output-format stream-json``), with OpenTrain's tools served to it by the MCP bridge, so every
OpenTrain tool call comes back to this server where it is recorded, counted and checked like any
other. The chat continues across turns with ``--resume <chat id>``. No token is read or reused:
Cursor signs in itself (``cursor-agent login``, or ``CURSOR_API_KEY`` for an API key).

Cursor always has its own shell and editor. The whole process therefore runs inside OpenTrain's
sandbox (``core.sandbox``): whatever it runs cannot read the sealed held-out tasks, the event log or
OpenTrain's saved credentials. Its approvals are off (nothing ever stops to ask). It runs in a private
workspace holding only the OpenTrain MCP config, with the project added as a folder, so the project's
own ``.cursor`` rules and MCP servers are not loaded and nothing is written into the project.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import sqlite3
import subprocess
import time
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING, Any

from opentrain.kernel import llm
from opentrain.kernel.context import system_prompt
from opentrain.kernel.engines.claude_code import INIT_NOTE, ClaudeCodeProvider, runner_now
from opentrain.kernel.turn_state import turn_state

if TYPE_CHECKING:
    from opentrain.kernel.loop import Runner, Turn


def cursor_path() -> str | None:
    """The user's Cursor CLI: on PATH, or where its installer puts it."""
    for name in ("cursor-agent",):
        found = shutil.which(name)
        if found:
            return found
    p = os.path.expanduser("~/.local/bin/cursor-agent")
    return p if os.path.isfile(p) and os.access(p, os.X_OK) else None


_login: dict[str, tuple[float, str | None]] = {}


def signed_in() -> str | None:
    """How Cursor is signed in ("cursor login" or "api key"), or None. Asks the CLI; never reads a token."""
    if os.environ.get("CURSOR_API_KEY"):
        return "api key"
    exe = cursor_path()
    if not exe:
        return None
    hit = _login.get(exe)
    if hit and time.monotonic() < hit[0]:
        return hit[1]
    try:
        out = subprocess.run([exe, "status"], capture_output=True, text=True, timeout=10,
                             stdin=subprocess.DEVNULL).stdout
        how = "cursor login" if re.search(r"logged in", out, re.I) and not re.search(r"not logged in", out, re.I) \
            else None
    except (OSError, subprocess.SubprocessError):
        how = None
    _login[exe] = (time.monotonic() + 60, how)
    return how


_MODEL_LINE = re.compile(r"^(\S+) - (.+?)\s*(?:\((?:default|current)[^)]*\))*\s*$")


def parse_models(text: str, provider: str = "cursor") -> list[llm.Model]:
    """``cursor-agent models`` prints ``<id> - <name>`` lines under a header."""
    out: list[llm.Model] = []
    for line in text.splitlines():
        m = _MODEL_LINE.match(line.strip())
        if not m:
            continue
        mid, name = m.group(1), re.sub(r"\s*\((?:default|current)\)", "", m.group(2)).strip()
        out.append(llm.Model(provider, mid, f"Cursor · {name} (your login)",
                             1_000_000 if re.search(r"\b1M\b", name) else 200_000, 64_000))
    return out


def cursor_models(exe: str) -> list[llm.Model]:
    out = subprocess.run([exe, "models"], capture_output=True, text=True, timeout=15, stdin=subprocess.DEVNULL)
    if out.returncode != 0:
        raise RuntimeError(out.stderr.strip()[-300:] or "cursor-agent models failed")
    return parse_models(out.stdout)


def _billing(init: dict[str, Any]) -> str:
    return "api" if init.get("apiKeySource") in ("env", "flag", "api_key") else "subscription"


class CursorProvider(ClaudeCodeProvider):
    id = "cursor"
    kind = "agent"

    def workspace(self, runner: Runner, sid: str, agent: Any) -> str:
        """A private workspace whose only config is the OpenTrain MCP server."""
        cfg = json.loads(open(self._mcp_config(runner, sid, agent)).read())
        d = runner.project.state / "tmp" / f"cursor-{sid}"
        (d / ".cursor").mkdir(parents=True, exist_ok=True)
        path = d / ".cursor" / "mcp.json"
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(cfg, f)
        return str(d)

    def argv(self, runner: Runner, sid: str, agent: Any, prompt: str, chat: str | None) -> list[str]:
        from opentrain.kernel.sandbox import wrap

        argv = [cursor_path() or "cursor-agent", "-p", "--output-format", "stream-json", "--force", "--trust",
                "--approve-mcps", "--sandbox", "disabled",  # OpenTrain's sandbox is around the whole process
                "--workspace", self.workspace(runner, sid, agent), "--add-dir", str(runner.project.directory)]
        if chat:
            argv += ["--resume", chat]
        if self.model not in ("default", ""):
            argv += ["--model", self.model]
        argv.append(prompt if not prompt.startswith("-") else " " + prompt)
        return wrap(argv)

    @staticmethod
    def _root(chat: str | None) -> str | None:
        """Where the chat stands in Cursor's own store: what it resumes from, which moves on when a step of a turn is
        saved, its prompt included ("" before the first). Neither its first thinking nor its first text says that it
        did (seen lost at both). None without the store."""
        home = os.environ.get("CURSOR_CONFIG_DIR") or (
            os.path.join(os.environ["XDG_CONFIG_HOME"], "cursor") if os.environ.get("XDG_CONFIG_HOME")
            else os.path.expanduser("~/.cursor"))
        f = next(Path(home, "chats").glob(f"*/{chat}/store.db"), None) if chat else None
        if f is None:
            return None
        try:
            with closing(sqlite3.connect(f"{f.as_uri()}?mode=ro", uri=True, timeout=1)) as db:
                for (value,) in db.execute("select value from meta"):
                    meta = json.loads(bytes.fromhex(value))
                    if "latestRootBlobId" in meta:
                        return meta["latestRootBlobId"] or ""
        except (sqlite3.Error, ValueError, TypeError):
            pass
        return None

    async def run_turn(self, runner: Runner, turn: Turn, agent: Any, ref: str) -> None:
        store, sid = runner.store, turn.session_id
        session = runner.project.session(sid)
        meta = session.get("metadata") or {}
        chat = meta.get("cursor_chat")
        seen = set(meta.get("cursor_seen") or [])
        prompt, ids = self._prompt(runner, sid, seen)
        prompt = f"{prompt}\n\n<system-reminder>{turn_state(runner.project, sid)}</system-reminder>"
        if not chat:  # Cursor has no system-prompt flag: the agent's instructions open the first turn
            note = f"The project is at {runner.project.directory}."
            prompt = f"{system_prompt(runner.project, agent, [INIT_NOTE, note], sid)}\n\n---\n\n{prompt}"
        msg = store.create("message", {"session_id": sid, "role": "assistant", "agent": agent.name, "model": ref,
                                       "time": {"created": runner_now()}, "tokens": {"input": 0, "output": 0},
                                       "cost": 0.0})
        turn.message_id = msg["id"]
        env = {**os.environ, "MCP_TOOL_TIMEOUT": str(24 * 3600 * 1000)}
        proc = await asyncio.create_subprocess_exec(*self.argv(runner, sid, agent, prompt, chat),
                                                    cwd=str(runner.project.directory), env=env,
                                                    stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
                                                    stderr=asyncio.subprocess.PIPE, limit=64 * 1024 * 1024,
                                                    start_new_session=True)
        runner.cli_started(turn, proc, self.id)
        usage, finish, error = llm.Usage(), "stop", None
        billing = "subscription" if signed_in() != "api key" else "api"
        thinking: list[str] = []
        read = reported = False  # the model answered; the turn ended by itself
        root = self._root(chat)
        try:
            assert proc.stdout is not None
            async for raw in proc.stdout:
                try:
                    ev = json.loads(raw)
                except ValueError:
                    continue
                t = ev.get("type")
                read = read or t in ("thinking", "assistant", "tool_call")
                if t == "system" and ev.get("subtype") == "init":
                    billing = _billing(ev)
                    chat = ev.get("session_id") or chat
                elif t == "thinking":
                    if ev.get("subtype") == "delta":
                        thinking.append(ev.get("text") or "")
                    elif thinking:
                        runner._reason(turn, "".join(thinking))
                        thinking = []
                elif t == "assistant":
                    text = "".join(p.get("text", "") for p in (ev.get("message") or {}).get("content", [])
                                   if p.get("type") == "text")
                    if text:
                        runner._text(turn, text + "\n")
                        runner._flush(turn)
                elif t == "tool_call" and ev.get("subtype") == "started":
                    if not any("mcp" in name.lower() for name in ev.get("tool_call") or {}):
                        turn.own_calls.add(ev.get("call_id"))
                elif t == "tool_call" and ev.get("subtype") == "completed":
                    turn.own_calls.discard(ev.get("call_id"))
                    # Cursor's own shell and editor (inside OpenTrain's sandbox): shown, so nothing is hidden
                    for name, body in (ev.get("tool_call") or {}).items():
                        if "mcp" in name.lower() or not isinstance(body, dict):
                            continue  # OpenTrain's own tools are recorded by the server; the rest is bookkeeping
                        args = body.get("args") or {}
                        what = args.get("command") or args.get("path") or ""
                        runner._reason(turn, f"{name.removesuffix('ToolCall')}: `{str(what)[:300]}`")
                elif t == "result":
                    reported = True
                    u = ev.get("usage") or {}
                    usage = llm.Usage(input=u.get("inputTokens", 0) or 0, output=u.get("outputTokens", 0) or 0,
                                      cache_read=u.get("cacheReadTokens", 0) or 0,
                                      cache_write=u.get("cacheWriteTokens", 0) or 0)
                    if ev.get("is_error") or ev.get("subtype") not in (None, "success"):
                        finish, error = "error", ev.get("result") or ev.get("subtype") or "cursor failed"
            await proc.wait()
            if proc.returncode not in (0, None) and finish != "error":
                err = (await proc.stderr.read()).decode(errors="replace")[-2000:] if proc.stderr else ""
                finish, error = "error", f"cursor-agent exited with {proc.returncode}: {err.strip() or 'no output'}"
        finally:
            await runner.cli_over(turn)
            runner._flush(turn)
            now = None if reported else self._root(chat)
            kept = reported or (read if now is None else now != (root or ""))
            given = {"cursor_chat": chat, "cursor_seen": sorted(seen | set(ids))} if kept else {}
            store.update("session", sid, {"metadata": {"billing": billing, **given}})
        store.update("message", msg["id"], {"finish": finish, "error": error, "cost": 0.0, "billing": billing,
                                            "tokens": {"input": usage.input, "output": usage.output,
                                                       "cache_read": usage.cache_read,
                                                       "cache_write": usage.cache_write},
                                            "time": {"completed": runner_now()}})
        runner._account(sid, msg["id"], usage, 0.0)
