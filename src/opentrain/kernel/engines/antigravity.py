"""Google's Antigravity CLI as the engine, under the user's own login (``antigravity/<model>``).

Each turn runs the user's own ``agy`` once, headless (``--output-format stream-json``), and the chat goes on across turns
with ``--conversation <id>``. No token is read or reused: Antigravity signs in itself (``agy login``, a Gemini API key or
a Google Cloud project). It is set up only through what Google documents for it, a custom agent with an MCP server, in a
private workspace: OpenTrain's instructions are the agent's own, the MCP bridge serves its tools, and
``excludeDefaultComponents`` leaves out Antigravity's shell, editor, user rules and the user's MCP tools. So every tool
call comes back to this server, where it is recorded, counted and checked like any other. The process runs inside
OpenTrain's sandbox all the same: the user's global hooks still run and their global MCP servers still start (the model
cannot call them), and Antigravity documents no switch for either.

Measured with agy 1.6.6, and what it means here:

- A conversation keeps the agent it began with, its instructions and its MCP command, whatever the file says later. So the
  command is a launcher at a path that stays, written again each turn with the server's address and password (which
  therefore never enter Antigravity's store), and what the person switches later is told in the prompt
  (``standing.switched``). A tool that did not exist when the chat began is not offered in it.
- It cuts, and says so to nobody, a tool result over 10 KiB (its middle) and a prompt over about 191,500
  bytes (its end). OpenTrain cuts both first and saves the whole where the agent can ``read`` it.
- It gives the tools of an agent 20,000 tokens, counted at 3 characters each, and leaves out the ones past that, also
  unsaid (``run`` was the first to go). ``bridge.within`` keeps the list under it.
- The totals of its ``result`` event are the whole conversation's; each step says its own.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shlex
import shutil
import subprocess
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from opentrain.kernel import llm
from opentrain.kernel.bridge import within
from opentrain.kernel.context import system_prompt, system_tail
from opentrain.kernel.engines import effort_for
from opentrain.kernel.engines.agents import AGENTS, cached_model, models_for
from opentrain.kernel.engines.claude_code import SERVER_NAME, ClaudeCodeProvider, runner_now
from opentrain.kernel.engines.standing import switched
from opentrain.kernel.tool import ToolContext, fit
from opentrain.kernel.turn_state import turn_state

if TYPE_CHECKING:
    from opentrain.kernel.loop import Runner, Turn

NOTE = ("Your tools are served by OpenTrain over MCP (names start with mcp_opentrain_). Use them for everything: there is "
        "no other shell or file access. A notice that background tasks were stopped by a server restart is about "
        "Antigravity's own tasks, never OpenTrain's jobs, which go on: `jobs` says what runs.")
PROMPT_BYTES = 180_000
"""The most bytes of a prompt sent: past about 191,500 Antigravity drops the end, where the newest message is."""
TOOLS_ROOM = 60_000
"""The most bytes of tool definitions listed to it, as ``bridge.within`` counts them: at 61,000 it kept every tool of
OpenTrain's, at 62,000 it dropped ``run``."""
RETRYING = ("A call to the model failed (a usage limit, or a busy service). Antigravity tries again by itself, waiting "
            "longer each time.\n")


def agy_path() -> str | None:
    """The user's Antigravity CLI: on PATH, or where its installer puts it."""
    found = shutil.which("agy")
    if found:
        return found
    p = os.path.expanduser("~/.local/bin/agy")
    return p if os.path.isfile(p) and os.access(p, os.X_OK) else None


_login: dict[str, tuple[float, str | None]] = {}


def signed_in() -> str | None:
    """How Antigravity is signed in ("antigravity login", "api key" or "google cloud"), or None. Asks the CLI; never
    reads a token. A Google Cloud project set only in its config file reads as a login. ``GEMINI_API_KEY`` alone says
    nothing: it counts only when the user's settings choose it."""
    exe = agy_path()
    if not exe:
        return None
    hit = _login.get(exe)
    if hit and time.monotonic() < hit[0]:
        return hit[1]
    try:
        out = subprocess.run([exe, "login", "--status"], capture_output=True, text=True, timeout=10,
                             stdin=subprocess.DEVNULL)
        how = None if out.returncode else "api key" if "API key" in out.stdout else \
            "google cloud" if os.environ.get("AGY_ADC_AUTH", "").lower() in ("1", "true") else "antigravity login"
    except (OSError, subprocess.SubprocessError):
        how = None
    _login[exe] = (time.monotonic() + 60, how)
    return how


_MODEL_LINE = re.compile(r"^([\w.-]+)(?:\t| {2,})\s*(\S.*?)\s*$")
_LEVEL = re.compile(r"^(.+?) \((\w+)\)$")
LEVELS = ("minimal", "low", "medium", "high", "xhigh", "max")


def parse_models(text: str, provider: str = "antigravity") -> list[llm.Model]:
    """``agy models`` prints ``<slug> <name>`` lines, one per effort (``gemini-4-neon-high``, ``Gemini 4 Neon (High)``).
    A model is listed once, with its efforts: agy takes the slug without the level, and ``--effort``."""
    names: dict[str, str] = {}
    levels: dict[str, set[str]] = {}
    for line in text.splitlines():
        m = _MODEL_LINE.match(line)
        if not m:
            continue
        slug, name = m.groups()
        lv = _LEVEL.match(name)
        level = lv.group(2).lower() if lv else ""
        if lv and level in LEVELS and slug.endswith(f"-{level}"):
            slug, name = slug.removesuffix(f"-{level}"), lv.group(1)
            levels.setdefault(slug, set()).add(level)
        names.setdefault(slug, name)
    # the documented window of the two it is documented for; 0: not known, and not shown
    return [llm.Model(provider, slug, f"Antigravity · {name} (your login)",
                      512_000 if re.search(r"neon|helium", slug) and "orchestrator" not in slug else 0, 64_000,
                      efforts=tuple(x for x in LEVELS if x in levels.get(slug, ())))
            for slug, name in names.items()]


def antigravity_models(exe: str) -> list[llm.Model]:
    out = subprocess.run([exe, "models"], capture_output=True, text=True, timeout=15, stdin=subprocess.DEVNULL)
    if out.returncode != 0:
        raise RuntimeError(out.stderr.strip()[-300:] or "agy models failed")
    return parse_models(out.stdout)


def _write(path: Path, text: str, mode: int) -> None:
    """Whole or not at all: the CLI of a turn that is ending may still read the one before."""
    new = path.with_name(path.name + ".new")
    new.unlink(missing_ok=True)
    with os.fdopen(os.open(new, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode), "w") as f:
        f.write(text)
    os.replace(new, path)


class AntigravityProvider(ClaudeCodeProvider):
    id = "antigravity"
    kind = "agent"
    result_bytes = 10_000  # agy 1.6.6 passes on 10,240, all blocks of a result together

    def workspace(self, runner: Runner, sid: str, agent: Any) -> Path:
        """A private workspace holding only the OpenTrain agent and the launcher of its MCP server."""
        with open(self._mcp_config(runner, sid, agent)) as f:
            server = json.load(f)["mcpServers"][SERVER_NAME]
        server["env"]["OPENTRAIN_TOOLS_ROOM"] = str(TOOLS_ROOM)
        tools, left_out = within([t.spec() for t in runner.tools_for(agent)], TOOLS_ROOM)
        d = runner.project.state / "tmp" / f"antigravity-{sid}"
        (d / ".agents" / "agents").mkdir(parents=True, exist_ok=True)
        launcher = d / "opentrain-tools"
        _write(launcher, "#!/bin/sh\n" + "".join(f"export {k}={shlex.quote(v)}\n" for k, v in server["env"].items())
               + f"exec {shlex.join([server['command'], *server['args']])}\n", 0o700)
        # eager: shown to the model at once, where the default needs a file reader it does not have. No timeout: a call
        # may wait hours for a job, and the default ends it after 180 s
        head = {"name": "opentrain", "description": "OpenTrain's agent", "excludeDefaultComponents": True,
                "mainAgent": True, "subagent": False,
                "mcpServers": [{"name": SERVER_NAME, "command": str(launcher), "args": [], "timeoutSeconds": -1,
                                "tools": {t["name"]: {"eager": True, "background": "off"} for t in tools}}]}
        notes = [NOTE, f"The project is at {runner.project.directory}."]
        if left_out:
            notes.append("Antigravity has no room for these tools of the person's MCP servers, so you cannot call them in "
                         f"this chat (another engine can): {', '.join(left_out)}.")
        body = system_prompt(runner.project, agent, notes, sid)
        front = "".join(f"{k}: {json.dumps(v)}\n" for k, v in head.items())  # JSON is YAML
        _write(d / ".agents" / "agents" / "opentrain.md", f"---\n{front}---\n\n{body}\n", 0o600)
        return d

    def argv(self, runner: Runner, sid: str, chat: str | None) -> list[str]:
        from opentrain.kernel.sandbox import wrap

        argv = [agy_path() or "agy", "--no-server", "--dangerously-skip-permissions",  # nothing ever stops to ask
                "--disable-slash-commands", "--agent", "opentrain",
                "--input-format", "stream-json", "--output-format", "stream-json"]
        if chat:
            argv += ["--conversation", chat]
        if self.model not in ("default", ""):
            argv += ["--model", self.model]
        if effort := effort_for(runner.project.session(sid), f"{self.id}/{self.model}"):
            argv += ["--effort", effort]
        return wrap(argv)

    def _record(self, session: str) -> Path | None:
        f = Path(os.path.expanduser("~/.gemini/antigravity-cli/brain"), session,
                 ".system_generated/logs/transcript_full.jsonl")  # only ever added to
        return f if f.is_file() else None

    @staticmethod
    def _heard(entry: dict[str, Any]) -> Any:
        return entry.get("content") if entry.get("type") in ("USER_INPUT", "GENERIC") else None

    async def run_turn(self, runner: Runner, turn: Turn, agent: Any, ref: str) -> None:
        store, sid = runner.store, turn.session_id
        session = runner.project.session(sid)
        meta = session.get("metadata") or {}
        chat = resumed = meta.get("antigravity_chat")
        seen = set(meta.get("antigravity_seen") or [])
        prompt, ids = self._prompt(runner, sid, seen)
        ending = f"<system-reminder>{turn_state(runner.project, sid)}</system-reminder>"
        since = self._size(chat)
        tail = system_tail(runner.project, sid)
        began = meta.get("antigravity_began") if chat else tail  # what the agent's own instructions say of autonomy
        told = switched(runner, sid, self.id, tail, began or "") if chat else ""
        msg = store.create("message", {"session_id": sid, "role": "assistant", "agent": agent.name, "model": ref,
                                       "time": {"created": runner_now()}, "tokens": {"input": 0, "output": 0},
                                       "cost": 0.0})
        turn.message_id = msg["id"]
        prompt = fit(ToolContext(runner.project, sid, msg["id"], "", agent), f"{told}{prompt}\n\n{ending}",
                     PROMPT_BYTES, f"prompt-{msg['id']}")
        if session.get("effort") and not cached_model(self.id, self.model):
            # which levels this model takes is in Antigravity's own list, and nothing has read it since the server started
            await asyncio.to_thread(models_for, AGENTS[self.id])
        billing = "api" if await asyncio.to_thread(signed_in) in ("api key", "google cloud") else "subscription"
        workspace = self.workspace(runner, sid, agent)
        proc = await asyncio.create_subprocess_exec(*self.argv(runner, sid, chat), cwd=str(workspace),
                                                    stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                                                    stderr=asyncio.subprocess.PIPE, limit=64 * 1024 * 1024,
                                                    start_new_session=True)
        runner.cli_started(turn, proc, self.id, saves=True)
        finish, error = "stop", None
        read = reported = gone = False  # the model answered; the turn ended by itself; the chat it resumed is not there
        retried = False
        steps: dict[Any, dict[str, Any]] = {}  # what each model call used, a compaction's too
        size: dict[str, Any] = {}  # what the last call that answered used: how full the chat is
        try:
            assert proc.stdin is not None and proc.stdout is not None
            try:
                proc.stdin.write(json.dumps({"event": "user", "message": {"content": prompt}}).encode() + b"\n")
                await proc.stdin.drain()
                proc.stdin.close()
            except ConnectionError:  # it ended before it read this: its result or exit code says why
                pass
            async for raw in proc.stdout:
                try:
                    ev = json.loads(raw)
                except ValueError:
                    continue
                t = ev.get("event")
                if t == "init":
                    chat = ev.get("conversation_id") or chat
                elif t == "step_update":
                    step = ev.get("step_update") or {}
                    kind, n = step.get("step_type"), step.get("step_index")
                    read = read or kind in ("agent_response", "tool")
                    if step.get("usage"):
                        steps[n] = step["usage"]
                    if kind == "agent_response":
                        size = step.get("usage") or size
                        if step.get("text_delta"):
                            retried = False  # it answers again: the next failure is news
                            runner._text(turn, step["text_delta"])
                        if step.get("state") == "DONE":
                            runner._flush(turn)
                    elif kind == "error_message" and not retried:  # it says no more than that, and again at each try
                        retried = True
                        runner._reason(turn, RETRYING)
                elif t == "result":
                    r = ev.get("result") or {}
                    if r.get("status") == "SUCCESS":
                        reported = True
                    else:
                        finish, error = "error", r.get("error") or f"antigravity ended with {r.get('status')}"
                        gone = bool(resumed) and not read and f'conversation "{resumed}" not found' in error
            await proc.wait()
            if proc.returncode not in (0, None) and finish != "error":
                err = (await proc.stderr.read()).decode(errors="replace")[-2000:] if proc.stderr else ""
                finish, error = "error", f"agy exited with {proc.returncode}: {err.strip() or 'no output'}"
        finally:
            await runner.cli_over(turn)
            runner._flush(turn)
            if gone:  # Antigravity has no such chat: a new one starts next, and nothing was read in it
                store.update("session", sid, {"metadata": {"antigravity_chat": None, "antigravity_seen": None}})
            given = {"antigravity_chat": chat, "antigravity_seen": sorted(seen | set(ids)), "antigravity_tail": tail,
                     "antigravity_began": began} if not gone and (reported or self._delivered(
                         runner, turn, chat, since, ending, read)) else {}
            store.update("session", sid, {"metadata": {"billing": billing, **given}})

        def used(key: str) -> int:
            return sum(int(u.get(key) or 0) for u in steps.values())

        usage = llm.Usage(input=used("input_tokens"), output=used("output_tokens"), cache_read=used("cache_read_tokens"),
                          requests=len(steps) or 1)
        store.update("message", msg["id"], {"finish": finish, "error": error, "cost": 0.0, "billing": billing,
                                            "tokens": {"input": usage.input, "output": usage.output,
                                                       "cache_read": usage.cache_read, "requests": usage.requests},
                                            "time": {"completed": runner_now()}})
        runner._account(sid, msg["id"], usage, 0.0)
        if size:
            model = cached_model(self.id, self.model)
            runner.context_used(sid, int(size.get("input_tokens") or 0) + int(size.get("cache_read_tokens") or 0),
                                model.context if model else None)
