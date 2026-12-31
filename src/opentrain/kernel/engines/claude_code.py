"""Claude Code as the engine, under the user's own login (``claude-code/<model>``).

Each turn runs ``claude -p`` once with: OpenTrain's system prompt for the agent, no built-in
tools (``--tools ""``), and OpenTrain's tools served to it by the MCP bridge
(``python -m opentrain.kernel.bridge``). Every tool call therefore comes back to this server, where
it is permission-checked, counted and recorded as a part of the current message, exactly as with
a direct API provider. The conversation continues across turns with ``--resume``.

Text and thinking stream from ``--include-partial-messages``. Steering input waits for the end of
the ``claude -p`` turn. User settings, hooks and plugins are not loaded (``--setting-sources ""``),
so a user's Claude Code configuration cannot change what the engine may do.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

from opentrain.kernel import llm
from opentrain.kernel.context import system_prompt
from opentrain.kernel.engines import effort_for, model_info
from opentrain.kernel.tool import ENGINE_TOKENS
from opentrain.kernel.turn_state import turn_state

if TYPE_CHECKING:
    from opentrain.kernel.loop import Runner, Turn

SERVER_NAME = "opentrain"
STOPS = {"error_max_turns": "Stopped: this turn reached the agent's limit of {steps} model calls in one turn."}
"""Claude Code's result subtypes for the limits OpenTrain passes it, said for the person."""
INIT_NOTE = ("Your tools are served by OpenTrain over MCP (names start with mcp__opentrain__). Use them for "
             "everything: there is no other shell or file access.")


ARG_MAX = 100_000
"""Bytes of a prompt passed as an argument; a longer one goes through stdin. Linux refuses to start a program with one
argument over 128 KiB, and a long message with the instructions before it can pass that."""


EARLIER = ("This session has not seen the chat so far. The person's messages follow, oldest first, without the replies "
           "they got: check `status` and `jobs` for what was done before doing any of it again.")


WINDOW_VAR = "CLAUDE_CODE_AUTO_COMPACT_WINDOW"
COMPACT_WINDOW = 400_000
"""The context size Claude Code is given to work in; it summarises older messages as it nears it (at 367,000 tokens in
2.1.358). This is its own default for models that hold 1M; it is set so that the chat can show it, since no event says
it, and its ``get_context_usage`` answered 967,000 where the run itself used 400,000."""


def _window(env: dict[str, str]) -> int:
    """The context size this run works in: the person's own setting, or ours, which ``env`` then carries."""
    if not env.get(WINDOW_VAR, "").isdigit():
        env[WINDOW_VAR] = str(COMPACT_WINDOW)
    return int(env[WINDOW_VAR])


USAGE_KEYS = ("inputTokens", "outputTokens", "cacheReadInputTokens", "cacheCreationInputTokens",
              "cacheCreationEphemeral5mInputTokens", "cacheCreationEphemeral1hInputTokens")
"""What a Claude Code result's ``modelUsage`` says per model, kept on the turn's message."""


def _billing(init: dict[str, Any]) -> str:
    return "subscription" if init.get("apiKeySource") == "none" else "api"


def _strings(x: Any) -> list[str]:
    if isinstance(x, str):
        return [x]
    return [s for v in (x.values() if isinstance(x, dict) else x if isinstance(x, list) else ()) for s in _strings(v)]


class ClaudeCodeProvider:
    id = "claude-code"
    kind = "agent"

    def __init__(self, model: str):
        self.model = model

    def _mcp_config(self, runner: Runner, sid: str, agent: Any) -> str:
        hub = runner.project.services["hub"]
        cfg = {"mcpServers": {SERVER_NAME: {
            "command": sys.executable, "args": ["-m", "opentrain.kernel.bridge"],
            "env": {"OPENTRAIN_SERVER": hub.url, "OPENTRAIN_SERVER_PASSWORD": hub.password,
                    "OPENTRAIN_SESSION": sid, "OPENTRAIN_DIRECTORY": str(runner.project.directory),
                    "OPENTRAIN_AGENT": agent.name, "OPENTRAIN_ENGINE": self.id, "PYTHONPATH": os.pathsep.join(sys.path)}}}}
        d = runner.project.state / "tmp"
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"mcp-{sid}.json"
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(cfg, f)
        return str(path)

    def _prompt(self, runner: Runner, sid: str, seen: set[str]) -> tuple[str, list[str]]:
        new, ids, answered = [], [], False
        for m in runner.project.messages(sid):
            if m["role"] == "assistant" and m.get("agent") != "system" and m["parts"]:
                answered = True
            # what came with a call's result was read by the engine that made the call: a new one, or one the chat
            # comes back to, is told it
            had = seen and m.get("answered_in_turn") and m.get("heard_by") in (None, self.id)
            if m["role"] in ("user", "synthetic") and m["id"] not in seen and not had:
                text = "\n".join(p.get("text", "") for p in m["parts"] if p["type"] == "text")
                new.append(f"<system-reminder>\n{text}\n</system-reminder>" if m["role"] == "synthetic" else text)
                ids.append(m["id"])
        # the same reminder again and again, from turns that failed before it was read, is said once
        parts = [t for i, t in enumerate(new) if not (t.startswith("<system-reminder>") and t in new[i + 1:])]
        if answered and not seen and len(parts) > 1:  # an engine new to the chat, or a new thread for a lost one
            parts.insert(0, f"<system-reminder>\n{EARLIER}\n</system-reminder>")
        return "\n\n".join(parts) or "Continue.", ids

    def _record(self, session: str) -> Path | None:
        """The CLI's own file of the session: what it resumes from, so what the model will see again."""
        home = os.environ.get("CLAUDE_CONFIG_DIR") or os.path.expanduser("~/.claude")
        return next(Path(home, "projects").glob(f"*/{session}.jsonl"), None)

    @staticmethod
    def _heard(entry: dict[str, Any]) -> Any:
        """What an entry of that file told the model (a prompt, a call's result), or None. Not Claude Code's
        ``queue-operation``, which holds a prompt it may never have sent."""
        return (entry.get("message") or {}).get("content") if entry.get("type") == "user" else None

    def _size(self, session: str | None) -> int:
        f = self._record(session) if session else None
        return f.stat().st_size if f else 0

    def _delivered(self, runner: Runner, turn: Turn, session: str | None, since: int, ending: str, read: bool) -> bool:
        """Whether a turn that was cut left its prompt (it ends with ``ending``) in the session, read from what the
        CLI added to its file past ``since``. No event says so: Claude Code saves the prompt about 0.1 s after it sent
        it, Codex before, and the first token comes seconds later. What the person wrote that was told with a call's
        result and is not there goes out again too. Without the file, ``read`` (the model answered) decides."""
        f = self._record(session) if session else None
        if f is None:
            return read
        told: list[str] = []
        with f.open("rb") as fh:
            fh.seek(since)
            for line in fh:
                try:
                    told += _strings(self._heard(json.loads(line)))
                except ValueError:  # cut while it was written
                    continue
        for mid, text in turn.handed:
            if not any(text in t for t in told):
                runner.store.update("message", mid, {"answered_in_turn": False})
        return any(ending in t for t in told)

    async def run_turn(self, runner: Runner, turn: Turn, agent: Any, ref: str) -> None:
        store, sid = runner.store, turn.session_id
        session = runner.project.session(sid)
        meta = session.get("metadata") or {}
        claude_session = meta.get("claude_session")
        resumed_from = claude_session
        # Claude Code's total_cost_usd is the running total of the resumed session, not this turn's: keep the last
        # total and record only what this turn added (summing totals counted the chat about 3x on 2026-12-08)
        before = float(meta.get("claude_cost_total") or 0.0) if claude_session else 0.0
        seen = set(meta.get("claude_seen") or [])
        prompt, ids = self._prompt(runner, sid, seen)
        ending = f"<system-reminder>{turn_state(runner.project, sid)}</system-reminder>"
        again = runner.retold(sid, self.id)
        prompt = "\n\n".join(x for x in (again, prompt, ending) if x)
        since = self._size(claude_session)
        tools = runner.tools_for(agent)  # every tool the agent may use; the bridge lists what is visible now
        allowed = ",".join(f"mcp__{SERVER_NAME}__{t.name}" for t in tools)
        piped = prompt.startswith("-") or len(prompt.encode()) > ARG_MAX  # "- a list" would be read as a flag
        argv = [shutil.which("claude") or "claude", "-p", *([] if piped else [prompt]), "--output-format", "stream-json", "--verbose",
                "--include-partial-messages", "--tools", "", "--mcp-config", self._mcp_config(runner, sid, agent),
                "--strict-mcp-config", "--setting-sources", "",
                "--system-prompt", system_prompt(runner.project, agent, [INIT_NOTE], sid)]
        if allowed:
            argv += ["--allowedTools", allowed]
        if self.model not in ("default", ""):
            argv += ["--model", self.model]
        if effort := effort_for(session, ref):
            argv += ["--effort", effort]
        # one turn of the CLI is bounded like one of ours: at most the agent's step limit of model calls
        argv += ["--max-turns", str(agent.steps)]
        if claude_session:
            argv += ["--resume", claude_session]
        else:
            claude_session = str(uuid.uuid4())
            argv += ["--session-id", claude_session]
        msg = store.create("message", {"session_id": sid, "role": "assistant", "agent": agent.name, "model": ref,
                                       "time": {"created": runner_now()}, "tokens": {"input": 0, "output": 0},
                                       "cost": 0.0})
        turn.message_id = msg["id"]
        env = {**os.environ, "MCP_TOOL_TIMEOUT": str(24 * 3600 * 1000), "MCP_TIMEOUT": "60000",
               "MAX_MCP_OUTPUT_TOKENS": str(ENGINE_TOKENS)}
        works_in = _window(env)
        proc = await asyncio.create_subprocess_exec(*argv, cwd=str(runner.project.directory), env=env,
                                                    stdin=asyncio.subprocess.PIPE if piped else asyncio.subprocess.DEVNULL,
                                                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                                                    limit=64 * 1024 * 1024, start_new_session=True)
        # told to end, it saves what it has not yet written to its session (2.1.353)
        runner.cli_started(turn, proc, self.id, saves=True)
        usage, cost, billing, finish, error = llm.Usage(), 0.0, "api", "stop", None
        reported = False  # a turn stopped before Claude Code's result event reports no total
        # Claude Code can be stopped before it saved the turn (right after ``init``): the session then does not
        # exist ("No conversation found") and its messages were never read, so neither is kept
        read = gone = False  # the model answered; the session it resumed is not there
        by_model: dict[str, dict[str, int]] = {}
        context, window = 0, min(works_in, model_info(ref).context)  # what the latest call read, and of how much
        try:
            if piped and proc.stdin is not None:
                proc.stdin.write(prompt.encode())
                proc.stdin.close()
            assert proc.stdout is not None
            async for raw in proc.stdout:
                try:
                    ev = json.loads(raw)
                except ValueError:
                    continue
                t = ev.get("type")
                if t == "system" and ev.get("subtype") == "init":
                    billing = _billing(ev)
                    if ev.get("session_id"):
                        claude_session = ev["session_id"]
                elif t == "system" and ev.get("subtype") == "compact_boundary":
                    held = ev.get("compact_metadata") or {}
                    runner.compacted(turn, held.get("pre_tokens") or context, held.get("post_tokens"), retell=self.id)
                elif t == "stream_event":
                    read = True
                    e = ev.get("event", {})
                    if e.get("type") == "content_block_delta":
                        d = e.get("delta", {})
                        if d.get("type") == "text_delta":
                            runner._text(turn, d.get("text", ""))
                        elif d.get("type") == "thinking_delta" and d.get("thinking"):
                            runner._reason(turn, d["thinking"])
                    elif e.get("type") == "message_start":
                        if turn.text_part:
                            runner._flush(turn)  # a new model message starts a new text part
                        u = (e.get("message") or {}).get("usage") or {}
                        context = sum(int(u.get(k) or 0) for k in
                                      ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
                        runner.context_used(sid, context, window)
                elif t == "result":
                    gone = bool(resumed_from and not read and ev.get("is_error")
                                and "No conversation found" in str(ev.get("errors") or ""))
                    u = ev.get("usage") or {}
                    usage = llm.Usage(input=u.get("input_tokens", 0) or 0, output=u.get("output_tokens", 0) or 0,
                                      cache_read=u.get("cache_read_input_tokens", 0) or 0,
                                      cache_write=u.get("cache_creation_input_tokens", 0) or 0)
                    usage.requests = int(ev.get("num_turns") or 0) or 1
                    # per model and per cache TTL: Claude Code writes the cache with the 1-hour TTL (2x input),
                    # and side calls (titles, summaries) run on other models; the turn's totals hide both
                    by_model = {name: {k: int((m or {}).get(k) or 0) for k in USAGE_KEYS}
                                for name, m in (ev.get("modelUsage") or {}).items()}
                    cost, reported = float(ev.get("total_cost_usd") or 0.0), True
                    holds = max((int((m or {}).get("contextWindow") or 0) for m in
                                 (ev.get("modelUsage") or {}).values()), default=0)
                    window = min(works_in, holds) if holds else window
                    if ev.get("is_error") or ev.get("subtype") not in (None, "success"):
                        finish, error = "error", STOPS.get(ev.get("subtype"), "").format(steps=agent.steps) or \
                            ev.get("result") or ev.get("subtype")
            await proc.wait()
            if proc.returncode not in (0, None) and finish != "error":
                err = (await proc.stderr.read()).decode(errors="replace")[-2000:] if proc.stderr else ""
                finish, error = "error", f"claude exited with {proc.returncode}: {err.strip() or 'no output'}"
        finally:
            await runner.cli_over(turn)
            runner._flush(turn)
            same = bool(resumed_from) and claude_session == resumed_from
            # a stopped turn has no total: keep the last one, or the next turn records the whole chat again
            # (12-09 to 12-14: each turn after an interruption recorded the running total; $125 kept for $48 spent)
            total = cost if reported or not same else before
            cost = (total - before) if same and total >= before else total
            if gone:  # Claude Code has no such session: a new one starts next, and nothing was read in it
                store.update("session", sid, {"metadata": {"claude_session": None, "claude_cost_total": None,
                                                           "claude_seen": None}})
            given = {"claude_session": claude_session, "claude_seen": sorted(seen | set(ids)),
                     "claude_cost_total": total} if not gone and (reported or self._delivered(
                         runner, turn, claude_session, since, ending, read)) else {"retell": self.id} if again else {}
            store.update("session", sid, {"metadata": {"billing": billing, **given}})
        store.update("message", msg["id"], {"finish": finish, "error": error, "cost": cost, "billing": billing,
                                            "tokens": {"input": usage.input, "output": usage.output,
                                                       "cache_read": usage.cache_read,
                                                       "cache_write": usage.cache_write,
                                                       "requests": usage.requests},
                                            "model_usage": by_model,
                                            "time": {"completed": runner_now()}})
        usage.cost = cost
        runner._account(sid, msg["id"], usage, cost if billing == "api" else 0.0)
        runner.context_used(sid, context, window)


def runner_now() -> float:
    import time

    return time.time()
