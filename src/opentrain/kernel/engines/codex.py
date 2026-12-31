"""Codex as the engine, under the user's own ChatGPT login (``codex/<model>``).

The same shape as ``claude-code``: each turn runs the user's installed Codex CLI once (``codex exec
--json``), with OpenTrain's tools served to it by the MCP bridge, so every OpenTrain tool call comes back
to this server where it is recorded, counted and checked like any other. The conversation continues
across turns with ``codex exec resume <thread>``. No token is read or reused: Codex signs in itself
(``codex login``, with ChatGPT or an API key), exactly as when the person runs it.

Codex always has its own shell. The whole Codex process therefore runs inside OpenTrain's sandbox
(``core.sandbox``), the one the agent's own shell uses: whatever Codex runs cannot read the sealed
held-out tasks, the event log or OpenTrain's saved credentials. Codex's own sandbox and approvals are
off (nothing ever stops to ask), and its user config, hooks and plugins are not loaded.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

from opentrain.kernel import llm
from opentrain.kernel.engines import effort_for
from opentrain.kernel.engines.agents import AGENTS, cached_model, models_for
from opentrain.kernel.engines.claude_code import ARG_MAX, INIT_NOTE, SERVER_NAME, ClaudeCodeProvider, runner_now
from opentrain.kernel.engines.standing import opened
from opentrain.kernel.turn_state import turn_state

if TYPE_CHECKING:
    from opentrain.kernel.loop import Runner, Turn


def codex_path() -> str | None:
    """The user's Codex CLI: on PATH, or where npm puts it in ~/.local/node."""
    found = shutil.which("codex")
    if found:
        return found
    for cand in ("~/.local/node/bin/codex", "~/.npm-global/bin/codex", "/opt/homebrew/bin/codex"):
        p = os.path.expanduser(cand)
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


def signed_in() -> str | None:
    """How Codex is signed in ("chatgpt" or "api key"), or None. Reads only the login mode, never a token."""
    home = os.environ.get("CODEX_HOME") or os.path.expanduser("~/.codex")
    try:
        with open(os.path.join(home, "auth.json")) as f:
            mode = (json.load(f) or {}).get("auth_mode")
    except (OSError, ValueError):
        return "api key" if os.environ.get("OPENAI_API_KEY") else None
    return {"chatgpt": "chatgpt", "apikey": "api key", "api_key": "api key"}.get(str(mode), str(mode) if mode else None)


def turn_cost(model: str, usage: llm.Usage, billing: str) -> float:
    """What a Codex turn cost. Under a ChatGPT login it is part of the person's plan, so nothing here; billed to an
    API key it is the tokens at the model's OpenAI price (0 for a model OpenTrain has no price for, such as
    Codex's unnamed default)."""
    if billing != "api":
        return 0.0
    from opentrain.kernel.engines import model_info

    return model_info(f"openai/{model}").price(usage)


class Rollout:
    """What Codex writes in its own file of a thread about tokens. Its events say less: ``turn.completed`` holds the
    whole thread's total on a resumed thread (``codex exec`` 0.177 to 0.180 counts from zero in each process), and none
    says what one model call read."""

    def __init__(self, path: Path | None, at: int = 0, used: int = 0):
        self.path, self.at = path, at
        self.total: dict[str, int] | None = None  # the thread's tokens so far
        self.used, self.window = used, 0  # what the latest model call read, and the size the thread is kept under

    def read(self) -> list[int]:
        """Take in the lines written since the last read. Returns what the thread held each time its older messages
        were summarised in them."""
        summaries: list[int] = []
        if self.path is None:
            return summaries
        with self.path.open("rb") as f:
            f.seek(self.at)
            for line in f:
                if not line.endswith(b"\n"):  # still being written
                    break
                self.at += len(line)
                if b'"token_count"' not in line and b'"compacted"' not in line:
                    continue
                entry = json.loads(line)
                info = (entry.get("payload") or {}).get("info")
                if entry.get("type") == "compacted":
                    summaries.append(self.used)
                elif entry.get("type") == "event_msg" and info:
                    self.total = info["total_token_usage"]
                    self.used = info["last_token_usage"]["input_tokens"] or self.used
                    self.window = info.get("model_context_window") or 0
        return summaries


def thread_usage(total: dict[str, int], before: dict[str, int]) -> llm.Usage:
    """What was added to a thread's total since ``before``. A total that fell was started again (Codex's own
    ``event_processor_with_jsonl_output.rs`` allows for a compaction doing so)."""
    if total["input_tokens"] < before.get("input_tokens", 0):
        before = {}
    new = {k: total.get(k, 0) - before.get(k, 0) for k in ("input_tokens", "cached_input_tokens", "output_tokens")}
    return llm.Usage(input=new["input_tokens"] - new["cached_input_tokens"],  # the cached ones are counted in both
                     output=new["output_tokens"], cache_read=new["cached_input_tokens"])


class CodexProvider(ClaudeCodeProvider):
    id = "codex"
    kind = "agent"

    def argv(self, runner: Runner, sid: str, agent: Any, prompt: str, thread: str | None) -> list[str]:
        from opentrain.evals.runtime.headless import _codex_mcp_overrides
        from opentrain.kernel.sandbox import wrap
        from opentrain.kernel.tool import ENGINE_TOKENS

        mcp = self._mcp_config(runner, sid, agent)
        exe = codex_path() or "codex"
        head = [exe, "exec"] + (["resume", thread] if thread else [])
        argv = [*head, "--json", "--skip-git-repo-check", "--ignore-user-config",
                "--dangerously-bypass-approvals-and-sandbox",  # OpenTrain's sandbox is around the whole process
                "-c", "approval_policy=\"never\"", "-c", f"tool_output_token_limit={ENGINE_TOKENS}",
                *_codex_mcp_overrides(mcp),
                # its own limit on a tool call is short: past it a `jobs wait` or a long shell's result is dropped
                "-c", f"mcp_servers.{SERVER_NAME}.tool_timeout_sec={24 * 3600}"]
        if not thread:
            argv += ["-C", str(runner.project.directory)]
        if self.model not in ("default", ""):
            argv += ["-m", self.model]
        if effort := effort_for(runner.project.session(sid), f"{self.id}/{self.model}"):
            argv += ["-c", f'model_reasoning_effort="{effort}"']
        argv.append("-" if len(prompt.encode()) > ARG_MAX else prompt if not prompt.startswith("-") else " " + prompt)
        return wrap(argv)

    def _record(self, session: str) -> Path | None:
        home = os.environ.get("CODEX_HOME") or os.path.expanduser("~/.codex")
        return next(Path(home, "sessions").glob(f"*/*/*/rollout-*-{session}.jsonl"), None)

    @staticmethod
    def _heard(entry: dict[str, Any]) -> Any:
        p = entry.get("payload") or {}
        if entry.get("type") != "response_item":
            return None
        return p.get("content") if p.get("role") == "user" else p.get("output")

    async def run_turn(self, runner: Runner, turn: Turn, agent: Any, ref: str) -> None:
        store, sid = runner.store, turn.session_id
        session = runner.project.session(sid)
        meta = session.get("metadata") or {}
        thread = meta.get("codex_thread")
        seen = set(meta.get("codex_seen") or [])
        prompt, ids = self._prompt(runner, sid, seen)
        ending = f"<system-reminder>{turn_state(runner.project, sid)}</system-reminder>"
        since = self._size(thread)
        rollout = Rollout(self._record(thread) if thread else None, since, (session.get("context") or {}).get("used", 0))
        # the thread's total at the last turn that was recorded: a turn cut short is counted with the next one
        before = meta.get("codex_total") if thread else {}
        if before is None:  # a thread from before it was kept
            earlier = Rollout(rollout.path)
            earlier.read()
            before = earlier.total or {}

        def watch() -> None:
            if rollout.path is None and thread:
                rollout.path = self._record(thread)
            for held in rollout.read():
                runner.compacted(turn, held)
            if rollout.window:
                runner.context_used(sid, rollout.used, rollout.window)

        prompt, told = opened(runner, sid, agent, "codex", thread, f"{prompt}\n\n{ending}", [INIT_NOTE])
        msg = store.create("message", {"session_id": sid, "role": "assistant", "agent": agent.name, "model": ref,
                                       "time": {"created": runner_now()}, "tokens": {"input": 0, "output": 0},
                                       "cost": 0.0})
        turn.message_id = msg["id"]
        env = {**os.environ, "MCP_TOOL_TIMEOUT": str(24 * 3600 * 1000)}
        if session.get("effort") and not cached_model(self.id, self.model):
            # which levels this model takes is in Codex's own list, and nothing has read it since the server started
            await asyncio.to_thread(models_for, AGENTS[self.id])
        argv = self.argv(runner, sid, agent, prompt, thread)
        piped = argv[-1] == "-"
        proc = await asyncio.create_subprocess_exec(*argv,
                                                    cwd=str(runner.project.directory), env=env,
                                                    stdin=asyncio.subprocess.PIPE if piped else asyncio.subprocess.DEVNULL,
                                                    stdout=asyncio.subprocess.PIPE,
                                                    stderr=asyncio.subprocess.PIPE, limit=64 * 1024 * 1024,
                                                    start_new_session=True)
        runner.cli_started(turn, proc, self.id)
        usage, finish, error = llm.Usage(), "stop", None
        read = reported = False  # the model answered; the turn ended by itself
        billing = "subscription" if signed_in() == "chatgpt" else "api"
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
                watch()
                t = ev.get("type")
                item = ev.get("item") or {}
                reported = reported or t == "turn.completed"
                if reported or (item and item.get("type") != "error"):  # an error item is a CLI warning
                    read = True
                if t == "thread.started" and ev.get("thread_id"):
                    thread = ev["thread_id"]
                elif t == "item.completed" and item.get("type") == "agent_message":
                    runner._text(turn, (item.get("text") or "") + "\n")
                    runner._flush(turn)
                elif t == "item.completed" and item.get("type") == "reasoning" and item.get("text"):
                    runner._reason(turn, item["text"])
                elif t == "item.started" and item.get("type") == "command_execution":
                    turn.own_calls.add(item.get("id"))
                elif t == "item.completed" and item.get("type") == "command_execution":
                    turn.own_calls.discard(item.get("id"))
                    # Codex's own shell (inside OpenTrain's sandbox): shown, so nothing it does is hidden
                    runner._reason(turn, f"ran `{str(item.get('command', ''))[:300]}` "
                                         f"(exit {item.get('exit_code')})")
                elif t == "turn.completed":
                    u = ev.get("usage") or {}
                    cached = u.get("cached_input_tokens", 0) or 0  # counted inside input_tokens too
                    usage = llm.Usage(input=max(0, (u.get("input_tokens", 0) or 0) - cached),
                                      output=u.get("output_tokens", 0) or 0, cache_read=cached)
                elif t in ("turn.failed", "error"):
                    finish = "error"
                    error = (ev.get("error") or {}).get("message") if isinstance(ev.get("error"), dict) else \
                        (ev.get("message") or str(ev.get("error") or "codex failed"))
            await proc.wait()
            watch()
            if proc.returncode not in (0, None) and finish != "error":
                err = (await proc.stderr.read()).decode(errors="replace")[-2000:] if proc.stderr else ""
                finish, error = "error", f"codex exited with {proc.returncode}: {err.strip() or 'no output'}"
        finally:
            await runner.cli_over(turn)
            runner._flush(turn)
            counted = {"codex_total": before}
            if not read and "no rollout found" in (error or ""):  # Codex has no such thread (an early Stop, a
                # deleted log): a new one starts next, and nothing was read in it
                counted = {}
                store.update("session", sid, {"metadata": {"codex_thread": None, "codex_seen": None,
                                                           "codex_total": None}})
            given = {"codex_thread": thread, "codex_seen": sorted(seen | set(ids)), **told} if \
                reported or self._delivered(runner, turn, thread, since, ending, read) else {}
            store.update("session", sid, {"metadata": {"billing": billing, **counted, **given}})
        if rollout.total:
            usage = thread_usage(rollout.total, before)
            store.update("session", sid, {"metadata": {"codex_total": rollout.total}})
        cost = turn_cost(self.model, usage, billing)
        store.update("message", msg["id"], {"finish": finish, "error": error, "cost": cost, "billing": billing,
                                            "tokens": {"input": usage.input, "output": usage.output,
                                                       "cache_read": usage.cache_read},
                                            "time": {"completed": runner_now()}})
        runner._account(sid, msg["id"], usage, cost)
