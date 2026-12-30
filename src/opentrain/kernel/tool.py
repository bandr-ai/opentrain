"""Tools: what the engine's model can call, and how a call is run.

A tool is a name, a description, a JSON schema and an ``execute`` function (sync functions run in
a worker thread). ``permission`` maps an input to the (action, resource) pairs the call needs; the
permission service decides allow / ask / deny for each before ``execute`` runs. Outputs are
clipped, head and tail kept, so one noisy command cannot flood the context; the whole output is saved to a
file the agent can read back, so nothing in the middle is lost.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from opentrain.kernel.project import Project

MAX_OUTPUT = 30_000
ENGINE_TOKENS = 40_000
"""What Claude Code and Codex are told a tool's result may hold. Results are cut here, where the rest is saved to a
file; an engine's own smaller cap (Codex 10,000 tokens, Claude Code 25,000) would cut them again, unsaid."""
TOLD_WITH = 1_500
"""Bytes left free under an engine's cap on a result (``ToolContext.result_bytes``) for what is added after it was
cut: a note of the loop guard, news of a job."""


class ToolError(Exception):
    """A refusal or failure the model should read and adapt to."""


@dataclass
class ToolResult:
    output: str
    title: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolContext:
    project: Project
    session_id: str
    message_id: str
    call_id: str
    agent: Any  # agent.Agent
    part_id: str = ""
    abort: asyncio.Event = field(default_factory=asyncio.Event)
    loop: asyncio.AbstractEventLoop | None = None
    plan_step: str | None = None  # the approved plan step this call's job runs under (set by the plan gate)
    plan_view: Any = None  # the plan as this call's last ask read it (``plan.View``), reused while it is unchanged
    for_item: str | None = None  # the work item or plan step this call's job is for (its ``item`` argument)
    result_bytes: int | None = None  # the most bytes of a result its engine passes on whole (None: ENGINE_TOKENS)

    def progress(self, **metadata: Any) -> None:
        """Update this call's live metadata (shown by clients while it runs)."""
        if self.part_id:
            self.project.store.update("part", self.part_id, {"tool": {"metadata": metadata}})

    async def ask(self, action: str, resources: list[str], *, metadata: dict | None = None,
                  always: list[str] | None = None) -> None:
        """Check permission; raises PermissionRejected. Pauses for the user when the answer is ask."""
        perms = self.project.services.get("permissions")
        if perms is not None:
            await perms.assert_allowed(self, action, resources, metadata=metadata or {}, always=always)

Execute = Callable[..., Any]


@dataclass
class Tool:
    name: str
    description: str
    schema: dict[str, Any]
    execute: Execute  # (ctx, **input) -> ToolResult | str | dict
    permission: Callable[[dict[str, Any]], list[tuple[Any, ...]]] | None = None  # (action, resource[, metadata])
    title: Callable[[dict[str, Any]], str] | None = None
    group: str = "general"  # "general" | "train" | "mcp"
    actions: dict[str, Tool] | None = None  # a verb (``opentrain.ot``): its actions, each an internal tool
    verbatim: bool = False  # its result is mostly someone else's words (files, rows, traces, a page): never `speak`-ed
    changes_state: bool = False  # a completed call is progress (files, the plan, data, versions; not reads or jobs)
    max_output: int | None = None  # characters of its result shown before the middle is saved to a file (MAX_OUTPUT)
    judges: tuple[str, ...] = ()  # arguments it checks itself: a wrong one is a note in its result, not a refusal
    binds: bool = False  # takes ``item``: the work item or plan step its job is for (``kernel.worklist``)

    def spec(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "schema": self.schema, "group": self.group}


def schema(props: dict[str, Any] | None = None, required: list[str] | None = None) -> dict[str, Any]:
    return {"type": "object", "properties": props or {}, "required": required or [], "additionalProperties": False}


def _bytes(text: str) -> int:
    return len(text.encode(errors="surrogatepass"))


def clip(text: str, limit: int = MAX_OUTPUT, saved: tuple[str, int, int] | None = None, reads: bool = True,
         most: int | None = None) -> str:
    """``text`` within ``limit`` characters, head and tail kept. ``saved``: where the whole of it was written and
    how many lines that file has and its longest line, so the middle is not lost but one ``read`` or ``grep`` away.
    ``reads``: the agent can ``read`` and ``grep``; one that cannot is told to narrow the call instead. ``most``: the
    bytes all of it, the note too, may take."""
    if most is not None:
        limit = min(limit, most)
        while (over := _bytes(out := clip(text, limit, saved, reads)) - most) > 0 and limit > 1:
            limit = max(1, limit - over // 4 - 1)  # a character is at most 4 bytes
        return out
    if len(text) <= limit:
        return text
    head, tail = text[: limit * 2 // 3], text[-limit // 3:]
    cut = len(text) - len(head) - len(tail)
    if not reads:
        note = (f"[{cut} characters cut from the middle: make the call again narrower (fewer rows, a filter, a "
                "smaller limit) for the part you need]")
    elif saved:
        path, lines, longest = saved
        note = (f"[{cut} characters not shown here. The whole output is saved, exactly, at {path} ({lines} lines): "
                "`read` it with offset and limit, or `grep` it, for the part you need"
                + (f"; its longest line is {longest} characters and `read` shows {READ_LINE} of a line, so parse "
                   "that one in the shell (python, jq)" if longest > READ_LINE else "") + ".]")
    else:
        note = f"[{cut} characters cut]"
    return f"{head}\n\n... {note} ...\n\n{tail}"


SPILL_DIR = "tool-output"
"""Under the project's state folder: the full text of tool results too long to show inline, one file per call."""

READ_LINE = 2000
"""How much of one line ``read`` shows (``tools/general.py`` ``MAX_LINE``): a saved result stays exactly as it
was, and the note says when a line is longer than this."""

SPILL_MAX = 20_000_000
"""Characters of one result saved at most: past it, its head and tail, and where it was cut."""


def _spill(ctx: ToolContext | None, whole: str) -> tuple[str, int, int] | None:
    """Write a result too long to show inline, exactly, to a file the agent can read back: (where, its line count,
    its longest line), or None when it could not be saved."""
    if ctx is None:
        return None
    try:
        d = Path(ctx.project.state) / SPILL_DIR / (ctx.session_id or "outside")
        d.mkdir(parents=True, exist_ok=True)
        name = re.sub(r"[^A-Za-z0-9_.-]", "_", ctx.call_id or ctx.part_id or "") or f"{time.time_ns()}"
        path = d / f"{name}.txt"
        if len(whole) > SPILL_MAX:
            whole = (f"{whole[: SPILL_MAX * 2 // 3]}\n\n... [cut at {SPILL_MAX} characters: the result was "
                     f"{len(whole)}] ...\n\n{whole[-SPILL_MAX // 3:]}")
        path.write_text(whole)
        return str(path), whole.count("\n") + 1, max(map(len, whole.split("\n")))
    except (OSError, AttributeError, TypeError):  # no state folder (a bare context in tests): clip as before
        return None


def _normalize(result: Any, ctx: ToolContext | None = None, limit: int | None = None) -> ToolResult:
    """A tool's return value as the agent sees it. Past ``limit`` characters the head and tail are shown and the
    whole is saved (structured results indented, long lines broken), its path in ``metadata["full_output"]`` so
    the web UI can show all of it when the call is opened."""
    limit = MAX_OUTPUT if limit is None else limit
    most = ctx.result_bytes - TOLD_WITH if ctx is not None and ctx.result_bytes else None
    structured = not isinstance(result, (ToolResult, str))
    if isinstance(result, ToolResult):
        text, title, metadata = result.output, result.title, result.metadata
    elif isinstance(result, str):
        text, title, metadata = result, None, {}
    else:
        text, title, metadata = json.dumps(result, indent=1, default=str), None, {}
    if len(text) <= limit and (most is None or _bytes(text) <= most):
        return ToolResult(text, title, metadata)
    saved = _spill(ctx, json.dumps(result, indent=1, ensure_ascii=False, default=str) if structured else text)
    if saved:
        metadata = {**metadata, "full_output": saved[0]}
    return ToolResult(clip(text, limit, saved, _reads(ctx), most), title, metadata)


def fit(ctx: ToolContext, text: str, most: int, name: str) -> str:
    """``text`` as it is within ``most`` bytes; else its head and tail, the whole saved under ``name``."""
    if _bytes(text) <= most:
        return text
    return clip(text, most, _spill(replace(ctx, call_id=name), text), _reads(ctx), most)


def _reads(ctx: ToolContext | None) -> bool:
    """Whether the calling agent can ``read`` and ``grep`` a saved result back (the recipe agent cannot)."""
    perms = ctx.project.services.get("permissions") if ctx is not None else None
    return perms is None or not (perms.hidden(ctx.agent, "read") or perms.hidden(ctx.agent, "grep"))


def validate(tool: Tool, args: dict[str, Any]) -> dict[str, Any]:
    """Check a call's arguments against the tool's schema before anything runs: types, allowed values,
    required and unknown keys, nested objects and lists. A mismatch is a ToolError naming the argument and
    the shape it needs. Optional arguments sent as null count as left out."""
    if not isinstance(args, dict):
        raise ToolError("arguments must be a JSON object")
    if "_invalid_json" in args:
        raise ToolError("the arguments were not valid JSON; send them again")
    args = {k: v for k, v in args.items() if v is not None or k in tool.schema.get("required", [])}
    props = tool.schema.get("properties", {})
    missing = [k for k in tool.schema.get("required", []) if k not in args]
    if missing:
        raise ToolError(f"missing required argument(s): {', '.join(missing)}")
    if tool.schema.get("additionalProperties") is False:
        extra = [k for k in args if k not in props]
        if extra:
            raise ToolError(f"unknown argument(s): {', '.join(extra)}; expected {', '.join(props) or 'none'}")
    for k, v in args.items():
        if k in props and k not in tool.judges:
            problem = mismatch(v, props[k], k)
            if problem:
                raise ToolError(problem)
    return args


_TYPES: dict[str, tuple[type, ...]] = {"string": (str,), "boolean": (bool,), "object": (dict,), "array": (list,),
                                       "number": (int, float), "integer": (int,), "null": (type(None),)}


def _shape(schema: dict[str, Any]) -> str:
    """The shape a schema asks for, in words: "a string", "one of a, b", "a list of objects"."""
    if schema.get("enum"):
        return "one of " + ", ".join(json.dumps(e) for e in schema["enum"])
    t = schema.get("type")
    if isinstance(t, list):
        return " or ".join(_shape({**schema, "type": x}) for x in t)
    if t == "array":
        inner = schema.get("items")
        return f"a list of {_shape(inner)[2:]}s" if isinstance(inner, dict) and inner.get("type") else "a list"
    if t == "object":
        keys = ", ".join(schema.get("properties", {}))
        return f"an object ({keys})" if keys else "an object"
    return {"integer": "a whole number", "number": "a number", "string": "a string", "boolean": "true or false",
            "null": "null"}.get(str(t), "a value of the right kind")


def _is(value: Any, t: str) -> bool:
    if t == "integer":
        return (isinstance(value, int) and not isinstance(value, bool)) or (
            isinstance(value, float) and value.is_integer())
    if t == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return isinstance(value, _TYPES.get(t, (object,)))


def mismatch(value: Any, schema: Any, where: str) -> str | None:
    """Why ``value`` does not fit ``schema`` (naming the argument at ``where``), or None. Keywords it does
    not know (anyOf, patterns, ...) are left to the tool itself."""
    if not isinstance(schema, dict):
        return None
    t = schema.get("type")
    if t is not None:
        kinds = t if isinstance(t, list) else [t]
        if not any(_is(value, k) for k in kinds if isinstance(k, str)):
            got = "a list" if isinstance(value, list) else "an object" if isinstance(value, dict) else \
                f"{type(value).__name__} {json.dumps(value, default=str)[:60]}"
            return f"argument `{where}` must be {_shape(schema)}; got {got}"
    if "enum" in schema and value not in schema["enum"]:
        return f"argument `{where}` must be {_shape(schema)}; got {json.dumps(value, default=str)[:60]}"
    if isinstance(value, dict):
        props = schema.get("properties", {})
        missing = [k for k in schema.get("required", []) if k not in value]
        if missing:
            return f"argument `{where}` is missing {', '.join(missing)}; it must be {_shape(schema)}"
        if schema.get("additionalProperties") is False:
            extra = [k for k in value if k not in props]
            if extra:
                return f"argument `{where}` has unknown key(s) {', '.join(extra)}; it must be {_shape(schema)}"
        for k, v in value.items():
            if k in props and v is not None:
                problem = mismatch(v, props[k], f"{where}.{k}")
                if problem:
                    return problem
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        for n, item in enumerate(value):
            problem = mismatch(item, schema["items"], f"{where}[{n}]")
            if problem:
                return problem
    return None


async def run(tool: Tool, ctx: ToolContext, args: dict[str, Any],
              begin: Callable[[], None] | None = None,
              late: Callable[[asyncio.Task], None] | None = None) -> ToolResult:
    """``_run``, reading only this chat's work (``scope``)."""
    from opentrain import scope

    with scope.chat(getattr(ctx, "project", None), getattr(ctx, "session_id", None)):
        return await _run(tool, ctx, args, begin, late)


async def _run(tool: Tool, ctx: ToolContext, args: dict[str, Any],
               begin: Callable[[], None] | None, late: Callable[[asyncio.Task], None] | None) -> ToolResult:
    """``begin`` is called once the call is allowed, as the tool starts its work. A tool that runs in a thread cannot
    be stopped: when its call is cancelled, ``late`` is given the task that ends with its result."""
    args = validate(tool, args)
    if tool.binds:
        ctx.for_item = args.pop("item", None) or ctx.for_item
    for action, resource, *more in (tool.permission(args) if tool.permission else [(tool.name, "*")]):
        # a third item adds to what the ask card and the approval check know (a publish's repo and visibility)
        await ctx.ask(action, [resource], metadata={"tool": tool.name, "input": args, **(more[0] if more else {})})
    if begin is not None:
        begin()
    from opentrain.kernel import plan

    call = plan.Call(tool.name, args)  # a plan step this call takes is its own until it links a job or ends
    token = plan.CALL.set(call)
    try:
        if inspect.iscoroutinefunction(tool.execute):
            result = await tool.execute(ctx, **args)
        else:
            ctx.loop = asyncio.get_running_loop()
            stopped = threading.Event()

            def execute() -> Any:
                if stopped.is_set():  # it was still waiting for a free thread
                    raise ToolError("stopped before it ran")
                return tool.execute(ctx, **args)

            work = ctx.loop.create_task(asyncio.to_thread(execute))
            try:
                result = await asyncio.shield(work)
            except asyncio.CancelledError:
                stopped.set()

                async def ending() -> ToolResult:
                    return _filed(_normalize(await work, ctx, tool.max_output), ctx, call)

                if late is not None:
                    late(ctx.loop.create_task(ending()))
                raise
    finally:
        call.ended = True
        plan.CALL.reset(token)
    return _filed(_normalize(result, ctx, tool.max_output), ctx, call)


def _filed(result: ToolResult, ctx: ToolContext, call: Any) -> ToolResult:
    """Every call that started a job says which plan step the job went on, or asks for it, whatever tool it was."""
    job_id = (result.metadata or {}).get("job_id")
    if not job_id or getattr(ctx, "project", None) is None:
        return result
    try:
        from opentrain.kernel import plan

        job = ctx.project.store.get("job", job_id) or {}
        if float((job.get("time") or {}).get("created") or 0) < call.began:
            return result  # it only looked at a job
        line = plan.filed(ctx.project, ctx.session_id, job_id, bool(ctx.for_item))
        if line and line not in result.output:
            result.output += "\n" + line
    except Exception:  # noqa: BLE001 - a line about the job, never a reason its call fails
        logging.getLogger("opentrain").warning("could not say where job %s was filed", job_id, exc_info=True)
    return result


class Registry:
    """The tools available in one project: built-ins, train tools, and MCP servers' tools."""

    def __init__(self) -> None:
        self.tools: dict[str, Tool] = {}

    def add(self, *tools: Tool) -> None:
        for t in tools:
            self.tools[t.name] = t

    def remove(self, name: str) -> None:
        self.tools.pop(name, None)

    def get(self, name: str) -> Tool:
        if name not in self.tools:
            raise ToolError(f"unknown tool {name!r}")
        return self.tools[name]

    def for_agent(self, agent: Any, perms: Any = None, packs: set[str] | None = None) -> list[Tool]:
        """Tools this agent may see: the harness tools and the verbs (``opentrain.ot``), each verb showing only
        the actions the agent may use; tools from MCP servers too. The same list on every turn: it never grows
        with a skill, so the prompt cache holds. Internal operations are reached through their verb. ``packs``
        is accepted and ignored (tool packs are gone)."""
        from opentrain.ot import INTERNAL, view

        out = []
        rules = perms.rules(agent) if perms is not None else None  # read once for every tool
        for t in self.tools.values():
            if t.name in INTERNAL:
                continue
            if t.actions is not None:
                v = view(t, agent, perms, rules)
                if v is not None:
                    out.append(v)
                continue
            if perms is not None and perms.hidden(agent, t.name, rules):
                continue
            out.append(t)
        return sorted(out, key=lambda t: (t.group != "general", t.name))
