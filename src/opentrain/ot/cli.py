"""``ot <verb> [action] [key=value ...]``: the verbs from a shell, for an agent that has a shell and no MCP.

The call goes to the user's OpenTrain server like an MCP call does (``/api/outside/call``): the same
operation, checks, spend and record. From the shell of an OpenTrain agent it says which one (``OPENTRAIN_AGENT``),
so a subagent gets no verb here that it is refused as a tool. Output is the operation's own text; the exit code is 1 when it
refused or failed, so ``&&`` chains stop where they should.

    ot help                      the verbs, one line each
    ot help data                 one verb: its actions and their arguments
    ot help data import          one action in full: its rules, defaults, costs and every argument
    ot data search query="python code review" limit=5
    ot jobs logs job_id=job_123
    ot eval dataset name=support model=base --json '{"limit": 50, "split": "train"}'

A value is read as JSON when it parses (``limit=5``, ``public=true``, ``tags=["a","b"]``) and as text
otherwise. ``key=@file`` reads the value from a file.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from opentrain.ot import DEFAULTS, VERBS


def wants(argv: list[str], human: tuple[str, ...]) -> bool:
    """Whether ``argv`` is a verb call. A verb that is also a human command (``run``, ``traces``, ``gpus``,
    ``export``) is a verb call only when an action of it follows (``ot run dataset ...``)."""
    if not argv or argv[0] not in VERBS:
        return False
    if argv[0] not in human:
        return True
    return len(argv) > 1 and argv[1] in VERBS[argv[0]][1]


def parse(verb: str, rest: list[str]) -> dict[str, Any]:
    actions = VERBS[verb][1]
    args: dict[str, Any] = {}
    if rest and "=" not in rest[0] and not rest[0].startswith("--"):
        args["action"] = rest.pop(0)
    i = 0
    while i < len(rest):
        word = rest[i]
        if word == "--json" and i + 1 < len(rest):
            extra = json.loads(rest[i + 1])
            if not isinstance(extra, dict):
                raise ValueError("--json takes an object")
            args.update(extra)
            i += 2
            continue
        if "=" not in word:
            raise ValueError(f"`{word}` is not key=value. Actions of {verb}: {', '.join(actions)}")
        key, value = word.lstrip("-").split("=", 1)
        if value.startswith("@"):
            value = Path(value[1:]).read_text()
            args[key] = value
        else:
            try:
                args[key] = json.loads(value)
            except ValueError:
                args[key] = value
        i += 1
    if "action" not in args and verb not in DEFAULTS:
        raise ValueError(f"{verb} needs an action: {', '.join(actions)} (ot help {verb})")
    return args


def _client() -> Any:
    from opentrain.app.client import connect

    return connect(os.environ.get("OPENTRAIN_DIRECTORY") or os.getcwd())


LINE = {"ask": "ask the person: a question, an approval with its price, an API key",
        "plan": "this chat's plan, approved once by the person",
        "artifact": "pages beside the chat",
        "status": "where the project and chat stand; init; this chat's goal",
        "research": "search papers, model and dataset cards, the web",
        "data": "find the best public datasets, import, shape, grade, label, data card",
        "traces": "the person's own coding-agent logs: import, score, what goes wrong",
        "tasks": "verified coding tasks: mine, generate, prove, teach, seal",
        "recipe": "design this run's recipe (existing, datasets, papers), show, export, price it",
        "run": "run a recipe step in the background: ladder, dataset, build, train, sample, prompt version, command",
        "jobs": "list, status, logs (crash and fix first), wait, stop",
        "eval": "score on sealed rows, compare, try one prompt, why a run went as it did",
        "ship": "the gate: propose or promote, versions, use, export, history",
        "gpus": "what runs on GPUs and what it bills; stop, serve, restart"}


def help_text(verb: str | None, action: str | None = None) -> str:
    """``ot help``: every verb in a line; ``ot help <verb>``: its actions, their summaries and arguments, then each
    action in full; ``ot help <verb> <action>``: that action in full. Read from the server's own registry
    (``kernel.tools.add_all``), so every action the server has is here."""
    if verb is None:
        lines = ["ot <verb> [action] [key=value ...]   (ot help <verb> [action]: its actions in full)", ""]
        lines += [f"  {v:9} {LINE.get(v, '')}" for v in VERBS]
        return "\n".join(lines)
    from opentrain import ot
    from opentrain.kernel.tool import Registry, ToolError
    from opentrain.kernel.tools import add_all

    t = add_all(Registry()).tools.get(verb)
    if t is None or t.actions is None:
        return f"ot {verb}: {VERBS[verb][0]}"
    try:
        full = ot.explain(verb, t.actions, action)
    except ToolError as exc:
        return str(exc)
    if action:
        return full
    return f"ot {verb}: {t.description}\n\n{full}"
def main(argv: list[str]) -> int:
    if argv and argv[0] == "help":
        verb = argv[1] if len(argv) > 1 and argv[1] in VERBS else None
        print(help_text(verb, argv[2] if verb and len(argv) > 2 else None))
        return 0
    verb, rest = argv[0], list(argv[1:])
    try:
        args = parse(verb, rest)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    from opentrain.app.client import ClientError

    try:
        r = _client().request("POST", "/api/outside/call", {"name": verb, "input": args,
                                                                 "agent": os.environ.get("OPENTRAIN_AGENT", "")}, timeout=7 * 24 * 3600)
    except (ClientError, RuntimeError) as exc:
        print(f"error: {getattr(exc, 'message', exc)}", file=sys.stderr)
        return 1
    print(r.get("output") or "(no output)")
    return 1 if r.get("is_error") else 0
