"""``ot <verb> [action] [key=value ...]``: the verbs from a shell, for an agent that has a shell and no MCP.

The call goes to the user's OpenTrain server like an MCP call does (``/api/outside/call``): the same
operation, checks, budget and record. Output is the operation's own text; the exit code is 1 when it
refused or failed, so ``&&`` chains stop where they should.

    ot help                      the verbs, one line each
    ot help data                 one verb: its actions and their arguments
    ot data search query="python code review" limit=5
    ot jobs logs job_id=job_123
    ot eval dataset name=support model=base --json '{"rows": 50}'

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
        "run": "run a recipe step as a job: train, build, sample, prompt version, command",
        "jobs": "list, status, logs (crash and fix first), wait, stop",
        "eval": "score on sealed rows, compare, try one prompt, why a run went as it did",
        "ship": "the gate: propose or promote, versions, use, export, history",
        "gpus": "what runs on GPUs and what it bills; stop, serve, restart"}


def help_text(verb: str | None) -> str:
    if verb is None:
        lines = ["ot <verb> [action] [key=value ...]   (ot help <verb>: its actions and their arguments)", ""]
        lines += [f"  {v:9} {LINE.get(v, '')}" for v in VERBS]
        return "\n".join(lines)
    from opentrain import ot
    from opentrain.kernel.tool import Registry
    from opentrain.kernel.tools import artifacts, coding, data, general, ops, recipe_design, research, train

    reg = Registry()
    for m in (general, ops, data, train, coding, artifacts, research, recipe_design):
        reg.add(*m.tools())
    ot.register(reg)
    t = reg.tools.get(verb)
    if t is None:
        return f"ot {verb}: {VERBS[verb][0]}"
    lines = [f"ot {verb}: {t.description}", "", "Arguments:"]
    for k, v in t.schema["properties"].items():
        if k != "action":
            lines.append(f"  {k}: {v.get('description', '').strip() or v.get('type', '')}")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    if argv and argv[0] == "help":
        print(help_text(argv[1] if len(argv) > 1 and argv[1] in VERBS else None))
        return 0
    verb, rest = argv[0], list(argv[1:])
    try:
        args = parse(verb, rest)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    from opentrain.app.client import ClientError

    try:
        r = _client().request("POST", "/api/outside/call", {"name": verb, "input": args}, timeout=7 * 24 * 3600)
    except (ClientError, RuntimeError) as exc:
        print(f"error: {getattr(exc, 'message', exc)}", file=sys.stderr)
        return 1
    print(r.get("output") or "(no output)")
    return 1 if r.get("is_error") else 0
