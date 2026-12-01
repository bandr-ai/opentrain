"""OpenTrain's train tools, served over MCP (stdio) to the engine's model: ``python -m opentrain.mcp``.

The engine's reasoning runs in the user's own ``claude -p`` or ``codex exec``. That process gets a
shell and files for ordinary work, and these tools for the actions that cost money, touch the
evals or change what is live (plan: "Train tools"). The server side of every tool enforces the
Trainfile: a tool cannot spend past the budget, ask the evaluator more often than the cap, read
held-out content, or promote without the gate.

Tools are scoped by role. The trainer never gets a tool that reads held-out tasks; the evaluator
never gets one that trains. In agent mode the trainer's CLI also gets no shell and no file writes,
and reads under ``.opentrain`` are denied (``engine.agent``). Against a process running as the same
user with a shell, only a separate OS account or container for the held-out store is a true wall.

Protocol: JSON-RPC 2.0, one message per line, MCP methods ``initialize``, ``tools/list``,
``tools/call`` and ``ping``. No dependencies.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import __version__
from .trainfile import Trainfile, find, for_project, load  # noqa: F401

PROTOCOL = "2025-06-18"

TOOLS_BY_ROLE = {
    "trainer": ["record_query", "budget_status", "tasks_list", "tasks_mine", "sample_run", "data_build",
                "train_launch", "train_status", "train_cancel", "eval_request", "version_propose"],
    "evaluator": ["record_query", "budget_status", "heldout_lint", "eval_request"],
}




def _schema(props: dict[str, Any] | None = None, required: list[str] | None = None) -> dict[str, Any]:
    return {"type": "object", "properties": props or {}, "required": required or [], "additionalProperties": False}


SPECS: dict[str, tuple[str, dict[str, Any]]] = {
    "record_query": ("Past and current runs: triggers, data, recipes, spend, scores, gate decisions. "
                     "Memory across sessions; read it before choosing what to try.",
                     _schema({"run_id": {"type": "string"}, "last": {"type": "integer", "default": 5}})),
    "budget_status": ("Dollars committed and left in this budget period, per the Trainfile.", _schema()),
    "tasks_list": ("Training tasks: id, family, instruction preview, verifier command. Held-out tasks "
                   "are not listed and cannot be read.", _schema({"family": {"type": "string"}})),
    "tasks_mine": ("Build verified tasks from the user's sessions (cl/mine + bandits/certify), then "
                   "re-split held-out by date.", _schema({"include_repairable": {"type": "boolean"}})),
    "sample_run": ("Run a model n times on training tasks; each attempt is verified by the task's "
                   "tests. Metered against the budget. teacher: 'frontier' or 'base'.",
                   _schema({"task_ids": {"type": "array", "items": {"type": "string"}},
                            "n": {"type": "integer", "default": 4},
                            "teacher": {"type": "string", "description": "frontier, base, or a version id"}})),
    "data_build": ("Assemble the training set: per task, the shortest verified pass from each model that passed it, "
                   "as chat JSONL. Records exactly which tasks went in.",
                   _schema({"task_ids": {"type": "array", "items": {"type": "string"}}})),
    "train_launch": ("Launch fine-tuning on the Trainfile's backend and base model. The estimate is "
                     "reserved against the budget first; refused if it does not fit.",
                     _schema({"epochs": {"type": "integer"}, "lora_rank": {"type": "integer"},
                              "learning_rate": {"type": "number"}})),
    "train_status": ("A training job's state, progress and cost. When it succeeds the checkpoint is "
                     "registered as a new version (not live).", _schema({"job_id": {"type": "string"}}, ["job_id"])),
    "train_cancel": ("Stop a training job.", _schema({"job_id": {"type": "string"}}, ["job_id"])),
    "eval_request": ("Ask the evaluator to score a version on held-out tasks. Returns pass/fail and "
                     "time per task id only, never task content. Capped per run.",
                     _schema({"version": {"type": "string"}}, ["version"])),
    "version_propose": ("Submit a version to the promotion gate. The gate, not you, decides and deploys.",
                        _schema({"version": {"type": "string"}}, ["version"])),
    "heldout_lint": ("Re-run verifier controls on held-out tasks; ids and reasons only.", _schema()),
}


from .service import RunService, ToolError, _freeze_training_data  # noqa: E402,F401  (callers import these here)


class Server(RunService):
    """The training service over MCP: one role's tools, as JSON-RPC on stdio."""

    def __init__(self, state: Path, role: str, run_id: str | None, tf: Trainfile | None = None):
        if role not in TOOLS_BY_ROLE:
            raise ValueError(f"unknown role {role!r}")
        super().__init__(state, role, run_id, tf)
        self.handlers: dict[str, Callable[..., Any]] = {n: getattr(self, f"t_{n}") for n in TOOLS_BY_ROLE[role]}

    # ------------------------------------------------------------------ protocol

    def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name not in self.handlers:
            return {"content": [{"type": "text", "text": f"tool {name!r} is not available to the {self.role} role"}],
                    "isError": True}
        try:
            result = self.handlers[name](**(args or {}))
            return {"content": [{"type": "text", "text": json.dumps(result, indent=1, default=str)}]}
        except (ToolError, TypeError, ValueError, KeyError) as exc:
            return {"content": [{"type": "text", "text": f"refused: {exc}"}], "isError": True}
        except Exception as exc:  # noqa: BLE001 - report to the model; the server stays up
            return {"content": [{"type": "text", "text": f"error: {type(exc).__name__}: {exc}"}], "isError": True}

    def handle(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        method, mid = msg.get("method"), msg.get("id")
        if mid is None:  # a notification
            return None
        if method == "initialize":
            result: Any = {"protocolVersion": msg.get("params", {}).get("protocolVersion", PROTOCOL),
                           "capabilities": {"tools": {"listChanged": False}},
                           "serverInfo": {"name": "opentrain", "version": __version__}}
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": [{"name": n, "description": SPECS[n][0], "inputSchema": SPECS[n][1]}
                                for n in TOOLS_BY_ROLE[self.role]]}
        elif method == "tools/call":
            p = msg.get("params", {})
            result = self.call(p.get("name", ""), p.get("arguments") or {})
        else:
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"no method {method}"}}
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    def serve(self, stdin=sys.stdin, stdout=sys.stdout) -> None:
        for line in stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                stdout.write(json.dumps({"jsonrpc": "2.0", "id": None,
                                         "error": {"code": -32700, "message": "parse error"}}) + "\n")
                stdout.flush()
                continue
            try:
                reply = self.handle(msg)
            except Exception:  # noqa: BLE001 - one bad message never stops the server; it is logged
                traceback.print_exc(file=sys.stderr)
                reply = {"jsonrpc": "2.0", "id": msg.get("id"), "error": {"code": -32603, "message": "internal error"}}
            if reply is not None:
                stdout.write(json.dumps(reply, default=str) + "\n")
                stdout.flush()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="opentrain mcp", description="Serve OpenTrain's train tools over MCP stdio.")
    p.add_argument("--state", required=True, help="the .opentrain folder")
    p.add_argument("--role", choices=sorted(TOOLS_BY_ROLE), default="trainer")
    p.add_argument("--run", help="run id the tools record into (default: open a new run)")
    a = p.parse_args(argv)
    Server(Path(a.state), a.role, a.run).serve()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
