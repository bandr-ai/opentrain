"""What T3 Code saved about a chat it ran, for an agent whose own log leaves it out.

T3 Code keeps every run in ``~/.t3/userdata/statev2.sqlite``: a provider thread names the agent's own
session (``nativeThreadRef.nativeId``), and each of its ``command_execution`` turn items has the
command, output, exit code and times. Read only, and only to fill in what the agent's log lacks.
"""

from __future__ import annotations

import json
import sqlite3
from collections import defaultdict

from opentrain.data.traces import Step, ToolUse, Trace
from opentrain.data.traces.readers._util import connect_ro, home, parse_ts


def _commands(driver: str, session_id: str) -> dict[str, list[dict]]:
    """The session's commands as T3 saw them run: ``{command: [record, ...]}`` in order."""
    db = home() / ".t3" / "userdata" / "statev2.sqlite"
    out: dict[str, list[dict]] = defaultdict(list)
    if not db.is_file():
        return out
    try:
        con = connect_ro(db)
        try:
            threads = [
                thread for thread, body in con.execute(
                    "select provider_thread_id, payload_json from orchestration_v2_projection_provider_threads "
                    "where driver = ? and instr(payload_json, ?)", (driver, session_id))
                if (json.loads(body).get("nativeThreadRef") or {}).get("nativeId") == session_id
            ]
            for thread in threads:
                for (body,) in con.execute(
                        "select payload_json from orchestration_v2_projection_turn_items "
                        "where provider_thread_id = ? and type = 'command_execution' order by ordinal", (thread,)):
                    record = json.loads(body)
                    if record.get("providerTurnId"):  # without one it is T3's own step, not the agent's
                        out[str(record.get("input") or "").strip()].append(record)
        finally:
            con.close()
    except (sqlite3.Error, ValueError):
        return defaultdict(list)  # another T3 version, or a database that cannot be read: the log stands alone
    return out


def fill_results(trace: Trace, driver: str) -> None:
    """Give the trace's shell calls the output, exit code and times T3 recorded for them.

    A command is matched by its exact text, and only when the log and T3 saw it the same number of times:
    otherwise there is no telling which run a result belongs to, and a wrong pass is worse than none.
    """
    calls: dict[str, list[tuple[Step, ToolUse]]] = defaultdict(list)
    for step in trace.steps:
        for tool in step.tools:
            if tool.kind == "shell":
                calls[str(tool.args.get("command") or "").strip()].append((step, tool))
    if not calls:
        return
    saved = _commands(driver, trace.trace_id)
    for command, made in calls.items():
        records = saved.get(command, [])
        if len(records) != len(made):
            continue
        for (step, tool), record in zip(made, records, strict=True):
            code = record.get("exitCode")
            if tool.output is not None or not isinstance(code, int):
                continue  # the log has its own result, or the command never finished
            tool.output, tool.exit_code, tool.is_error = str(record.get("output") or ""), code, code != 0
            tool.started_at, tool.ended_at = parse_ts(record.get("startedAt")), parse_ts(record.get("completedAt"))
            step.at = step.at or tool.started_at
            trace.extra["results_from"] = "t3"
