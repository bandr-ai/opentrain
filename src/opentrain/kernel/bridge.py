"""The MCP bridge: serves a session's OpenTrain tools to an agent provider (Claude Code, Codex, Cursor, Antigravity).

Started by the provider as ``python -m opentrain.kernel.bridge`` with the server url, password,
session and directory in its environment. ``tools/list`` asks the server which tools the
session's agent may see; ``tools/call`` posts the call to the server, which checks permission,
runs it (a repeated costly call once), records it in the session and returns the output. The bridge
makes no decisions: it only hands the calls over in the order the provider sent them.

Protocol: JSON-RPC 2.0, one message per line (MCP stdio).
"""

from __future__ import annotations

import json
import os
import sys
import threading
import uuid
from typing import Any

from opentrain import __version__
from opentrain.app.client import Client, ClientError

PROTOCOL = "2025-06-18"

def side_by_side(spec: dict[str, Any], engine: str) -> dict[str, Any]:
    """The hint for OpenTrain's own CLI sessions. Claude Code and Codex send the calls of one reply together only for
    tools marked read-only, and one at a time otherwise.

    Claude Code has no tools but OpenTrain's and sends a reply's calls in the order written, so every tool is marked:
    the server, which knows the action of each call, then decides what waits for what (``kernel/loop.py``
    ``_start_call``), and a plain read of a verb that can also write does not wait. Codex has a shell of its own that
    the server does not see, and it may send marked calls out of order, so it is told which tools can change something
    and orders those itself (both measured 2026-12-27: Claude Code 2.1.353, Codex 0.179).

    The CLIs run with every OpenTrain tool allowed and their own approvals off, so the hint skips no prompt: the server
    checks each call's permission. Claude Code repeats a read-only call that was in flight when its MCP connection
    dropped; the server runs such a repeat of anything that starts work, spends or deletes only once
    (``kernel/loop.py`` ``Repeats``). An agent outside OpenTrain (``opentrain mcp``) runs under its user's own
    permission modes, so it gets ``labels``."""
    from opentrain.ot import SIDE_BY_SIDE

    return {"readOnlyHint": engine != "codex" or all(o in SIDE_BY_SIDE for o in operations(spec))}


def operations(spec: dict[str, Any]) -> list[str]:
    """The operations a listed tool can run: those of the actions it shows, or itself."""
    from opentrain.ot import HELP, VERBS

    name = spec["name"]
    if name not in VERBS:
        return [name]
    acts = VERBS[name][1]
    shown = ((spec.get("schema") or {}).get("properties") or {}).get("action", {}).get("enum") or list(acts)
    return [acts.get(a, f"{name}_{a}") for a in shown if a != HELP]


def accepted(schema: Any) -> Any:
    """``schema`` as Google's API takes it: one list that does not say what it holds, or one empty ``enum`` choice, in any
    tool (a person's own MCP server's too) and it refuses every request of the chat."""
    if not isinstance(schema, dict):
        return schema
    out = dict(schema)
    for k, v in schema.items():
        if k in ("properties", "$defs", "definitions") and isinstance(v, dict):
            out[k] = {name: accepted(s) for name, s in v.items()}
        elif k in ("anyOf", "oneOf", "allOf", "prefixItems") and isinstance(v, list):
            out[k] = [accepted(s) for s in v]
        elif k in ("items", "additionalProperties"):
            out[k] = accepted(v)
    if out.get("type") == "array" and "items" not in out:
        out["items"] = {}
    if isinstance(out.get("enum"), list) and "" in out["enum"]:
        out["enum"] = [x for x in out["enum"] if x != ""]
        if not out["enum"]:
            del out["enum"]
    return out


def within(specs: list[dict[str, Any]], most: int) -> tuple[list[dict[str, Any]], list[str]]:
    """``specs`` in at most ``most`` bytes, for an engine that drops the tools it has no room for without a word: (the
    tools to list, the names of those left out). What a verb's arguments mean goes first, from the verb where that is
    longest: its ``help`` says the same. Then the largest tools of the person's own MCP servers, never one of OpenTrain's. Each
    schema is as Google's API takes it (``accepted``)."""
    from opentrain.ot import VERBS

    def size(t: dict[str, Any]) -> int:
        return len(json.dumps([t["name"], t["description"], t["schema"]], separators=(",", ":"), ensure_ascii=False)
                   .encode(errors="surrogatepass")) + 50  # a line of the engine's own about each

    def plain(t: dict[str, Any]) -> dict[str, Any]:
        props = {k: {a: b for a, b in v.items() if a != "description"} for k, v in t["schema"]["properties"].items()}
        props["action"]["description"] = "which action; `help`, with one as its `topic`, says what each argument means"
        return {**t, "schema": {**t["schema"], "properties": props}}

    specs = [{**t, "schema": accepted(t["schema"])} for t in specs]
    out = {t["name"]: t for t in specs}
    for t in sorted((t for t in specs if t["name"] in VERBS), key=lambda t: size(plain(t)) - size(t)):
        if sum(map(size, out.values())) <= most:
            break
        out[t["name"]] = plain(t)
    left = []
    for t in sorted((t for t in specs if t.get("group") == "mcp"), key=size, reverse=True):
        if sum(map(size, out.values())) <= most:
            break
        left.append(out.pop(t["name"])["name"])
    return list(out.values()), left


def labels(spec: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """(annotations, _meta) for a tool listed to an agent outside OpenTrain. Read-only only when every action the
    tool shows only reads (one name cannot be read-only for ``data show`` and not for ``data label``); destructive
    when any action starts work, spends or deletes (``opentrain.ot.COSTLY``); and asking the user every time when
    all of them do (``run``), since a CLI's read-only or auto-approve mode would otherwise skip the prompt."""
    from opentrain.ot import COSTLY, READS

    ops = operations(spec)
    if ops and all(o in READS for o in ops):
        return {"readOnlyHint": True}, {}
    costly = [o for o in ops if o in COSTLY]
    meta = {"anthropic/requiresUserInteraction": True} if ops and len(costly) == len(ops) else {}
    return {"readOnlyHint": False, "destructiveHint": bool(costly)}, meta


def call_id(params: dict[str, Any]) -> str:
    """The CLI's own id for a tool call, when it sends one (seen 2026-12-16: Claude Code 2.1 sends
    ``_meta.claudecode/toolUseId``, the model's tool_use id; Codex 0.177 sends ``_meta.itemId``, the model's
    function-call item, beside ``callId``, an id of its own per execution)."""
    meta = params.get("_meta") or {}
    return str(meta.get("claudecode/toolUseId") or meta.get("itemId") or "")


INSTRUCTIONS = """OpenTrain post-trains models: it measures models on a dataset's sealed held-out rows,
trains a small open model when that is worth it, and ships a version only if it beats the baseline.
Do only what the user's request needs: an eval question ends at the eval.

What the tools are for:
- data: datasets, dataset_show; dataset_search / dataset_peek (Hugging Face, Kaggle);
  dataset_import (a file, hf= or kaggle=; templates reshape columns; heldout=1 for an eval-only
  benchmark); dataset_add (rows you write: heldout=1 for eval rows you write first, 0 for
  training rows after them); dataset_label (distil answers from a teacher); dataset_generate
  (synthetic rows or styled answers from a teacher, by instructions you write from a method you found).
- grading: dataset_edit grader= (exact, contains, regex, json, number, judge, command, or python:
  the user's reward(prompt, answer, reference), which also drives RL); dataset_grade checks it on
  answers you write.
- measuring: dataset_eval (held-out: the score that counts; split=train: a quick look you may read,
  with evals eval_id= for the answers); model_try for one prompt. modal/<hf id> and runpod/<hf id>
  run open models on the user's own GPU account; dataset_eval of local/<hf id> runs one on this machine.
- the recipe (optional): recipe_design with the goal and what you checked (observations) starts a
  recipe agent in the background; nothing waits for it. OpenTrain cannot see the user's
  messages to you, so the recipe agent treats all of it as your reading, not the user's choice. It researches the recipe
  (Hugging Face and Kaggle datasets, papers, blogs, past runs here; a few minutes) and files one
  recipe (datasets, data recipe, method, settings, the model, eval, each with its source) that
  dataset_train and job_start then train with. recipe_show shows it; recipe_set changes it (a
  change is scored as a variant of it); its options are the choices worth piloting when time
  allows. Training, prices and data builds run with or without a filed recipe.
- training: trainer_set (where and what), dataset_recipe (task kind, a plan of methods sft / opd /
  rl / rejection, settings, and the price), dataset_train, then dataset_eval the new version and
  dataset_promote (the gate decides).
- coding work (a small model that does the user's own coding): traces_scan / traces_import (every
  coding agent's logs on this machine, read locally), moments + themes_set / themes_choose (what
  went wrong, which the user picks), tasks_mine and tasks_from_history (verified tasks from sessions
  and the repos' commits), sample_run, data_build, job_start, eval_request (a version, or base),
  version_propose. Playbook: goal/coding.
- skills (the skill tool) are playbooks to adapt: goal/coding, data/diagnose, data/history, data/find (a use case with no data or thin data), data/explain
  (the user shares data and wants to understand it), data/tasks (their data or documents, turned into training data), data/triage (is this data good enough), train/env (a reward
  for RL).

Work runs on the OpenTrain server and returns at once; job_wait waits up to its timeout (call it
again if it is still going), jobs / job_status / job_logs look. The user watches the same
project in the web app (opentrain web). Ask the user before any call that spends money, uploads
their data, trains or changes what is live; say the price (dataset_recipe gives it for training).
The server counts what each call spends and never lets anyone read held-out rows."""


def instructions() -> str:
    """The MCP server's instructions in the verbs an outside agent calls (``job_status`` is ``jobs status``)."""
    from opentrain.ot import speak

    return speak(INSTRUCTIONS)


class Bridge:
    def __init__(self, outside: bool = False) -> None:
        env = os.environ
        self.outside = outside
        if outside:  # an agent outside OpenTrain, in this directory, against the user's server
            from opentrain.app.client import connect

            self.client = connect(env.get("OPENTRAIN_DIRECTORY") or os.getcwd())
            self.session = ""
        else:
            self.client = Client(env["OPENTRAIN_SERVER"], env["OPENTRAIN_SERVER_PASSWORD"], env["OPENTRAIN_DIRECTORY"])
            self.session = env["OPENTRAIN_SESSION"]

    def tools(self) -> list[dict[str, Any]]:
        specs = self.client.get("/api/outside/tools" if self.outside else f"/api/session/{self.session}/tools")
        if room := int(os.environ.get("OPENTRAIN_TOOLS_ROOM") or 0):
            specs = within(specs, room)[0]
        out = []
        for t in specs:
            annotations, meta = labels(t) if self.outside else (side_by_side(t, os.environ.get("OPENTRAIN_ENGINE", "")), {})
            out.append({"name": t["name"], "description": t["description"], "inputSchema": t["schema"],
                        "annotations": annotations, **({"_meta": meta} if meta else {})})
        return out

    def call(self, name: str, args: dict[str, Any], cli_id: str = "", taken: Any = None) -> dict[str, Any]:
        try:
            path = "/api/outside/call" if self.outside else f"/api/session/{self.session}/tool-call"
            r = self.client.request("POST", path,
                                    {"name": name, "input": args or {}, "call_id": cli_id or f"mcp_{uuid.uuid4().hex[:16]}",
                                     "repeat_id": cli_id, "via_mcp": True},
                                    timeout=7 * 24 * 3600, taken=taken)
        except ClientError as exc:
            return {"content": [{"type": "text", "text": f"error: {exc.message}"}], "isError": True}
        content = [{"type": "text", "text": r.get("output") or "(no output)"}]
        if isinstance(r.get("image"), dict) and r["image"].get("data"):  # ``read`` of a picture: the picture itself
            content.append({"type": "image", "data": r["image"]["data"], "mimeType": r["image"].get("mime") or "image/png"})
        return {"content": content, "isError": bool(r.get("is_error"))}

    def handle(self, msg: dict[str, Any], taken: Any = None) -> dict[str, Any] | None:
        method, mid = msg.get("method"), msg.get("id")
        if mid is None:
            return None
        try:
            if method == "initialize":
                result: Any = {"protocolVersion": msg.get("params", {}).get("protocolVersion", PROTOCOL),
                               "capabilities": {"tools": {"listChanged": True}}, "serverInfo": {"name": "opentrain", "version": __version__},
                               **({"instructions": instructions()} if self.outside else {})}
            elif method == "tools/list":
                result = {"tools": self.tools()}
            elif method == "tools/call":
                p = msg.get("params", {})
                result = self.call(p.get("name", ""), p.get("arguments") or {}, call_id(p), taken)
            elif method == "ping":
                result = {}
            else:
                return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"unknown method {method}"}}
        except Exception as exc:  # noqa: BLE001 - the agent sees the error; the bridge stays up
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32000, "message": f"{type(exc).__name__}: {exc}"}}
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    def serve(self) -> None:
        lock = threading.Lock()

        def reply(msg: dict[str, Any], taken: Any = None) -> None:
            out = self.handle(msg, taken)
            if out is not None:
                with lock:
                    sys.stdout.write(json.dumps(out) + "\n")
                    sys.stdout.flush()

        sent = threading.Event()  # the server has the call before
        sent.set()
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if msg.get("method") == "tools/call":  # calls may wait on a permission prompt: run them side by side
                before, sent = sent, threading.Event()

                def call_then_notify(m: dict[str, Any] = msg, before: threading.Event = before,
                                     sent: threading.Event = sent) -> None:
                    if not self.outside:  # one after another to the server, which keeps their order
                        before.wait()
                    try:
                        reply(m, sent.set)
                    finally:
                        sent.set()
                    if (m.get("params") or {}).get("name") == "skill":  # a skill may bring tools: list again
                        with lock:
                            sys.stdout.write(json.dumps({"jsonrpc": "2.0",
                                                         "method": "notifications/tools/list_changed"}) + "\n")
                            sys.stdout.flush()

                threading.Thread(target=call_then_notify, daemon=True).start()
            else:
                reply(msg)


if __name__ == "__main__":
    Bridge().serve()
