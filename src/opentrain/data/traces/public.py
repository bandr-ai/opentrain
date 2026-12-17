"""Public coding-agent trajectories from Hugging Face as traces (recipe ``data/find`` for coding).

Open datasets of solved software tasks can add to the person's own traces. Whether to add them, and how
much, is the agent's call per person (skill goal/coding); this module only reads them and says where they
came from. Each row becomes a :class:`~opentrain.data.traces.Trace` and then training examples exactly like the
person's own traces (``opentrain.recipes.data.traces_sft``), so the trained model sees one format whatever the source.

Shapes read:

- **messages**: OpenAI-style ``tool_calls`` and ``tool`` turns (SWE-smith, SWE-rebench OpenHands), function
  calls written in the text (``<function=name><parameter=key>value</parameter></function>``, answered by a
  user turn, as R2E-Gym and SWE-Gym write them), Hermes ``<tool_call>{json}</tool_call>``, and ShareGPT
  ``conversations`` (``from``/``value``);
- **events**: the SWE-rebench trajectory schema 1.x (``participant``, ``prompts``, ``events`` of
  ``tool_call`` / ``tool_result`` / ``assistant_message``), which holds runs of Claude Code, Codex, Cursor
  and the common ``swelike`` scaffold;
- **bash blocks**: mini-swe-agent, one fenced ``bash`` command per assistant turn, answered by
  ``<returncode>``/``<output>``.

Editors (``str_replace_editor``, ``file_editor``, ``Edit``, ``Write``) map to read/write/edit; ``bash``,
``execute_bash``, ``Bash``, ``shell`` to shell; ``Grep``/``search`` to search; ``finish``/``submit`` end the
work; anything else is kept as ``other`` (and so not learned from).

Every spec and every import carries its license and who produced the trajectories. When a commercial model
wrote them, :data:`TERMS_NOTE` is shown; it never blocks anything, the person decides.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

from opentrain.data.traces import Step, ToolUse, Trace

TERMS_NOTE = ("outputs may be subject to the model provider's terms (e.g. restrictions on training competing "
              "models)")
# Models (or agents) whose makers sell them under terms that may restrict using their outputs.
COMMERCIAL = re.compile(r"claude|anthropic|fable|\bgpt|openai|\bo[134](?:-|\b)|gemini|google|grok|xai|composer|"
                        r"cursor|codex|junie|jetbrains", re.I)

# Datasets known to convert. ``where`` is the dataset viewer's row filter that keeps solved trajectories (only
# those rows are downloaded); ``resolved`` is the same check made on rows read without it. ``model_field`` and
# ``agent_field`` name the per-row columns for provenance and for the scaffold/model filters.
SPECS: dict[str, dict[str, Any]] = {
    "SWE-bench/SWE-smith-trajectories": {
        "config": "default", "split": "tool", "resolved": "resolved", "format": "messages", "license": "MIT",
        "agent": "SWE-agent", "model": "claude-3-7-sonnet (also claude-3-5-sonnet, gpt-4o)", "commercial": True,
        "note": "SWE-agent solving SWE-smith's synthetic tasks"},
    "SWE-Gym/OpenHands-SFT-Trajectories": {
        "config": "default", "split": "train.success.oss", "format": "messages", "license": "MIT",
        "agent": "OpenHands", "model": "gpt-4o, claude-3-5-sonnet", "commercial": True,
        "note": "OpenHands, successful SWE-Gym trajectories"},
    "R2E-Gym/R2EGym-SFT-Trajectories": {
        "config": "default", "split": "train", "format": "messages", "license": "MIT",
        "agent": "R2E-Gym (OpenHands-style)", "model": "claude-3-5-sonnet-v2", "commercial": True,
        "note": "R2E-Gym agent, verified trajectories"},
    "nebius/SWE-rebench-leaderboard-trajectories": {
        "config": "python_spring2026", "configs": ["python_spring2026", "multilingual_2026_07"], "split": "train",
        "where": '"resolved"=1', "resolved": "resolved", "format": "events", "license": "CC-BY-4.0",
        "agent": "per row: claude-code, codex, cursor, junie, swelike-py, swelike", "model": "per row (30 models)",
        "model_field": "model", "agent_field": "scaffold", "commercial": None,
        "note": "SWE-rebench leaderboard runs on real GitHub issues, including real Claude Code CLI runs "
                "(scaffold='claude-code'); junie rows have no tool calls and do not convert"},
    "nebius/SWE-rebench-openhands-trajectories": {
        "config": "default", "split": "train", "where": '"resolved"=1', "resolved": "resolved", "format": "messages",
        "license": "CC-BY-4.0", "agent": "OpenHands 0.54.0", "model": "Qwen3-Coder-480B-A35B-Instruct",
        "commercial": False, "note": "OpenHands on real GitHub issues from SWE-rebench, OpenAI tool-call format"},
    "nebius/Longtail-SWE-trajectories": {
        "config": "default", "split": "train", "where": '"resolved"=1', "resolved": "resolved", "format": "events",
        "license": "CC-BY-4.0", "agent": "swelike", "model": "per row (11 configurations)",
        "model_field": "model", "agent_field": "scaffold", "commercial": None,
        "note": "hard long-tail tasks in many languages; resolved is null for some rows (left out)"},
    "ricdomolm/mini-coder-trajs-400k": {
        "config": "default", "split": "train", "where": '"verified"=true', "resolved": "verified",
        "format": "bash", "license": "MIT", "agent": "mini-swe-agent", "model": "Qwen3-Coder-30B-A3B-Instruct",
        "model_field": "model", "commercial": False, "note": "bash-only trajectories on SWE-smith tasks"},
}

_FN = re.compile(r"<function=([\w.-]+)>(.*?)(?:</function>|$)", re.DOTALL)
_PARAM = re.compile(r"<parameter=([\w.-]+)>(.*?)</parameter>", re.DOTALL)
_HERMES = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_RESULT = re.compile(r"^(?:EXECUTION RESULT of \[[\w.-]+\]:|Execution output of \[[\w.-]+\]:|OBSERVATION:)\s*\n?")
_ROOT = re.compile(r"(/testbed|/workspace/[\w.@-]+)")
_BASH = re.compile(r"```(?:bash|sh|shell)\s*\n(.*?)```", re.DOTALL)
_RETURN = re.compile(r"<returncode>(-?\d+)</returncode>\s*(?:<output>\n?(.*?)\n?</output>)?", re.DOTALL)
_WRAPPED = re.compile(r"""^/bin/(?:ba)?sh\s+-l?c\s+(['"])(.*)\1$""", re.DOTALL)
_SUBMIT = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(c.get("text", "")) for c in content if isinstance(c, dict))
    if isinstance(content, dict):
        return json.dumps(content, ensure_ascii=False)
    return "" if content is None else str(content)


def _int(v: Any) -> int | None:
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def tool_use(call_id: str, name: str, args: dict[str, Any], output: str | None) -> ToolUse | None:
    """One public-dataset tool call in OpenTrain's kinds; None for calls that are not work (think)."""
    n = name.lower()
    args = args if isinstance(args, dict) else {}
    if n in ("think",):
        return None
    if n in ("bash", "execute_bash", "run_bash", "shell", "bash_terminal", "exec_command", "run_shell_command"):
        cmd = args.get("command") or args.get("cmd") or ""
        if isinstance(cmd, list):
            cmd = " ".join(map(str, cmd))
        m = _WRAPPED.match(cmd.strip()) if isinstance(cmd, str) else None
        if m:  # codex runs every command as /bin/bash -lc '...'
            cmd = m.group(2).replace("'\\''", "'") if m.group(1) == "'" else m.group(2)
        return ToolUse(call_id, name, "shell", {**args, "command": cmd}, output)
    if n in ("str_replace_editor", "file_editor", "str_replace_based_edit_tool", "edit_file"):
        cmd, path = args.get("command"), args.get("path")
        if cmd == "view":
            rng = args.get("view_range")
            extra: dict[str, Any] = {}
            if isinstance(rng, str):
                try:
                    rng = json.loads(rng)
                except ValueError:
                    rng = None
            if isinstance(rng, list) and len(rng) == 2 and all(isinstance(x, int) for x in rng):
                extra = {"offset": rng[0], **({"limit": rng[1] - rng[0] + 1} if rng[1] > 0 else {})}
            return ToolUse(call_id, name, "read", {**args, "path": path, **extra}, output)
        if cmd == "create":
            return ToolUse(call_id, name, "write", {**args, "path": path, "content": args.get("file_text") or ""},
                           output)
        if cmd == "str_replace":
            return ToolUse(call_id, name, "edit", {**args, "path": path, "old": args.get("old_str"),
                                                   "new": args.get("new_str") or ""}, output)
        return ToolUse(call_id, name, "other", args, output)  # insert, undo_edit
    path = args.get("file_path") or args.get("path") or args.get("FILENAME") or args.get("filename")
    if n in ("read", "read_file", "view"):
        extra = {k: _int(args.get(k)) for k in ("offset", "limit") if (_int(args.get(k)) or 0) > 0}
        return ToolUse(call_id, name, "read", {**args, "path": path, **extra}, output)
    if n in ("edit", "replace") and isinstance(args.get("old_string"), str):
        return ToolUse(call_id, name, "edit", {**args, "path": path, "old": args["old_string"],
                                               "new": args.get("new_string") or ""}, output)
    if n in ("write", "write_file", "create", "create_file"):
        content = args.get("content", args.get("file_text", args.get("contents", "")))
        return ToolUse(call_id, name, "write", {**args, "path": path, "content": content or ""}, output)
    if n in ("apply_patch",):
        return ToolUse(call_id, name, "patch", {"patch": args.get("input") or args.get("patch") or ""}, output)
    if n == "search":
        return ToolUse(call_id, name, "search", {**args, "pattern": args.get("search_term"),
                                                 "path": args.get("path") or "."}, output)
    if n in ("grep", "glob", "rg"):
        return ToolUse(call_id, name, "search", {**args, "path": args.get("path") or "."}, output)
    if n in ("finish", "submit"):
        return ToolUse(call_id, name, "other", {**args, "finish": True}, output)
    return ToolUse(call_id, name, "other", args, output)


def _args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    try:
        out = json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {}
    return out if isinstance(out, dict) else {}


def _role(m: dict[str, Any]) -> str | None:
    r = m.get("role") or m.get("from")
    return {"human": "user", "gpt": "assistant", "ai": "assistant", "function_call": "assistant",
            "observation": "tool", "function_response": "tool", "ipython": "tool"}.get(r, r)


def _body(m: dict[str, Any]) -> str:
    """A message's text, whichever key the dataset keeps it under."""
    for k in ("content", "value", "text"):
        if m.get(k) is not None:
            return _text(m[k])
    return ""


def trace_from_messages(messages: list[dict[str, Any]], trace_id: str, agent: str) -> Trace:
    first_user = next((_body(m) for m in messages if _role(m) == "user"), "")
    root = _ROOT.search(first_user)
    t = Trace(trace_id=trace_id, agent=agent, path=trace_id, cwd=root.group(1) if root else "/testbed",
              started_at=None, ended_at=None)
    pending: dict[str, ToolUse] = {}
    last_calls: list[ToolUse] = []
    seen_prompt = False
    for m in messages:
        role, text = _role(m), _body(m)
        if role == "system":
            continue
        if role == "user" and not seen_prompt:
            t.steps.append(Step("user", text))
            seen_prompt = True
        elif role == "assistant":
            uses: list[ToolUse] = []
            for c in m.get("tool_calls") or []:
                fn = c.get("function") or {}
                u = tool_use(str(c.get("id") or f"{trace_id}-{len(pending)}"), fn.get("name") or "?",
                             _args(fn.get("arguments")), None)
                if u:
                    pending[u.id] = u
                    uses.append(u)
            body = text
            if not uses:
                for i, f in enumerate(_FN.finditer(text)):
                    args = {k: v.strip("\n") for k, v in _PARAM.findall(f.group(2))}
                    u = tool_use(f"{trace_id}-{len(t.steps)}-{i}", f.group(1), args, None)
                    if u:
                        uses.append(u)
                body = _FN.split(text)[0] if uses else text
            if not uses:
                for i, h in enumerate(_HERMES.finditer(text)):
                    call = _args(h.group(1))
                    u = tool_use(f"{trace_id}-{len(t.steps)}-{i}", str(call.get("name") or "?"),
                                 _args(call.get("arguments")), None)
                    if u:
                        uses.append(u)
                body = _HERMES.sub("", text) if uses else body
            last_calls = list(uses)
            t.steps.append(Step("agent", body.strip(), uses))
        elif role == "tool":
            out = _RESULT.sub("", re.sub(r"^\s*<tool_response>\s*|\s*</tool_response>\s*$", "", text))
            ids = m.get("tool_call_ids") or ([m["tool_call_id"]] if m.get("tool_call_id") else [])
            if ids:
                for i in ids:
                    if i in pending:
                        pending[i].output = out
            elif last_calls:  # a result with no id answers the calls just made, in order
                last_calls.pop(0).output = out
        elif role == "user":
            out = _RESULT.sub("", re.sub(r"^\s*<tool_response>\s*|\s*</tool_response>\s*$", "", text))
            if text == out:  # no result marker: the person speaking again, and calls still open got no answer
                t.steps.append(Step("user", text))
                pending.clear()
            for u in last_calls if text != out else ():  # the answer to text-format calls, marked as a result
                u.output = out
            last_calls = []
    return t


def trace_from_bash_blocks(messages: list[dict[str, Any]], trace_id: str, agent: str) -> Trace:
    """mini-swe-agent: each assistant turn is a THOUGHT and one fenced bash command; the next user turn is
    ``<returncode>N</returncode><output>...</output>``. The submit command ends the work."""
    t = Trace(trace_id=trace_id, agent=agent, path=trace_id, cwd="/testbed", started_at=None, ended_at=None)
    last: ToolUse | None = None
    seen_prompt = False
    for m in messages:
        role, text = _role(m), _body(m)
        if role == "system":
            continue
        if role == "user" and not seen_prompt:
            t.steps.append(Step("user", text))
            seen_prompt = True
        elif role == "assistant":
            blocks = _BASH.findall(text)
            body = _BASH.sub("", text).strip()
            body = re.sub(r"^THOUGHT:\s*", "", body)
            last = None
            uses = []
            if blocks:
                cmd = blocks[-1].strip()
                if _SUBMIT in cmd:
                    uses = [ToolUse(f"{trace_id}-{len(t.steps)}", "submit", "other", {"finish": True}, None)]
                else:
                    last = ToolUse(f"{trace_id}-{len(t.steps)}", "bash", "shell", {"command": cmd}, None)
                    uses = [last]
            t.steps.append(Step("agent", body, uses))
        elif role == "user" and last is not None:
            r = _RETURN.search(text)
            last.output = (r.group(2) or "") if r else text
            last.exit_code = int(r.group(1)) if r else None
            last.is_error = bool(last.exit_code)
            last = None
    return t


def trace_from_events(traj: dict[str, Any], trace_id: str, agent: str, cwd: str | None = None) -> Trace:
    """The SWE-rebench trajectory schema (1.x): ``prompts`` then ``events`` in ``seq`` order. Tool calls join
    the agent's message before them; results are matched by ``tool_call_id``. Reasoning summaries
    (``assistant_analysis``), bookkeeping (``attempt_*``, ``plan_update``, ``background_task``) and
    ``file_change`` notices (no content) are left out."""
    t = Trace(trace_id=trace_id, agent=agent, path=trace_id, cwd=cwd, started_at=None, ended_at=None)
    prompt = next((_text(m.get("content")) for m in traj.get("prompts") or [] if m.get("role") == "user"), None)
    if prompt is None:
        first = next((e for e in traj.get("events") or [] if e.get("type") == "prompt"), {})
        prompt = next((_text(m.get("content")) for m in first.get("messages") or [] if m.get("role") == "user"), "")
    t.steps.append(Step("user", prompt))
    pending: dict[str, ToolUse] = {}
    said: list[str] = []
    open_step: Step | None = None  # the agent step new calls join, until a result comes back
    for e in sorted(traj.get("events") or [], key=lambda e: e.get("seq") or 0):
        kind = e.get("type")
        if kind in ("assistant_message", "final_message"):
            text = _text(e.get("content")).strip()
            if kind == "final_message" and (not text or text in said or any(s and s in text for s in said[-1:])):
                continue  # a final message that repeats what was said
            said.append(text)
            open_step = Step("agent", text)
            t.steps.append(open_step)
        elif kind == "tool_call":
            u = tool_use(str(e.get("tool_call_id") or f"{trace_id}-{e.get('seq')}"), str(e.get("tool") or "?"),
                         _args(e.get("input")), None)
            if u is None:
                continue
            pending[u.id] = u
            if open_step is None:
                open_step = Step("agent", "")
                t.steps.append(open_step)
            open_step.tools.append(u)
        elif kind == "tool_result":
            u = pending.get(str(e.get("tool_call_id")))
            if u is not None:
                u.output = _text(e.get("content"))
                u.exit_code = _int(e.get("exit_code"))
                u.is_error = e.get("status") == "error" or bool(u.exit_code)
            open_step = None
    return t


def finished(t: Trace) -> Trace:
    """Drop the closing finish/submit call (the example adds its own ``finish``), and make the
    dataset's checkout folder (``/testbed``) the repository root, as it is where the model will work."""
    root = (t.cwd or "").rstrip("/")

    def local(text: str) -> str:
        return text.replace(root + "/", "").replace(root, ".") if root else text

    for s in t.steps:
        finishes = [u for u in s.tools if u.args.get("finish")]
        if finishes:
            summary = next((u.args.get("summary") or u.args.get("message") for u in finishes
                            if u.args.get("summary") or u.args.get("message")), None)
            s.text = str(summary) if summary else ""
        elif not s.tools and re.search(r"(?:now |let.s )?(?:submit|finish)\s*:?$", s.text.strip(), re.I):
            s.text = ""
        s.tools = [u for u in s.tools if not u.args.get("finish")]
        for u in s.tools:
            if u.kind == "read" and (u.output or "").lstrip().startswith("Here's the files and directories"):
                # the editor's view of a folder: the shell command that lists the same thing
                u.kind, u.args = "shell", {"command": f"find {u.args.get('path') or '.'} -maxdepth 2 -not -path '*/.*'"}
            if isinstance(u.args.get("command"), str):
                u.args["command"] = local(u.args["command"])
            if u.output:
                u.output = local(u.output)
    return t


# ---------------------------------------------------------------------- rows to traces, with reasons


def _maybe_json(v: Any) -> Any:
    if isinstance(v, str) and v[:1] in "[{":
        try:
            return json.loads(v)
        except ValueError:
            return None
    return v


def _events_root(traj: dict[str, Any], row: dict[str, Any]) -> str | None:
    """Where an events trajectory worked: the repository's folder (``/vera`` for aallan/vera) when the
    calls use it, else ``/testbed`` or ``/workspace/...`` when they do."""
    repo = str(traj.get("repository") or row.get("repo") or "")
    calls = " ".join(json.dumps(e.get("input"))[:400] for e in (traj.get("events") or [])[:40]
                     if e.get("type") == "tool_call")
    name = repo.rsplit("/", 1)[-1]
    if name and re.search(rf"/{re.escape(name)}(?:/|\b)", calls):
        return f"/{name}"
    m = _ROOT.search(calls)
    return m.group(1) if m else None


def convert_row(dataset: str, row: dict[str, Any], i: int, fmt: str = "auto") -> tuple[Trace | None, str]:
    """One dataset row as a trace, or None and why not. ``fmt``: messages, events, bash or auto (detect)."""
    tid = str(row.get("trajectory_id") or row.get("traj_id") or row.get("instance_id") or row.get("id")
              or f"{dataset}#{i}")
    agent = f"hf:{dataset}"
    traj = _maybe_json(row.get("trajectory"))
    if isinstance(traj, dict) and isinstance(traj.get("events"), list) and fmt in ("auto", "events"):
        t = trace_from_events(traj, tid, agent, _events_root(traj, row))
    else:
        msgs = None
        for key in ("messages", "trajectory", "conversations", "conversation", "chat", "history"):
            v = _maybe_json(row.get(key))
            if isinstance(v, list) and v and all(isinstance(m, dict) for m in v):
                msgs = v
                break
        if msgs is None:
            if any(isinstance(_maybe_json(row.get(k)), (str, dict)) for k in ("messages", "trajectory")):
                return None, "trajectory is not a list of messages or SWE-rebench events"
            return None, f"no messages/trajectory/conversations column (have: {', '.join(sorted(row)[:8])})"
        has_calls = any(m.get("tool_calls") for m in msgs) or any(
            _FN.search(_body(m)) or _HERMES.search(_body(m))
            for m in msgs if _role(m) == "assistant")
        bash = any(_BASH.search(_body(m)) for m in msgs if _role(m) == "assistant")
        if fmt == "bash" or (fmt == "auto" and not has_calls and bash):
            t = trace_from_bash_blocks(msgs, tid, agent)
        else:
            t = trace_from_messages(msgs, tid, agent)
    if not any(s.source == "user" and s.text.strip() for s in t.steps):
        return None, "no task prompt"
    if not any(u.kind != "other" for s in t.steps for u in s.tools):
        return None, "no tool calls an OpenTrain model can learn from (shell, read, write, edit, search)"
    return finished(t), ""


def _solved(row: dict[str, Any], key: str | None) -> bool:
    if not key:
        return True
    v = row.get(key)
    return v not in (None, 0, False, "0", "false", "False", "")


def convert_rows(dataset: str, rows: list[dict[str, Any]], spec: dict[str, Any] | None = None,
                 resolved_only: bool = True) -> tuple[list[Trace], Counter, Counter, Counter]:
    """Traces from rows, with why each other row did not convert, and the producing agents and models seen."""
    spec = spec if spec is not None else SPECS.get(dataset, {})
    fmt = spec.get("format") or "auto"
    traces: list[Trace] = []
    why: Counter = Counter()
    agents: Counter = Counter()
    models: Counter = Counter()
    for i, r in enumerate(rows):
        if resolved_only and not _solved(r, spec.get("resolved")):
            why["not resolved"] += 1
            continue
        t, reason = convert_row(dataset, r, i, fmt)
        if t is None:
            why[reason] += 1
            continue
        traces.append(t)
        traj = _maybe_json(r.get("trajectory"))
        part = traj.get("participant") if isinstance(traj, dict) else None
        part = part if isinstance(part, dict) else {}
        a = r.get(spec.get("agent_field") or "scaffold") or part.get("scaffold")
        m = r.get(spec.get("model_field") or "model") or part.get("model")
        if a:
            agents[str(a)] += 1
        if m:
            models[str(m)] += 1
    return traces, why, agents, models


def provenance(dataset: str, spec: dict[str, Any] | None, *, license: str | None = None,
               agents: Counter | None = None, models: Counter | None = None) -> dict[str, Any]:
    """License and who made the trajectories, for a spec or an import. Shown, never decided on: a dataset
    without a declared license is flagged, and a commercial model's outputs carry :data:`TERMS_NOTE`."""
    spec = spec or {}
    lic = license or spec.get("license")
    out: dict[str, Any] = {"dataset": dataset, "license": lic or "none declared"}
    if not lic or str(lic).lower() in ("unknown", "other", "none"):
        out["license_note"] = ("no usable license declared on the card: ask the owner or the person before "
                               "training on it" if not lic else f"license '{lic}': read the card's terms")
    if agents:
        out["agents"] = dict(Counter(agents).most_common(8))
    elif spec.get("agent"):
        out["agents"] = spec["agent"]
    if models:
        out["models"] = dict(Counter(models).most_common(12))
    elif spec.get("model"):
        out["models"] = spec["model"]
    if models or agents:  # what was actually imported decides
        hits = sorted({x for x in [*(models or {}), *(agents or {})] if COMMERCIAL.search(x)})
        if hits:
            out["model_output_terms"] = f"{TERMS_NOTE}: {', '.join(hits[:8])}"
    elif spec.get("commercial") is None and spec:
        out["model_output_terms"] = f"{TERMS_NOTE}, for the rows a commercial model produced (models vary by row)"
    elif spec.get("commercial") or COMMERCIAL.search(f"{spec.get('model') or ''}"):
        out["model_output_terms"] = TERMS_NOTE
    return out


def catalog() -> list[dict[str, Any]]:
    """The known datasets with their license, producer and note (what coding_data_import offers)."""
    return [{**provenance(d, s), "configs": s.get("configs") or [s["config"]], "note": s.get("note", ""),
             **({"filters": [f for f in ("agent_field", "model_field") if s.get(f)]} if s.get("where") else {})}
            for d, s in SPECS.items()]


# ---------------------------------------------------------------------- reading rows


def where_clause(spec: dict[str, Any], *, resolved_only: bool = True, scaffold: str | None = None,
                 model: str | None = None, where: str | None = None) -> str | None:
    """The viewer filter for an import: solved rows, then the scaffold and model asked for, then any extra."""
    def lit(v: str) -> str:
        return "'" + str(v).replace("'", "''") + "'"

    parts = [spec["where"]] if resolved_only and spec.get("where") else []
    for value, field in ((scaffold, spec.get("agent_field")), (model, spec.get("model_field"))):
        if value:
            if not field:
                raise ValueError("this dataset has no per-row scaffold/model column to filter on; use where")
            parts.append(f'"{field}"={lit(value)}')
    if where:
        parts.append(f"({where})")
    return " AND ".join(parts) or None


def read_rows(dataset: str, *, config: str, split: str, limit: int, where: str | None = None,
              fetch=None, say=None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Rows of a Hugging Face dataset, only the matching ones when ``where`` is given (the viewer's filter,
    so unsolved trajectories are never downloaded). Pages are small: trajectories can be ~200 KB each."""
    import urllib.parse

    from opentrain.data.datasets import HF_ROWS, DatasetError, _get_json, read_hf

    fetch = fetch or (lambda url: _get_json(url, timeout=180))
    if not where:
        rows, info = read_hf(dataset, config=config, split=split, limit=limit, fetch=fetch)
        return rows, {**info, "matching": None}
    q = urllib.parse.quote
    rows: list[dict[str, Any]] = []
    total = None
    while len(rows) < limit:
        n = min(20, limit - len(rows))
        page = fetch(f"{HF_ROWS}/filter?dataset={q(dataset)}&config={q(config)}&split={q(split)}"
                     f"&where={q(where)}&offset={len(rows)}&length={n}") or {}
        if page.get("error"):
            raise DatasetError(f"the dataset viewer could not filter {dataset}: {str(page['error'])[:200]}")
        got = [r["row"] for r in page.get("rows") or []]
        total = page.get("num_rows_total", total)
        rows += got
        if say:
            say(f"{len(rows)} of {min(limit, total or limit)} rows")
        if len(got) < n or len(rows) >= (total or 0):
            break
    return rows, {"hf": dataset, "config": config, "split": split, "where": where, "matching": total}
