"""Scaffolds: the coding agent a trained model will run inside, and exactly what that agent sends it.

A model trained on one tool format and served in another falls apart quietly, so training examples are
rendered in the format of the agent the person will use. ``pi.json`` is pi's own request, recorded from
pi itself against a local endpoint (``capture``): its system prompt, its four tools (read, bash, edit,
write), how it writes tool calls and how it reports their results; ``context`` says where its session log records
that it summarised its context, and how it sends the summary back. ``opentrain`` is OpenTrain's own
direct runtime (``runtime/direct.py``), kept for attempts made with it.
"""

from __future__ import annotations

import functools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DEFAULT = "pi"
CONTAINER_CWD = "/app"


@dataclass(frozen=True)
class Scaffold:
    name: str
    system_template: str
    tools: list[dict[str, Any]]
    profile: dict[str, Any]

    def system(self, cwd: str = CONTAINER_CWD) -> str:
        return self.system_template.replace("{cwd}", cwd).replace("{pi_root}", self.profile.get("pi_root", ""))

    @property
    def tool_names(self) -> set[str]:
        return {t["function"]["name"] for t in self.tools}

    @property
    def tool_kinds(self) -> dict[str, str]:
        """What each of its tools does, by name: ``shell``, ``read``, ``write``, ``edit`` (``call``) or ``finish``."""
        args = dict.fromkeys(("command", "path", "content", "old", "new"), "")
        ends = {c["function"]["name"]: "finish" for c in self.finish("", 0).get("tool_calls") or []}
        return {**{self.call(kind, args)[0]: kind for kind in ("shell", "read", "write", "edit")}, **ends}

    # -------------------------------------------------- one canonical step, in this scaffold's words

    def user(self, text: str) -> dict[str, Any]:
        if self.profile.get("user_content") == "parts":
            return {"role": "user", "content": [{"type": "text", "text": text}]}
        return {"role": "user", "content": text}

    def call(self, kind: str, args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        """A canonical tool use (shell, read, write, edit) as this scaffold's (tool name, arguments)."""
        if self.name == "pi":
            if kind == "shell":
                return "bash", {"command": args["command"]}
            if kind == "read":
                out = {"path": args["path"]}
                if isinstance(args.get("offset"), int):
                    out["offset"] = args["offset"]
                if isinstance(args.get("limit"), int):
                    out["limit"] = args["limit"]
                return "read", out
            if kind == "write":
                return "write", {"path": args["path"], "content": args["content"]}
            if kind == "edit":
                return "edit", {"path": args["path"], "edits": [{"oldText": args["old"], "newText": args["new"]}]}
        else:
            names = {"shell": "bash", "read": "read_file", "write": "write_file", "edit": "edit_file"}
            if kind == "edit":
                return "edit_file", {"path": args["path"], "old_string": args["old"], "new_string": args["new"]}
            if kind in names:
                return names[kind], {k: v for k, v in args.items() if k != "old"}
        raise KeyError(kind)

    def result(self, kind: str, args: dict[str, Any], output: str, code: int | None = None) -> str:
        """The tool result text this scaffold would send back for that call."""
        if self.name != "pi":
            if kind == "shell":
                return f"exit code {code or 0}\n{output}"
            return output or ("written" if kind == "write" else "edited" if kind == "edit" else "")
        r = self.profile["results"]
        if kind == "shell":
            out = output.rstrip("\n")
            return r["bash_error"].format(output=out, code=code) if code else (out + "\n" if out else "(no output)")
        if kind == "edit":
            return r["edit"].format(n=1, path=args["path"])
        if kind == "write":
            return r["write"].format(path=args["path"])
        return output

    def arguments(self, args: dict[str, Any]) -> str:
        """Arguments as the agent serializes them (pi: compact JSON)."""
        if self.name == "pi":
            return json.dumps(args, ensure_ascii=False, separators=(",", ":"))
        return json.dumps(args, ensure_ascii=False)

    def finish(self, summary: str, n: int) -> dict[str, Any]:
        """How a turn ends: pi ends with a plain reply; the direct runtime calls ``finish``."""
        if self.name == "pi":
            return {"role": "assistant", "content": summary or "Done."}
        return {"role": "assistant", "content": "", "tool_calls": [{"id": f"call_{n}", "type": "function",
                "function": {"name": "finish", "arguments": json.dumps({"summary": summary})}}]}


@functools.cache
def get(name: str = DEFAULT) -> Scaffold:
    if name == "opentrain":
        from opentrain.evals.runtime.direct import SYSTEM_PROMPT, TOOLS

        return Scaffold("opentrain", SYSTEM_PROMPT, TOOLS, {})
    path = HERE / f"{name}.json"
    if not path.exists():
        raise KeyError(f"no scaffold {name!r}; known: pi, opentrain")
    prof = json.loads(path.read_text())
    return Scaffold(name, prof["system"], prof["tools"], prof)


def tool_kinds(name: str | None = None) -> dict[str, str]:
    """``Scaffold.tool_kinds`` of ``name``; of every scaffold there is when an attempt does not say which made it;
    none for a scaffold not known here."""
    try:
        names = [name] if name else ["opentrain", *sorted(p.stem for p in HERE.glob("*.json"))]
        return {tool: kind for n in names for tool, kind in get(n).tool_kinds.items()}
    except KeyError:
        return {}


_RUNTIME = {"bash": "shell", "read_file": "read", "write_file": "write", "edit_file": "edit"}


def convert(example: dict[str, Any], to: str = DEFAULT) -> dict[str, Any]:
    """An example in any known scaffold's format, rendered in ``to``'s. Same work, same results; only the
    agent's words change (tool names, arguments, result text, how the turn ends)."""
    src = example.get("scaffold") or ("opentrain" if any(t.get("function", {}).get("name") == "finish"
                                                           for t in example.get("tools") or []) else DEFAULT)
    if src == to:
        return example
    if src != "opentrain":
        raise ValueError(f"cannot convert from {src!r}")
    sc = get(to)
    import re as _re

    msgs = example["messages"]
    out: list[dict[str, Any]] = []
    kinds: dict[str, tuple[str, dict[str, Any]]] = {}
    n = 0
    for m in msgs:
        before = len(out)
        role = m.get("role")
        if role == "system":
            out.append({"role": "system", "content": sc.system()})
        elif role == "user":
            text = m["content"] if isinstance(m["content"], str) else "".join(p.get("text", "") for p in m["content"])
            out.append(sc.user(text))
        elif role == "assistant":
            calls = []
            for c in m.get("tool_calls") or []:
                fn = c["function"]
                args = json.loads(fn.get("arguments") or "{}")
                if fn["name"] == "finish":
                    out.append({"role": "assistant", "content": m.get("content") or args.get("summary") or "Done."})
                    break
                kind = _RUNTIME.get(fn["name"])
                if kind is None:
                    raise ValueError(f"{fn['name']} has no counterpart in {to}")
                canon = ({"path": args["path"], "old": args["old_string"], "new": args["new_string"]}
                         if kind == "edit" else args)
                tool, targs = sc.call(kind, canon)
                cid = f"call_{n}"
                n += 1
                kinds[c["id"]] = (kind, targs, cid)
                calls.append({"id": cid, "type": "function", "function": {"name": tool, "arguments": sc.arguments(targs)}})
            else:
                if calls:
                    out.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": calls})
                elif m.get("content"):
                    out.append({"role": "assistant", "content": m["content"]})
        elif role == "tool":
            if m.get("tool_call_id") not in kinds:
                continue  # the result of finish
            kind, targs, cid = kinds[m["tool_call_id"]]
            text, code = m.get("content") or "", None
            if kind == "shell":
                mm = _re.match(r"exit code (-?\d+)\n", text)
                if mm:
                    text, code = text[mm.end():], int(mm.group(1))
            out.append({"role": "tool", "tool_call_id": cid, "content": sc.result(kind, targs, text, code)})
        if "train" in m:
            for converted in out[before:]:
                converted["train"] = m["train"]
    return {**{k: v for k, v in example.items() if k not in ("messages", "tools")}, "messages": out,
            "tools": sc.tools, "scaffold": to}
