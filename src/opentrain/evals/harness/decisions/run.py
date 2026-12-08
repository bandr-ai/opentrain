"""Sample the agent's next turn for each case under two arms.

An arm is a version of the main agent's prompt:

- ``current``: the prompt this checkout builds (``src/opentrain/kernel/prompt.py``),
- a file path: an agent file (front matter is dropped) or a plain prompt,
- ``git:<ref>`` (or ``git:<ref>:<path>``): that file as it was at a commit, branch or tag.

Each request is the one the engine sends at that point: the arm's prompt with the environment and skills
index, the case's transcript, and the tools the chat had loaded. Tools are offered and never executed: a
sample is the model's text and the calls it asked for. The model is any step provider
(``anthropic/...``, an OpenAI-compatible endpoint, ``scripted/<name>`` in tests); agent providers that run
their own loop (Claude Code, Codex) cannot answer one step and are refused.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import tempfile
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from opentrain.evals.harness.decisions.cases import Case

AGENT_FILE = "src/opentrain/agents/train.md"
PROMPT_FILE = "src/opentrain/kernel/prompt.py"
OUT_TOKENS = 700
"""Assumed output tokens per sampled turn, for estimates (a brief runs 300 to 900)."""


@dataclass
class Arm:
    name: str
    prompt: str
    source: str


def _body(text: str) -> str:
    """An agent file's prompt: the text after its front matter."""
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            return text[end + 4:].lstrip("\n")
    return text


def _repo_root() -> Path:
    here = Path(__file__).resolve().parent
    r = subprocess.run(["git", "-C", str(here), "rev-parse", "--show-toplevel"], capture_output=True, text=True)
    if r.returncode:
        raise ValueError("git: arms need a git checkout of OpenTrain")
    return Path(r.stdout.strip())


def resolve_arm(spec: str, name: str) -> Arm:
    spec = (spec or "current").strip()
    if spec == "current":
        from opentrain.kernel import prompt

        return Arm(name, prompt.DEFAULT, "current (kernel/prompt.py)")
    if spec.startswith("git:"):
        ref, _, rel = spec[4:].partition(":")
        r = subprocess.run(["git", "-C", str(_repo_root()), "show", f"{ref}:{rel or AGENT_FILE}"],
                           capture_output=True, text=True)
        if r.returncode:
            raise ValueError(f"{spec}: {r.stderr.strip() or 'not found'}")
        body = _body(r.stdout)
        if not body.strip() and not rel:  # from this change on, the prompt is built in code at that ref
            body = _prompt_at(ref)
        return Arm(name, body, spec)
    p = Path(spec).expanduser()
    if not p.is_file():
        raise ValueError(f"{spec}: not 'current', 'git:<ref>' or a prompt file")
    return Arm(name, _body(p.read_text()), str(p))


def _prompt_at(ref: str) -> str:
    """The train agent's full prompt as ``kernel/prompt.py`` builds it at a git ref (OpenTrain's own code)."""
    r = subprocess.run(["git", "-C", str(_repo_root()), "show", f"{ref}:{PROMPT_FILE}"], capture_output=True,
                       text=True)
    if r.returncode:
        raise ValueError(f"git:{ref}: no prompt in {AGENT_FILE} or {PROMPT_FILE}")
    scope: dict[str, Any] = {"__name__": "opentrain_prompt_at_ref"}
    exec(compile(r.stdout, f"{ref}:{PROMPT_FILE}", "exec"), scope)  # noqa: S102 - this repository's own file
    return scope["build"]()


class Harness:
    """A throwaway project that gives the engine's system prompt and tool list, without the person's state."""

    def __init__(self) -> None:
        from opentrain.kernel.agent import Agents
        from opentrain.kernel.project import Project
        from opentrain.kernel.tool import Registry
        from opentrain.kernel.tools import register_all

        self._tmp = tempfile.TemporaryDirectory(prefix="ot-decision-evals-")
        self.project = Project(self._tmp.name, state=Path(self._tmp.name) / ".opentrain")
        self.project.services["tools"] = Registry()
        register_all(self.project)
        self.agent = Agents(self.project).get("train")

    def system(self, arm: Arm) -> str:
        from opentrain.kernel.context import system_prompt

        return system_prompt(self.project, types.SimpleNamespace(prompt=arm.prompt))

    def tools(self, case: Case) -> list[Any]:
        from opentrain.kernel import llm

        tools = self.project.services["tools"].for_agent(self.agent, None)
        return [llm.ToolSpec(t.name, t.description, t.schema) for t in tools]

    def close(self) -> None:
        self.project.store.close()
        self._tmp.cleanup()


def estimate(cases: list[Case], arms: list[Arm], samples: int, model_ref: str, *, judge: bool = False,
             harness: Harness | None = None) -> dict[str, Any]:
    """Tokens and dollars a run would take, from the requests it would send. Nothing is called."""
    from opentrain.kernel.engines import model_info

    h = harness or Harness()
    try:
        tokens_in = 0
        for c in cases:
            tools = json.dumps([t.__dict__ for t in h.tools(c)])
            msgs = json.dumps(c.messages, default=str)
            for arm in arms:
                tokens_in += samples * (len(h.system(arm)) + len(tools) + len(msgs)) // 4
    finally:
        if harness is None:
            h.close()
    n = len(cases) * len(arms) * samples
    tokens_out = n * OUT_TOKENS
    judge_in = judge_out = 0
    if judge:  # one blind comparison per case and sample pair: the transcript tail, both turns, the rubric
        judge_in = len(cases) * samples * (2 * OUT_TOKENS + 3000)
        judge_out = len(cases) * samples * 200
    m = model_info(model_ref)
    usd = ((tokens_in + judge_in) * m.input_price + (tokens_out + judge_out) * m.output_price) / 1e6
    return {"model": model_ref, "cases": len(cases), "arms": [a.source for a in arms], "samples_per_arm": samples,
            "requests": n + (len(cases) * samples if judge else 0), "tokens_in": tokens_in + judge_in,
            "tokens_out": tokens_out + judge_out, "usd": round(usd, 2),
            "priced": bool(m.input_price or m.output_price)}


def as_called(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A recorded chat's history as the model would have made it today: each call to an operation becomes the
    verb call that reaches it (cases recorded before the verbs name the operations)."""
    from opentrain.ot import VERBS

    verb_of = {name: (verb, action) for verb, (_, acts) in VERBS.items() for action, name in acts.items()
               if name != verb}
    out = []
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            content = [{**c, "name": verb_of[c["name"]][0], "input": {"action": verb_of[c["name"]][1],
                                                                       **(c.get("input") or {})}}
                       if c.get("type") == "tool_call" and c.get("name") in verb_of else c for c in content]
            m = {**m, "content": content}
        out.append(m)
    return out


async def _one(provider: Any, req: Any, registry: Any = None) -> dict[str, Any]:
    from opentrain.kernel import llm
    from opentrain.ot import operation

    text, calls, usage, finish, error = "", [], llm.Usage(), "stop", None
    try:
        async for ev in provider.stream(req):
            if isinstance(ev, llm.Delta):
                text += ev.text
            elif isinstance(ev, llm.ToolCall):  # recorded as the operation it runs, like the chat records it
                name, args = operation(registry, ev.name, ev.input) if registry is not None else (ev.name, ev.input)
                calls.append({"name": name, "input": args})
            elif isinstance(ev, llm.Usage):
                usage = ev
            elif isinstance(ev, llm.Finish):
                finish, error = ev.reason, ev.error
    except llm.ProviderError as exc:
        finish, error = "error", str(exc)
    return {"text": text.strip(), "tool_calls": calls, "finish": finish, "error": error,
            "usage": {"input": usage.input, "output": usage.output}, "cost_usd": usage.cost}


async def sample(cases: list[Case], arms: list[Arm], samples: int, model_ref: str, *, concurrency: int = 4,
                 on_sample: Any = None) -> list[dict[str, Any]]:
    """Every case, every arm, ``samples`` times. Returns one record per sampled turn."""
    from opentrain.kernel import llm
    from opentrain.kernel.engines import get, model_info

    provider = get(model_ref)
    if getattr(provider, "kind", "step") != "step":
        raise ValueError(f"{model_ref} runs its own agent loop and cannot answer one step: pick a step model "
                         "(an anthropic/... model, an OpenAI-compatible endpoint)")
    model = model_info(model_ref)
    h = Harness()
    gate = asyncio.Semaphore(max(1, concurrency))
    try:
        async def job(case: Case, arm: Arm, i: int) -> dict[str, Any]:
            req = llm.Request(model=model.id, system=h.system(arm), messages=as_called(case.messages), tools=h.tools(case),
                              max_tokens=min(model.output, 4000))
            async with gate:
                out = await _one(provider, req, h.project.services["tools"])
            rec = {"case": case.id, "kind": case.kind, "arm": arm.name, "i": i, **out}
            if on_sample:
                on_sample(rec)
            return rec

        return list(await asyncio.gather(*(job(c, a, i) for c in cases for a in arms for i in range(samples))))
    finally:
        h.close()
