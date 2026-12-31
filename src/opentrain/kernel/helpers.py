"""Which model a helper (a subagent, a data review: a chat that another chat starts) runs on.

Every one is started here, whoever asked for it: the agent (``subagent``), or OpenTrain itself (recipe and framework
research, the data review). The first of these that names a model decides:

1. the call: ``subagent`` with ``model``;
2. the chat: its ``helper_model``, set by ``subagent_model`` or above the message bar;
3. the helper's agent file (``model:``);
4. the model of the chat that starts it.

A model that was named and cannot run here is refused, with those that can: a helper never runs on another one unsaid.
"""

from __future__ import annotations

from typing import Any

from opentrain.kernel.tool import ToolError

LISTED = 12
"""Models named per provider when one is refused; Cursor lists hundreds."""


def connected(ref: str = "") -> str:
    """The models that can run here, a line per provider, the ones most like ``ref`` first; only its provider's when
    that one is connected."""
    from difflib import SequenceMatcher

    from opentrain.kernel.engines import providers

    here = [p for p in providers() if p.connected and p.models]
    here = [p for p in here if p.id == ref.partition("/")[0]] or here
    lines = []
    for p in here:
        refs = [m.ref for m in p.models if m.id != "default"] or [m.ref for m in p.models]
        if len(refs) > LISTED:
            refs.sort(key=lambda r: -SequenceMatcher(None, ref, r).ratio())
        more = f" and {len(refs) - LISTED} more" if len(refs) > LISTED else ""
        lines.append(f"- {p.name}: {', '.join(refs[:LISTED])}{more}")
    return "\n".join(lines) or "- none"


def cannot_run(ref: str) -> str | None:
    """Why ``ref`` cannot run here, or None. An id is refused only when its CLI lists its models and lacks it: a new
    Claude model runs without a change here, and Claude Code itself refuses a name it does not know."""
    from opentrain.kernel.engines import missing
    from opentrain.kernel.engines.agents import AGENTS, listed

    if why := missing(ref):
        return why
    provider, _, mid = ref.partition("/")
    ids = listed(AGENTS[provider]) if provider in AGENTS and mid != "default" else []
    return f"{AGENTS[provider].name} has no model {mid!r}" if ids and mid not in ids else None


def check(ref: str, effort: str = "") -> None:
    """Refuse a model that cannot run here, or an effort it does not take. May ask a CLI for its models: not for the
    server's loop."""
    from opentrain.kernel.engines import model_info

    if why := cannot_run(ref):
        raise ToolError(f"no helper can run on {ref!r}: {why}. Models connected here:\n{connected(ref)}")
    takes = model_info(ref).efforts
    if effort and effort not in takes:
        raise ToolError(f"{ref} takes no effort {effort!r}: " + (f"use one of {', '.join(takes)}" if takes else
                        "OpenTrain knows of no effort levels for it") + ", or leave effort out")


def runs_on(project: Any, session: dict[str, Any]) -> str:
    """The model a chat runs on, as provider/model."""
    return project.services["runner"].resolve_model(session, project.services["agents"].get(session.get("agent")))


def pick(project: Any, parent_id: str, agent: Any, model: str = "", effort: str = "") -> dict[str, str]:
    """The ``model`` and ``effort`` a new helper of this chat gets, not checked (``check``). Without ``effort`` it thinks
    as hard as the chat that starts it, where its model takes that (``effort_for``)."""
    parent = project.session(parent_id)
    if not model:
        effort = effort or parent.get("helper_effort") or ""
    return {"model": model or parent.get("helper_model") or agent.model or runs_on(project, parent),
            **({"effort": effort} if effort else {})}


def start(project: Any, parent_id: str, agent: str, title: str, picked: dict[str, str]) -> dict[str, Any]:
    """The helper's chat, on what ``pick`` chose."""
    return project.create_session(title=title, agent=agent, parent_id=parent_id, **picked)
