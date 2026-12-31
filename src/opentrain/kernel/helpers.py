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

import logging
import re
import threading
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from opentrain.kernel.tool import Tool, ToolError

log = logging.getLogger("opentrain.helpers")

LISTED = 12
"""Models named per provider; Cursor lists hundreds."""


def connected(ref: str = "") -> str:
    """The models that can run here, a line per provider, the ones most like ``ref`` first; only its provider's when
    that one is connected. Without ``ref``, a provider with more than ``LISTED`` names one of each family."""
    from difflib import SequenceMatcher

    from opentrain.kernel.engines import providers

    here = [p for p in providers() if p.connected and p.models]
    here = [p for p in here if p.id == ref.partition("/")[0]] or here
    lines = []
    for p in here:
        refs = [m.ref for m in p.models if m.id != "default"] or [m.ref for m in p.models]
        if len(refs) > LISTED and not ref:
            families: dict[str, str] = {}
            for r in refs:
                families.setdefault(re.split(r"[-\d]", r.partition("/")[2])[0], r)
            lines.append(f"- {p.name}: {len(refs)} models, such as {', '.join([*families.values()][:LISTED])}; a wrong name is "
                         "answered with the closest")
            continue
        if len(refs) > LISTED:
            refs.sort(key=lambda r: -SequenceMatcher(None, ref, r).ratio())
        more = f" and {len(refs) - LISTED} more" if len(refs) > LISTED else ""
        lines.append(f"- {p.name}: {', '.join(refs[:LISTED])}{more}")
    return "\n".join(lines) or "- none"


class Listing:
    """The connected models, read on a thread of its own: a CLI takes seconds to list its models the first time
    (Antigravity 7, Cursor 3) and nothing waits for that. After it they are cached (``engines.agents``), and a read is
    a millisecond, so each look reads again: a provider connected a moment ago is there."""

    WAIT = 0.05
    """Seconds a look waits for its read."""

    def __init__(self, read: Callable[[], str] = connected):
        self.read = read
        self.text = ""
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def get(self) -> str:
        """The models now, or what was last read ("" before the first) when a CLI is slow to say."""
        with self._lock:
            if not (self._thread and self._thread.is_alive()):
                self._thread = threading.Thread(target=self._refresh, name="connected-models", daemon=True)
                self._thread.start()
            thread = self._thread
        thread.join(self.WAIT)
        return self.text

    def _refresh(self) -> None:
        try:
            self.text = self.read()
        except Exception:  # noqa: BLE001 - the last list stands
            log.warning("could not list the connected models", exc_info=True)


LISTING = Listing()

BY_VERBS = ("recipe", "framework", "explore", "lead", "researcher")
"""Subagents that ``recipe design`` and ``recipe framework`` start with a brief of their own."""

DESCRIPTION_MAX = 4096
"""Characters of a tool's description Claude Code passes on (2.1.358, seen on the request it sends); it cuts the rest,
and the models are at the end."""


def offer(project: Any, sid: str | None, agent: Any, tools: list[Tool]) -> list[Tool]:
    """``tools`` with the names a chat's ``subagent`` takes: its subagents and the connected models. A chat that is
    itself a helper starts none, so it gets them unchanged."""
    session = project.store.get("session", sid) if sid else None
    if not session or session.get("parent_id") or not agent.primary:
        return tools
    return [replace(t, description=f"{t.description}\n\n{_names(project, session, len(t.description) + 2)}")
            if t.name == "subagent" else t for t in tools]


_KEEPING = threading.Lock()


def _names(project: Any, session: dict[str, Any], taken: int) -> str:
    """The names, the same for the life of the chat: another text would lose its prompt cache. Until the models were
    listed once, the subagents alone, and nothing is kept."""
    if kept := session.get("subagent_names"):
        return kept
    models = LISTING.get()
    models = f"\n\nModels for `model`:\n{models}" if models else ""
    agents, room = project.services["agents"].subagents(), DESCRIPTION_MAX - taken
    for width in (160, 80, 0):  # characters said of each subagent: fewer when many were added
        said = _subagents(agents, width)
        if len(said) + len(models) <= room:
            break
    models = _cut(models, max(room - len(said), room // 2))  # still too long: each keeps half
    text = _cut(said, room - len(models)) + models
    if not models:
        return text
    with _KEEPING:  # two first looks at once: the chat keeps one text
        if kept := project.session(session["id"]).get("subagent_names"):
            return kept
        project.store.update("session", session["id"], {"subagent_names": text})
    return text


def _cut(text: str, most: int) -> str:
    """``text`` in at most ``most`` characters, cut between words where it has them."""
    return text if len(text) <= most else (text[:most - 1].rsplit(" ", 1)[0] or text[:most - 1]).rstrip(" ,") + "…"


def _subagents(agents: list[Any], width: int) -> str:
    def about(a: Any) -> str:
        first = re.split(r"(?<=[^.\s]{2})\. ", " ".join(str(a.description).split()), maxsplit=1)[0].rstrip(".")
        return f": {_cut(first, width)}" if width else ""

    lines = [f"- {a.name}{about(a)}" for a in agents if a.name not in BY_VERBS]
    if verbs := [a.name for a in agents if a.name in BY_VERBS]:
        lines.append(f"- {', '.join(verbs)}: for research; `recipe design` and `recipe framework` start these themselves")
    return "Subagents for `agent`:\n" + "\n".join(lines)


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


def ran_on(project: Any, session: dict[str, Any]) -> str:
    """``runs_on``, with the model its CLI said it ran in place of an unnamed default."""
    ref = runs_on(project, session)
    if not ref.endswith("/default"):
        return ref
    said = next((m["ran_model"] for m in reversed(project.store.find("message", session_id=session["id"]))
                 if m.get("ran_model") and m.get("model") == ref), "default")
    return f"{ref.partition('/')[0]}/{said}"


def note_ran(project: Any, job_id: str, session: dict[str, Any]) -> None:
    """Put ``ran_on`` on the helper's finished job. Only a label: failing to write it must not fail the job."""
    try:
        project.store.update("job", job_id, {"runs_on": ran_on(project, session)})
    except Exception:  # noqa: BLE001
        log.warning("could not note the model of run %s", job_id, exc_info=True)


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
