"""What the engine's model is told: the agent's instructions, the environment, the policy, the skills and the
instruction files the person named for OpenTrain (``instructions`` in opentrain.jsonc).

The repository's own AGENTS.md / CLAUDE.md are not part of it: they are written for coding in that repository,
not for post-training a model on it. What in them a post-training run needs (how the repo runs its tests) is the
task environment's to read (``tasks repo_env``, from the person's sessions), not the agent's instructions."""

from __future__ import annotations

import platform
import subprocess
from collections import OrderedDict
from datetime import date
from pathlib import Path
from typing import Any


def _git(directory: Path) -> str:
    try:
        branch = subprocess.run(["git", "-C", str(directory), "rev-parse", "--abbrev-ref", "HEAD"],
                                capture_output=True, text=True, timeout=5).stdout.strip()
        return f"git repo, branch {branch}" if branch else "not a git repo"
    except (OSError, subprocess.SubprocessError):
        return "not a git repo"


def environment(project: Any) -> str:
    info = project.info()
    pol = info.get("policy") or {}
    lines = [
        f"Working directory: {project.directory}",
        f"Project state: {project.state} (only the server's tools write here)",
        f"Repository: {_git(project.directory)}",
        f"Platform: {platform.system()} {platform.machine()}",
        f"Today: {date.today().isoformat()}",
    ]
    if pol:
        lines.append("Trainfile policy as this chat started (enforced by the server; you cannot change it; `status "
                     "show` has it as it is now): "
                     f"{int(pol['heldout'] * 100)}% of tasks sealed, "
                     f"scores per run {pol['eval_cap']} (how many times this chat may score a model on all the sealed "
                     f"tasks, not a number of tasks). The goal is not in the Trainfile: each chat has its own, "
                     f"from what the person asks in it (`status goal` records it for this chat). Neither is the model "
                     f"to post-train: each chat picks its own base model and trainer from its goal "
                     f"(`recipe trainer`), within the project's allowed models.")
    elif info.get("policy_error"):
        lines.append(f"Trainfile problem: {info['policy_error']}")
    else:
        lines.append("No Trainfile yet: the defaults apply until one is written (`status init` writes it).")
    from opentrain.kernel import walls

    # as the chat started (money left is in each message's [Now: ...] line; datasets in `data list`)
    lines += walls.lines(walls.capabilities(), budget=False)
    return "\n".join(lines)


def configured_instructions(directory: Path) -> list[tuple[str, str]]:
    """Extra instruction files named under ``instructions`` in opentrain.jsonc (paths or globs)."""
    from opentrain.kernel import config

    try:
        names = config.load(directory).get("instructions") or []
    except ValueError:
        return []
    out = []
    for n in names:
        for f in sorted(directory.glob(n)) if not Path(n).expanduser().is_absolute() else [Path(n).expanduser()]:
            if f.is_file():
                out.append((str(f), f.read_text(errors="replace")[:20_000]))
    return out


def chat_facts(project: Any, session_id: str | None) -> dict[str, bool]:
    """What the train prompt is assembled from, worked out once when the chat starts and kept in its session:
    a folder or a connection that appears mid-chat must not change the prompt (and break its cache)."""
    from opentrain.kernel import prompt as built_in

    session = project.store.get("session", session_id) if session_id else None
    kept = ((session or {}).get("metadata") or {}).get("prompt_facts")
    if isinstance(kept, dict):
        return kept
    found = built_in.facts(project)
    if session:
        project.store.update("session", session_id, {"metadata": {"prompt_facts": found}})
    return found


FROZEN_CHATS = 256
"""How many chats' prompts one server process keeps (the oldest is put together again if its chat comes back)."""

_frozen: OrderedDict[tuple[str, str, str, int], str] = OrderedDict()


def system_prompt(project: Any, agent: Any, extra: list[str] | None = None, session_id: str | None = None) -> str:
    """The system prompt for one step of a chat.

    Its body (the agent's prompt, the environment, the skills index, the configured instruction files, the chat's
    kind) is put together once per chat, at its first step, and every later step of that chat gets it byte for
    byte: the engine's prompt cache holds, and no step re-reads every SKILL.md, the Trainfile and the config or
    runs git. So a skill, the Trainfile or opentrain.jsonc edited mid-chat reaches the prompt at the next chat
    (or the chat's first step after this server restarts), never between two steps. The tools that read them
    (``skill``, ``status show``) read them live. Only the tail can change within a chat: autonomy, which the
    person switches, and ``extra`` (the step-limit note on a turn's last step)."""
    key = (str(getattr(project, "directory", "")), session_id, getattr(agent, "name", ""),
           hash(getattr(agent, "prompt", ""))) if session_id else None
    body = _frozen.get(key) if key else None
    if body is None:
        body = _body(project, agent, session_id)
        if key:
            _frozen[key] = body
            while len(_frozen) > FROZEN_CHATS:
                _frozen.popitem(last=False)
    elif key:
        _frozen.move_to_end(key)
    parts = [body, system_tail(project, session_id), *(extra or [])]
    return "\n\n".join(p for p in parts if p)


def system_tail(project: Any, session_id: str | None) -> str:
    """The part of a chat's system prompt that the person can change between two steps: the autonomous-mode
    section (with its time limit), "" when autonomy is off. An engine that is given the system prompt only when its
    thread starts (Codex) gets this again whenever it changed."""
    from opentrain.kernel import autonomy

    return autonomy.system(project, session_id) if autonomy.is_on(project, session_id) else ""


def _body(project: Any, agent: Any, session_id: str | None) -> str:
    from opentrain.kernel import prompt as built_in
    from opentrain.kernel.skills import Skills
    from opentrain.ot import speak

    text = agent.prompt
    if getattr(agent, "name", "") == "train" and text == built_in.DEFAULT:  # not replaced by the person: per chat
        text = built_in.build(known=chat_facts(project, session_id))
    parts = [speak(text.strip())]
    index = Skills(project.directory).index()
    if index:
        parts.append("# Skills (the skill tool loads one)\n" + speak(index))
    for path, text in configured_instructions(project.directory):
        parts.append(f"# Instructions from {path}\n{text.strip()}")
    # last: what differs between chats of one project (the date, the policy as the chat started) and what the
    # tail adds within a chat (autonomy, the step-limit note). Everything above it is the same for every chat
    # with the same facts, so a provider with explicit breakpoints caches it once for all of them (VOLATILE).
    parts.append(VOLATILE + environment(project))
    return "\n\n".join(p for p in parts if p)


VOLATILE = "# Environment\n"
"""Where the system prompt's per-chat part starts: providers that place cache breakpoints put one before it."""


def split_volatile(system: str) -> tuple[str, str]:
    """(the part of a system prompt shared across chats, the per-chat part from VOLATILE on; "" when absent)."""
    i = system.rfind("\n\n" + VOLATILE)
    return (system, "") if i < 0 else (system[:i], system[i + 2:])
