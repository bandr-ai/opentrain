"""What the engine's model is told: the agent's instructions, the environment, the policy, and
the project's own instructions (AGENTS.md / CLAUDE.md)."""

from __future__ import annotations

import platform
import subprocess
from datetime import date
from pathlib import Path
from typing import Any

INSTRUCTION_FILES = ("AGENTS.md", "CLAUDE.md")


def _git(directory: Path) -> str:
    try:
        branch = subprocess.run(["git", "-C", str(directory), "rev-parse", "--abbrev-ref", "HEAD"],
                                capture_output=True, text=True, timeout=5).stdout.strip()
        return f"git repo, branch {branch}" if branch else "not a git repo"
    except (OSError, subprocess.SubprocessError):
        return "not a git repo"


def instructions(directory: Path) -> list[tuple[str, str]]:
    """Project instruction files, nearest first; AGENTS.md wins over CLAUDE.md in the same folder."""
    out = []
    for d in [directory, *directory.parents][:4]:
        for name in INSTRUCTION_FILES:
            f = d / name
            if f.is_file():
                out.append((str(f), f.read_text(errors="replace")[:20_000]))
                break
        if (d / ".git").exists():
            break
    return out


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
        lines.append("Trainfile policy (enforced by the server; you cannot change it): "
                     f"budget {pol['budget']}, {int(pol['heldout'] * 100)}% of tasks sealed, "
                     f"scores per run {pol['eval_cap']} (how many times this chat may score a model on all the sealed "
                     f"tasks, not a number of tasks). The goal is not in the Trainfile: each chat has its own, "
                     f"from what the person asks in it (`goal_set` records it for this chat). Neither is the model "
                     f"to post-train: each chat picks its own base model and trainer from its goal "
                     f"(`cook trainer`), within the project's allowed models.")
    elif info.get("policy_error"):
        lines.append(f"Trainfile problem: {info['policy_error']}")
    else:
        lines.append("No Trainfile yet: the defaults apply until the user writes one (the `init` tool can).")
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


def artifact_style(project: Any, agent: Any) -> str:
    """Shared visual preferences, including for resumed provider CLI conversations."""
    from opentrain.kernel.skills import Skills
    from opentrain.kernel.tool import ToolError

    if getattr(agent, "name", "") != "train":
        return ""
    try:
        style = Skills(project.directory).get("excalidraw-diagram")
    except ToolError:
        return ""
    return f"# Shared artifact style ({style.name})\n{style.body.strip()}"


# What kind of agent a chat is training, as picked on home ("What you're training"). The ids match the web's
# AGENT_KINDS (web/src/pages/Dock.tsx). Each says what suits that kind, so the agent picks its tasks, data
# recipes and grader along those lines. It is a hint, never a filter: every recipe and method stays open.
AGENT_KINDS: dict[str, str] = {
    "coding": (
        "a coding agent: it works in a repository with tools (read, edit, run commands and tests). Often suits it: "
        "tasks sealed from the person's own coding sessions and checked by tests; data recipes built from their "
        "sessions and verified passes (cleaned, passes only, fewer better sessions, plus public coding-agent runs); "
        "graders that run the tests."
    ),
    "research": (
        "a deep research agent: it takes a question, searches the web over many steps, reads and cross-checks "
        "sources, and writes a cited answer or report. Often suits it: tasks that are research questions with a "
        "reference answer or a rubric, held out before any training, graded by a judge that also checks each "
        "citation supports its claim; data recipes built from research trajectories (the searches, the pages "
        "read, the final report), keeping only those that grade well; rewards for a correct, well-supported "
        "answer, with fewer wasted searches as the tie-break."
    ),
}


def chat_facts(project: Any, session_id: str | None) -> dict[str, bool]:
    """What the train prompt is assembled from, worked out once when the chat starts and kept in its session:
    a folder or a connection that appears mid-chat must not change the prompt (and break its cache)."""
    from opentrain.kernel import prompt as built_in

    session = project.store.get("session", session_id) if session_id else None
    kept = ((session or {}).get("metadata") or {}).get("prompt_facts")
    if isinstance(kept, dict):
        return kept
    found = built_in.facts(project, chat_kind(project, session_id))
    if session:
        project.store.update("session", session_id, {"metadata": {"prompt_facts": found}})
    return found


def chat_kind(project: Any, session_id: str | None) -> str | None:
    """The kind of agent this chat trains, as picked on home (``coding``, ``research``), or None."""
    if not session_id:
        return None
    try:
        from opentrain.kernel.plan import root_session

        meta = (project.session(root_session(project, session_id)) or {}).get("metadata") or {}
    except (KeyError, AttributeError):
        return None
    return str(meta.get("kind") or "") or None


def kind_note(project: Any, session_id: str | None) -> str:
    """The chat's agent kind as a system-prompt section, or "" when none was picked."""
    what = AGENT_KINDS.get(chat_kind(project, session_id) or "")
    if not what:
        return ""
    return ("# What this chat is training\nThe person said they are training " + what
            + " Take it as a starting idea, not a rule: lean toward what fits that kind when you suggest tasks, data "
              "recipes, methods and a grader, but keep every recipe and method open, and follow the person when "
              "they ask for something else.")


def system_prompt(project: Any, agent: Any, extra: list[str] | None = None, session_id: str | None = None) -> str:
    from opentrain.kernel import prompt as built_in
    from opentrain.kernel.skills import Skills
    from opentrain.ot import speak

    text = agent.prompt
    if getattr(agent, "name", "") == "train" and text == built_in.DEFAULT:  # not replaced by the person: per chat
        text = built_in.build(known=chat_facts(project, session_id))
    parts = [speak(text.strip()), "# Environment\n" + environment(project)]
    index = Skills(project.directory).index()
    style = artifact_style(project, agent)
    if style:
        parts.append(style)
    if index:
        parts.append("# Skills (load one with the skill tool before running that recipe)\n" + speak(index))
    for path, text in instructions(project.directory) + configured_instructions(project.directory):
        parts.append(f"# Instructions from {path}\n{text.strip()}")
    parts.append(kind_note(project, session_id))
    from opentrain.kernel import autonomy

    if autonomy.is_on(project, session_id):
        parts.append(autonomy.SYSTEM)
    parts.extend(extra or [])
    return "\n\n".join(p for p in parts if p)
