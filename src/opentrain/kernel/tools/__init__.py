"""The tools the engine's model can call: general ones (shell, files, search, todo, question,
skill, subagent, webfetch), the dataset tools (any data, graders, evals, training, the gate) and
the coding-session tools (mining tasks from agent sessions, sampling, jobs, versions)."""

from __future__ import annotations

from typing import Any

# What the main agent always sees: talking, files, the plan and jobs, status and pages. Everything else
# arrives with the skill that needs it (a skill's ``tools:`` names packs), so a turn starts small.
CORE = frozenset({
    "shell", "read", "write", "edit", "glob", "grep", "todo", "question", "key_request", "propose", "skill",
    "subagent", "webfetch", "status", "init", "goal_set", "plan_set", "plan_show", "jobs", "job_status",
    "job_wait", "job_logs", "job_stop", "artifact_make", "artifacts", "artifact_show",
    # what is running on a GPU and stopping it, and restarting the server: needed in any chat, skill or not
    "gpus", "gpu_stop", "serving_start", "server_restart",
})
PACKS: dict[str, frozenset[str]] = {
    # the person's coding agents: traces, tasks from sessions, commits and generated bugs, attempts with pi
    "coding": frozenset({"traces_scan", "traces_import", "traces_score", "traces", "trace_show", "moments", "themes", "themes_set",
                         "themes_choose", "tasks_mine", "tasks_from_history", "tasks_generate", "tasks_prove",
                         "tasks_list", "task_show", "task_add", "tasks_lint", "tasks_rewrite", "sample_run", "repo_env",
                         "attempt_show", "coding_data_import", "personal_eval", "students"}),
    # training, scoring and shipping, on any data
    "train": frozenset({"data_build", "recipe_set", "train_estimate", "job_start", "job_command", "trainer_set",
                        "backends", "eval_request", "eval_comparison", "version_propose", "versions", "version_use",
                        "record_query", "export", "data_card", "run_doctor", "prompt_version"}),
    # any other data: find, import, grade, evaluate, train, gate
    "data": frozenset({"dataset_search", "dataset_peek", "dataset_import", "dataset_add", "dataset_edit",
                       "dataset_label", "dataset_show", "datasets", "dataset_recipe", "dataset_grade", "dataset_eval",
                       "evals", "dataset_train", "dataset_promote", "model_try"}),
    # recipes from the literature: the main agent hands the reading to the research subagent
    "research": frozenset({"research_recipes", "research_search", "paper_read"}),
    # the research subagent's own tools; no skill loads these into the main agent's chat
    "research_agent": frozenset({"page_read", "recipes_report"}),
}


def session_packs(project: Any, sid: str | None) -> set[str]:
    """Packs this chat has loaded (kept on its root session, so subsessions and later turns see them)."""
    if not sid:
        return set()
    try:
        from opentrain.kernel.plan import root_session

        meta = (project.session(root_session(project, sid)) or {}).get("metadata") or {}
    except (KeyError, ValueError):
        return set()
    return set(meta.get("packs") or [])


def add_packs(project: Any, sid: str, packs: list[str] | tuple[str, ...]) -> list[str]:
    """Make ``packs`` visible in this chat from now on; return the ones that were new."""
    from opentrain.kernel.plan import root_session

    new = [p for p in packs if p in PACKS and p not in session_packs(project, sid)]
    if new:
        root = root_session(project, sid)
        meta = dict((project.session(root) or {}).get("metadata") or {})
        meta["packs"] = sorted({*meta.get("packs", []), *new})
        project.store.update("session", root, {"metadata": meta})
    return new


def pack_of(tool: str) -> str | None:
    if tool in CORE:
        return None
    return next((p for p, names in PACKS.items() if tool in names), "other")


def register_all(project: Any) -> None:
    from opentrain.kernel.tools import artifacts, coding, data, general, ops, research, train

    reg = project.services["tools"]
    reg.add(*general.tools())
    reg.add(*ops.tools())
    reg.add(*data.tools())
    reg.add(*train.tools())
    reg.add(*coding.tools())
    reg.add(*artifacts.tools())
    reg.add(*research.tools())
