"""The tools the agent sees: a fixed set of post-training verbs, the same in every chat, engine and turn.

Each verb is one tool with an ``action``. An action runs one of OpenTrain's typed operations (the internal
tools in ``kernel/tools``), with that operation's own arguments, validation, permission check and spend record:
the verb only chooses which. So the whole surface the model sees is this table, and nothing about what a
call is allowed to do changes with it.

Why verbs and not one tool per operation: 91 tools cost about 14k tokens before the first message, and
the model picked among overlapping names (three ways to start a paid job, two to score, two to ship). A
list that changed when a skill loaded broke the prompt cache and hid tools a playbook named. A dozen verbs
that never change fix all three.

A call is recorded under the operation it ran (``{"tool": {"name": "tasks_mine", ...}}``), so the app,
the plan and the guards read the same records as before; the model's own history keeps the verb it called.
"""

from __future__ import annotations

import json
import re
from typing import Any

from opentrain.kernel.tool import Tool, ToolError

# verb -> (what it is for, {action: internal tool}). The first action is the default where a verb keeps the
# name of the operation it replaces (status, traces, jobs, gpus): an old call still means the same thing.
VERBS: dict[str, tuple[str, dict[str, str]]] = {
    # ---------------------------------------------------------------- talking to the person, the plan, pages
    "ask": ("Ask the person, only when they alone can answer",
            {"question": "question", "approve": "propose", "key": "key_request"}),
    "plan": ("This chat's plan: one step per paid or long job, each with its estimate; approved "
             "once by the person, then every approved step runs without asking again",
             {"set": "plan_set", "show": "plan_show", "approve": "plan_approve", "limit": "plan_limit",
              "item": "plan_item", "file": "plan_file", "end": "plan_end"}),
    "artifact": ("Pages beside the chat that lead the work (load skill artifact-design before your first make)",
                 {"make": "artifact_make", "list": "artifacts", "show": "artifact_show"}),
    # ---------------------------------------------------------------- the post-training loop
    "status": ("Where this project and chat stand, its Trainfile and goal, and problems with OpenTrain itself",
               {"show": "status", "init": "init", "goal": "goal_set", "report": "problem_report"}),
    "research": ("Search papers and practice, read a paper or a page, map how others do something (`map`), price a "
                 "scale, and what web search uses. For a recipe with its sources, `recipe design`",
                 {"search": "research_search", "map": "field_map", "paper": "paper_read", "page": "page_read",
                  "engine": "web_search_engine", "price": "research_price", "plan": "research_plan",
                  "review": "research_review", "findings": "findings_file"}),
    "data": ("Datasets: find the best public data for a use case, bring it in, read and shape it, say how answers "
             "are graded, label it or generate new rows with a teacher, and show the data card",
             {"search": "dataset_search", "peek": "dataset_peek", "import": "dataset_import",
              "public_traces": "coding_data_import", "list": "datasets", "show": "dataset_show", "sample": "data_sample",
              "add": "dataset_add", "edit": "dataset_edit", "label": "dataset_label", "generate": "dataset_generate",
              "grade": "dataset_grade", "check": "data_check", "measure": "data_measure", "review_file": "review_file",
              "card": "data_card"}),
    "traces": ("The person's own coding-agent logs on this machine (Claude Code, Codex, Cursor, ...): find and "
               "import them, score them as training examples, and name what goes wrong (moments, themes)",
               {"list": "traces", "scan": "traces_scan", "import": "traces_import", "score": "traces_score",
                "show": "trace_show", "moments": "moments", "themes": "themes", "themes_set": "themes_set",
                "themes_choose": "themes_choose", "profile": "traces_profile"}),
    "tasks": ("Verified coding tasks, each with a check that runs the repo's tests: mined from sessions and "
              "commits or generated from covered code, proved by controls, solved by a teacher, the newest sealed",
              {"mine": "tasks_mine", "from_history": "tasks_from_history", "generate": "tasks_generate",
               "prove": "tasks_prove", "import": "tasks_import", "pick": "tasks_pick", "list": "tasks_list", "show": "task_show", "add": "task_add",
               "lint": "tasks_lint", "rewrite": "tasks_rewrite", "repo_env": "repo_env",
               "attempt": "attempt_show", "teach": "tasks_teach"}),
    "recipe": ("This run's recipe: what it trains on, how, and how to tell it worked. `design` researches one with "
               "its sources (the plan this chat trains from; a step that differs from it says how and why); `show`, `export`, `set`, `defaults` (the tested "
               "starting points and price for a dataset), `estimate`, and which model trains where",
               {"design": "recipe_design", "show": "recipe_show", "export": "recipe_export", "set": "recipe_set", "skip": "recipe_skip",
                "defaults": "dataset_recipe", "estimate": "train_estimate", "trainer": "trainer_set", "models": "model_search",
                "backends": "backends", "students": "students", "library": "recipe_library",
                "file": "recipe_file", "map": "explore_file", "fit": "recipe_fit", "framework": "framework_design",
                "frameworks": "frameworks_list", "framework_file": "framework_file", "chat": "chat_read", "deps": "deps_check",
                "request": "request_lock"}),
    "run": ("Run a recipe step as a job: it returns at once and you are woken when it ends. `build` then `train` "
            "is the coding training set and its run. Read an action's `help` before its first paid run: the "
            "pre-flight and the order rules it checks are there",
            {"ladder": "dataset_ladder", "recipe": "recipe_run", "dataset": "dataset_train", "build": "data_build", "train": "job_start",
             "sample": "sample_run", "rl": "rl_update", "prompt": "prompt_version", "command": "job_command"}),
    "jobs": ("Jobs: what runs, one job's state and charts (a sampling or scoring job: its attempts so far and its "
             "model server's load), its log (cleaned, the crash and its known fix first); "
             "`charts`: look at and redraw the graphs the person sees for a run; `watch`: what wakes you "
             "while a job's attempts run",
             {"list": "jobs", "status": "job_status", "logs": "job_logs", "wait": "job_wait", "stop": "job_stop",
              "charts": "job_charts", "watch": "job_watch"}),
    "eval": ("Measure: freeze a test, score on sealed rows or tasks, past results, the before/after page, one "
             "prompt, the person's own eval, and why the latest run went the way it did",
             {"dataset": "dataset_eval", "freeze": "test_freeze", "tests": "tests_show", "version": "eval_request",
              "pick": "versions_pick", "general": "general_check",
              "results": "evals",
              "compare": "eval_comparison", "try": "model_try", "personal": "personal_eval",
              "doctor": "run_doctor"}),
    "ship": ("Ship through the gate, which decides; versions, what serving answers with, export, and the record "
             "of past runs",
             {"propose": "version_propose", "promote": "dataset_promote", "versions": "versions",
              "register": "version_register", "use": "version_use", "export": "export", "history": "record_query"}),
    "gpus": ("What OpenTrain runs on a GPU now and what it bills, stopping and serving it, and restarting this "
             "OpenTrain server",
             {"list": "gpus", "stop": "gpu_stop", "serve": "serving_start", "restart": "server_restart"}),
}

DEFAULTS = {"status": "show", "traces": "list", "jobs": "list", "gpus": "list"}

COSTLY: frozenset[str] = frozenset({
    # start work on a trainer, a GPU or a teacher
    "dataset_ladder", "recipe_run", "dataset_train", "data_build", "job_start", "sample_run", "rl_update", "prompt_version",
    "job_command", "dataset_eval", "versions_pick", "general_check", "data_check", "test_freeze", "eval_request", "model_try", "personal_eval", "dataset_label", "dataset_generate",
    "dataset_grade",
    "traces_score", "tasks_mine", "tasks_from_history", "tasks_generate", "tasks_prove", "tasks_teach",
    "recipe_design", "framework_design", "field_map", "subagent",
    # add, import or delete data
    "dataset_import", "coding_data_import", "dataset_add", "dataset_edit", "traces_import", "tasks_import",
    "task_add", "tasks_rewrite",
    # change what is live, stop what runs, approve spending, file an issue
    "version_propose", "dataset_promote", "version_register", "version_use", "export", "gpu_stop", "serving_start",
    "server_restart", "job_stop", "plan_approve", "problem_report",
})
"""Operations that start work, spend money, delete, or change what is live. The same call again from Claude Code or
Codex runs once (``kernel/loop.py`` ``Repeats``); for an agent outside OpenTrain, a verb with one of these is
listed as destructive (``kernel/bridge.py``)."""

READS: frozenset[str] = frozenset({
    "plan_show", "deps_check", "artifacts", "artifact_show", "status", "research_search", "paper_read", "page_read",
    "research_price",
    "dataset_search", "dataset_peek", "datasets", "dataset_show", "data_sample", "data_measure", "traces", "trace_show", "moments", "themes",
    "tasks_list", "task_show", "attempt_show", "recipe_show", "dataset_recipe", "train_estimate", "model_search",
    "backends", "students", "recipe_library", "chat_read", "frameworks_list", "jobs", "job_status", "job_logs",
    "job_wait", "evals", "tests_show", "versions", "record_query", "gpus", "skill", "read", "glob", "grep", "webfetch",
} | {f"{v}_help" for v in VERBS})
"""Operations that only read. For an agent outside OpenTrain a tool is listed read-only only if every action it
shows is one of these: a verb that also writes (``data`` shows and labels) is listed as writing."""

SIDE_BY_SIDE: frozenset[str] = READS | {"subagent"}
"""Operations a reply's later calls do not wait for. Any other may change what a later call reads or starts from, a
shell included, so the calls written after it run once it has ended (``kernel/loop.py`` ``_start_call``)."""

CHEAP_WRITES: frozenset[str] = frozenset({
    "artifact_make", "data_card", "eval_comparison", "framework_file", "goal_set", "init", "job_charts", "job_watch",
    "key_request",
    "plan_set", "plan_limit", "plan_item", "plan_file", "plan_end", "propose", "question", "recipe_export", "recipe_file", "recipe_fit", "recipe_set", "recipe_skip", "repo_env",
    "review_file", "run_doctor", "tasks_lint", "tasks_pick", "themes_choose", "themes_set", "traces_profile", "traces_scan",
    "trainer_set", "web_search_engine", "research_plan", "research_review", "findings_file", "explore_file",
    "request_lock",
})
"""Operations that are neither ``COSTLY`` nor ``READS``: they write the chat's own notes, settings or pages, or look at
this machine, and cost nothing, so a repeat of one does no harm. Every operation is in exactly one of the three
(``tests/test_bridge.py``), so a new one that spends cannot miss ``Repeats`` by being left out."""

HELP = "help"
"""Every verb's last action: the full description of its actions. A verb's own description carries one line per
action (the first sentence of the operation's description); the rules, defaults, costs and formats in the rest of
it are read through ``help``, so the tool list stays small and nothing in a description is out of reach."""

INTERNAL: frozenset[str] = (frozenset(t for _, acts in VERBS.values() for t in acts.values()) - set(VERBS)) | {
    f"{v}_help" for v in VERBS}
"""Operations reached only through a verb: registered (the API and tests call them by name), never listed."""


SUMMARY_MAX = 180
"""The longest an action's line in its verb's description may be: the line is the first sentence of the
operation's description, whole, so that sentence is written to stand alone."""


def summary(text: str) -> str:
    """An operation's one-line summary: the first sentence of its description, never cut. A sentence ends at a
    period followed by a space (or the end) outside brackets; ``e.g.`` and ``i.e.`` do not end one."""
    words = " ".join(text.split())
    depth = 0
    for i, ch in enumerate(words):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif (ch == "." and depth == 0 and (i + 1 == len(words) or words[i + 1] == " ")
              and not re.search(r"\b(e\.g|i\.e|etc|vs)$", words[:i])):
            return words[:i]
    return words.rstrip(".")


def _args(t: Tool) -> str:
    props = t.schema.get("properties", {})
    req = set(t.schema.get("required", []))
    return ", ".join(f"{k}*" if k in req else k for k in props)


def _merge(inner: dict[str, Tool]) -> dict[str, Any]:
    """One object schema for every action: ``action`` plus each action's arguments. A name two actions share
    keeps its shape when they agree; when they disagree (one takes a list, another an object; one allows five
    methods, another any), it takes what any of them takes, and its description says what each action takes. When
    the descriptions or shapes differ, it says what it means for each action, * marking the ones that require it
    (each action still checks its own arguments)."""
    from opentrain.kernel.tool import _shape

    users: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for action, t in inner.items():
        if "action" in t.schema.get("properties", {}):  # it would replace the verb's own list of actions
            raise ValueError(f"{t.name} takes `action`: rename it, a verb's `action` names the operation")
        req = set(t.schema.get("required", []))
        for k, v in t.schema.get("properties", {}).items():
            users.setdefault(k, []).append((action + ("*" if k in req else ""), _spoken(v)))
    props: dict[str, Any] = {}
    for k, used in users.items():
        shapes = [{k2: v2 for k2, v2 in v.items() if k2 != "description"} for _, v in used]
        same = len({json.dumps(s, sort_keys=True) for s in shapes}) == 1
        props[k] = used[0][1] if same else _union(shapes)
        said = [(a, v.get("description", "")) for a, v in used]
        if len(used) > 1 and (not same or len({d for _, d in said}) > 1):
            if not same:  # each action's own shape, since the merged one is wider than some of them
                said = [(a, f"{d} ({_shape(s)})" if d else _shape(s)) for (a, d), s in zip(said, shapes)]
            text = "; ".join(f"{a}: {d}" for a, d in said if d)
            bare = [a for a, d in said if not d]
            props[k] = {**props[k], "description": text + (f"; also {', '.join(bare)}" if bare else "")}
    return props


_FOR_TYPE = {"items": "array", "minItems": "array", "maxItems": "array", "properties": "object",
             "required": "object", "additionalProperties": "object", "minimum": "number", "maximum": "number",
             "minLength": "string", "maxLength": "string", "pattern": "string"}
"""The JSON-schema keywords that only constrain values of one type."""


def _union(shapes: list[dict[str, Any]]) -> dict[str, Any]:
    """A schema that accepts every value any of ``shapes`` accepts: the union of their types, and a keyword (an
    enum, an item shape, a minimum) only when every shape it could apply to has the same one."""

    def types(s: dict[str, Any]) -> list[str] | None:
        t = s.get("type")
        return None if t is None else t if isinstance(t, list) else [t]

    out: dict[str, Any] = {}
    every = [types(s) for s in shapes]
    if all(t is not None for t in every):
        kinds = list(dict.fromkeys(x for t in every for x in t))
        out["type"] = kinds[0] if len(kinds) == 1 else kinds
    for key in dict.fromkeys(k for s in shapes for k in s if k != "type"):
        kind = _FOR_TYPE.get(key)
        applies = [s for s, t in zip(shapes, every) if kind is None or t is None or kind in t
                   or (kind == "number" and "integer" in t)]
        values = {json.dumps(s.get(key), sort_keys=True) for s in applies}
        if len(values) == 1 and key in applies[0]:
            out[key] = applies[0][key]
    return out


def _spoken(schema: Any) -> Any:
    """A schema with its descriptions in the verbs the model calls."""
    if isinstance(schema, dict):
        return {k: speak(v) if k == "description" and isinstance(v, str) else _spoken(v) for k, v in schema.items()}
    if isinstance(schema, list):
        return [_spoken(x) for x in schema]
    return schema


def build_verb(verb: str, about: str, inner: dict[str, Tool]) -> Tool:
    default = DEFAULTS.get(verb)
    lines = [f"{about}.", "", "Actions (* = required; each action takes only its own arguments):"]
    for action, t in inner.items():
        lines.append(f"- {action}: {speak(summary(t.description))}. Args: {_args(t) or 'none'}")
    props = {"action": {"type": "string", "enum": list(inner),
                        "description": "which action" + (f" (default {default})" if default else "")},
             **_merge(inner)}
    schema = {"type": "object", "properties": props, "required": [] if default else ["action"],
              "additionalProperties": False}

    async def execute(ctx: Any, **args: Any) -> Any:
        """A verb called directly (the API, a test, a colliding name): run the action's tool, with its checks."""
        from opentrain.kernel.tool import run

        _, inner_args = resolve(verb, args, inner)
        return await run(inner[_action_of(verb, args, inner)], ctx, inner_args)

    return Tool(verb, "\n".join(lines), schema, execute, permission=lambda a: [], group="general", actions=inner)


def _action_of(verb: str, args: dict[str, Any], inner: dict[str, Tool]) -> str:
    action = args.get("action") or DEFAULTS.get(verb)
    if action not in inner:
        given = f"`{action}`" if action else "no action"
        hint = ""
        owners = [v for v, (_, acts) in VERBS.items() if v != verb and action in acts]
        best = _closest(action, args, inner, by_name=not owners, fit_at_least=2 if owners else 1)
        if owners and not best:  # the wrong verb (`eval build` for `run build`)
            hint = f" `{action}` is an action of {', '.join(owners)}: call that verb with action {action}."
        elif best:
            props = {k: v for k, v in ((inner[best].schema or {}).get("properties") or {}).items() if k != "action"}
            need = set((inner[best].schema or {}).get("required") or [])
            sig = ", ".join(f"{k}{'*' if k in need else ''}" for k in props)
            hint = f" Closest: {{\"action\": \"{best}\"{', ...' if props else ''}}} with {sig or 'no arguments'}."
        raise ToolError(f"{verb}: {given} is not one of its actions: {', '.join(inner)}.{hint} Call {verb} with "
                        f"action set to one of them and that action's own arguments; the same call again fails "
                        f"the same way.")
    return action


def _closest(action: Any, args: dict[str, Any], inner: dict[str, Tool], by_name: bool = True,
             fit_at_least: int = 1) -> str | None:
    """The action a wrong call most likely meant: the one taking most of its arguments, else (``by_name``) the
    nearest name."""
    import difflib

    given = {k for k in args if k != "action"}
    if given:
        fit = {a: len(given & set((t.schema or {}).get("properties") or {})) for a, t in inner.items()}
        best = max(fit, key=fit.get)
        if fit[best] >= fit_at_least:  # one shared argument does not outweigh an action of that name elsewhere
            return best
    if not by_name:
        return None
    near = difflib.get_close_matches(str(action or ""), list(inner), n=1, cutoff=0.5)
    return near[0] if near else None


def resolve(verb: str, args: dict[str, Any], inner: dict[str, Tool]) -> tuple[str, dict[str, Any]]:
    """(the internal tool's name, its arguments) for a verb call. Arguments another action of the verb takes
    are refused with the ones this action takes, so a mixed-up call says how to fix itself."""
    action = _action_of(verb, args, inner)
    t = inner[action]
    rest = {k: v for k, v in args.items() if k != "action" and v is not None}
    own = t.schema.get("properties", {})
    stray = [k for k in rest if k not in own]
    if stray:
        raise ToolError(f"{verb} {action} does not take {', '.join(stray)}; it takes {_args(t) or 'no arguments'} "
                        "(* = required).")
    return t.name, rest


def operation(reg: Any, name: str, args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """The operation a call runs, as the records name it: a verb call -> (internal tool, its arguments); any
    other call, or a verb call that cannot run, stays as it is."""
    t = reg.tools.get(name)
    if t is None or t.actions is None:
        return name, args
    try:
        return resolve(name, args, t.actions)
    except ToolError:
        return name, args


def explain(verb: str, inner: dict[str, Tool], topic: str | None = None) -> str:
    """The full description of a verb's actions (or of one, ``topic``), with each argument's meaning, in the
    verbs the model calls."""
    acts = {a: t for a, t in inner.items() if a != HELP}
    if topic:
        if topic not in acts:
            raise ToolError(f"{verb} help: `{topic}` is not one of its actions: {', '.join(acts)}.")
        acts = {topic: acts[topic]}
    out = []
    for action, t in acts.items():
        req = set(t.schema.get("required", []))
        args = [f"  - {k}{'*' if k in req else ''}: {' '.join(str(v.get('description') or v.get('type') or '').split())}"
                for k, v in t.schema.get("properties", {}).items()]
        out.append(f"## {verb} {action}\n{' '.join(t.description.split())}\n"
                   + ("Arguments (* = required):\n" + "\n".join(args) if args else "Arguments: none"))
    return speak("\n\n".join(out))


def _help_tool(verb: str, inner: dict[str, Tool]) -> Tool:
    async def execute(ctx: Any, topic: str | None = None) -> str:
        perms = ctx.project.services.get("permissions") if ctx is not None else None
        rules = perms.rules(ctx.agent) if perms is not None and ctx.agent is not None else None
        shown = {a: t for a, t in inner.items() if rules is None or not perms.hidden(ctx.agent, t.name, rules)}
        return explain(verb, shown, topic)

    return Tool(f"{verb}_{HELP}",
                "Any action's full description: its rules, defaults and costs. `topic`: one action (default all). "
                "Free; read it before an action's first paid or long call. It names every argument and what it means.",
                {"type": "object", "properties": {"topic": {"type": "string", "description": "an action (default: all)"}},
                 "required": [], "additionalProperties": False}, execute, permission=lambda a: [], group="general")


def register(reg: Any) -> None:
    """Add the verbs to a registry that already holds every internal tool, each with its ``help`` action."""
    for verb, (about, actions) in VERBS.items():
        inner = {a: reg.tools[name] for a, name in actions.items() if name in reg.tools and a != HELP}
        if inner:
            reg.add(_help_tool(verb, inner))
            inner[HELP] = reg.tools[f"{verb}_{HELP}"]
            reg.add(build_verb(verb, about, inner))


def view(t: Tool, agent: Any, perms: Any, rules: list[dict[str, Any]] | None = None) -> Tool | None:
    """The verb as this agent sees it: only the actions it may use (None when it may use none but ``help``).
    ``rules``: the agent's permission rules, when already read."""
    inner = t.actions
    if inner is None or perms is None:
        return t
    rules = perms.rules(agent) if rules is None else rules
    allowed = {a: x for a, x in inner.items() if not perms.hidden(agent, x.name, rules)}
    if not set(allowed) - {HELP}:
        return None
    if len(allowed) == len(inner):
        return t
    return build_verb(t.name, VERBS[t.name][0], allowed)


# ---------------------------------------------------------------- one vocabulary in everything the model reads

SAY: dict[str, str] = {name: f"{verb} {action}" for verb, (_, acts) in VERBS.items() for action, name in acts.items()
                       if name != verb} | {f"{v}_help": f"{v} help" for v in VERBS}
"""Each internal operation's name -> how the model calls it (``dataset_recipe`` -> ``recipe defaults``)."""

_LONG = re.compile(r'(?<![\w/.-])(' + "|".join(sorted((n for n in SAY if "_" in n), key=len, reverse=True))
                   + r')(?![\w"])')
_TICKED = re.compile(r"`(" + "|".join(sorted((n for n in SAY if "_" not in n), key=len, reverse=True)) + r")`")


def speak(text: str) -> str:
    """Text the model reads (a playbook, a tool's result or error, a job's reminder) in the verbs it can call:
    ``dataset_recipe`` becomes ``recipe defaults``. One-word names (``datasets``, ``versions``) change only when
    quoted as code, so plain words stay plain; a name that is a whole quoted value or key (an artifact kind
    "data_card", a JSON field) stays as it is."""
    if not text:
        return text
    text = _LONG.sub(_say, text)
    return _TICKED.sub(lambda m: f"`{SAY[m.group(1)]}`", text)


def _say(m: re.Match[str]) -> str:
    """One internal name in verb form, unless it already is one (``tasks repo_env``: the action keeps the name)."""
    said = SAY[m.group(1)]
    verb = said.split(" ", 1)[0]
    return m.group(1) if m.string[:m.start()].endswith(verb + " ") else said
