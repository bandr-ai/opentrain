"""The train agent's prompt, built from sections in kernel/prompt.py: what every chat gets, what only some do."""

from __future__ import annotations

import types
from pathlib import Path

import opentrain
from opentrain.kernel import prompt


def _project(tmp_path, **files):
    for rel, text in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return types.SimpleNamespace(directory=tmp_path, state=tmp_path)


def test_every_chat_carries_the_guarantees(tmp_path, monkeypatch):
    """The rules OpenTrain's numbers rest on are in every assembly, and stated more than once where they can
    be broken."""
    monkeypatch.setattr(prompt, "_connected", lambda iid: False)
    for text in (prompt.DEFAULT, prompt.build(_project(tmp_path))):
        for rule in ("TRAINING ON SEALED DATA", "SPENDING BEFORE THE GO-AHEAD", "SHIPPING PAST THE GATE",
                     "REPORTING A NUMBER THAT WAS NOT MEASURED", "never read `.opentrain/heldout/`",
                     "the gate decides", "The guards are in code"):
            assert rule in text, rule
        assert text.count("spend nothing") + text.count("Spend nothing") >= 2  # restated where it is broken
        assert text.count("held-out") >= 4


def test_sections_that_do_not_apply_are_left_out(tmp_path, monkeypatch):
    monkeypatch.setattr(prompt, "_connected", lambda iid: False)
    monkeypatch.setattr(prompt, "_trainer", lambda project: "tinker")  # the default depends on what is installed
    monkeypatch.setattr("shutil.which", lambda name: None)
    plain = prompt.build(_project(tmp_path))
    assert "# Coding work" not in plain and "load `goal/coding` first" in plain
    assert "is not a hang" not in plain and "modal container stop" not in plain
    assert "claude-code/*" not in plain
    coding = prompt.build(_project(tmp_path / "c", **{"traces/index.jsonl": "{}\n"}))
    assert "# Coding work" in coding  # the project has the person's traces
    monkeypatch.setattr(prompt, "_connected", lambda iid: iid == "modal")
    gpu = prompt.build(_project(tmp_path / "g"))
    assert "is not a hang" in gpu and "modal container stop" in gpu
    assert len(plain) < len(prompt.DEFAULT)
    # every section on: about 6.4k tokens before 2026-12-10 (less the install path, whose length is the machine's)
    assert (len(prompt.DEFAULT) - len(str(Path(opentrain.__file__).resolve().parent))) / 4 < 4800


def test_only_a_chat_on_opentrain_itself_is_told_where_its_code_runs():
    """Round 7: an agent read another checkout of OpenTrain, so the prompt named where the running code is. A
    benchmark agent then spent its first 23 minutes reading that code: a path to it, and "read the source", read
    as a place to look. Only a chat whose project is OpenTrain gets the path; no chat is pointed at the source."""
    code = str(Path(opentrain.__file__).resolve().parent)
    assert code in prompt.build(known={"own_code": True})
    assert code not in prompt.build(known={}) and code not in prompt.build(known={"own_code": False})
    assert "read the source" not in prompt.DEFAULT


def test_the_prompt_is_the_same_turn_after_turn(tmp_path):
    p = _project(tmp_path)
    assert prompt.build(p) == prompt.build(p)  # nothing per turn in it: the engine's prompt cache holds


def test_the_train_agent_gets_the_built_prompt_and_a_person_can_replace_it(tmp_path, monkeypatch):
    monkeypatch.setattr("opentrain.kernel.context.environment", lambda _: "test environment")
    from opentrain.kernel.agent import load
    from opentrain.kernel.context import system_prompt

    agents, _ = load(tmp_path)
    assert agents["train"].prompt == prompt.DEFAULT
    project = types.SimpleNamespace(directory=tmp_path, state=tmp_path / ".opentrain")
    assert "# Never" in system_prompt(project, agents["train"])
    own = tmp_path / ".opentrain" / "agents"
    own.mkdir(parents=True)
    (own / "train.md").write_text("---\nsteps: 9\n---\nYou are my own trainer.")
    agents, _ = load(tmp_path)
    text = system_prompt(project, agents["train"])
    assert text.startswith("You are my own trainer.") and "# Never" not in text


def test_the_facts_are_worked_out_once_per_chat(tmp_path, monkeypatch):
    from opentrain.kernel import context

    calls = []
    monkeypatch.setattr(prompt, "facts", lambda project=None: calls.append(1) or
                        {"coding": False, "gpu_accounts": False, "modal": False, "claude_code": False})
    sessions = {"s1": {"id": "s1", "metadata": {}}}

    class Store:
        def get(self, kind, oid):
            return sessions.get(oid)

        def update(self, kind, oid, patch):
            sessions[oid]["metadata"].update(patch["metadata"])

    project = types.SimpleNamespace(store=Store(), directory=str(tmp_path))
    first = context.chat_facts(project, "s1")
    (tmp_path / "tasks").mkdir()  # a folder that appears mid-chat changes nothing
    assert context.chat_facts(project, "s1") == first and len(calls) == 1


def test_rules_for_the_agents_own_code_and_the_turn_state():
    text = prompt.DEFAULT
    for rule in ("disk is gone when the job ends", "Every value in what you run is real", "`[Now: ...]`", "a forecast, not a limit",
                 "check it against the real inputs", "`status report`"):
        assert rule in text, rule
    for gone in ("renamed or removed", "pin every dependency", "flash-attention", "accumulation steps",
                 "An error you have not seen", "then run the step again", "Offer another trainer",
                 "Reuse an existing recipe", "or read the source"):
        assert gone not in " ".join(text.split()), gone  # a prescription learned from past runs, not a fact


def test_the_recipe_gets_the_persons_words_and_the_agents_plan_as_an_idea():
    """02-trl: told to pass "the goal and what they said", the agent appended its own plan to the goal, and the
    recipe kept that plan as the person's."""
    text = " ".join(prompt.DEFAULT.split())
    assert "`recipe design` with the goal and what they said" not in text
    assert "preliminary recipe estimate" not in text  # a price waits for the recipe like training does
    for rule in ("`recipe design` takes the goal and what you checked. It returns at once",
                 "A choice they left open goes in `assumes` with its tradeoff", "price and time from `research price`",
"undoing it would waste data generation or training",
                 "the options mean substantially different work", "nothing you can check settles it"):
        assert rule in text, rule


def test_what_the_model_reads_names_each_call_once_and_no_internal_names(tmp_path):
    """The prompt, every skill, the environment and every verb's schema, as the model reads them: no call
    named twice (`tasks tasks repo_env`) and no operation the model cannot call (`goal_set`, `dataset_train`)."""
    import json
    import re
    from pathlib import Path

    from opentrain import ot
    from opentrain.kernel import autonomy, context
    from opentrain.kernel.skills import Skills
    from opentrain.kernel.tools import artifacts, coding, data, general, ops, research, train

    root = Path(__file__).resolve().parents[1]
    tools = {t.name: t for m in (general, ops, data, train, coding, artifacts, research) for t in m.tools()}
    pol = {"trainer": "tinker", "base_model": "m", "heldout": 0.2, "eval_cap": 3}
    project = types.SimpleNamespace(directory=tmp_path, state=tmp_path / ".opentrain", info=lambda: {"policy": pol})
    texts = {"prompt": ot.speak(prompt.DEFAULT), "skills index": ot.speak(Skills(root).index()),
             "environment": context.environment(project), "autonomy": autonomy.SYSTEM + autonomy.NUDGE}
    texts.update({f"skill {sk.name}": ot.speak(sk.body) for sk in Skills(root).all().values()})
    for verb, (about, acts) in ot.VERBS.items():
        t = ot.build_verb(verb, about, {a: tools[n] for a, n in acts.items() if n in tools})
        texts[f"verb {verb}"] = t.description + "\n" + json.dumps(t.schema)
    twice = re.compile(r"\b(" + "|".join(ot.VERBS) + r") \1 [a-z_]+")
    actions = {a for _, acts in ot.VERBS.values() for a in acts}
    internal = sorted((n for n in ot.SAY if "_" in n and n not in actions), key=len, reverse=True)
    leak = re.compile(r"(?<![\w/.-])(" + "|".join(internal) + r")(?![\w])")
    for where, text in texts.items():
        assert not twice.search(text), f"{where}: {twice.search(text).group(0)}"
        assert not leak.search(text), f"{where}: {leak.search(text).group(0)}"


def test_no_line_tells_the_agent_to_stop_early_or_hold_back():
    """Round 5: these lines told the agent to stop at a pilot, skip training or keep the Claude login for a few
    rows. The goal stops the ladder's rungs, not the run; a shared topic with the test is not a leak."""
    text = " ".join(prompt.DEFAULT.split())
    for gone in ("Finishing early is fine", "A baseline alone can be the answer", "20 rows or fewer",
                 "until the goal is met", "stopping at the goal", "makes every later score meaningless"):
        assert gone not in text, gone
    for gone in ("in parallel, and keep the winners", "all the data, holdouts kept only to measure"):
        assert gone not in text, gone  # method left to the agent
    for kept in ("Deliver the strongest validated result", "`plan end` with what you judged",
                 "the goal stops its rungs, not the run",
                 "Sharing a term, name or topic with the test is fine", "comparisons include noise"):
        assert kept in text, kept
    assert "Lean toward trying" not in text


def test_one_stop_rule_the_agent_ends_the_run_the_person_cancels():
    """Round 6: the prompt said both "stop paid work only when the person says so" and "`plan end`". One rule:
    the run goes on while something is worth trying; the agent ends it with `plan end`, the person by cancelling."""
    text = " ".join(prompt.DEFAULT.split())
    assert "Stop paid work only when the person says so" not in text
    assert text.count("`plan end`") == 1 and "the person by cancelling" in text
    assert "No spend limit unless the person sets one" in text and "money left or spent is never a reason to stop" in text
    for gone in ("only the parts of the work it needs", "read only the relevant source", "a few cents per eval",
                 "the better bulk route", "methods in order", "for cents", "Assumed 9B", "4B costs half",
                 "then OPD, rejection or RL"):
        assert gone not in text, gone  # minimising, a fixed order, a size anchor or an unmeasured price


def test_agents_and_skills_read_as_much_as_needed_and_carry_no_run_examples():
    """The recipe agent and the researchers read a source as far as the question needs (no "abstracts first",
    no tool-call budget); no example model, task kind or size anchor taken from a past run steers a choice."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    files = [*(root / "src/opentrain/agents").glob("*.md"),
             *(p for p in (root / "skills").rglob("*.md") if p.name not in ("recipes.md", "students.md"))]
    text = {p.name if "agents" in p.parts else str(p.relative_to(root)): " ".join(p.read_text().split())
            for p in files}
    for where, body in text.items():
        for gone in ("Read abstracts first", "Stop reading a source", "about ten tool calls", "two or three",
                     "when time allows", "Assumed 9B", "4B costs half", "a TTS model", "such as a speech model",
                     "a speech model, another framework", "SWE-Master", "Qwen3.5-4B", "the cheap check",
                     "the coding model in an hour", "is the default first run", "Prefer a small one first"):
            assert gone not in body, (where, gone)
    assert "as much of a source as your question needs" in text["recipe.md"]
    assert "as much of it as your question needs" in text["researcher.md"]


def test_shared_data_is_explained_before_it_is_judged():
    """On 2026-12-23 a person who asked "check it out" about their files got an audit (leakage, label errors) and
    three pages of charts before anyone said what a row was. Asking what data is has a playbook of its own, and the
    order holds even when the skill is not loaded."""
    from opentrain.kernel.skills import Skills

    text = " ".join(prompt.DEFAULT.split())
    assert "`data/explain`, before you open or chart it" in text
    assert "one real row in plain words before any problems" in text and "which meanings are guesses" in text
    assert "one Data page that shows it" in text  # a person who shares data sees it without asking for charts
    skills = Skills().all()
    assert "without naming a training job" in skills["data/explain"].description
    assert "data/explain" in skills["data/tasks"].description  # the neighbour says where understanding goes
