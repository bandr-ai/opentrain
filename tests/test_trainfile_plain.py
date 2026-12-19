"""The Trainfile in plain words: each line explained, plain names, and older files still read."""

from __future__ import annotations

from opentrain.kernel import trainfile

OLD = """\
# Trainfile: what OpenTrain may do on your behalf. The server enforces every line.
goal         My own coding model
budget       $30 a week, model tokens and compute together
promote      beats current on held-out, no task regresses
trainer      modal
base model   Qwen/Qwen3.8-27B
data         local until I approve
heldout      30%
eval cap     8 per run
"""


def test_plain_names_and_old_names_mean_the_same():
    new = trainfile.parse("goal  x\nbudget  $5 a week\nsealed  25%\nscores per run  3\n")
    assert new.heldout_fraction == 0.25 and new.eval_cap == 3
    old = trainfile.parse(OLD)
    assert old.heldout_fraction == 0.3 and old.eval_cap == 8 and old.trainer == "modal"


def test_every_line_is_explained_and_values_survive_a_rewrite(tmp_path):
    (tmp_path / "Trainfile").write_text(OLD)
    trainfile.set_value(tmp_path, "sealed", "20%")
    text = (tmp_path / "Trainfile").read_text()
    assert "# Share of your tasks kept sealed" in text and "sealed          20%" in text
    assert "scores per run  8\n" in text and "heldout" not in text.split("sealed")[0].splitlines()[-1]
    tf = trainfile.parse(text)
    assert (tf.trainer, tf.base_model, tf.eval_cap, tf.heldout_fraction) == ("modal", "Qwen/Qwen3.8-27B", 8, 0.2)
    assert "budget" not in text and not hasattr(tf, "budget")  # retired: a rewrite drops the old line
    assert "goal" not in tf.raw  # the old project-wide goal goes: in the app each chat has its own


def test_required_settings_cannot_be_emptied(tmp_path):
    (tmp_path / "Trainfile").write_text(OLD)
    import pytest

    with pytest.raises(trainfile.TrainfileError, match="trainer cannot be empty"):
        trainfile.set_values(tmp_path, {"trainer": ""})
    trainfile.set_values(tmp_path, {"promote": ""})  # an optional one can go
    assert "promote" not in trainfile.parse((tmp_path / "Trainfile").read_text()).raw


def test_removing_a_setting_takes_its_sentence_with_it(tmp_path):
    (tmp_path / "Trainfile").write_text("# mine\n\n# Whether your data may leave this machine.\ndata  local\n\nbudget  $5 a week\n"
                                        "trainer  modal\nbase model  x\n")
    trainfile.set_values(tmp_path, {"data": ""})
    text = (tmp_path / "Trainfile").read_text()
    assert text.startswith("# mine") and "Whether your data" not in text and "data" not in trainfile.parse(text).raw


def test_a_rule_that_mentions_regressing_blocks_regressions():
    from opentrain.evals.rule import parse

    assert parse("beats current on held-out, no task regresses").regressions == "weigh"  # the old default line
    assert parse("never let a task regress").regressions == "none"
    assert parse("beats current on held-out").regressions == "weigh"
    assert parse("beats current, regressions allowed").regressions == "allow"


def test_a_trainfile_in_home_does_not_govern_projects_under_it(tmp_path, monkeypatch):
    from opentrain.kernel import trainfile

    monkeypatch.setattr(trainfile.Path, "home", classmethod(lambda cls: tmp_path))
    (tmp_path / "Trainfile").write_text("sealed  20%\n")
    proj = tmp_path / "work" / "proj"
    proj.mkdir(parents=True)
    assert trainfile.find(proj) is None
    assert trainfile.ignored(proj) == tmp_path / "Trainfile"
    (tmp_path / "work" / ".git").mkdir()  # inside a repo: its root's Trainfile governs
    (tmp_path / "work" / "Trainfile").write_text("sealed  25%\n")
    assert trainfile.find(proj) == tmp_path / "work" / "Trainfile"


def test_allowed_models_must_include_the_starting_one():
    import pytest

    from opentrain.kernel.trainfile import TrainfileError, parse

    tf = parse("base model  Qwen/Qwen3-8B\nmodels  Qwen/Qwen3-8B, Qwen/Qwen3-32B\n")
    assert tf.allows("Qwen/Qwen3-32B") and not tf.allows("meta-llama/Llama-3.1-8B-Instruct")
    assert parse("models  any\n").allows("anything/at-all")
    with pytest.raises(TrainfileError, match="not one of the allowed"):
        parse("base model  Qwen/Qwen3-8B\nmodels  Qwen/Qwen3-32B\n")


def test_an_allowlist_without_the_cli_default_still_lets_a_chat_pick_an_allowed_model(tmp_path):
    from opentrain.kernel.project import Project
    from opentrain.kernel.trainfile import for_chat, for_project, parse

    tf = parse("models  Qwen/Qwen3.5-4B\n")  # rules only: no base model line, and the default is not listed
    assert tf.allowed_models == ("Qwen/Qwen3.5-4B",)
    (tmp_path / "Trainfile").write_text("models  Qwen/Qwen3.5-4B\n")
    assert for_project(tmp_path).base_model == "Qwen/Qwen3.5-4B"  # the command line keeps to the list too
    project = Project(tmp_path, state=tmp_path / "state")
    sid = project.create_session(metadata={"model": {"trainer": "runpod", "base_model": "Qwen/Qwen3.5-4B"}})["id"]
    chat = for_chat(project, sid)
    assert chat.chosen and (chat.trainer, chat.base_model) == ("runpod", "Qwen/Qwen3.5-4B")


def test_a_rule_that_forbids_regressions_is_not_read_as_allowing_them():
    from opentrain.evals.rule import parse as rule
    from opentrain.kernel.trainfile import parse

    assert parse("promote  do not allow regressions\n").gate.regressions == "none"
    for words in ("do not allow regressions", "never allow regressions", "don't allow any regressions",
                  "beats current, does not allow task regressions", "regressions are not allowed",
                  "regressions not allowed"):
        assert rule(words).regressions == "none", words
    for words in ("allow regressions", "beats current, allow regressions", "allows a regression",
                  "regressions are ok", "a task may regress"):
        assert rule(words).regressions == "allow", words


def test_the_gate_bar_is_set_in_plain_words_on_the_promote_line():
    import pytest

    from opentrain.evals.rule import parse as rule

    default = trainfile.parse("sealed  30%\n").gate
    assert (default.regressions, default.chance, default.min_gain, default.per_try) == ("weigh", 0.05, 0.0, True)
    # the line every Trainfile was written with: never the person's choice, so it reads as the default
    assert trainfile.parse(OLD).gate == type(default)(text=trainfile.parse(OLD).promote)
    assert trainfile.parse(OLD).gate.regressions != "allow"
    for words in ("beats current on held-out, no row may regress", "do not allow regressions",
                  "regressions are not allowed", "never let a task regress"):
        assert rule(words).regressions == "none", words
    for words in ("beats current, regressions allowed", "a task may regress"):
        assert rule(words).regressions == "allow", words
    assert rule("fixes may outweigh regressions").regressions == "weigh"
    assert rule("beats current, chance 1 in 100").chance == 0.01
    assert rule("beats current, p < 0.1").chance == 0.1
    assert rule("beats current, gain of at least 2 points").min_gain == 0.02
    assert rule("beats current by 3 points").min_gain == 0.03
    assert rule("any gain beyond chance").min_gain == 0.0
    # the default size shrinks near the top (a quarter of what is left); a size the line names does not
    assert rule("").floor(0.5) == 0.0 and rule("").floor(0.92) == 0.0 and rule("").floor(None) == 0.0  # no hidden size
    assert rule("beats current, gain of at least 5 points").floor(0.96) == 0.05
    assert rule("").gained(0.03, 0.85) and not rule("").gained(0.0, 0.5)
    assert not rule("beats current, gain of at least 5 points").gained(0.03, 0.85)
    assert not rule("each version on its own").per_try
    assert rule("").bar(4) == 0.0125 and rule("each version on its own").bar(4) == 0.05
    assert "1 in 80" in rule("").describe(4) and "no row may regress" in rule("no row may regress").describe()
    with pytest.raises(trainfile.TrainfileError, match="1 in 4"):
        trainfile.parse("promote  beats current, chance 1 in 2\n")
