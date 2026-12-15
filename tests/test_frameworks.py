"""What each training loop runs is declared once (``opentrain.recipes.frameworks``) and every trainer refuses, before
anything is priced, a method or recipe setting its loop would not run as asked."""

from __future__ import annotations

import ast
import itertools
import random
import re
from pathlib import Path

import pytest

from opentrain.kernel.plugs import RECIPE_OPTIONS, TrainSpec
from opentrain.recipes import frameworks
from opentrain.recipes.backends import algorithm, check

ROOT = Path(__file__).parents[1] / "src/opentrain/recipes"
ON = {"thinking": True, "prefer": "shortest", "length_penalty": 0.3, "lora_target": "attention"}


def _spec(method, **extra):
    return TrainSpec(base_model="Qwen/Qwen3.5-4B", data=Path("d.jsonl"), method=method, extra=extra)


@pytest.mark.parametrize("trainer,method", list(itertools.product(frameworks.TRAINERS, algorithm.METHODS)))
def test_every_trainer_and_method_runs_or_is_refused_with_where_it_runs(trainer, method):
    cap = frameworks.capabilities(frameworks.NATIVE[trainer], trainer)
    if method in cap.methods:
        check(trainer, _spec(method))
        return
    with pytest.raises(ValueError, match=rf"not {method}; {method} runs on: ") as e:
        check(trainer, _spec(method))
    for where in frameworks.where(method):
        assert where in str(e.value)


@pytest.mark.parametrize("trainer,method,option",
                         list(itertools.product(frameworks.TRAINERS, algorithm.METHODS, RECIPE_OPTIONS)))
def test_a_recipe_setting_is_applied_or_refused_never_dropped(trainer, method, option):
    cap = frameworks.capabilities(frameworks.NATIVE[trainer], trainer)
    if method not in cap.methods:
        return
    spec = _spec(method, **{option: ON[option]})
    if option in cap.options.get(method, ()):
        check(trainer, spec)
    else:
        with pytest.raises(ValueError, match=option):
            check(trainer, spec)


def test_settings_left_at_their_off_value_are_not_refused():
    check("tinker", _spec("sft", thinking=False, lora_target="all", length_penalty=0, prefer=None))


def test_the_options_a_loop_claims_are_the_ones_its_code_reads():
    """The sampling options are read by the shared recipes; lora_target and thinking by the GPU policy."""
    src = (ROOT / "backends/algorithm.py").read_text()
    assert 's.get("prefer")' in src and 's.get("length_penalty")' in src
    gpu = (ROOT / "backends/gpu_train.py").read_text()
    assert "lora_targets(self.s)" in gpu and 'thinking=bool(s.get("thinking"))' in gpu


def test_an_unknown_framework_is_refused():
    with pytest.raises(ValueError, match="no training framework"):
        check("modal", TrainSpec(base_model="x", data=Path("d"), framework="nope"))


def test_a_framework_on_a_trainer_it_does_not_run_on_is_refused():
    with pytest.raises(ValueError, match="does not run on trainer modal"):
        check("modal", TrainSpec(base_model="x", data=Path("d"), framework="tinker"))


def test_the_menu_follows_the_model_catalog():
    assert {c["trainer"] for c in frameworks.menu("thinkingmachines/Inkling-2-Mini")} == {"tinker"}
    assert {c["trainer"] for c in frameworks.menu("someone/unknown-model")} == set(frameworks.TRAINERS)


def test_every_place_that_ships_gpu_train_ships_algorithm_and_its_defaults_next_to_it():
    for f in ("backends/opentrain_modal.py", "backends/runpod_backend.py", "frameworks/remote.py"):
        src = (ROOT / f).read_text()
        assert src.count('"gpu_train.py"') == src.count('"algorithm.py"') == src.count('"defaults.py"'), f


def _top_imports(path):
    tree = ast.parse(path.read_text())
    names = {a.name.split(".")[0] for n in tree.body for a in getattr(n, "names", []) if isinstance(n, ast.Import)}
    names |= {n.module.split(".")[0] for n in tree.body if isinstance(n, ast.ImportFrom) and n.module}
    for n in tree.body:  # ``try: from opentrain... except ImportError: import defaults`` (a loose file on a GPU)
        if isinstance(n, ast.Try):
            for m in ast.walk(n):
                if isinstance(m, ast.Import):
                    names |= {a.name.split(".")[0] for a in m.names}
                elif isinstance(m, ast.ImportFrom) and m.module:
                    names.add(m.module.split(".")[0])
    return names


def test_algorithm_and_its_defaults_import_only_the_standard_library():
    """They run on a GPU as loose files next to gpu_train, where opentrain is not installed: algorithm reads its
    settings from ``defaults`` (the package's, or the loose copy beside it), and defaults imports nothing else."""
    assert _top_imports(ROOT / "backends/algorithm.py") <= {"__future__", "math", "time", "collections", "typing",
                                                            "opentrain", "defaults"}
    assert _top_imports(ROOT / "defaults.py") <= {"__future__", "re", "typing"}


def test_gpu_train_keeps_the_names_other_modules_import():
    from opentrain.recipes.backends import gpu_train

    for name in ("settings", "DEFAULTS", "METHODS", "final_answer", "cosine", "completion_ids", "text_of",
                 "grader_fn", "lora_targets", "trace_tokens", "run"):
        assert hasattr(gpu_train, name), name


class FakePolicy:
    """A policy with the operations ``algorithm`` uses, scored by hand: the teacher prefers token 1."""

    def __init__(self):
        self.s = {**algorithm.DEFAULTS["opd"], "steps": 2, "prompts_per_step": 2, "teacher": "t"}
        self.spec = {"learning_rate": 1e-4}
        self.loaded, self.dropped, self.steps = None, False, []

    def stop(self):
        return False

    def sample(self, prompts, n, temperature, max_new):
        return [[[1, 2]] * n for _ in prompts]

    def decode(self, ids):
        return " ".join(map(str, ids))

    def set_lr(self, lr):
        pass

    def load_teacher(self, teacher_id):
        self.loaded = teacher_id

    def token_logprobs(self, seqs, teacher=False):
        return [[-0.1 if teacher else -0.5, -2.0 if teacher else -1.0] for _ in seqs]

    def drop_teacher(self):
        self.dropped = True

    def step(self, seqs, advs):
        self.steps.append(advs)
        return 0.0


def test_opd_pushes_toward_the_teacher_token_by_token_through_the_policy_operations():
    pol, events = FakePolicy(), []
    items = [{"p": [7], "text": "q", "reference": "r"}, {"p": [8], "text": "q", "reference": "r"}]
    out = algorithm.run("opd", pol, items, events.append, None, random.Random(0), 0.0)
    assert out == {"method": "opd", "steps": 2, "teacher": "t"}
    assert pol.loaded == "t" and pol.dropped
    for advs in pol.steps:  # teacher minus student, per token
        assert all(a == pytest.approx([0.4, -1.0]) for a in advs)
    kls = [e["kl"] for e in events if e["event"] == "step"]
    assert kls == [pytest.approx(0.3)] * 2  # mean of (student - teacher) over tokens: (-0.4 + 1.0) / 2


def test_opd_frees_the_teacher_when_a_step_fails():
    pol = FakePolicy()
    pol.step = lambda seqs, advs: (_ for _ in ()).throw(RuntimeError("boom"))
    with pytest.raises(RuntimeError, match="boom"):
        algorithm.run("opd", pol, [{"p": [7], "text": "q", "reference": "r"}], lambda e: None, None,
                      random.Random(0), 0.0)
    assert pol.dropped


def test_no_trainer_names_methods_by_hand_any_more():
    for f in (ROOT / "backends").glob("*.py"):
        assert not re.search(r"only_methods|UNSUPPORTED\s*=", f.read_text()), f.name


def test_rl_reports_the_share_of_prompts_with_signal_and_answer_length():
    pol, events = FakePolicy(), []
    pol.s = {**algorithm.DEFAULTS["rl"], "steps": 1, "prompts_per_step": 2, "samples": 2}
    pol.sample = lambda prompts, n, t, m: [[[1, 2, 3], [4]] for _ in prompts]
    items = [{"p": [7], "text": "a", "reference": "r"}, {"p": [8], "text": "b", "reference": "r"}]
    # prompt "a" scores its two samples differently (signal); prompt "b" scores both 0 (none)
    grade = lambda text, answer, ref: 1.0 if text == "a" and answer == "1 2 3" else 0.0  # noqa: E731
    algorithm.run("rl", pol, items, events.append, grade, random.Random(0), 0.0)
    step = next(e for e in events if e["event"] == "step")
    assert step["signal"] == 0.5 and step["length"] == 2.0
    assert algorithm.metrics_of(step) == {"signal": 0.5, "length": 2.0}


def test_gepa_series_keeps_each_candidate_and_the_best_so_far():
    from opentrain.kernel.tools.data import gepa_series

    s = gepa_series([0.4, 0.3, 0.6])
    assert [p[:2] for p in s["candidate"]] == [[0.0, 0.4], [0.5, 0.3], [1.0, 0.6]]
    assert [p[:2] for p in s["best"]] == [[0.0, 0.4], [0.5, 0.4], [1.0, 0.6]]
    assert [p[2]["candidate"] for p in s["best"]] == [1, 2, 3]  # drawn by candidate number, not progress
    assert gepa_series([]) == {}
