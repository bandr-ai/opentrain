"""On-policy distillation: the match is measured first, fixed answers are scored once, a collapse stops the run."""

import random
import types

import pytest

from opentrain.kernel.plugs import TrainSpec
from opentrain.recipes import defaults, frameworks, hardware
from opentrain.recipes.backends import algorithm, tinker
from opentrain.recipes.backends import modal_backend as mb

ITEMS = [{"p": [i], "text": f"q{i}", "reference": "r"} for i in range(50, 60)]
GOOD, LOOP = [1, 2, 9], [7] * 40  # 9 ends an answer


class Pol:
    """A policy scored by hand. ``bad_from``: the optimizer step whose weights start to answer in loops."""

    def __init__(self, bad_from=None, **s):
        self.s = {**algorithm.DEFAULTS["opd"], "steps": 24, "prompts_per_step": 2, "max_new_tokens": 40,
                  "teacher": "t", **s}
        self.spec = {"learning_rate": 1e-4}
        self.done, self.bad_from, self.said, self.advs, self.held, self.kept = 0, bad_from, [], [], None, None

    def stop(self):
        return False

    def set_lr(self, lr):
        pass

    def decode(self, ids):
        return " ".join(map(str, ids))

    def finished(self, ids):
        return ids[-1] == 9

    def sample(self, prompts, n, temperature, max_new):
        self.said.append("sample")
        bad = self.bad_from is not None and self.done >= self.bad_from
        return [[LOOP if bad else GOOD] * n for _ in prompts]

    def rest_sampler(self):
        self.said.append("rest")

    def load_teacher(self, t):
        self.said.append("teacher")

    def drop_teacher(self):
        self.said.append("drop")

    def token_logprobs(self, seqs, teacher=False):
        return [[(-0.1 if teacher else -0.5), (-30.0 if teacher else -1.0), -0.2][:len(c)] for _, c in seqs]

    def top_tokens(self, seqs, k, positions, teacher=False):
        return [[[1, 2, 3, 4] if teacher else [1, 2, 5, 6] for _ in at] for at in positions]

    def step(self, seqs, advs):
        self.said.append("step")
        self.advs.append(advs)
        self.done += 1
        return 0.0

    def hold(self):
        self.held = self.done

    def go_back(self):
        return self.held

    def keep_rollouts(self, head, rows):
        self.kept = {"head": head, "rows": rows}

    def kept_rollouts(self):
        return None


def go(pol, **kw):
    events = []
    out = algorithm.run("opd", pol, kw.pop("items", ITEMS), events.append, kw.pop("grade", None), random.Random(0), 0.0, **kw)
    return out, events


def test_fixed_answers_are_sampled_then_scored_then_trained_on_and_the_match_comes_first():
    pol = Pol()
    out, events = go(pol)
    first = pol.said.index("step")
    assert [x for x in pol.said[:first]] == ["sample", "rest", "teacher", "drop"]  # one model on the GPU at a time
    assert "teacher" not in pol.said[first:] and pol.said.count("step") == 24
    m = next(e["match"] for e in events if e.get("match"))
    assert m["overlap"] == 0.5 and m["teacher"] == "t" and m["unfinished"] == 0
    assert m["prepare"]["answers"] == 48 and m["teacher_ends"] == pytest.approx(0.8187, abs=1e-3)
    assert "50% of the top 64 next tokens shared" in algorithm.match_note(m)
    assert out["steps"] == 24 and out["match"] == m and "stopped_on_collapse" not in out
    assert all("gap" in e and "kl" not in e for e in events if e["event"] == "step")


def test_one_impossible_token_counts_for_no_more_than_the_clip():
    pol = Pol(steps=1)
    go(pol)
    assert pol.advs[0][0] == pytest.approx([0.4, -5.0, 0.0])
    pol = Pol(steps=1, advantage_clip=0)
    go(pol)
    assert pol.advs[0][0][1] == pytest.approx(-29.0)


@pytest.mark.parametrize(("mode", "back"), [("fixed", 10), ("fresh", 14)])
def test_a_collapse_stops_the_run_at_the_last_healthy_step(mode, back):
    out, events = go(Pol(bad_from=15, rollouts=mode))
    assert out["stopped_on_collapse"] and out["steps"] == out["step"] == back
    assert f"went back to step {back}" in events[-1]["note"] and "100% repeating" in events[-1]["note"]


def test_a_collapse_with_nothing_healthy_fails_and_a_run_told_to_ignore_it_goes_on():
    with pytest.raises(RuntimeError, match="no healthy step to keep"):
        go(Pol(bad_from=1))
    out, _ = go(Pol(bad_from=1, stop_on_collapse=0))
    assert out["steps"] == 24


def test_a_policy_that_keeps_no_weights_fails_instead_of_shipping_the_collapsed_ones():
    class Hosted(Pol):
        hold = go_back = None

    with pytest.raises(algorithm.NothingKept, match="collapsed: .*no healthy step"):
        go(Hosted(bad_from=5))


def test_a_resumed_run_checks_its_save_first_and_can_go_back_to_it():
    first = Pol()
    go(first)
    pol = Pol(bad_from=15)
    pol.done, pol.kept_rollouts = 14, lambda: first.kept
    out, _ = go(pol, start=14)
    assert out["stopped_on_collapse"] and out["steps"] == 14  # healthy at 14, collapsed after
    pol = Pol(bad_from=0)
    pol.done, pol.kept_rollouts = 14, lambda: first.kept
    with pytest.raises(algorithm.NothingKept):  # the save itself was collapsed: not a step is paid for
        go(pol, start=14)
    assert "step" not in pol.said


def test_a_cut_off_answer_does_not_count_as_an_end_the_teacher_agrees_with():
    class Hosted(Pol):
        finished = None

    pol = Hosted(steps=1, max_new_tokens=3)  # every answer uses its whole budget
    out, _ = go(pol)
    assert "teacher_ends" not in out["match"]


def test_a_student_cut_off_from_the_start_is_not_a_collapse():
    out, _ = go(Pol(bad_from=0))
    assert out["steps"] == 24


def test_kept_answers_skip_sampling_and_scoring_and_only_this_runs_prompts_count():
    a = Pol()
    go(a)
    b = Pol(steps=30)
    b.kept_rollouts = lambda: a.kept
    out, events = go(b, items=ITEMS[:5])
    assert "teacher" not in b.said and b.said[0] == "step" and out["steps"] == 30
    assert any("left out: their prompts are not in this training set" in e.get("note", "") for e in events)
    assert next(e["match"] for e in events if e.get("match")).get("prepare") is None  # not measured again
    c = Pol()
    c.kept_rollouts = lambda: a.kept
    with pytest.raises(ValueError, match="none of the kept answers"):
        go(c, items=[{"p": [999], "text": "", "reference": ""}])


def test_a_restart_goes_on_with_the_answers_its_step_would_have_had():
    seen = []

    class Rec(Pol):
        def step(self, seqs, advs):
            seen.append([p for p, _ in seqs])
            return super().step(seqs, advs)

    a = Rec()
    go(a)
    whole, seen[:] = list(seen), []
    b = Rec()
    b.kept_rollouts = lambda: a.kept
    go(b, start=11)
    assert seen == whole[11:]


@pytest.mark.parametrize(("ids", "is_loop"), [
    ([5] * 24, True), ([1, 2, 3] * 10, True), (list(range(40)) + [8, 9] * 14, True), ([5] * 12, False),
    (list(range(100)), False), ([1, 2, 3] * 10 + [4], False), ([], False)])
def test_looping_reads_the_end_of_the_answer(ids, is_loop):
    assert algorithm.looping(ids) is is_loop


def test_rollouts_takes_two_values():
    with pytest.raises(ValueError, match="fixed .* or fresh"):
        go(Pol(rollouts="sometimes"))


# ---- where it runs, what it needs, what it costs

def spec(**extra):
    return TrainSpec(base_model="Qwen/Qwen3-4B", data="x", method="opd",
                     extra={"teacher": "Qwen/Qwen3-8B", "steps": 100, "prompts_per_step": 64, "samples": 1,
                            "max_new_tokens": 512, **extra})


ROWS = [{"messages": [{"role": "user", "content": "q" * 400}, {"role": "assistant", "content": "a"}]}] * 50


def test_opd_runs_on_our_loop_unless_a_framework_is_named():
    assert frameworks.default_for(spec(), "modal", ROWS)[0] == "own"
    assert frameworks.default_for(TrainSpec(base_model="Qwen/Qwen3-4B", data="x"), "modal", ROWS)[0] == "unsloth"
    frameworks.check(spec(framework="trl"), "modal")
    frameworks.check(spec(framework="trl", rollouts="fresh"), "modal")
    for bad in ({"rollouts": "fixed"}, {"advantage_clip": 3}, {"rollouts_from": "j"}):
        with pytest.raises(ValueError, match="does not apply"):
            frameworks.check(spec(framework="trl", **bad), "modal")
    with pytest.raises(ValueError, match="cannot be fresh"):
        frameworks.check(spec(rollouts="fresh", rollouts_from="j"), "modal")


def test_a_staged_run_needs_its_largest_stage_and_a_fresh_one_the_sum():
    def need(how):
        return hardware.train_memory("Qwen/Qwen3-8B", "opd", "Qwen/Qwen3-32B", 16384, 2560, rollouts=how)

    assert hardware.needed_gb(need("fixed")) < hardware.needed_gb(need("fresh")) - 10
    assert hardware.train_fits("H100", need("fixed")) and not hardware.train_fits("H100", need("fresh"))
    assert defaults.sampler_share("opd") == 0.5 and defaults.sampler_share("rl") == 0.3


def test_a_smoke_run_prices_the_sampling_and_scoring_no_step_shows():
    b = mb.breakdown(spec(), ROWS)
    assert b["answers_sampled"] == 6400 + 8 * algorithm.CHECK_ANSWERS
    smoke = {"seconds_per_step": 2.0, "gpu": "H100", "match": {"prepare": {"answers": 320, "sample_s": 32, "score_s": 64}}}
    got = mb._before_steps(spec(), b, smoke)
    assert got == pytest.approx(b["answers_sampled"] * 0.3)
    again = mb.breakdown(spec(rollouts_from="j"), ROWS)
    assert again["answers_sampled"] == 8 * algorithm.CHECK_ANSWERS and again["teacher_s"] == 0
    assert mb._before_steps(spec(rollouts_from="j"), again, smoke) < got / 10


def test_the_hosted_estimate_covers_the_students_own_logprobs_and_the_checks():
    s = types.SimpleNamespace(method="opd", extra=spec().extra)
    fixed = tinker.loop_tokens(s, 5000, 50)
    fresh = tinker.loop_tokens(types.SimpleNamespace(method="opd", extra={**s.extra, "rollouts": "fresh"}), 5000, 50)
    assert fixed["prefill"] > fresh["prefill"] + 6400 * 500 and fixed["sample"] > fresh["sample"] > 6400 * 512


def test_a_prompt_with_no_answer_is_a_row_for_distillation_only():
    row = {"messages": [{"role": "user", "content": "hi"}]}
    assert mb.loop_row(row, "opd") == {"prompt": [{"role": "user", "content": "hi"}], "completion": []}
    with pytest.raises(ValueError, match="must end with the assistant"):
        mb.loop_row(row, "rl")


def test_the_recipe_says_the_loops_defaults_without_writing_them_into_the_settings():
    r = defaults.recipe("reason", 7000, "Qwen/Qwen3-1.7B", method="opd")
    assert r["defaulted"]["rollouts"] == "fixed" and "rollouts" not in r["extra"]
    assert r["extra"]["steps"] * r["extra"]["prompts_per_step"] == 6400 and r["extra"]["samples"] == 1


def test_kept_answers_hold_training_prompts_so_no_export_of_the_adapter_takes_them(tmp_path):
    from opentrain.recipes.backends import gpu_train

    assert gpu_train.ROLLOUTS_FILE.split("/")[0] == "checkpoints"  # what export, upload and a local copy leave out


def test_rollouts_from_is_checked_before_a_gpu_starts(tmp_path):
    from opentrain.recipes.backends import JobStore
    from opentrain.recipes.service import RunService

    store = JobStore(tmp_path / ".opentrain")
    jid = store.new("modal", spec())["job_id"]
    store.update(jid, state="failed")  # a collapsed run still kept its answers
    svc = types.SimpleNamespace(state=tmp_path / ".opentrain", _base_model=lambda: "Qwen/Qwen3-4B")
    ask = lambda src, teacher="Qwen/Qwen3-8B": RunService._scored_answers(  # noqa: E731
        svc, src, types.SimpleNamespace(store=store), {"teacher": teacher})
    assert ask(jid) == ask(f"modal://{jid}") == jid
    with pytest.raises(Exception, match="scored other answers .teacher Qwen/Qwen3-8B, here x/y"):
        ask(jid, "x/y")
    with pytest.raises(Exception, match="no distillation run"):
        ask("nope")
