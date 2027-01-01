"""TRL, ART and SkyRL on Modal, and where multi-turn RL on Harbor tasks runs: what each runs and refuses,
the dry run, Modal's side of a framework job, and each runner's real code against a faked framework
(what TRL, ART and SkyRL compute themselves is faked; the inputs OpenTrain hands them are not)."""

from __future__ import annotations

import contextlib
import importlib.machinery
import importlib.util
import json
import re
import sys
import types
from pathlib import Path

import pytest

from opentrain.kernel import trainfile
from opentrain.kernel.plugs import TrainSpec
from opentrain.recipes import frameworks
from opentrain.recipes.backends import JobStore, modal_backend
from opentrain.recipes.frameworks import external
from opentrain.recipes.models import SERVE_VLLM

ROOT = Path(__file__).parents[1] / "src/opentrain/recipes"
ROWS = [{"messages": [{"role": "user", "content": "1+1"}, {"role": "assistant", "content": "2"}]},
        {"messages": [{"role": "user", "content": "2+2"}, {"role": "assistant", "content": "4"}]}]
GRADER = {"type": "exact"}


def _spec(method="rl", framework="trl", **extra):
    return TrainSpec(base_model="Qwen/Qwen3.5-4B", data=Path("d.jsonl"), method=method, framework=framework,
                     extra={"grader": GRADER, **extra})


# ------------------------------------------------------------------ what runs where


@pytest.mark.parametrize("name", ["trl", "unsloth", "art", "skyrl"])
def test_outside_frameworks_run_on_modal_only(name):
    assert frameworks.capabilities(name, "modal") is not None
    for trainer in ("runpod", "tinker", "fireworks", "local"):
        assert frameworks.capabilities(name, trainer) is None
        with pytest.raises(ValueError, match=f"framework {name} does not run on trainer {trainer}"):
            frameworks.check(_spec(framework=name), trainer)


def test_methods_each_framework_lacks_are_refused_with_where_they_run():
    with pytest.raises(ValueError, match=r"framework art on trainer modal runs rl, not sft; sft runs on: .*trl@modal"):
        frameworks.check(_spec("sft", "art"), "modal")
    assert {"trl@modal", "art@modal", "skyrl@modal"} <= set(frameworks.where("rl"))
    assert "trl@modal" in frameworks.where("opd") and "art@modal" not in frameworks.where("opd")


@pytest.mark.parametrize("name", ["trl", "unsloth"])
@pytest.mark.parametrize("method", ["sft", "rl", "opd"])
def test_thinking_is_accepted_where_the_runner_renders_with_it(name, method):
    # the host stamps it on every row as chat_template_kwargs, and every method of these runners reads it there
    frameworks.check(_spec(method, name, thinking=True, teacher="t"), "modal")
    spec = _spec(method, name, thinking=True)
    rows = modal_backend.template_rows(spec, ROWS)
    assert all(r.get("chat_template_kwargs") for r in rows)


def test_a_setting_a_runner_does_not_apply_is_refused():
    frameworks.check(_spec(length_penalty=0.2, lora_target="attention"), "modal")  # TRL applies both for rl
    with pytest.raises(ValueError, match="does not apply lora_target"):
        frameworks.check(_spec(framework="art", lora_target="attention"), "modal")
    with pytest.raises(ValueError, match="does not apply prefer"):
        frameworks.check(_spec(framework="skyrl", prefer="shortest"), "modal")


def test_the_framework_can_come_in_the_settings_or_the_trainfile(tmp_path):
    spec = TrainSpec(base_model="x", data=Path("d"), method="rl", extra={"framework": "skyrl"})
    assert frameworks.framework_of(spec, "modal") == "skyrl"
    assert frameworks.split_choice({"framework": "art", "steps": 3}) == ("art", {"steps": 3})
    assert frameworks.split_choice({"steps": 3}, "trl") == ("trl", {"steps": 3})
    tf = trainfile.parse("goal speed\ntrainer modal\nframework trl\n")
    assert tf.framework == "trl"
    with pytest.raises(trainfile.TrainfileError, match="framework must be one of"):
        trainfile.parse("trainer modal\nframework verl\n")


def test_the_dry_run_says_what_would_run_and_starts_nothing():
    plan = external("trl").build(_spec(steps=5, length_penalty=0.1))
    assert plan["framework"] == "trl" and plan["runner"] == "frameworks/runners/trl_run.py"
    assert plan["image"]["pip"] == ["trl[vllm,peft]==1.19.0", f"vllm=={SERVE_VLLM}", "datasets==5.2.0"]
    assert plan["settings"]["steps"] == 5
    assert "grader" not in plan["settings"]
    assert external("skyrl").gpus(_spec(framework="skyrl", gpus=2)) == ["B200:2", "H200:2", "H100:2"]  # by published peak, nothing measured
    assert external("own") is None and external("tinker") is None


def test_a_chosen_gpu_reaches_modal_as_its_name():
    # job_start's gpu= and the chat's train gpu arrive as a list (``_with_train_gpu``); text is parsed the same way
    assert external("trl").gpus(_spec(gpu=["H100"])) == ["H100"]
    assert external("trl").gpus(_spec(gpu="H100 or H200")) == ["H100", "H200"]
    assert external("skyrl").gpus(_spec(framework="skyrl", gpu=["H200"], gpus=2)) == ["H200:2"]


def test_every_pin_is_a_version():
    for name in ("trl", "unsloth", "art", "skyrl"):
        fw = external(name)
        pinned = [p for p in fw.pins if p not in ("peft", "datasets", "accelerate")]
        # a version, or an exact commit (Unsloth's main until a release fits OpenTrain's versions)
        assert all("==" in p or re.search(r"@ https://github\.com/\S+/archive/[0-9a-f]{40}\.tar\.gz$", p) for p in pinned), (name, fw.pins)
        from opentrain.recipes.frameworks.remote import shipped

        for f in shipped(fw.runner).values():
            assert f.is_file(), f


def test_runner_lines_become_events_and_chatter_stays_out():
    fw = external("skyrl")
    ev = fw.parse('(entry pid=12) OT_EVENT {"event": "step", "step": 1, "total": 4, "loss": 0.2}')
    assert ev == {"event": "step", "step": 1, "total": 4, "loss": 0.2}
    assert fw.parse("Traceback (most recent call last):")["event"] == "log"
    assert fw.parse("INFO vllm: loading weights 37%") is None


def test_the_cli_dry_run(capsys):
    from opentrain.app.commands.top import cmd_frameworks

    a = types.SimpleNamespace(name="art", trainer=None, method="rl", base_model="Qwen/Qwen3.5-4B", data="d.jsonl",
                              set=["steps=3"])
    assert cmd_frameworks(a) == 0
    assert json.loads(capsys.readouterr().out)["settings"]["steps"] == 3
    a.method = "sft"
    assert cmd_frameworks(a) == 1 and "refused" in capsys.readouterr().out


# ------------------------------------------------------------------ Modal's side


@pytest.mark.parametrize("method", ["rl", "sft"])
def test_a_framework_job_on_modal_uses_the_framework_image_and_records_its_steps(monkeypatch, tmp_path, method):
    seen = {}
    events = [{"event": "started", "gpu": "NVIDIA H100 80GB HBM3", "versions": {"framework": "trl"}},
              {"event": "out", "line": "INFO some vllm chatter"},
              {"event": "out", "line": "RuntimeError: CUDA out of memory (retrying smaller)"},
              {"event": "step", "step": 1, "total": 2, "loss": 0.3, "reward": 0.5, "seconds": 1},
              {"event": "step", "step": 2, "total": 2, "loss": 0.2, "reward": 0.75, "seconds": 2},
              {"event": "done", "adapter": "/vol/adapters/j", "steps": 2, "seconds": 3}]

    if method == "sft":
        for ev in events:
            ev.pop("reward", None)
        events.insert(-1, {"event": "validation", "epoch": 1., "step": 2, "val_loss": .45})
        events[-1]["selected_checkpoint"] = {"epoch": 1., "step": 2, "eval_loss": .45}

    def load_app(**env):
        seen.update(env)
        app = types.SimpleNamespace(app_id="ap-fw", run=lambda detach=False: contextlib.nullcontext())

        def remote_gen(jid, spec, rows):
            seen["rows"] = rows
            yield from events

        return types.SimpleNamespace(app=app, train=types.SimpleNamespace(remote_gen=remote_gen))

    monkeypatch.setitem(sys.modules, "modal", types.SimpleNamespace(enable_output=contextlib.nullcontext))
    monkeypatch.setattr(modal_backend, "load_app", load_app)
    monkeypatch.setattr(modal_backend, "stop_app", lambda a: (True, f"Modal app {a} stopped"))
    data = tmp_path / "d.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in ROWS))
    store = JobStore(tmp_path)
    spec = TrainSpec(base_model="Qwen/Qwen3.5-4B", data=data, method=method, framework="trl",
                     extra={"grader": GRADER, "steps": 2} if method == "rl" else {"validation_fraction": .5})
    job = store.new("modal", spec, gpu=["H100"])
    modal_backend.run(store, job)
    got = store.load(job["job_id"])
    assert seen["OT_MODAL_MODE"] == "framework" and json.loads(seen["OT_FW"])["runner"] == "trl_run.py"
    # the runner gets the rows as they are, stamped with the run's thinking switch (rendered by TRL per example)
    assert seen["rows"] == [{**r, "chat_template_kwargs": {"enable_thinking": False}} for r in ROWS]
    assert got["state"] == "succeeded" and got["checkpoint"] == f"modal://{job['job_id']}"
    if method == "rl":
        assert got["reward"] == .75 and "selected_checkpoint" not in got
    else:
        assert got["selected_checkpoint"] == events[-1]["selected_checkpoint"]
        assert got["validation_loss"] == got["metrics"]["val_loss"] == .45
        assert got["loss"] == .2  # validation does not invent new training loss
    log = store.log_path(job["job_id"]).read_text()
    assert "CUDA out of memory" in log and "vllm chatter" not in log and "with trl" in log


def test_the_modal_app_defines_the_framework_mode():
    src = (ROOT / "backends/opentrain_modal.py").read_text()
    assert 'if MODE == "framework":' in src and "OT_STOP_FILE" in src and "adapter_config.json" in src
    # the container imports the file again and must define the same app: its image carries the mode and the
    # framework (without them it defined the training app, and Modal refused every framework container)
    fw = src[src.index('if MODE == "framework":'):src.index('if MODE == "serve":')]
    assert '"OT_MODAL_MODE": "framework", "OT_FW": os.environ["OT_FW"]' in fw
    assert '"TRITON_CACHE_DIR": TRITON_CACHE' in fw  # a framework's compiled kernels kept across runs
    compile(src, "opentrain_modal.py", "exec")


# ------------------------------------------------------------------ the runners, on faked frameworks


@pytest.fixture
def runners(monkeypatch):
    for d in (ROOT / "frameworks/runners", ROOT / "backends", ROOT / "data"):
        monkeypatch.syspath_prepend(str(d))
    names = ("common", "trl_run", "unsloth_run", "art_run", "skyrl_run", "skyrl_env", "algorithm", "gpu_train", "graders",
             "checkpoints")
    for n in names:
        monkeypatch.delitem(sys.modules, n, raising=False)
    # Hugging Face datasets is in the GPU image, not in the test env: rows go in and come out as a list
    datasets = types.ModuleType("datasets")
    datasets.Dataset = types.SimpleNamespace(from_list=list)
    monkeypatch.setitem(sys.modules, "datasets", datasets)
    peft = types.ModuleType("peft")  # the same for peft: a LoRA config is its settings
    peft.__spec__ = importlib.machinery.ModuleSpec("peft", None)  # transformers asks whether peft is installed
    peft.LoraConfig = Cfg
    monkeypatch.setitem(sys.modules, "peft", peft)
    if importlib.util.find_spec("transformers") is None:  # and transformers, for TRL's callback base class
        tf = types.ModuleType("transformers")
        tf.TrainerCallback = type("TrainerCallback", (), {})
        monkeypatch.setitem(sys.modules, "transformers", tf)
    import common

    yield common
    for n in names:
        sys.modules.pop(n, None)


def _events(capsys):
    return [json.loads(line[len("OT_EVENT "):]) for line in capsys.readouterr().out.splitlines()
            if line.startswith("OT_EVENT ")]


def test_the_shared_reward_is_the_grader_on_the_final_answer_with_the_length_penalty(runners):
    spec = {"method": "rl", "extra": {"grader": GRADER, "length_penalty": 0.5, "max_new_tokens": 100}}
    score = runners.reward(spec)
    assert score("1+1", "<think>hmm</think>2", "2", 0) == 1.0
    assert score("1+1", "2", "2", 50) == pytest.approx(0.75)
    assert score("1+1", "3", "2", 50) == 0.0
    with pytest.raises(ValueError, match="grader that runs on the GPU"):
        runners.reward({"method": "rl", "extra": {"grader": {"type": "judge"}}})
    with pytest.raises(ValueError, match="single-turn"):
        runners.prompts([{"messages": [{"role": "user", "content": "x"},
                                       {"role": "assistant", "content": "", "tool_calls": [{}]}]}])


class Cfg:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class HF:
    """What the runners use of an HF trainer besides train and save_model: its args and its callbacks."""

    @property
    def args(self):
        return self.__dict__.setdefault("_args", types.SimpleNamespace())

    @args.setter
    def args(self, value):
        self.__dict__["_args"] = value

    def add_callback(self, cb):
        self.__dict__.setdefault("added", []).append(cb)


def test_trl_rl_is_grpo_with_dr_grpo_advantages_and_opentrains_reward(runners, monkeypatch, tmp_path, capsys):
    made = {}

    class GRPOTrainer(HF):
        def __init__(self, model, reward_funcs, args, train_dataset, peft_config, callbacks):
            made.update(model=model, args=args, data=train_dataset, lora=peft_config)
            self.reward, self.cb = reward_funcs, callbacks[0]
            self.state = types.SimpleNamespace(global_step=0, max_steps=args.max_steps)

        def train(self, resume_from_checkpoint=None):
            rows = list(made["data"])
            scores = self.reward([r["prompt"] for r in rows], [[{"role": "assistant", "content": "2"}]] * len(rows),
                                 completion_ids=[[1, 2]] * len(rows), reference=[r["reference"] for r in rows],
                                 text=[r["text"] for r in rows])
            made["scores"] = scores
            self.state.global_step = 1
            self.cb.on_log(None, self.state, types.SimpleNamespace(), logs={"loss": 0.1, "reward": 0.5})

        def save_model(self, out):
            Path(out).mkdir(parents=True, exist_ok=True)
            Path(out, "adapter_config.json").write_text("{}")

    monkeypatch.setitem(sys.modules, "trl", types.SimpleNamespace(GRPOConfig=Cfg, GRPOTrainer=GRPOTrainer))
    import trl_run

    spec = {"method": "rl", "base_model": "Qwen/Qwen3.5-4B", "lora_rank": 8, "learning_rate": 1e-5,
            "extra": {"grader": GRADER, "steps": 3, "samples": 4, "prompts_per_step": 2, "lora_target": "attention"}}
    trl_run.run(spec, ROWS, str(tmp_path / "out"))
    a = made["args"]
    assert (a.num_generations, a.per_device_train_batch_size, a.gradient_accumulation_steps) == (4, 4, 2)
    assert a.scale_rewards == "none" and a.loss_type == "dapo" and a.use_vllm and a.vllm_mode == "colocate"
    assert made["scores"] == [1.0, 0.0]  # "2" is right for 1+1, wrong for 2+2
    assert "q_proj" in made["lora"].target_modules and "gate_proj" not in made["lora"].target_modules
    evs = _events(capsys)
    assert {"step": 1, "reward": 0.5} .items() <= next(e for e in evs if e["event"] == "step").items()
    assert evs[-1]["event"] == "summary" and evs[-1]["method"] == "rl"


def test_trl_opd_is_gkd_fully_on_policy_with_reverse_kl(runners, monkeypatch, tmp_path):
    made = {}

    class GKDTrainer(HF):
        def __init__(self, model, teacher_model, args, train_dataset, peft_config, callbacks):
            made.update(teacher=teacher_model, args=args, data=list(train_dataset))
            self.state = types.SimpleNamespace(global_step=2)

        def train(self, resume_from_checkpoint=None):
            pass

        def save_model(self, out):
            Path(out).mkdir(parents=True, exist_ok=True)
            Path(out, "adapter_config.json").write_text("{}")

    gkd = types.ModuleType("trl.experimental.gkd")
    gkd.GKDConfig, gkd.GKDTrainer = Cfg, GKDTrainer
    monkeypatch.setitem(sys.modules, "trl", types.ModuleType("trl"))
    monkeypatch.setitem(sys.modules, "trl.experimental", types.ModuleType("trl.experimental"))
    monkeypatch.setitem(sys.modules, "trl.experimental.gkd", gkd)
    import trl_run

    spec = {"method": "opd", "base_model": "Qwen/Qwen3.5-4B", "lora_rank": 8, "learning_rate": 1e-5, "max_tokens": 512,
            "extra": {"teacher": "Qwen/Qwen3.5-27B", "steps": 2}}
    trl_run.run(spec, ROWS, str(tmp_path / "out"))
    assert made["teacher"] == "Qwen/Qwen3.5-27B" and made["args"].lmbda == 1.0 and made["args"].beta == 1.0
    assert made["data"][0]["messages"][-1] == {"role": "assistant", "content": "2"}


def test_a_runner_that_leaves_no_adapter_fails(runners, monkeypatch, tmp_path, capsys):
    class T(HF):
        def __init__(self, **kw):
            self.state = types.SimpleNamespace(global_step=0)

        def train(self, resume_from_checkpoint=None):
            pass

        def save_model(self, out):
            pass

    monkeypatch.setitem(sys.modules, "trl", types.SimpleNamespace(GRPOConfig=Cfg, GRPOTrainer=T))
    import trl_run

    spec_file, rows_file = tmp_path / "s.json", tmp_path / "r.jsonl"
    spec_file.write_text(json.dumps({"method": "rl", "base_model": "m", "lora_rank": 8, "learning_rate": 1e-5,
                                     "extra": {"grader": GRADER}}))
    rows_file.write_text("\n".join(json.dumps(r) for r in ROWS))
    with pytest.raises(SystemExit):
        runners.main(trl_run.run, ["x", str(spec_file), str(rows_file), str(tmp_path / "out")])
    assert "without a PEFT adapter" in _events(capsys)[-1]["error"]


def test_art_rolls_out_scores_and_trains_groups_then_keeps_the_last_checkpoint(runners, monkeypatch, tmp_path, capsys):
    calls = {"train": []}

    class Choice:
        def __init__(self, text):
            self.message = types.SimpleNamespace(content=text)
            self.logprobs = types.SimpleNamespace(content=[0] * 3)

    class Client:
        class chat:  # noqa: N801 - the OpenAI client's shape
            class completions:  # noqa: N801
                @staticmethod
                async def create(model, messages, n, **kw):
                    return types.SimpleNamespace(choices=[Choice("2"), Choice("5")][:n])

    class Model:
        def __init__(self, **kw):
            self.kw, self.step = kw, 0

        async def register(self, backend):
            pass

        def openai_client(self):
            return Client()

        def get_inference_name(self):
            return "m"

        async def get_step(self):
            return self.step

    class Backend:
        def __init__(self, path):
            self.path = path

        async def train(self, model, groups, learning_rate):
            calls["train"].append([[t.reward for t in g.trajectories] for g in groups])
            model.step += 1
            ck = Path(tmp_path / "art" / f"{model.step:04d}")
            ck.mkdir(parents=True)
            (ck / "adapter_config.json").write_text("{}")
            return types.SimpleNamespace(metrics={"loss": 0.4})

    art = types.ModuleType("art")
    art.TrainableModel = Model
    art.Trajectory = lambda messages_and_choices, reward: types.SimpleNamespace(reward=reward)
    art.TrajectoryGroup = lambda trajs: types.SimpleNamespace(trajectories=trajs)
    local = types.ModuleType("art.local")
    local.LocalBackend = Backend
    dirs = types.ModuleType("art.utils.output_dirs")
    dirs.get_model_dir = lambda model, path: str(tmp_path / "art")
    dirs.get_step_checkpoint_dir = lambda d, step: f"{d}/{step:04d}"
    for name, mod in (("art", art), ("art.local", local), ("art.utils", types.ModuleType("art.utils")),
                      ("art.utils.output_dirs", dirs)):
        monkeypatch.setitem(sys.modules, name, mod)
    import art_run

    spec = {"method": "rl", "base_model": "Qwen/Qwen3.5-4B", "lora_rank": 8, "learning_rate": 1e-5,
            "extra": {"grader": GRADER, "steps": 2, "prompts_per_step": 1, "samples": 2}}
    art_run.run(spec, ROWS, str(tmp_path / "out"))
    assert len(calls["train"]) == 2 and all(len(g[0]) == 2 for g in calls["train"])
    assert sorted(calls["train"][0][0] + calls["train"][1][0]) in ([0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0])
    assert Path(tmp_path / "out/adapter_config.json").is_file()
    assert _events(capsys)[-1] == {"event": "summary", "method": "rl", "steps": 2, "art_step": 2,
                                   "stopped_early": False}


def test_skyrl_gets_opentrains_settings_as_config_overrides_and_reports_steps(runners, tmp_path, capsys):
    import skyrl_run

    spec = {"method": "rl", "base_model": "Qwen/Qwen3.5-4B", "lora_rank": 16, "learning_rate": 2e-6, "name": "j",
            "extra": {"grader": GRADER, "steps": 4, "prompts_per_step": 2, "samples": 6, "gpus": 2,
                      "lora_target": "attention"}}
    s = runners.settings(spec)
    o = skyrl_run.overrides(spec, s, n_items=2, data=Path("/tmp/skyrl/train.jsonl"))
    assert "trainer.policy.model.lora.rank=16" in o and "generator.n_samples_per_prompt=6" in o
    assert "trainer.epochs=4" in o and "trainer.placement.policy_num_gpus_per_node=2" in o
    assert any(x.startswith("trainer.policy.model.lora.target_modules=[") and "q_proj" in x for x in o)
    assert "environment.env_class=opentrain" in o and "trainer.policy.optimizer_config.lr=2e-06" in o
    skyrl_run.Reporter(8).log({"policy/policy_loss": 0.3, "reward/avg_raw_reward": 0.25, "x": 1}, 3)
    skyrl_run.Reporter(8).log({"timing/step": 1.0}, 4)  # not a training step: nothing reported
    evs = _events(capsys)
    assert len(evs) == 1 and evs[0]["step"] == 3 and evs[0]["loss"] == 0.3 and evs[0]["reward"] == 0.25
    data = tmp_path / "train.jsonl"
    skyrl_run.dataset(runners.prompts(ROWS), data)
    first = json.loads(data.read_text().splitlines()[0])
    assert first["env_class"] == "opentrain" and first["reward_spec"]["ground_truth"] == "2"


def test_skyrl_env_scores_with_the_shared_reward(runners, monkeypatch, tmp_path):
    base = types.ModuleType("skyrl_gym.envs.base_text_env")

    class BaseTextEnv:
        def __init__(self):
            pass

    base.BaseTextEnv = BaseTextEnv
    base.BaseTextEnvStepOutput = lambda **kw: kw
    for name in ("skyrl_gym", "skyrl_gym.envs"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "skyrl_gym.envs.base_text_env", base)
    spec_file = tmp_path / "spec.json"
    spec_file.write_text(json.dumps({"method": "rl", "extra": {"grader": GRADER}}))
    monkeypatch.setenv("OT_SPEC", str(spec_file))
    import skyrl_env

    env = skyrl_env.Env(extras={"reward_spec": {"ground_truth": "4"}, "extra_info": {"text": "2+2"}})
    assert env.step("4")["reward"] == 1.0 and env.step("5")["reward"] == 0.0 and env.step("4")["done"]


# ------------------------------------------------------------------ Harbor tasks, multi-turn, on Tinker


def test_an_update_from_attempts_runs_on_modal_and_tinker_and_applies_only_lora_target():
    spec = TrainSpec(base_model="Qwen/Qwen3.5-4B", data=Path("d"), method="rl", extra={"environment": "attempts"})
    frameworks.check(spec, "tinker")
    frameworks.check(TrainSpec(**{**spec.__dict__, "extra": {"environment": "attempts", "lora_target": "attention"}}),
                     "tinker")
    frameworks.check(spec, "modal")
    with pytest.raises(ValueError, match="does not run rl from scored attempts; it runs there on: modal, tinker"):
        frameworks.check(spec, "runpod")
    with pytest.raises(ValueError, match="does not apply length_penalty"):
        frameworks.check(TrainSpec(**{**spec.__dict__, "extra": {"environment": "attempts", "length_penalty": 0.2}}),
                         "tinker")
    with pytest.raises(ValueError, match="does not run sft from scored attempts"):
        frameworks.check(TrainSpec(**{**spec.__dict__, "method": "sft"}), "tinker")
    assert frameworks.capabilities("tinker", "tinker").public()["from_attempts"] == ["rl"]


TRACE = {"tools": [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}],
         "messages": [{"role": "system", "content": "you code"}, {"role": "user", "content": "fix it"},
                      {"role": "assistant", "content": None, "tool_calls": [
                          {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": '{"cmd": "ls"}'}}]},
                      {"role": "tool", "tool_call_id": "c1", "name": "bash", "content": "a.py"},
                      {"role": "assistant", "content": "done"}]}


class TraceTok:
    """A prefix-stable chat template over characters that shows tool specs, tool calls and tool results."""

    def __init__(self):
        self.tools_seen = []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, tools=None):
        self.tools_seen.append(tools)
        text = f"<tools>{json.dumps(tools)}</>" if tools else ""
        for m in messages:
            calls = "".join(f"<call>{c['function']['name']}{json.dumps(c['function']['arguments'])}</call>"
                            for c in m.get("tool_calls") or [])
            text += f"<{m['role']}>{m.get('content') or ''}{calls}</>"
        return text + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        return {"input_ids": [ord(c) for c in text], "offset_mapping": [(i, i + 1) for i in range(len(text))]}


def test_trl_sft_keeps_tool_calls_and_trains_on_every_assistant_turn(runners, monkeypatch, tmp_path):
    made = {}

    class SFTTrainer(HF):
        def __init__(self, model, args, train_dataset, peft_config, callbacks):
            made.update(args=args, data=list(train_dataset))
            self.state = types.SimpleNamespace(global_step=1, max_steps=1)

        def train(self, resume_from_checkpoint=None):
            pass

        def save_model(self, out):
            Path(out).mkdir(parents=True, exist_ok=True)
            Path(out, "adapter_config.json").write_text("{}")

    tok = TraceTok()
    monkeypatch.setitem(sys.modules, "trl", types.SimpleNamespace(SFTConfig=Cfg, SFTTrainer=SFTTrainer))
    monkeypatch.setattr(sys.modules["transformers"], "AutoTokenizer",
                        types.SimpleNamespace(from_pretrained=lambda name: tok), raising=False)
    import trl_run

    spec = {"method": "sft", "base_model": "Qwen/Qwen3.5-4B", "lora_rank": 8, "learning_rate": 1e-4, "epochs": 1,
            "batch_size": 2, "max_tokens": 4096, "extra": {}}
    trl_run.run(spec, [TRACE, ROWS[0]], str(tmp_path / "out"))
    data = made["data"]
    assert len(data) == 2 and all(set(x) == {"input_ids", "labels"} for x in data)  # TRL's pre-tokenized rows
    text = "".join(chr(t) for t in data[0]["input_ids"])
    trained = "".join(chr(t) for t, lab in zip(data[0]["input_ids"], data[0]["labels"]) if lab != -100)
    assert '"name": "bash"' in text and "a.py" in text  # the tool specs and the tool's result are in the example
    assert '<call>bash{"cmd": "ls"}</call>' in trained and "done" in trained  # both assistant turns trained
    assert "fix it" not in trained and "a.py" not in trained and "you code" not in trained
    assert TRACE["tools"] in tok.tools_seen
    # only prompt-answer rows: TRL's own conversational prompt-completion pairs, as before
    trl_run.run(spec, ROWS, str(tmp_path / "out2"))
    assert made["data"][0] == {"prompt": [{"role": "user", "content": "1+1"}],
                               "completion": [{"role": "assistant", "content": "2"}]}


@pytest.mark.parametrize("method", ["sft", "rl"])
def test_a_trl_run_saves_on_the_volume_and_goes_on_from_resume_from(runners, monkeypatch, tmp_path, capsys, method):
    made = {}

    class Trainer(HF):
        def __init__(self, model, args, train_dataset, peft_config, callbacks, reward_funcs=None):
            self.state = types.SimpleNamespace(global_step=0, max_steps=2)

        def train(self, resume_from_checkpoint=None):
            made["resume"], made["args"], made["added"] = resume_from_checkpoint, self.args, self.added
            self.state.global_step = 7
            self.added[0].on_save(self.args, self.state, None)  # the trainer saved: OpenTrain hears of it

        def save_model(self, out):
            Path(out).mkdir(parents=True, exist_ok=True)
            Path(out, "adapter_config.json").write_text("{}")

    monkeypatch.setitem(sys.modules, "trl", types.SimpleNamespace(SFTConfig=Cfg, SFTTrainer=Trainer,
                                                                  GRPOConfig=Cfg, GRPOTrainer=Trainer))
    import checkpoints
    import trl_run

    before = tmp_path / "adapters" / "job-a" / "checkpoints"
    for n, whole in ((4, True), (6, False)):  # step 6 was cut off while saving: never resumed from
        (before / f"checkpoint-{n}").mkdir(parents=True)
        if whole:
            (before / f"checkpoint-{n}" / checkpoints.HF_DONE).write_text("{}")
    out = tmp_path / "adapters" / "job-b"
    spec = {"method": method, "base_model": "Qwen/Qwen3.5-4B", "lora_rank": 8, "learning_rate": 1e-4, "epochs": 1,
            "batch_size": 2, "max_tokens": 512,
            "extra": {"resume_from": "job-a", "checkpoint_keep": 3, "device_batch": 2, "grader": GRADER}}
    trl_run.run(spec, ROWS, str(out))
    assert made["resume"] == str(before / "checkpoint-4")
    assert made["args"].output_dir == str(out / "checkpoints") and made["args"].save_total_limit == 3
    evs = _events(capsys)
    assert {"event": "checkpoint", "step": 7, "path": str(out / "checkpoints" / "checkpoint-7")}.items() <= \
        next(e for e in evs if e["event"] == "checkpoint").items()
    assert evs[-1]["event"] == "summary" and evs[-1]["resumed_from"] == 4


def test_a_framework_that_keeps_no_saves_refuses_resume_from():
    frameworks.check(_spec(framework="trl", resume_from="job-a"), "modal")
    frameworks.check(_spec("sft", framework="unsloth", resume_from="job-a"), "modal")
    with pytest.raises(ValueError, match="cannot resume job-a.*leave resume_from out.*trl@modal"):
        frameworks.check(_spec(framework="art", resume_from="job-a"), "modal")
    with pytest.raises(ValueError, match="cannot resume"):
        frameworks.check(_spec(framework="skyrl", resume_from="job-a"), "modal")


def test_trl_on_modal_offers_sft_on_agent_traces(tmp_path):
    from opentrain.recipes.backends import check

    assert frameworks.capabilities("trl", "modal").traces
    data = tmp_path / "d.jsonl"
    data.write_text(json.dumps(TRACE) + "\n")
    check("modal", TrainSpec(base_model="Qwen/Qwen3.5-4B", data=data, framework="trl"))


def test_trl_sft_passes_on_the_token_accuracy_it_logs(runners, monkeypatch, tmp_path, capsys):
    class SFTTrainer(HF):
        def __init__(self, model, args, train_dataset, peft_config, callbacks):
            self.cb = callbacks[0]
            self.state = types.SimpleNamespace(global_step=0, max_steps=4)

        def train(self, resume_from_checkpoint=None):
            self.state.global_step = 1
            self.cb.on_log(None, self.state, types.SimpleNamespace(), logs={"loss": 0.9, "mean_token_accuracy": 0.71})

        def save_model(self, out):
            Path(out).mkdir(parents=True, exist_ok=True)
            Path(out, "adapter_config.json").write_text("{}")

    monkeypatch.setitem(sys.modules, "trl", types.SimpleNamespace(SFTConfig=Cfg, SFTTrainer=SFTTrainer))
    import trl_run

    spec = {"method": "sft", "base_model": "Qwen/Qwen3.5-4B", "lora_rank": 8, "learning_rate": 1e-4, "epochs": 1,
            "batch_size": 2, "max_tokens": 512, "extra": {}}
    trl_run.run(spec, ROWS, str(tmp_path / "out"))
    step = next(e for e in _events(capsys) if e["event"] == "step")
    from opentrain.recipes.backends.algorithm import metrics_of

    assert step["loss"] == 0.9 and metrics_of(step) == {"token_acc": 0.71}  # charted as its own series




# ------------------------------------------------------------------ Unsloth: TRL's methods on Unsloth's model


def _unsloth(monkeypatch, made, trainers):
    """A faked Unsloth loader and TRL, recording what the runner asks of them and in which order."""
    order = made.setdefault("order", [])

    class Fast:
        @staticmethod
        def from_pretrained(**kw):
            made["load"] = kw
            return "model", TraceTok()

        @staticmethod
        def get_peft_model(model, **kw):
            made["lora"] = kw
            return "peft-model"

    unsloth = types.ModuleType("unsloth")
    unsloth.FastLanguageModel, unsloth.__version__ = Fast, "2026.12.10"
    trl = types.ModuleType("trl")
    trl.SFTConfig = trl.GRPOConfig = Cfg
    for name, cls in trainers.items():
        setattr(trl, name, cls)
    gkd = types.ModuleType("trl.experimental.gkd")
    gkd.GKDConfig, gkd.GKDTrainer = Cfg, trainers.get("GKDTrainer")
    for n, m in {"trl": trl, "trl.experimental": types.ModuleType("trl.experimental"), "trl.experimental.gkd": gkd,
                 "unsloth": unsloth}.items():
        monkeypatch.setitem(sys.modules, n, m)
    real = __builtins__["__import__"] if isinstance(__builtins__, dict) else __builtins__.__import__

    def imp(name, *a, **k):
        if name.split(".")[0] in ("unsloth", "trl", "transformers"):
            order.append(name.split(".")[0])
        return real(name, *a, **k)

    monkeypatch.setattr("builtins.__import__", imp)


def _trainer(made):
    class Trainer(HF):
        def __init__(self, model, args, train_dataset, callbacks, processing_class=None, **kw):
            made.update(model=model, args=args, data=list(train_dataset), kw=kw)
            self.args, self.state = args, types.SimpleNamespace(global_step=2, max_steps=2)

        def train(self, resume_from_checkpoint=None):
            pass

        def save_model(self, out):
            Path(out).mkdir(parents=True, exist_ok=True)
            Path(out, "adapter_config.json").write_text("{}")

    return Trainer


def test_unsloth_sft_is_16bit_lora_unpacked_on_adamw_with_unsloth_imported_first(runners, monkeypatch, tmp_path,
                                                                                  capsys):
    made = {}
    _unsloth(monkeypatch, made, {"SFTTrainer": _trainer(made)})
    import unsloth_run

    spec = {"method": "sft", "base_model": "org/any-model", "lora_rank": 8, "learning_rate": 1e-4, "epochs": 1,
            "batch_size": 4, "max_tokens": 1024, "extra": {"kernels": "off"}}
    unsloth_run.run(spec, ROWS, str(tmp_path / "out"))
    order = made["order"]
    assert order.index("unsloth") < min(order.index(n) for n in ("trl", "transformers") if n in order)
    load = made["load"]
    assert load["load_in_16bit"] is True and load["load_in_4bit"] is False and load["full_finetuning"] is False
    assert "fast_inference" not in load and load["max_seq_length"] == 1024
    # Unsloth's LoRA guide: every attention and MLP projection, alpha 2r, no dropout or bias, its own checkpointing
    assert made["lora"]["r"] == 8 and made["lora"]["lora_alpha"] == 16
    assert made["lora"]["target_modules"] == "all-linear"
    assert made["lora"]["lora_dropout"] == 0.0 and made["lora"]["bias"] == "none"
    assert made["lora"]["use_gradient_checkpointing"] == "unsloth" and made["args"].gradient_checkpointing is False
    assert "finetune_vision_layers" not in made["lora"]  # SFT trains the adapter where OpenTrain's own does
    assert made["model"] == "peft-model" and made["args"].packing is False  # Unsloth would pack by default
    assert made["args"].optim == "adamw_torch_fused"  # not the 8-bit AdamW Unsloth's config switches to
    assert made["args"].weight_decay == 0.01 and made["args"].learning_rate == 1e-4  # the recipe's rate stands
    # the loss on the answer only, masked from the chat template's own render (train_on_responses_only's job)
    ex = made["data"][0]
    text = "".join(chr(t) for t in ex["input_ids"])
    learned = "".join(chr(t) for t, lab in zip(ex["input_ids"], ex["labels"]) if lab != -100)
    assert "1+1" in text and "1+1" not in learned and "2" in learned
    events = _events(capsys)
    assert any(e["event"] == "settings" and e["settings"]["framework"] == "unsloth 2026.12.10" for e in events)


def test_unsloth_rl_is_trls_grpo_sampling_on_unsloths_vllm_engine(runners, monkeypatch, tmp_path, capsys):
    made = {}
    _unsloth(monkeypatch, made, {"GRPOTrainer": _trainer(made)})
    import unsloth_run

    spec = {"method": "rl", "base_model": "org/any-model", "lora_rank": 16, "learning_rate": 1e-5, "max_tokens": 1024,
            "extra": {"grader": GRADER, "steps": 3, "samples": 4, "prompts_per_step": 2, "kernels": "off"}}
    unsloth_run.run(spec, ROWS, str(tmp_path / "out"))
    load, a = made["load"], made["args"]
    assert load["fast_inference"] is True and load["max_lora_rank"] == 16  # one copy of the weights
    assert made["lora"]["target_modules"] == "all-linear"  # the recipe default, as on every loop
    assert (a.num_generations, a.per_device_train_batch_size, a.gradient_accumulation_steps) == (4, 4, 2)
    assert a.scale_rewards == "none" and a.loss_type == "dapo" and a.beta == 0.0  # the same GRPO as TRL's runner
    assert a.optim == "adamw_torch_fused" and made["model"] == "peft-model"
    assert made["kw"]["reward_funcs"].__name__ == "opentrain_grader"
    # a vision-language base: vLLM's LoRA covers the language layers, so the adapter is named by family
    monkeypatch.setattr(unsloth_run, "_has_vision", lambda m: True)
    unsloth_run.run(spec, ROWS, str(tmp_path / "out_vl"))
    lora = made["lora"]
    assert lora["target_modules"] is None and lora["finetune_vision_layers"] is False
    assert lora["finetune_language_layers"] and lora["finetune_attention_modules"] and lora["finetune_mlp_modules"]
    monkeypatch.setattr(unsloth_run, "_has_vision", lambda m: False)
    # 4-bit QLoRA when asked; TRL's own vLLM when Unsloth's engine is turned off
    spec["extra"] |= {"load_in_4bit": True, "fast_inference": False}
    unsloth_run.run(spec, ROWS, str(tmp_path / "out2"))
    assert made["load"]["load_in_4bit"] is True and "fast_inference" not in made["load"]


def test_unsloth_opd_is_gkd_with_the_teacher_and_rejection_stays_with_opentrains_loop(runners, monkeypatch, tmp_path):
    made = {}
    _unsloth(monkeypatch, made, {"GKDTrainer": _trainer(made)})
    import unsloth_run

    spec = {"method": "opd", "base_model": "org/student", "lora_rank": 8, "learning_rate": 1e-5, "max_tokens": 512,
            "extra": {"teacher": "org/teacher", "steps": 2, "kernels": "off"}}
    unsloth_run.run(spec, ROWS, str(tmp_path / "out"))
    assert made["kw"]["teacher_model"] == "org/teacher" and made["args"].lmbda == 1.0 and made["args"].beta == 1.0
    assert made["model"] == "peft-model"
    with pytest.raises(ValueError, match="Unsloth here runs sft, rl, opd"):
        unsloth_run.run({**spec, "method": "rejection"}, ROWS, str(tmp_path / "o2"))


def test_unsloth_runs_on_opentrains_exact_versions_from_pinned_commits():
    from opentrain.recipes.frameworks import unsloth

    fw = external("unsloth")
    assert frameworks.capabilities("unsloth", "modal").methods == ("sft", "rl", "opd")
    img = fw.image()
    for pin in ("torch==2.14.0", "transformers==5.22.2", "trl[vllm,peft]==1.19.0", f"vllm=={SERVE_VLLM}"):
        assert pin in img["pip"]  # the same versions as OpenTrain's own images, so fastpath's wheels fit
    assert any(unsloth.UNSLOTH_COMMIT in p for p in img["pip"]) and any(unsloth.ZOO_COMMIT in p for p in img["pip"])
    assert img["env"]["UNSLOTH_DISABLE_STATISTICS"] == "1"
    assert {"fastpath.py", "trl_run.py"} <= set(img["files"])


def test_trl_epoch_validation_splits_training_rows_and_keeps_resume_separate(runners, monkeypatch, tmp_path):
    """One trace is indivisible even when it spans rows; HF selects minimum validation loss, not train loss."""
    made = {}

    class Trainer(HF):
        def __init__(self, model, args, train_dataset, eval_dataset, peft_config, callbacks):
            self.args = args
            self.state = types.SimpleNamespace(global_step=9, best_metric=0.3,
                                               best_global_step=3, best_model_checkpoint=str(out / "checkpoints/checkpoint-3"),
                                               log_history=[{"step": 3, "epoch": 1., "eval_loss": .3}])
            made.update(args=args, train=train_dataset, val=eval_dataset)
            self.cb = callbacks[0]

        def train(self, resume_from_checkpoint=None):
            made["resume"] = resume_from_checkpoint

        def save_model(self, out):
            Path(out).mkdir(parents=True, exist_ok=True)
            Path(out, "adapter_config.json").write_text("{}")

    monkeypatch.setitem(sys.modules, "trl", types.SimpleNamespace(SFTConfig=Cfg, SFTTrainer=Trainer))
    monkeypatch.setattr(runners, "answer_only", lambda spec, rows, **kw: [r["meta"]["trace"] for r in rows])
    import trl_run

    out = tmp_path / "j"
    for n in (3, 8):  # the run already has saves: 3 was best for inference, 8 was last for resuming training
        path = out / "checkpoints" / f"checkpoint-{n}"
        path.mkdir(parents=True)
        (path / "trainer_state.json").write_text("{}")
        (path / "adapter_model.safetensors").touch()
    rows = [dict(ROWS[i % 2], meta={"trace": str(i // 2)}) for i in range(8)]
    spec = {"method": "sft", "base_model": "model", "lora_rank": 4, "learning_rate": .001, "epochs": 3,
            "batch_size": 2, "max_tokens": 128,
            "extra": {"validation_fraction": .25, "checkpoint_keep": 1, "device_batch": 2}}
    trl_run.run(spec, rows, str(out))
    cfg = made["args"]
    assert len(made["train"]) == 6 and len(made["val"]) == 2
    assert set(made["train"]).isdisjoint(made["val"])
    assert cfg.save_strategy == cfg.eval_strategy == "epoch" and cfg.load_best_model_at_end
    assert cfg.metric_for_best_model == "eval_loss" and cfg.greater_is_better is False
    assert cfg.save_total_limit == 2 and cfg.per_device_eval_batch_size == 2
    assert made["resume"] == str(out / "checkpoints/checkpoint-8")


def test_trl_epoch_validation_rejects_an_unsplittable_request(runners, tmp_path):
    import trl_run

    rows = [dict(r, meta={"trace": "one-session"}) for r in ROWS]
    path = tmp_path / "rows.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)))
    from opentrain.recipes.backends import check

    request = TrainSpec(base_model="Qwen/Qwen3.5-4B", data=path, framework="trl", extra={"validation_fraction": .1})
    with pytest.raises(ValueError, match="at least two"):
        check("modal", request)
    # The shipped runner checks too if invoked without the host. No model download and no silently unvalidated best.
    spec = {"method": "sft", "base_model": "model", "extra": {"validation_fraction": .1}}
    with pytest.raises(ValueError, match="at least two"):
        trl_run.sft(spec, rows, spec["extra"])


@pytest.mark.parametrize("value", [-.1, 1, float("nan"), True, "oops"])
def test_bad_trl_validation_fraction_is_refused_before_training(value):
    with pytest.raises(ValueError, match="validation_fraction"):
        frameworks.check(_spec("sft", validation_fraction=value), "modal")


def test_validation_is_method_specific():
    frameworks.check(_spec("sft", validation_fraction=.2), "modal")
    with pytest.raises(ValueError, match="does not apply validation_fraction"):
        frameworks.check(_spec("rl", validation_fraction=.2), "modal")



def test_trl_validation_rejects_nonfinite_metrics_and_respects_stop(runners):
    import trl_run

    cb = trl_run.reporter([False])
    args = Cfg(load_best_model_at_end=True)
    state = Cfg(global_step=2, max_steps=5, epoch=0.7)
    control = Cfg(should_training_stop=True, should_evaluate=True, should_save=True)
    cb.on_epoch_end(args, state, control)
    assert not control.should_evaluate and control.should_save
    with pytest.raises(ValueError, match="cannot select"):
        cb.on_evaluate(args, state, control, {"eval_loss": float("nan")})
