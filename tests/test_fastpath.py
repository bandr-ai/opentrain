"""The kernel packages a model's fast paths run on: read from its modeling code for any model, built once per
image, installed before the model loads, and checked once per model on the server."""

from __future__ import annotations

import contextlib
import json
import sys
import types
import zipfile

from opentrain.kernel.plugs import TrainSpec
from opentrain.recipes.backends import JobStore, fastpath, modal_backend

SOURCE = '''
@use_kernel_func_from_hub_with_fallback("causal_conv1d_fn", "causal_conv1d")
def causal_conv1d_fn(x): ...
@use_kernel_func_from_hub_with_fallback( 'chunk_gated_delta_rule' , 'fla.ops.gated_delta_rule' )
def chunk(q): ...
@use_kernel_func_from_hub_with_fallback("selective_scan_fn", "mamba_ssm", internal_path="ops")
def scan(u): ...
'''


def test_the_packages_come_from_the_modeling_code_not_a_list_of_models():
    assert fastpath.wanted_in([SOURCE]) == ["causal_conv1d", "fla", "mamba_ssm"]
    assert fastpath.wanted_in(["class LlamaAttention: ...", ""]) == []  # no fast path: nothing to build
    assert fastpath.wanted_in([]) == []


def test_pypi_names():
    assert fastpath.dist_of("fla") == "flash-linear-attention"
    assert fastpath.dist_of("causal_conv1d") == "causal-conv1d" and fastpath.dist_of("mamba_ssm") == "mamba-ssm"
    assert fastpath.dist_of("some_new_kernels") == "some-new-kernels"  # unknown: its own name on PyPI
    assert fastpath.canon("Causal-Conv1d") == fastpath.canon("causal_conv1d") == "causal_conv1d"


def _wheel(where, name, version, requires=()):
    path = where / f"{name}-{version}-cp312-cp312-linux_x86_64.whl"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(f"{name}-{version}.dist-info/METADATA",
                   "Name: x\n" + "".join(f"Requires-Dist: {r}\n" for r in requires))
    return path


def test_kept_wheels_are_found_by_name_newest_last(tmp_path):
    import os

    old = _wheel(tmp_path, "causal_conv1d", "1.6.0")
    new = _wheel(tmp_path, "causal_conv1d", "1.7.0")
    os.utime(old, (1, 1))
    _wheel(tmp_path, "mamba_ssm", "2.3.0")
    assert fastpath.wheels(str(tmp_path), "causal-conv1d") == [str(old), str(new)]
    assert fastpath.wheels(str(tmp_path / "none"), "causal-conv1d") == []


def test_install_uses_what_imports_and_says_what_falls_back(tmp_path, monkeypatch):
    monkeypatch.setattr(fastpath, "image_key", lambda: "torch2.14.0-cu128-py312")
    where = tmp_path / "torch2.14.0-cu128-py312"
    where.mkdir()
    _wheel(where, "causal_conv1d", "1.7.0")
    installed = {"json": "builtin"}
    calls = []

    def pip(*args, **kw):
        calls.append(args)
        installed["causal_conv1d"] = "1.7.0"
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(fastpath, "_pip", pip)
    monkeypatch.setattr(fastpath, "version_of", lambda p: installed.get(p))
    said = []
    got = fastpath.install(str(tmp_path), ["json", "causal_conv1d", "fla"], said.append)
    assert got == {"json": "builtin", "causal_conv1d": "1.7.0", "fla": None}
    # from the kept wheels only, with every installed package held where it is
    assert calls[0][:3] == ("install", "--no-index", "--find-links") and calls[0][-1] == "causal-conv1d"
    assert "-c" in calls[0]
    assert len(said) == 1 and "fla is not built for this image" in said[0] and "fallback" in said[0]


def test_a_wheel_that_does_not_install_falls_back_and_says_why(tmp_path, monkeypatch):
    monkeypatch.setattr(fastpath, "image_key", lambda: "k")
    (tmp_path / "k").mkdir()
    _wheel(tmp_path / "k", "mamba_ssm", "2.3.0")
    monkeypatch.setattr(fastpath, "_pip", lambda *a, **k: types.SimpleNamespace(returncode=1, stdout="",
                                                                                 stderr="undefined symbol"))
    monkeypatch.setattr(fastpath, "version_of", lambda p: None)
    said = []
    assert fastpath.install(str(tmp_path), ["mamba_ssm"], said.append) == {"mamba_ssm": None}
    assert "undefined symbol" in said[0]


def test_build_takes_the_release_pip_picks_for_this_image_and_keeps_it(tmp_path, monkeypatch):
    monkeypatch.setattr(fastpath, "image_key", lambda: "k")
    monkeypatch.setattr(fastpath, "pinned", lambda: "torch==2.14.0\n")
    built = []

    def pip(*args, env=None, timeout=0):
        if args[0] == "install":  # the dry run: pip's resolver, installed packages held
            report = args[args.index("--report") + 1]
            json.dump({"install": [{"metadata": {"name": "causal-conv1d", "version": "1.7.0"}},
                                   {"metadata": {"name": "einops", "version": "0.8.1"}}]}, open(report, "w"))
        else:  # wheel
            name, ver = args[-1].split("==")
            built.append((args[-1], env))
            _wheel(__import__("pathlib").Path(args[args.index("-w") + 1]), fastpath.canon(name), ver)
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(fastpath, "_pip", pip)
    monkeypatch.setattr(fastpath, "_installed", lambda n: None)
    said = []
    got = fastpath.build(str(tmp_path), ["causal_conv1d"], said.append)
    assert got == {"causal_conv1d": "1.7.0"}
    assert [b[0] for b in built] == ["causal-conv1d==1.7.0", "einops==0.8.1"]
    assert "TORCH_CUDA_ARCH_LIST" in built[0][1] and "10.0" in built[0][1]["TORCH_CUDA_ARCH_LIST"]
    assert built[0][1]["CXX"] == "g++"  # not the clang a standalone Python's sysconfig names
    assert fastpath.wheels(str(tmp_path / "k"), "causal-conv1d") and fastpath.wheels(str(tmp_path / "k"), "einops")
    assert any("building causal-conv1d" in s for s in said) and any("built causal-conv1d 1.7.0" in s for s in said)
    # kept: the next check builds nothing
    built.clear()
    assert fastpath.build(str(tmp_path), ["causal_conv1d"], said.append) == {"causal_conv1d": "1.7.0"}
    assert built == []


def test_a_build_tool_a_built_package_needs_at_run_time_is_kept_with_it(tmp_path, monkeypatch):
    from pathlib import Path

    where = tmp_path / "k"
    where.mkdir()
    _wheel(where, "causal_conv1d", "1.7.0", requires=["torch", "ninja", "packaging", "pytest; extra == 'dev'"])
    monkeypatch.setattr(fastpath, "_installed", lambda n: {"ninja": "1.13.0", "packaging": "25.0"}.get(n))
    got = []

    def pip(*args, **kw):
        got.append(args[-1])
        name, ver = args[-1].split("==")
        _wheel(Path(args[args.index("-d") + 1]), name, ver)
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(fastpath, "_pip", pip)
    fastpath._keep_tools(str(where), [].append)
    assert sorted(got) == ["ninja==1.13.0", "packaging==25.0"]  # not torch (the image has it), not a dev extra
    got.clear()
    fastpath._keep_tools(str(where), [].append)
    assert got == []  # kept already


def test_the_build_image_has_the_build_tools():
    from pathlib import Path

    app = (Path(fastpath.__file__).parent / "opentrain_modal.py").read_text()
    assert ".uv_pip_install(*TRAIN_PACKAGES, " + ", ".join(f'"{t}"' for t in fastpath.BUILD_TOOLS) + ")" in app


def test_a_package_no_release_of_which_fits_the_image_is_reported_not_forced(tmp_path, monkeypatch):
    monkeypatch.setattr(fastpath, "image_key", lambda: "k")
    monkeypatch.setattr(fastpath, "pinned", lambda: "torch==2.14.0\n")
    monkeypatch.setattr(fastpath, "_pip", lambda *a, **k: types.SimpleNamespace(
        returncode=1, stdout="", stderr="Cannot install mamba-ssm because torch==2.14.0 is held"))
    said = []
    got = fastpath.build(str(tmp_path), ["mamba_ssm"], said.append)
    assert got["mamba_ssm"].startswith("build failed") and "torch==2.14.0" in got["mamba_ssm"]
    assert "PyTorch fallback" in said[-1]


def test_the_server_checks_a_model_once_per_image(tmp_path):
    rep = {"model_type": "qwen3_5", "packages": ["causal_conv1d", "fla"],
           "built": {"causal_conv1d": "1.7.0", "fla": "0.6.1"}}
    assert fastpath.known(str(tmp_path), "m", "img") is None
    fastpath.remember(str(tmp_path), "m", "img", rep)
    assert fastpath.known(str(tmp_path), "m", "img") == rep
    assert fastpath.known(str(tmp_path), "m", "other-img") is None  # a new image checks (and builds) again
    fastpath.remember(str(tmp_path), "f", "img", {**rep, "built": {"causal_conv1d": "build failed: x", "fla": "0.6.1"}})
    assert fastpath.known(str(tmp_path), "f", "img") is None  # a failed build is tried again next run
    assert "causal_conv1d 1.7.0" in fastpath.said(rep) and "fla 0.6.1" in fastpath.said(rep)
    assert "no optional kernel packages" in fastpath.said({"model_type": "llama", "packages": [], "built": {}})


def _job(monkeypatch, tmp_path, extra=None, report=None, done=None, loaded=None):
    events = [{"event": "started", "gpu": "NVIDIA L4", "versions": {}},
              {"event": "step", "step": 1, "total": 1, "loss": 0.5, "seconds": 1},
              {"event": "done", "adapter": "/vol/adapters/j", "seconds": 2, **(done or {})}]
    checks = []

    def ready(model, refresh):
        checks.append((model, refresh))
        return report or {"model_type": "qwen3_5", "image": "k", "packages": ["causal_conv1d"],
                          "built": {"causal_conv1d": "1.7.0"}, "lines": ["built causal-conv1d 1.7.0 for k"]}

    gen = types.SimpleNamespace(remote_gen=lambda jid, spec, rows: iter(events))
    mod = types.SimpleNamespace(app=types.SimpleNamespace(app_id="ap", run=lambda detach=False: contextlib.nullcontext()),
                                train=gen, train_loop=gen, TORCH="2.14.0", TRANSFORMERS="5.22.2",
                                kernels_ready=types.SimpleNamespace(remote=ready))
    monkeypatch.setitem(sys.modules, "modal", types.SimpleNamespace(enable_output=contextlib.nullcontext))
    monkeypatch.setattr(modal_backend, "load_app", lambda **env: (loaded if loaded is not None else {}).update(env) or mod)
    monkeypatch.setattr(modal_backend, "stop_app", lambda a: (True, "stopped"))
    tmp_path.mkdir(parents=True, exist_ok=True)
    data = tmp_path / "d.jsonl"
    data.write_text('{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}\n')
    store = JobStore(tmp_path / "jobs")
    job = store.new("modal", TrainSpec(base_model="org/hybrid-1B", data=data, extra=extra or {}))
    job["job_id"] = "j"
    store.save(job)
    return store, job, checks


def test_a_run_builds_what_its_model_lacks_before_the_gpu_and_counts_the_cost(monkeypatch, tmp_path):
    store, job, checks = _job(monkeypatch, tmp_path)
    modal_backend.run(store, job)
    log = store.log_path("j").read_text()
    assert checks == [("org/hybrid-1B", False)]
    assert "built causal-conv1d 1.7.0" in log and "of CPU" in log
    got = store.load("j")
    assert got["state"] == "succeeded" and "kernels_usd" in got and got["cost_usd"] >= got["kernels_usd"]
    # the next run of that model on that image does not check again
    job2 = store.new("modal", TrainSpec(base_model="org/hybrid-1B", data=job["spec"]["data"]))
    job2["job_id"] = "j"
    store.save(job2)
    modal_backend.run(store, job2)
    assert len(checks) == 1


def test_the_agent_can_turn_it_off_or_rebuild_at_the_newest(monkeypatch, tmp_path):
    store, job, checks = _job(monkeypatch, tmp_path, extra={"kernels": "off"})
    modal_backend.run(store, job)
    assert checks == []
    store, job, checks = _job(monkeypatch, tmp_path / "b", extra={"kernels": "refresh"})
    modal_backend.run(store, job)
    assert checks == [("org/hybrid-1B", True)]


def test_a_run_under_a_spend_limit_still_builds_its_kernels_and_may_use_the_whole_room(monkeypatch, tmp_path):
    loaded = {}
    store, job, checks = _job(monkeypatch, tmp_path, extra={"spend_limit_usd": 5.0}, loaded=loaded,
                              done={"stopped_at_cap": True, "step": 1})
    gpus = modal_backend.job_gpus(modal_backend.spec_from_dict(job["spec"]))
    budget = int(5.0 / min(modal_backend.rate(g) for g in gpus))
    modal_backend.load_app().TRAIN_TIMEOUT_S = budget  # the limit buys less time than the hang limit
    modal_backend.run(store, job)
    assert checks == [("org/hybrid-1B", False)]  # the fast kernels are built whether or not a limit is set
    assert loaded["OT_BUDGET_SECONDS"] == str(budget)
    assert "$5.00 left under the person's spend limit" in store.load("j")["detail"]


def test_a_failed_check_never_stops_the_run(monkeypatch, tmp_path):
    store, job, checks = _job(monkeypatch, tmp_path)
    mod = modal_backend.load_app()
    mod.kernels_ready = types.SimpleNamespace(remote=lambda m, r: (_ for _ in ()).throw(RuntimeError("no quota")))
    modal_backend.run(store, job)
    assert store.load("j")["state"] == "succeeded"
    assert "could not check the model's kernel packages" in store.log_path("j").read_text()


def test_a_compiler_for_another_cuda_is_caught_before_building(tmp_path, monkeypatch):
    monkeypatch.setattr(fastpath, "compiler_mismatch", lambda: "nvcc is CUDA 12.9 and torch 2.14.0 is built for CUDA 13.0")
    said = []
    got = fastpath.build(str(tmp_path), ["causal_conv1d"], said.append)
    assert "CUDA 12.9" in got["causal_conv1d"] and "cannot compile" in said[0]


def test_the_build_image_compiles_with_torchs_cuda():
    from pathlib import Path

    app = (Path(fastpath.__file__).parent / "opentrain_modal.py").read_text()
    assert 'f"nvidia/cuda:{TORCH_CUDA}.0-devel-ubuntu22.04"' in app and 'TORCH_CUDA = "13.0"' in app


def test_the_modeling_folder_is_found_by_type_without_importing_transformers(tmp_path):
    models = tmp_path / "models"
    (models / "qwen3_5").mkdir(parents=True)
    (models / "xlm_roberta").mkdir()
    (models / "xlm_roberta" / "configuration_xlm_roberta.py").write_text('class C:\n    model_type = "xlm-roberta"\n')
    (models / "gpt_neox_japanese").mkdir()
    (models / "gpt_neox_japanese" / "configuration_gpt_neox_japanese.py").write_text("model_type = 'odd-name'\n")
    assert fastpath.modeling_dirs("qwen3_5", str(models)) == [str(models / "qwen3_5")]
    assert fastpath.modeling_dirs("xlm-roberta", str(models)) == [str(models / "xlm_roberta")]
    assert fastpath.modeling_dirs("odd-name", str(models)) == [str(models / "gpt_neox_japanese")]
    assert fastpath.modeling_dirs("unknown", str(models)) == [] and fastpath.modeling_dirs("", str(models)) == []
