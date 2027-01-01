"""Run the shipped TRL worker on CPU (optional ML stack); no account, GPU or download.

Set OPENTRAIN_TEST_TRL_MODEL to a local copy of trl-internal-testing/tiny-Qwen2ForCausalLM-2.5
or cache that model first. Only device arguments are changed. The test scores the real held-out
answers and checks the actual exported PEFT tensors against the winning and latest checkpoints.
"""

import builtins
import hashlib
import json
import os
import subprocess
import sys

import pytest


def test_trl_worker_exports_the_minimum_loss_adapter_and_keeps_the_optimizer(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("trl")
    pytest.importorskip("peft")
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    from safetensors.torch import load_file

    model = os.environ.get("OPENTRAIN_TEST_TRL_MODEL")
    if not model:
        try:
            model = snapshot_download("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", local_files_only=True)
        except LocalEntryNotFoundError:
            pytest.skip("cache the tiny test model or set OPENTRAIN_TEST_TRL_MODEL to its local directory")
    from opentrain.recipes.frameworks.remote import shipped

    # Import the same layout as the worker image, not an incidental package on the test machine.
    files = tmp_path / "worker"
    files.mkdir()
    for name, source in shipped("trl_run.py").items():
        (files / name).write_bytes(source.read_bytes())
    # A small distribution shift exercises earlier-wins: held groups ask about constants, others about functions.
    names = ("len", "repr", "print", "id", "ord", "pow", "None", "Ellipsis")
    groups = sorted(map(str, range(8)), key=lambda g: hashlib.sha256(f"31:{g}".encode()).hexdigest())
    rows = [{"meta": {"trace": g}, "messages": [
        {"role": "user", "content": f"Is Python's built-in {name} callable?"},
        {"role": "assistant", "content": str(callable(getattr(builtins, name)))}]}
        for g, name in zip(groups[2:] + groups[:2], names)]
    spec = {"method": "sft", "base_model": str(model), "batch_size": 2, "lora_rank": 2, "learning_rate": .2,
            "epochs": 6, "max_tokens": 128, "extra": {"device_batch": 1, "seed": 31, "validation_fraction": .25,
                                                     "checkpoint_keep": 1, "checkpoint_every_steps": 2}}
    data, cfg, out = tmp_path / "rows.jsonl", tmp_path / "spec.json", tmp_path / "adapter"
    cfg.write_text(json.dumps(spec))
    data.write_text("\n".join(map(json.dumps, rows)) + "\n")
    # The production image is CUDA/bf16. Override only those device defaults and run the real file entry
    # point in a child process, so imported worker modules cannot affect another test.
    cpu = """import runpy, sys, trl
original = trl.SFTConfig
trl.SFTConfig = lambda *a, **kw: original(*a, **{**kw, "bf16": False, "use_cpu": True, "disable_tqdm": True})
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1", "OT_LOOP_TIMEOUT_S": "0",
           "OT_STOP_FILE": str(tmp_path / "not-stopped"), "OMP_NUM_THREADS": "2", "TOKENIZERS_PARALLELISM": "false"}
    worker = subprocess.run([sys.executable, "-c", cpu, "trl_run.py", str(cfg), str(data), str(out)],
                            cwd=files, env=env, text=True, capture_output=True, timeout=180)
    assert worker.returncode == 0, worker.stdout[-4000:] + worker.stderr[-2000:]
    events = [json.loads(line.removeprefix("OT_EVENT ")) for line in worker.stdout.split("\n")
              if line.startswith("OT_EVENT ")]
    scores = [e for e in events if e["event"] == "validation"]
    assert [e["step"] for e in scores] == [3, 6, 9, 12, 15, 18]
    winner = min(scores, key=lambda e: e["val_loss"])
    assert events[-1]["selected_checkpoint"] == {"epoch": winner["epoch"], "step": winner["step"],
                                                 "eval_loss": winner["val_loss"]}
    best = out / "checkpoints" / f"checkpoint-{winner['step']}"
    latest = out / "checkpoints" / "checkpoint-18"
    exported = load_file(out / "adapter_model.safetensors")
    selected = load_file(best / "adapter_model.safetensors")
    assert exported.keys() == selected.keys() and all(torch.equal(t, selected[k]) for k, t in exported.items())
    assert (latest / "optimizer.pt").is_file()
    if latest != best:
        last = load_file(latest / "adapter_model.safetensors")
        assert any(not torch.equal(t, last[k]) for k, t in exported.items())
