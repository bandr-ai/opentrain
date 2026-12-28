"""RunPod and the training methods, without the network: RunPod's API is faked."""

import json

import pytest

from opentrain.kernel.plugs import TrainSpec
from opentrain.recipes.backends import get_backend
from opentrain.recipes.backends import runpod_backend as rb
from opentrain.recipes.defaults import recipe, task_kind, teacher_for


@pytest.fixture
def keys(tmp_path, monkeypatch):
    monkeypatch.setenv("RUNPOD_API_KEY", "rp-test")
    monkeypatch.setenv("OPENTRAIN_AUTH_FILE", str(tmp_path / "auth.json"))
    monkeypatch.delenv(rb.SERVE_KEY_ENV, raising=False)


def test_a_pod_goes_to_the_first_gpu_with_capacity(keys, monkeypatch):
    seen = []

    def api(method, path, body=None, timeout=60):
        seen.append((body["gpu"]["id"], body["cloud"]))
        if body["gpu"]["id"] == "NVIDIA A100 80GB PCIe" and body["cloud"] == "SECURE":
            return 201, {"id": "p1", "cost": 2.09}
        return 400, {"error": "no capacity"}

    monkeypatch.setattr(rb, "_api", api)
    pod = rb.create_pod("t", ["L40S", "A100-80GB"], log=lambda s: None)
    assert pod["id"] == "p1" and pod["hourly"] == 2.09 and pod["url"] == "https://p1-8000.proxy.runpod.net"
    assert seen == [("NVIDIA L40S", "COMMUNITY"), ("NVIDIA L40S", "SECURE"),
                    ("NVIDIA A100 80GB PCIe", "COMMUNITY"), ("NVIDIA A100 80GB PCIe", "SECURE")]


def test_the_pod_carries_the_agent_and_a_generated_key(keys, monkeypatch):
    bodies = []
    monkeypatch.setattr(rb, "_api", lambda m, p, body=None, timeout=60: bodies.append(body) or (201, {"id": "p"}))
    rb.create_pod("t", ["L4"], log=lambda s: None)
    env = bodies[0]["env"]
    assert env["OT_TOKEN"].startswith("ot-") and env["OT_RUNPOD_KEY"] == "rp-test"
    assert b"def watchdog" in __import__("base64").b64decode(env["OT_BOOT"])
    assert bodies[0]["ports"] == ["8000/http"] and bodies[0]["image"].startswith("vllm/vllm-openai:")


def test_no_money_and_no_capacity_say_so(keys, monkeypatch):
    monkeypatch.setattr(rb, "_api", lambda *a, **k: (402, {"error": "balance"}))
    with pytest.raises(rb.RunPodError, match="balance"):
        rb.create_pod("t", ["L4"], log=lambda s: None)
    monkeypatch.setattr(rb, "_api", lambda *a, **k: (400, {"error": "none"}))
    with pytest.raises(rb.RunPodError, match="no RunPod GPU available"):
        rb.create_pod("t", ["L4"], log=lambda s: None)


def test_estimates_per_method(keys, tmp_path):
    data = tmp_path / "t.jsonl"
    data.write_text("\n".join(json.dumps({"messages": [{"role": "user", "content": "q " * 60},
                                                       {"role": "assistant", "content": "a " * 100}]})
                              for _ in range(200)))
    b = get_backend("runpod", tmp_path)
    costs = {}
    for m in ("sft", "rejection", "rl", "opd"):
        r = recipe("reason", 200, "Qwen/Qwen3-1.7B", grader={"type": "number"}, method=m)
        costs[m] = b.estimate(TrainSpec(base_model="Qwen/Qwen3-1.7B", data=data, method=m, extra=r["extra"]))
    assert 0 < costs["sft"] < costs["rejection"] and costs["sft"] < costs["rl"] and all(c < 5 for c in costs.values())


def test_this_machine_takes_every_method(tmp_path):
    data = tmp_path / "t.jsonl"
    data.write_text(json.dumps({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}))
    for method in ("sft", "rejection", "opd", "rl"):
        extra = {"teacher": "Qwen/Qwen3-1.7B"} if method == "opd" else {}
        assert get_backend("local", tmp_path).estimate(TrainSpec(base_model="Qwen/Qwen3-0.6B", data=data,
                                                                 method=method, extra=extra)) == 0.0


def test_recipes_pick_a_method_plan():
    gsm = ["Natalia sold 48/2 = <<48/2=24>>24 clips in May. Altogether she sold 48+24 = 72 clips. #### 72"] * 20
    assert task_kind({"type": "number"}, gsm) == "reason"
    r = recipe("reason", 7000, "Qwen/Qwen3-1.7B", grader={"type": "number"})
    assert r["plan"] == ["sft", "opd", "rejection", "rl"] and r["method"] == "sft"  # what can run, not a ranking
    assert r["defaulted"]["method"] == "sft"
    rl = recipe("reason", 7000, "Qwen/Qwen3-1.7B", grader={"type": "number"}, method="rl")
    assert rl["extra"]["grader"] == {"type": "number"} and rl["learning_rate"] < 1e-4
    assert recipe("reason", 7000, "Qwen/Qwen3-1.7B", method="opd")["extra"]["teacher"] == "Qwen/Qwen3-8B"
    assert teacher_for("Qwen/Qwen3.5-2B") == "Qwen/Qwen3.5-9B" and teacher_for("Qwen/Qwen3-14B") is None
    with pytest.raises(ValueError, match="grader"):
        recipe("answer", 100, "Qwen/Qwen3-1.7B", grader={"type": "judge"}, method="rl")
    with pytest.raises(ValueError, match="teacher"):
        recipe("label", 100, "Qwen/Qwen3-14B", method="opd")


def test_kaggle_reads_the_largest_table_in_the_zip(tmp_path, monkeypatch):
    import zipfile

    from opentrain.data import sources
    from opentrain.data.datasets import DatasetError, kaggle_auth, read_kaggle

    urls = []

    def download(url, dest, headers=None):
        urls.append(url)
        dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(dest / "x.zip", "w") as z:
            z.writestr("readme.txt", "hi")
            z.writestr("small.csv", "q,a\n1,2\n")
            z.writestr("data/train.csv", "question,answer\n" + "".join(f"what is {i}+1,{i + 1}\n" for i in range(50)))
        return dest / "x.zip"

    monkeypatch.setattr(sources, "download", download)
    monkeypatch.setenv("KAGGLE_API_TOKEN", "t")
    rows, src = read_kaggle("someone/sums", cache=tmp_path, limit=10)
    assert urls == ["https://www.kaggle.com/api/v1/datasets/download/someone/sums"]
    assert len(rows) == 10 and src["file"] == "train.csv" and src["rows_total"] == 50
    assert all(r["answer"] == str(int(r["question"].split()[2].split("+")[0]) + 1) for r in rows)
    assert read_kaggle("someone/sums", file="small.csv", cache=tmp_path)[1]["file"] == "small.csv"
    with pytest.raises(DatasetError):
        read_kaggle("not a dataset id", cache=tmp_path)
    for k in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("KAGGLE_KEY", "me:abc")
    assert kaggle_auth()["Authorization"].startswith("Basic ")


def test_a_runpodctl_sign_in_is_enough(tmp_path, monkeypatch):
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    monkeypatch.setenv("OPENTRAIN_AUTH_FILE", str(tmp_path / "auth.json"))
    cfg = tmp_path / "config.toml"
    cfg.write_text('apikey = "rpa_fromcli"\napiurl = "https://api.runpod.io/graphql"\n')
    monkeypatch.setenv("RUNPOD_CONFIG", str(cfg))
    assert rb.api_key() == "rpa_fromcli"


def test_flash_login_keys_count_too(tmp_path, monkeypatch):
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    monkeypatch.setenv("OPENTRAIN_AUTH_FILE", str(tmp_path / "auth.json"))
    cfg = tmp_path / "config.toml"
    cfg.write_text('[default]\napi_key = "rpa_fromflash"\n')
    monkeypatch.setenv("RUNPOD_CONFIG", str(cfg))
    assert rb.api_key() == "rpa_fromflash"


def test_browser_login_stores_the_approved_key(tmp_path, monkeypatch):
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    monkeypatch.setenv("OPENTRAIN_AUTH_FILE", str(tmp_path / "auth.json"))
    replies = iter([{"createFlashAuthRequest": {"id": "r1"}},
                    {"flashAuthRequestStatus": {"status": "PENDING"}},
                    {"flashAuthRequestStatus": {"status": "APPROVED", "apiKey": "rpa_approved"}}])
    monkeypatch.setattr(rb, "_graphql", lambda q, v=None: next(replies))
    monkeypatch.setattr(rb.time, "sleep", lambda s: None)
    said = []
    assert rb.browser_login(open_browser=False, say=said.append).startswith("rpa_ap")
    assert "console.runpod.io/flash/login?request=r1" in said[0] and rb.api_key() == "rpa_approved"


def test_a_new_project_trains_where_it_can(monkeypatch, tmp_path):
    """No Trainfile yet: the default trainer is one that is set up here, not Tinker regardless."""
    from opentrain.kernel import trainfile
    from opentrain.recipes.backends import modal_backend, runpod_backend

    monkeypatch.setattr(modal_backend, "configured", lambda: (False, "no"))
    monkeypatch.setattr(runpod_backend, "api_key", lambda: "")
    assert trainfile.for_project(tmp_path).trainer == "tinker"
    monkeypatch.setattr(runpod_backend, "api_key", lambda: "rk")
    assert trainfile.for_project(tmp_path).trainer == "runpod"
    monkeypatch.setattr(modal_backend, "configured", lambda: (True, "token"))
    monkeypatch.setattr("opentrain.recipes.backends.missing_modules", lambda *m: [])
    assert trainfile.for_project(tmp_path).trainer == "modal"
    assert "trainer" not in trainfile.default_text()  # the project's rules only: chats pick where they train
    (tmp_path / "Trainfile").write_text(trainfile.DEFAULT + "trainer  tinker\n")
    assert trainfile.for_project(tmp_path).trainer == "tinker"  # a written trainer line is the user's choice


def test_qwen3_8b_distils_from_14b():
    from opentrain.recipes.backends.modal_backend import loop_gpu
    from opentrain.recipes.defaults import teacher_for

    assert teacher_for("Qwen/Qwen3-8B") == "Qwen/Qwen3-14B"
    fresh = loop_gpu("Qwen/Qwen3-8B", "opd", "Qwen/Qwen3-14B", rollouts="fresh")
    assert "H200" in fresh and "H100" not in fresh  # the two and the sampler together need a 141 GB GPU
    assert "L40S" in loop_gpu("Qwen/Qwen3-8B", "opd", "Qwen/Qwen3-14B")  # in turn (fixed answers), 48 GB


def test_the_web_app_signs_in_to_runpod(live, monkeypatch):
    from opentrain.kernel import credentials
    from opentrain.recipes.backends import runpod_backend as rb

    replies = iter([{"createFlashAuthRequest": {"id": "req1", "status": "PENDING"}},
                    {"flashAuthRequestStatus": {"status": "PENDING"}},
                    {"flashAuthRequestStatus": {"status": "APPROVED", "apiKey": "rpa_webkey123"}}])
    monkeypatch.setattr(rb, "_graphql", lambda q, v=None: next(replies))
    c = live.client(live.proj)
    start = c.post("/api/integration/runpod/login")
    assert start["request"] == "req1" and "flash/login?request=req1" in start["url"]
    assert c.get("/api/integration/runpod/login/req1") == {"connected": False, "hint": None}
    assert c.get("/api/integration/runpod/login/req1")["connected"]
    assert credentials.get("runpod")["key"] == "rpa_webkey123"


def test_a_chosen_train_gpu_list_launches_and_is_priced(keys, tmp_path, monkeypatch):
    """``train gpu`` arrives as a list (``_with_train_gpu``): the pod asks for those GPUs, the estimate prices them."""
    data = tmp_path / "t.jsonl"
    data.write_text(json.dumps({"messages": [{"role": "user", "content": "q " * 60},
                                             {"role": "assistant", "content": "a " * 100}]}))
    b = get_backend("runpod", tmp_path)
    monkeypatch.setattr(b, "available", lambda: (True, "ok"))
    monkeypatch.setattr(b.store, "spawn", lambda *a, **k: None)
    spec = lambda g: TrainSpec(base_model="Qwen/Qwen3-1.7B", data=data, method="sft", extra={"gpu": g})  # noqa: E731
    job = b.launch(spec(["H100"]))
    assert json.loads(b.store.path(job).read_text())["gpu"] == ["H100"]
    both = {o["gpu"]: o for o in rb.quote(spec(["H100", "L4"]))["options"]}  # each GPU priced for its own time
    assert both["L4"]["minutes"] >= both["H100"]["minutes"]  # a lower published peak than the estimate's GPU: slowed
    for g in ("H100", "L4"):
        assert both[g]["usd"] == pytest.approx(rb.HOURLY[g] * both[g]["minutes"] / 60, rel=0.05)


def test_with_no_gpu_chosen_and_nothing_measured_a_pod_starts_on_the_highest_published_peak(keys, tmp_path, monkeypatch):
    data = tmp_path / "t.jsonl"
    data.write_text("\n".join(json.dumps({"messages": [{"role": "user", "content": "q " * 60},
                                                       {"role": "assistant", "content": "a " * 100}]})
                              for _ in range(50)))
    b = get_backend("runpod", tmp_path)
    monkeypatch.setattr(b, "available", lambda: (True, "ok"))
    monkeypatch.setattr(b.store, "spawn", lambda *a, **k: None)
    spec = TrainSpec(base_model="Qwen/Qwen3.5-0.8B", data=data, method="sft", max_tokens=4096)
    q = rb.quote(spec)
    peaks = [o["peak_tflops"] or 0 for o in q["options"]]
    assert q["gpus"] == [o["gpu"] for o in q["options"]] and peaks == sorted(peaks, reverse=True)
    assert "L4" in q["gpus"] and "fewer than two measured: the highest published peak" in q["note"]
    job = b.launch(spec)
    assert json.loads(b.store.path(job).read_text())["gpu"] == q["gpus"]
    assert b.estimate(spec) == q["usd"]


def test_a_runpod_quote_never_defaults_to_a_framework_runpod_cannot_run(tmp_path):
    """RunPod's estimate goes through Modal's quote: it once settled the framework as if the trainer were Modal
    (Unsloth), and the launch then refused it."""
    import json

    from opentrain.kernel.plugs import TrainSpec
    from opentrain.recipes.backends import runpod_backend as rb
    from opentrain.recipes.frameworks import check

    data = tmp_path / "t.jsonl"
    data.write_text("\n".join(json.dumps({"messages": [{"role": "user", "content": f"q{i}"},
                                                        {"role": "assistant", "content": "a"}]}) for i in range(50)))
    spec = TrainSpec(base_model="Qwen/Qwen3-1.7B", data=data, method="sft")
    q = rb.quote(spec)
    assert q["framework"]["name"] == "own" and "unsloth" not in q["note"]
    check(spec, "runpod")  # no error: the run would start


def test_serving_offers_only_gpus_runpod_has(monkeypatch):
    """Modal's serving list has A10 and A100-40GB, which RunPod does not: a chosen one is refused, and a default
    list keeps only RunPod's."""
    from opentrain.recipes import models
    from opentrain.recipes.backends import modal_backend
    from opentrain.recipes.backends import runpod_backend as rp

    monkeypatch.setattr(models, "look_up", lambda base: None)
    with pytest.raises(ValueError, match="RunPod has no A10 here"):
        rp._endpoint("org/m", None, 0, "A10")
    monkeypatch.setattr(modal_backend, "serve_gpu", lambda base, gpu=None: ["A100-40GB", "A10"])
    with pytest.raises(ValueError, match="no GPU RunPod has here holds org/m"):
        rp._endpoint("org/m", None, 0)
