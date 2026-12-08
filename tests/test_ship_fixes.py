"""Bugs a first real run would hit, kept fixed: Hugging Face reads, dataset shapes, Fireworks limits."""

from __future__ import annotations

import io
import json
import urllib.error

import pytest

from opentrain.data import datasets as d


def test_alpaca_rows_keep_the_instruction():
    row = d.normalize({"instruction": "Identify the odd one out.", "input": "Twitter, Instagram, Telegram",
                       "output": "Telegram"})
    assert row["messages"][0] == {"role": "user", "content": "Identify the odd one out.\n\nTwitter, Instagram, Telegram"}
    assert d.normalize({"instruction": "Say hi", "input": "", "output": "hi"})["messages"][0]["content"] == "Say hi"


def test_a_preference_dataset_is_refused_not_mangled():
    with pytest.raises(d.DatasetError, match="preference dataset"):
        d.normalize({"chosen": "\n\nHuman: hi\n\nAssistant: hello", "rejected": "\n\nHuman: hi\n\nAssistant: no"})


def _http(code):
    def urlopen(req, timeout=None):
        _http.seen = req
        raise urllib.error.HTTPError(req.full_url, code, "x", {}, io.BytesIO(b""))
    return urlopen


def test_a_missing_or_gated_dataset_says_what_to_do(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.setattr(d.urllib.request, "urlopen", _http(401))
    with pytest.raises(d.DatasetError, match="connect Hugging Face"):
        d.read_hf(" nobody/nothing ")
    assert _http.seen.full_url.endswith("dataset=nobody/nothing")  # the stray spaces are gone


def test_a_connected_token_signs_hub_reads_only(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    seen = []

    class R(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def urlopen(req, timeout=None):
        seen.append((req.full_url, req.get_header("Authorization")))
        return R(json.dumps({"datasets": []}).encode())

    monkeypatch.setattr(d.urllib.request, "urlopen", urlopen)
    d._get_json("https://datasets-server.huggingface.co/splits?dataset=a/b")
    d._get_json("https://www.kaggle.com/api/v1/datasets/list?search=x")
    assert seen[0][1] == "Bearer hf_test" and seen[1][1] is None


def test_fireworks_lists_its_base_models():
    from opentrain.kernel.integrations import BASE_MODELS

    assert any(m["id"] == "Qwen/Qwen3.6-35B-A3B" for m in BASE_MODELS["fireworks"])


def test_fireworks_refuses_coding_data_before_billing(tmp_path):
    from opentrain.kernel.plugs import TrainSpec
    from opentrain.recipes.backends.fireworks import FireworksBackend

    data = tmp_path / "train.jsonl"
    data.write_text(json.dumps({"messages": [
        {"role": "user", "content": "fix it"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c", "type": "function",
                                                            "function": {"name": "bash", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c", "content": "ok"},
        {"role": "assistant", "content": "done"}]}) + "\n")
    spec = TrainSpec(base_model="Qwen/Qwen3.6-35B-A3B", data=data)
    with pytest.raises(ValueError, match="cannot train coding agents"):
        FireworksBackend.__new__(FireworksBackend).estimate(spec)


def test_preference_rows_are_told_apart_from_prompt_answer_rows():
    # a prompt and a plain chosen answer is an ordinary example (rejected is ignored), any key case
    assert d.normalize({"Prompt": "Q", "chosen": "A", "rejected": "B"})["messages"][-1]["content"] == "A"
    with pytest.raises(d.DatasetError, match="preference dataset"):  # transcripts, even beside a prompt
        d.normalize({"prompt": "Q", "chosen": "\n\nHuman: Q\n\nAssistant: A", "rejected": "\n\nHuman: Q\n\nAssistant: B"})


def test_a_conversation_folded_into_the_prompt_counts_as_a_trace():
    from opentrain.recipes.backends.gpu_train import multi_turn

    plain = {"prompt": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
             "completion": [{"role": "assistant", "content": "a"}]}
    assert not multi_turn(plain)
    assert multi_turn({**plain, "prompt": [*plain["prompt"], {"role": "assistant", "content": "x"},
                                           {"role": "user", "content": "y"}]})


def test_tinker_says_why_it_refuses_instead_of_hanging(monkeypatch):
    from opentrain.recipes.backends import tinker as tk

    body = b'{"detail": "Access is blocked due to billing status. (organization: \\"someone - default org\\" tml:x)"}'

    def urlopen(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 402, "x", {}, io.BytesIO(body))

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    with pytest.raises(RuntimeError, match="blocked due to billing") as e:
        tk.preflight()
    assert "organization" not in str(e.value)


def test_inkling_trains_through_tml_renderers():
    from opentrain.recipes.backends.tinker_worker import tml_model

    assert tml_model("thinkingmachines/Inkling-2-Mini:peft:65536:free")
    assert not tml_model("Qwen/Qwen3.5-4B")


def test_shell_commands_train_from_the_repo_not_this_machine(monkeypatch):
    from opentrain.recipes.data import traces_sft as sft

    monkeypatch.setattr(sft, "HOME", "/Users/me")
    root = "/Users/me/code/app"
    assert sft.relative_command(f"cd {root} && grep -rn foo src", root) == "grep -rn foo src"
    assert sft.relative_command(f"cd '{root}'; pytest", root) == "pytest"
    assert sft.relative_command(f"cat {root}/a.py; ls {root}", root) == "cat a.py; ls ."
    assert sft.relative_command("ls /Users/me/code/other", root) == "ls ~/code/other"
    assert sft.relative_command("grep -r /Users/me .", root) == "grep -r ~ ."
    assert sft.relative_command("ls /Users/meg", root) == "ls /Users/meg"  # another user's folder


def test_tinker_preflight_asks_the_deployment_the_sdk_will_use(monkeypatch):
    from opentrain.recipes.backends import tinker as tk

    monkeypatch.delenv("TINKER_BASE_URL", raising=False)
    assert tk.api_base() == "https://tinker.thinkingmachines.dev/services/tinker-prod/api/v1"
    monkeypatch.setenv("TINKER_BASE_URL", "https://example.test/tinker/")
    assert tk.api_base() == "https://example.test/tinker/api/v1"


def test_a_launch_that_fails_gives_the_budget_back(tmp_path, monkeypatch):
    import types

    from opentrain.kernel.budget import Ledger
    from opentrain.kernel.trainfile import Budget
    from opentrain.recipes import backends
    from opentrain.recipes.service import RunService, ToolError

    drafts = tmp_path / "data" / "drafts" / "r1"  # run r1's own training set
    drafts.mkdir(parents=True)
    (drafts / "train.jsonl").write_text('{"messages": []}\n')
    (drafts / "manifest.json").write_text('{"tasks": []}')

    class Refusing:
        def available(self):
            return True, "ok"

        def estimate(self, spec):
            return 1.0

        def launch(self, spec):
            raise RuntimeError("Tinker: Access is blocked due to billing status")

    monkeypatch.setattr(backends, "get_backend", lambda name, state: Refusing())
    t = RunService.__new__(RunService)  # only what t_train_launch reads
    t.state, t.ledger = tmp_path, Ledger(tmp_path, Budget(5.0, 7, "$5 a week"))
    t.tf = types.SimpleNamespace(trainer="tinker", base_model="m")
    t.run = types.SimpleNamespace(run_id="r1", add=lambda *a, **k: None, events=lambda: [])
    with pytest.raises(ToolError, match="billing"):
        t.t_train_launch()
    assert t.ledger.reserved() == 0 and t.ledger.remaining() == 5.0
