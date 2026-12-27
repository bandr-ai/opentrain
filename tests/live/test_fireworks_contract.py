"""What OpenTrain assumes of Fireworks, checked against the real thing. Opt-in, in three steps:

- ``OPENTRAIN_LIVE_FIREWORKS=1``: the pinned SDK and cookbook, installed by uv as the worker installs them. No key and
  no spend; it downloads the packages (about 1 GB) and four tokenizers. For every model: the prompt it is asked with is
  an exact prefix of what it trains on, each turn's stop token is trained, and tool calls survive the round trip.
- ``OPENTRAIN_LIVE_FIREWORKS=run``, with FIREWORKS_API_KEY: also one tiny run per free model on the free tier ($0)
  through the backend, kept as a model in the account, and its download tried; and one of rejection sampling and of RL,
  whose sampling is part of the free run. Nothing in it is billed.
- ``OPENTRAIN_LIVE_FIREWORKS=ask``: the same, then a question with a tool to what it trained (billed, under a cent).
"""

from __future__ import annotations

import json
import os
import subprocess
import textwrap
import time

import pytest

from opentrain.data.export import shared_outer
from opentrain.kernel.plugs import TrainSpec
from opentrain.recipes.backends import fireworks

MODE = os.environ.get("OPENTRAIN_LIVE_FIREWORKS")
pytestmark = pytest.mark.skipif(MODE not in ("1", "run", "ask"), reason="live Fireworks contract: set OPENTRAIN_LIVE_FIREWORKS")

TOOLS = [{"type": "function", "function": {"name": "bash", "description": "Run a command", "parameters": {
    "type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "integer"}},
    "required": ["command"]}}}]


def _call(i: str, command: str) -> dict:
    return {"id": i, "type": "function", "function": {
        "name": "bash", "arguments": json.dumps({"command": command, "timeout": 5})}}


TRACE = {"tools": TOOLS, "messages": [
    {"role": "system", "content": "You code."},
    {"role": "user", "content": "fix <|user|> it"},  # a marker quoted in the text
    {"role": "assistant", "content": "Looking.", "tool_calls": [_call("c1", "ls"), _call("c2", "echo '<b>\"x\"</b>'")]},
    {"role": "tool", "tool_call_id": "c1", "content": "a.py"}, {"role": "tool", "tool_call_id": "c2", "content": "x"},
    {"role": "assistant", "content": None, "tool_calls": [_call("c3", "cat a.py")]},
    {"role": "tool", "tool_call_id": "c3", "content": "1"},
    {"role": "assistant", "content": "Done."}]}

RENDERING = textwrap.dedent('''
    import inspect, json, sys

    from fireworks.training import sdk

    from opentrain.recipes.backends.fireworks import MODELS
    from opentrain.recipes.backends.fireworks_chat import Chat
    from opentrain.recipes.backends.fireworks_worker import batch_datums, supervised

    assert "training_tier" in inspect.signature(sdk.FiretitanServiceClient.create_lora_training_client).parameters
    trace = json.loads(sys.argv[1])
    calls = lambda m: [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in m.get("tool_calls", [])]
    for fid, m in MODELS.items():
        chat, msgs = Chat(m.tokenizer, m.renderer), trace["messages"]
        row = trace if m.traces else {"messages": [msgs[0], msgs[1], msgs[-1]]}
        examples = supervised([row], chat, 16384, print)
        batch_datums(sdk, examples)
        sdk.SamplingParams(max_tokens=8, temperature=1.0, top_p=1.0, stop=chat.stop_text)
        assert [chat.tokenizer.encode(s, add_special_tokens=False) for s in chat.stop_text] == [[i] for i in chat.stop]
        for i, turn in enumerate(row["messages"]):
            if turn["role"] != "assistant":
                continue
            prompt = chat.prompt(row["messages"][:i], row.get("tools"))
            found = [(t, w) for t, w in examples if t[:len(prompt)] == prompt]
            assert found, f"{fid}: turn {i} is not asked as it is trained"
            tokens, weights = found[0]
            end = len(prompt)
            while end < len(weights) and weights[end] > 0:
                end += 1
            assert end > len(prompt) and tokens[end - 1] in chat.stop, f"{fid}: turn {i} does not train its stop"
            for sampled in (tokens[len(prompt):end], tokens[len(prompt):end - 1]):  # with the stop token, and without
                got = chat.answer(sampled)
                assert got["content"] == (turn["content"] or "") and calls(got) == calls(turn), (fid, i, got)
        print("ok", fid)
''')


def test_every_model_is_asked_exactly_as_it_was_trained(monkeypatch, tmp_path):
    monkeypatch.setattr(fireworks, "api_key", lambda: "unused")
    cmd, env = fireworks.runner()
    script = tmp_path / "rendering.py"
    script.write_text(RENDERING)
    p = subprocess.run([*cmd, str(script), json.dumps(TRACE)], env={**os.environ, **env}, capture_output=True,
                       text=True, timeout=900)
    assert p.returncode == 0, p.stderr[-3000:]
    assert [ln.split()[1] for ln in p.stdout.splitlines() if ln.startswith("ok ")] == list(fireworks.MODELS)


@pytest.mark.skipif(MODE not in ("run", "ask"), reason="starts a free run: set OPENTRAIN_LIVE_FIREWORKS=run")
@pytest.mark.parametrize("base, method", [("thinkingmachines/Inkling-2-Small", "rejection"),
                                          ("zai-org/GLM-5.3-Flash", "rl")])
def test_a_free_run_samples_grades_and_trains(base, method, tmp_path):
    data = tmp_path / "train.jsonl"
    data.write_text("".join(json.dumps({"messages": [
        {"role": "user", "content": f"Think of a number from 1 to 9, then answer with only it. Try {i}."},
        {"role": "assistant", "content": "7"}]}) + "\n" for i in range(4)))
    backend = fireworks.FireworksBackend(tmp_path)
    extra = {"samples": 4, "max_new_tokens": 400, "temperature": 1.0, "grader": {"type": "contains"},
             **({"rounds": 1, "keep": 1} if method == "rejection" else {"steps": 1, "prompts_per_step": 4})}
    job = backend.launch(TrainSpec(base_model=base, data=data, method=method, batch_size=4, lora_rank=8, extra=extra))
    until = time.monotonic() + 3600
    while not (st := backend.status(job)).done:
        assert time.monotonic() < until, st.detail
        time.sleep(10)
    print("\n".join(backend.store.logs(job)))
    assert st.state == "succeeded" and st.cost_usd == 0, "\n".join(backend.store.logs(job))


@pytest.mark.skipif(MODE not in ("run", "ask"), reason="starts a free run: set OPENTRAIN_LIVE_FIREWORKS=run")
@pytest.mark.parametrize("base", [m.tokenizer for m in fireworks.MODELS.values() if m.free])
def test_a_free_run_trains_a_trace_and_keeps_its_weights(base, tmp_path):
    data = tmp_path / "train.jsonl"
    data.write_text((json.dumps(TRACE) + "\n") * 4)
    backend = fireworks.FireworksBackend(tmp_path)
    spec = TrainSpec(base_model=base, data=data, epochs=1, batch_size=4, lora_rank=8)
    assert backend.estimate(spec) == 0
    job = backend.launch(spec)
    until = time.monotonic() + 3600  # free runs wait behind paid ones
    while not (st := backend.status(job)).done:
        assert time.monotonic() < until, st.detail
        time.sleep(10)
    assert st.state == "succeeded" and st.cost_usd == 0, "\n".join(backend.store.logs(job))
    print("\n".join(backend.store.logs(job)))
    assert backend.store.load(job).get("fireworks_output_model"), "the snapshot was not promoted"
    try:
        print("downloaded", fireworks.download(backend.store, job, tmp_path / "adapter"), "shared-outer:",
              shared_outer(tmp_path / "adapter"))
    except ValueError as e:  # firectl missing or not signed in: that is an answer too
        print("no download:", e)
    if MODE != "ask":
        return
    s = fireworks._sampler(st.checkpoint, base)
    try:
        r = s.ask({"messages": TRACE["messages"][:2], "tools": TOOLS, "max_tokens": 512}, 600)
        assert r["choices"][0]["finish_reason"] in ("tool_calls", "stop", "length") and r["usage"]["completion_tokens"]
    finally:
        s.close()
