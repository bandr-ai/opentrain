"""A base model whose chat-template turn-end row is untrained: measured (on the loaded weights, or from the Hub's
safetensors by range reads), trained around (answers' targets end on eos), and said to the agent."""
import json
import random
import struct
import types

import pytest

from opentrain.recipes.backends import gpu_train as G

DIM, ROWS, REGULAR = 8, 300, 256
TURN, EOS, START = 257, 256, 258  # specials after the ordinary rows; rows 259.. are padding past the tokenizer
SPECIALS = {EOS: "<|endoftext|>", TURN: "<|im_end|>", START: "<|im_start|>"}
CHATML = ("{%- for message in messages %}{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>' + "
          "'\\n' }}{%- endfor %}")


def matrix(untrained: bool) -> list[list[float]]:
    """Ordinary rows of norm ~1.6; never-seen rows (``START`` and the padding) all the same small vector, as
    pretraining leaves them; the turn-end row one of them when ``untrained``, else small but its own direction."""
    rnd = random.Random(0)
    rows = [[rnd.gauss(0, 0.57) for _ in range(DIM)] for _ in range(ROWS)]
    floor = [0.13] * DIM
    for i in range(START, ROWS):
        rows[i] = list(floor)
    rows[TURN] = list(floor) if untrained else [0.16 * (-1) ** k for k in range(DIM)]
    return rows


def facts() -> dict:
    return {"specials": SPECIALS, "eos": EOS, "turn_end": TURN, "regular": REGULAR}


class Row(list):
    def detach(self):
        return self

    def float(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return list(self)


class Weight:
    def __init__(self, rows):
        self.rows, self.shape = rows, (len(rows), DIM)

    def __getitem__(self, i):
        return Row(self.rows[i])


class Model:
    def __init__(self, rows):
        self.w = types.SimpleNamespace(weight=Weight(rows))

    def get_output_embeddings(self):
        return self.w


def safetensors(rows: list[list[float]], dtype: str, name: str = "model.embed_tokens.weight") -> bytes:
    if dtype == "BF16":
        data = b"".join(struct.pack("<H", struct.unpack("<I", struct.pack("<f", x))[0] >> 16) for r in rows for x in r)
    else:
        data = struct.pack(f"<{len(rows) * DIM}{'e' if dtype == 'F16' else 'f'}", *(x for r in rows for x in r))
    other = struct.pack("<4f", 1, 2, 3, 4)
    header = {"model.norm.weight": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
              name: {"dtype": dtype, "shape": [ROWS, DIM], "data_offsets": [16, 16 + len(data)]}}
    h = json.dumps(header).encode()
    return struct.pack("<Q", len(h)) + h + other + data


def reader(files: dict[str, bytes], reads: list | None = None):
    def get_json(name):
        if name not in files:
            raise FileNotFoundError(name)
        return json.loads(files[name])

    def get_bytes(name, a, b):
        if reads is not None:
            reads.append((name, a, b))
        return files[name][a:b + 1]

    return get_json, get_bytes


def test_an_untrained_turn_end_row_is_flagged_and_a_trained_one_is_not():
    bad = G.measure_turn_end(facts(), model=Model(matrix(True)))
    assert bad["untrained"] and bad["twin_cos"] >= 0.99 and bad["ratio"] < 0.5 and bad["eos_trained"]
    assert bad["token"] == "<|im_end|>" and bad["eos"] == "<|endoftext|>"
    good = G.measure_turn_end(facts(), model=Model(matrix(False)))  # small, as in instruct models, but its own
    assert good["ratio"] < 0.5 and not good["untrained"]
    assert G.turn_end_note(good) is None and G.eos_target(good) is None
    assert G.eos_target(bad) == (TURN, EOS)
    note = G.turn_end_note(bad)
    assert "<|im_end|> is untrained here" in note and f"{bad['norm']:.2f}" in note and f"{bad['median']:.2f}" in note


def test_a_zeroed_row_is_untrained_whatever_it_resembles():
    rows = matrix(False)
    rows[TURN] = [0.0] * DIM
    assert G.measure_turn_end(facts(), model=Model(rows))["untrained"]


@pytest.mark.parametrize("dtype", ["BF16", "F16", "F32"])
def test_the_rows_are_range_read_from_safetensors_without_the_whole_file(dtype):
    blob = safetensors(matrix(True), dtype)
    reads: list = []
    v = G.measure_turn_end(facts(), **dict(zip(("get_json", "get_bytes"), reader({"model.safetensors": blob}, reads))))
    assert v["untrained"] and v["eos_trained"]
    assert sum(b - a + 1 for _, a, b in reads) < len(blob) / 2 and len(reads) <= 14
    ok = safetensors(matrix(False), dtype)
    assert not G.measure_turn_end(facts(), **dict(zip(("get_json", "get_bytes"),
                                                      reader({"model.safetensors": ok}))))["untrained"]


def test_a_sharded_checkpoint_reads_its_output_layer_over_tied_embeddings():
    out = matrix(True)
    files = {"model.safetensors.index.json": json.dumps({"weight_map": {
        "model.embed_tokens.weight": "a.safetensors", "lm_head.weight": "b.safetensors"}}).encode(),
        "a.safetensors": safetensors(matrix(False), "BF16"),
        "b.safetensors": safetensors(out, "BF16", "lm_head.weight")}
    get_json, get_bytes = reader(files)
    _, _, picked = G.checkpoint_rows(get_json, get_bytes, lambda rows: G.row_plan(rows, REGULAR, TURN, EOS, SPECIALS))
    assert picked == "lm_head.weight"
    assert G.measure_turn_end(facts(), get_json=get_json, get_bytes=get_bytes)["untrained"]


def test_targets_end_on_eos_when_flagged_and_stay_as_they_are_otherwise():
    trace = {"input_ids": [1, 2, TURN, 10, 3, TURN, 10], "labels": [-100, 2, TURN, 10, -100, TURN, 10]}
    item = {"p": [1, 2], "a": [5, 6, TURN]}
    same = json.loads(json.dumps([trace, {"trace": trace}, item]))
    assert G.end_with_eos(same, None) == 0 and same == [trace, {"trace": trace}, item]
    changed = json.loads(json.dumps([trace, {"trace": dict(trace, labels=list(trace["labels"]))}, item]))
    assert G.end_with_eos(changed, (TURN, EOS)) == 5
    assert changed[0]["labels"] == [-100, 2, EOS, 10, -100, EOS, 10]
    assert changed[0]["input_ids"] == trace["input_ids"]  # later turns still read the template's turn end
    assert changed[1]["trace"]["labels"][2] == EOS and changed[2]["a"] == [5, 6, EOS]


class Tok:
    """A ChatML tokenizer over characters, with its special tokens as single ids."""

    chat_template, eos_token_id, vocab_size = CHATML, EOS, REGULAR
    added_tokens_decoder = {i: types.SimpleNamespace(content=t, special=True) for i, t in SPECIALS.items()}

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kw):
        text = "".join(f"<|im_start|>{m['role']}\n{m.get('content') or ''}<|im_end|>\n" for m in messages)
        return text + ("<|im_start|>assistant\n" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        ids, offs, i = [], [], 0
        while i < len(text):
            sp = next(((k, t) for k, t in SPECIALS.items() if text.startswith(t, i)), None)
            n = len(sp[1]) if sp else 1
            ids.append(sp[0] if sp else ord(text[i]) % REGULAR)
            offs.append((i, i + n))
            i += n
        return {"input_ids": ids, "offset_mapping": offs}


@pytest.fixture
def runner(monkeypatch):
    import sys
    from pathlib import Path

    root = Path(G.__file__).resolve().parents[1]
    for d in (root / "frameworks/runners", root / "backends"):
        monkeypatch.syspath_prepend(str(d))
    for n in ("common", "gpu_train", "algorithm", "checkpoints"):
        monkeypatch.delitem(sys.modules, n, raising=False)
    import common

    return common


ROWS_IN = [{"messages": [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4"}]}]


def test_the_trainer_ends_answers_on_eos_when_the_row_is_untrained_and_says_so(runner, capsys):
    out = runner.answer_only({"base_model": "org/base", "max_tokens": 200}, ROWS_IN, Tok(), model=Model(matrix(True)))
    learned = [t for t in out[0]["labels"] if t != -100]
    assert EOS in learned and TURN not in learned
    assert TURN in out[0]["input_ids"]
    said = capsys.readouterr().out
    assert "turn-end token <|im_end|> is untrained here" in said and "ending each answer's target on <|endoftext|>" in said


def test_the_trainer_is_unchanged_when_the_row_is_trained(runner, capsys):
    out = runner.answer_only({"base_model": "org/base", "max_tokens": 200}, ROWS_IN, Tok(), model=Model(matrix(False)))
    learned = [t for t in out[0]["labels"] if t != -100]
    assert TURN in learned and EOS not in learned
    assert "untrained" not in capsys.readouterr().out


def test_trl_rows_are_tokenized_with_eos_targets_when_flagged(runner, monkeypatch):
    import gpu_train

    blob = safetensors(matrix(True), "BF16")
    monkeypatch.setattr(gpu_train, "hub_reader", lambda m: reader({"model.safetensors": blob}))
    out = runner.sft_examples({"base_model": "org/base", "max_tokens": 200}, ROWS_IN, Tok())
    assert "input_ids" in out[0] and EOS in [t for t in out[0]["labels"] if t != -100]
    ok = safetensors(matrix(False), "BF16")
    monkeypatch.setattr(gpu_train, "hub_reader", lambda m: reader({"model.safetensors": ok}))
    assert "prompt" in runner.sft_examples({"base_model": "org/base", "max_tokens": 200}, ROWS_IN, Tok())[0]


def test_a_check_that_cannot_read_changes_nothing(runner, capsys):
    out = runner.answer_only({"base_model": "org/base", "max_tokens": 200}, ROWS_IN, Tok())  # the Hub is offline
    assert TURN in [t for t in out[0]["labels"] if t != -100]
    assert "was not measured" in capsys.readouterr().out


def hub(monkeypatch, tmp_path, untrained: bool):
    from opentrain.recipes import models

    monkeypatch.setenv("OPENTRAIN_HOME", str(tmp_path))
    cfg = {"chat_template": CHATML, "eos_token": "<|endoftext|>",
           "added_tokens_decoder": {str(i): {"content": t, "special": True} for i, t in SPECIALS.items()}}
    monkeypatch.setattr(models, "_fetch", lambda url, timeout=15: cfg)
    blob = safetensors(matrix(untrained), "BF16")
    monkeypatch.setattr(G, "hub_reader", lambda m: reader({"model.safetensors": blob}))
    return models


def test_the_hub_check_is_cached_and_the_fact_names_the_measure_and_both_fixes(monkeypatch, tmp_path):
    models = hub(monkeypatch, tmp_path, True)
    v = models.turn_end_row("org/base")
    assert v["untrained"] and (tmp_path / "cache/turn_end_row/org__base.json").is_file()
    monkeypatch.setattr(G, "hub_reader", lambda m: pytest.fail("read again"))
    assert models.turn_end_row("org/base") == v
    fact = models.turn_end_fact("org/base", "modal")
    assert "<|im_end|> is untrained" in fact and f"{v['norm']:.2f}" in fact and f"{v['median']:.2f}" in fact
    assert "trainable tokens" in fact and "<|endoftext|>" in fact and "Check a few generations stop" in fact
    assert models.turn_end_fact("org/base", "tinker") is None  # its loop is not ours: no claim about it


def test_no_fact_for_a_trained_row(monkeypatch, tmp_path):
    models = hub(monkeypatch, tmp_path, False)
    assert models.turn_end_row("org/inst")["untrained"] is False and models.turn_end_fact("org/inst") is None


def test_the_fact_reaches_the_agent_in_the_built_in_trainer_note(monkeypatch, tmp_path):
    from test_job_command import _chat

    from opentrain.kernel.tools.command import builtin_note

    hub(monkeypatch, tmp_path / "home", True)
    p, sid, ctx = _chat(tmp_path)
    p.store.update("session", sid, {"metadata": {"model": {"trainer": "modal"}}})  # a trainer whose loops are ours
    note = builtin_note(ctx)
    assert note and "turn-end token <|im_end|> is untrained" in note and "Check a few generations stop" in note
