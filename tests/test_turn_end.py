"""A base model's tokenizer ends text, not turns: evals, generation and RL sampling stop at the template's turn end."""
from opentrain.recipes.backends.batch_gen import sampling_kwargs
from opentrain.recipes.backends.gpu_train import turn_end

CHATML = ("{%- for message in messages %}{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>' + "
          "'\\n' }}{%- endfor %}{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}")
SPECIALS = {151643: "<|endoftext|>", 151644: "<|im_start|>", 151645: "<|im_end|>"}


def test_a_base_model_stops_at_its_templates_turn_end():
    assert turn_end(CHATML, SPECIALS, {151643}) == [151645]


def test_an_instruct_model_already_stopping_there_gets_nothing_added():
    assert turn_end(CHATML, SPECIALS, {151645}) == []


def test_no_template_or_no_specials_adds_nothing():
    assert turn_end("", SPECIALS, {151643}) == [] and turn_end(CHATML, {}, {151643}) == []


def test_batch_generation_passes_the_stop_tokens():
    assert sampling_kwargs({"max_tokens": 8, "stop_token_ids": [151645]})["stop_token_ids"] == [151645]
    assert "stop_token_ids" not in sampling_kwargs({"max_tokens": 8})


def test_request_extra_adds_them_for_a_base_model(monkeypatch):
    from opentrain.recipes import models

    monkeypatch.setattr(models, "turn_end_ids", lambda m: [151645] if m.endswith("-Base") else [])
    monkeypatch.setattr(models, "chat_template_kwargs", lambda m, t: {})
    assert models.request_extra("Qwen/Qwen3-4B-Base") == {"stop_token_ids": [151645]}
    assert models.request_extra("Qwen/Qwen3-4B") == {}
