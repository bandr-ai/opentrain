"""Qwen3.5 renders only the last assistant turn with an empty think block: train every turn from one render."""

from opentrain.recipes.backends.gpu_train import chatml_spans

FULL = ("<|im_start|>user\nfix it<|im_end|>\n<|im_start|>assistant\nlooking<|im_end|>\n"
        "<|im_start|>user\n<tool_response>ok</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\ndone<|im_end|>\n")
MSGS = [{"role": "user"}, {"role": "assistant"}, {"role": "tool"}, {"role": "assistant"}]


def test_each_assistant_turn_is_found_once_in_the_full_render():
    spans = chatml_spans(FULL, MSGS)
    assert [FULL[a:b] for a, b in spans] == ["looking<|im_end|>", "<think>\n\n</think>\n\ndone<|im_end|>"]


def test_a_context_only_turn_is_not_trained():
    msgs = [*MSGS[:1], {"role": "assistant", "train": False}, *MSGS[2:]]
    assert [FULL[a:b] for a, b in chatml_spans(FULL, msgs)] == ["<think>\n\n</think>\n\ndone<|im_end|>"]


def test_blocks_that_do_not_line_up_fall_back():
    assert chatml_spans(FULL, MSGS + [{"role": "assistant"}]) is None
