"""The recipe's tuning settings (LoRA alpha and dropout, warmup, schedule, weight decay, clipping, optimizer) reach
the built-in loops, and the recipe check reads the loop a job that names no framework trains on (Unsloth on
Modal), so a recipe that sets them is not sent to its own script."""

from __future__ import annotations

import sys
from pathlib import Path

from opentrain.recipes.backends import runtime
from opentrain.recipes.fit import fit
from opentrain.recipes.frameworks import split_choice

RUNNERS = Path(__file__).resolve().parents[1] / "src/opentrain/recipes/frameworks/runners"
BACKENDS = Path(__file__).resolve().parents[1] / "src/opentrain/recipes/backends"


def test_defaults_when_nothing_is_set():
    t = runtime.tuning({}, 16)
    assert t["lora_alpha"] == 32 and t["lora_dropout"] == 0.0
    assert t["args"] == {"warmup_steps": 0.05, "lr_scheduler_type": "cosine", "weight_decay": 0.0}
    assert t["set"] == {}


def test_recipe_values_reach_the_loop():
    t = runtime.tuning({"lora_alpha": 16, "warmup": 0.1, "lr_scheduler": "linear", "weight_decay": 0.05,
                        "max_grad_norm": 0.5, "optim": "adamw_8bit", "lora_dropout": 0.05}, 8)
    assert t["lora_alpha"] == 16 and t["lora_dropout"] == 0.05
    assert t["args"] == {"warmup_steps": 0.1, "lr_scheduler_type": "linear", "weight_decay": 0.05,
                         "max_grad_norm": 0.5, "optim": "adamw_8bit"}
    assert set(t["set"]) == {"warmup_steps", "lr_scheduler_type", "weight_decay", "max_grad_norm", "optim"}


def test_warmup_in_steps_stays_steps():
    assert runtime.tuning({"warmup": 20}, 8)["args"]["warmup_steps"] == 20


def test_loop_defaults_kept_for_what_is_unset():
    t = runtime.tuning({"warmup": 0.02}, 8, weight_decay=0.01, optim="adamw_torch_fused")
    assert t["args"]["weight_decay"] == 0.01 and t["args"]["optim"] == "adamw_torch_fused"
    assert t["set"] == {"warmup_steps": 0.02}


def test_a_name_no_loop_reads_is_reported_with_the_names_it_does_read():
    """No silent renaming: a setting under another library's name is not applied, and the agent is told the names
    the loop reads, so it decides what to pass."""
    r = fit({"method": "sft", "settings": {"warmup_ratio": 0.03}}, "Qwen/Qwen3-4B", "modal", look=False)
    (x,) = r["not_applied"]
    assert x["setting"] == "warmup_ratio" and "reads:" in x["why"] and "warmup" in x["why"]
    assert split_choice({"framework": "trl", "warmup_ratio": 0.1}) == ("trl", {"warmup_ratio": 0.1})


def test_check_reads_unsloth_on_modal_and_applies_tuning():
    r = fit({"method": "sft", "settings": {"lr": 2e-4, "lora_alpha": 32, "warmup": 0.03,
                                           "lr_scheduler": "linear", "weight_decay": 0.0}},
            "Qwen/Qwen3-4B", "modal", look=False)
    assert r["framework"] == "unsloth"
    assert r["not_applied"] == []
    assert r["applied"]["lora_alpha"] == 32 and r["applied"]["warmup"] == 0.03
    assert r["applied"]["lr_scheduler"] == "linear"


def test_a_named_framework_is_still_checked_as_named():
    r = fit({"method": "rl", "settings": {"warmup": 0.1}}, "Qwen/Qwen3-4B", "modal", framework="trl", look=False)
    assert r["framework"] == "trl"
    assert [x["setting"] for x in r["not_applied"]] == ["warmup"]


def _load(name: str, *paths: Path):
    for p in paths:
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    __import__(name)
    return sys.modules[name]


def test_unsloth_runner_config_takes_the_recipe():
    u = _load("unsloth_run", RUNNERS, BACKENDS)
    spec = {"method": "sft", "learning_rate": 1e-4, "lora_rank": 8,
            "extra": {"warmup": 0.1, "lr_scheduler": "linear", "weight_decay": 0.0}}
    a = u.args(spec)
    assert a["warmup_steps"] == 0.1 and a["lr_scheduler_type"] == "linear" and a["weight_decay"] == 0.0
    assert a["optim"] == "adamw_torch_fused" and a["gradient_checkpointing"] is False
    d = u.args({**spec, "extra": {}})
    assert d["warmup_steps"] == 0.05 and d["lr_scheduler_type"] == "cosine" and d["weight_decay"] == 0.01


def test_unsloth_runner_rl_keeps_trl_defaults_unless_set():
    u = _load("unsloth_run", RUNNERS, BACKENDS)
    a = u.args({"method": "rl", "learning_rate": 5e-6, "lora_rank": 8, "extra": {}})
    assert "warmup_steps" not in a and "lr_scheduler_type" not in a
    b = u.args({"method": "rl", "learning_rate": 5e-6, "lora_rank": 8, "extra": {"warmup": 0.1}})
    assert b["warmup_steps"] == 0.1


def test_a_value_the_loop_cannot_take_is_named_back_not_marked_applied():
    """"3%" for warmup would crash on the GPU after its start was paid: the check names it, and so does launch."""
    import pytest

    from opentrain.kernel.plugs import TrainSpec
    from opentrain.recipes.frameworks import check

    r = fit({"method": "sft", "settings": {"warmup": "3%", "lora_alpha": "2r", "weight_decay": 0.01}},
            "Qwen/Qwen3-4B", "modal", look=False)
    assert {x["setting"] for x in r["not_applied"]} == {"warmup", "lora_alpha"} and r["applied"]["weight_decay"] == 0.01
    with pytest.raises(ValueError, match="warmup is a number"):
        check(TrainSpec(base_model="m", data=Path("d"), framework="unsloth", extra={"warmup": "3%"}), "modal")
