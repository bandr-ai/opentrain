"""The GPU images pin transformers 5 and trl 1.19: an argument they dropped fails every run on the GPU only,
minutes in, after the image built. These checks read the code, so they run without those packages."""

from __future__ import annotations

import ast
from pathlib import Path

import opentrain

SRC = Path(opentrain.__file__).parent
DROPPED = {  # removed in transformers 5 / trl 1.x, with what replaced them
    "warmup_ratio": "warmup_steps (a float under 1 is a ratio)",
    "evaluation_strategy": "eval_strategy",
    "max_seq_length": "max_length",
    "tokenizer": "processing_class",
    "overwrite_output_dir": "nothing (it was removed)",
}
CALLS = {"SFTConfig", "GRPOConfig", "DPOConfig", "TrainingArguments", "SFTTrainer", "GRPOTrainer", "DPOTrainer"}


def test_no_trainer_call_passes_an_argument_the_pinned_libraries_dropped():
    bad = []
    for p in (SRC / "recipes").rglob("*.py"):
        for node in ast.walk(ast.parse(p.read_text())):
            if isinstance(node, ast.Call):
                f = node.func
                name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
                if name in CALLS:
                    bad += [f"{p.relative_to(SRC)}:{node.lineno} {name}({k.arg}=): use {DROPPED[k.arg]}"
                            for k in node.keywords if k.arg in DROPPED]
    assert not bad, "\n".join(bad)
