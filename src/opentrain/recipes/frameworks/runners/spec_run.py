"""A researched framework on the GPU (``frameworks/specs.py``): any training command, run the way OpenTrain runs
every framework.

``python spec_run.py spec.json rows.jsonl <adapter dir>``, with the researched spec at ``OT_FRAMEWORK_SPEC``
(``/root/framework.json`` where the execution backend ships it; Modal today). Nothing here is tied to a provider:
it needs a shell, the spec's packages and GPUs, and writes only to its work folder and the adapter folder. SFT, RL
(scored by ``opentrain_reward.py``, the dataset's grader) and OPD (from a teacher), a PEFT adapter as the output.
It writes the training set in the format the spec names, writes the spec's files, runs its setup lines and then its
command with the placeholders filled in (paths and numbers quoted for the shell), turns the framework's own log
into OpenTrain step events (loss and step counts, whatever the framework prints them like), and copies the PEFT
adapter the framework left under its output folder into OpenTrain's adapter folder. Stop-early asks the command to
end (SIGINT, as Ctrl-C would), so a framework that saves on interrupt keeps its adapter."""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import common

FRAMEWORK = Path(os.environ.get("OT_FRAMEWORK_SPEC", "/root/framework.json"))
WORK = Path(os.environ.get("OT_FRAMEWORK_WORK", "/tmp/ot/framework"))
LOSS = re.compile(r"""['"]?\b(?:train_)?loss['"]?\s*[:=]\s*([0-9]+(?:\.[0-9]+)?(?:e-?\d+)?)""", re.I)
STEP = re.compile(r"""\b(\d+)\s*/\s*(\d+)\b""")
REWARD = re.compile(r"""['"]?\b(?:train_|rewards/\w+/)?reward(?:_mean|/mean)?['"]?\s*[:=]\s*(-?[0-9]+(?:\.[0-9]+)?(?:e-?\d+)?)""", re.I)


def data_rows(rows: list[dict[str, Any]], fmt: str) -> list[dict[str, Any]]:
    """The training set in the spec's format: chat messages with tool calls kept, or prompt-completion pairs."""
    out = []
    for r in rows:
        msgs = common.hf_chat(r.get("messages") or [*(r.get("prompt") or []), *(r.get("completion") or [])])
        if not msgs or msgs[-1]["role"] != "assistant":
            continue
        tools = r.get("tools")
        if isinstance(tools, str):
            tools = json.loads(tools)
        # the run's thinking switch, as the host stamped it (``modal_backend.template_rows``): TRL-style trainers
        # render each example with it, so without it the template's own default (often thinking on) is trained
        kw = {"chat_template_kwargs": dict(r["chat_template_kwargs"])} if r.get("chat_template_kwargs") else {}
        if fmt == "prompt_completion":
            out.append({"prompt": msgs[:-1], "completion": msgs[-1:], **kw})
        else:
            out.append({"messages": msgs, **({"tools": tools} if tools else {}), **kw})
    if not out:
        raise ValueError("no training examples ending with the assistant's answer")
    return out


HERE = Path(__file__).resolve().parent


def prompt_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """RL and OPD's prompts: ``{prompt: chat messages, reference: the answer}``, one a line."""
    return [{"prompt": x["prompt"], "reference": x["reference"]} for x in common.prompts(rows)]


def values(spec: dict[str, Any], fw: dict[str, Any], work: Path) -> dict[str, str]:
    extra = spec.get("extra") or {}
    v = {"model": spec["base_model"], "data": str(work / "train.jsonl"), "out": str(work / "out"),
         "workdir": str(work), "epochs": spec.get("epochs"), "lr": spec.get("learning_rate"),
         "lora_rank": spec.get("lora_rank"), "batch_size": spec.get("batch_size"),
         "max_tokens": spec.get("max_tokens"), "gpus": int(extra.get("gpus") or fw.get("gpus") or 1),
         "seed": int(extra.get("seed", 0)), "reward": str(HERE / "opentrain_reward.py"), "reward_dir": str(HERE)}
    if (spec.get("method") or "sft") != "sft":
        s = common.settings(spec)
        v.update({k: s.get(k) for k in ("steps", "samples", "prompts_per_step", "max_new_tokens", "temperature")})
        v["teacher"] = s.get("teacher") or extra.get("teacher")
    for name in fw.get("applies") or []:
        if name in extra:
            v[f"setting.{name}"] = extra[name]
    return {k: ("" if x is None else str(x)) for k, x in v.items()}


def fill(text: str, vals: dict[str, str], quote: bool) -> str:
    def one(m: re.Match) -> str:
        key = m.group(1)
        if key not in vals:
            raise ValueError(f"{{{key}}} has no value for this run (a setting the recipe did not give?)")
        return shlex.quote(vals[key]) if quote else vals[key]

    return re.sub(r"\{([^{}\s]+)\}", one, text)


def adapter_dir(out: Path, pattern: str) -> Path:
    found = sorted(out.glob(pattern), key=lambda p: p.stat().st_mtime)
    if not found:
        raise RuntimeError(f"the command finished without a PEFT adapter (no {pattern} under {out}); the spec must "
                           "train LoRA and save the adapter under {out}")
    return found[-1].parent


def run(spec: dict[str, Any], rows: list[dict[str, Any]], out: str) -> None:
    fw = json.loads(FRAMEWORK.read_text())
    work = WORK
    (work / "out").mkdir(parents=True, exist_ok=True)
    method = spec.get("method") or "sft"
    data = data_rows(rows, fw.get("data_format") or "messages") if method == "sft" else prompt_rows(rows)
    (work / "train.jsonl").write_text("\n".join(json.dumps(r) for r in data))
    (work / "spec.json").write_text(json.dumps(spec))  # what opentrain_reward.py scores with
    vals = values(spec, fw, work)
    if method == "opd" and not vals.get("teacher"):
        raise ValueError("OPD needs a teacher model (extra.teacher) that shares the student's tokenizer")
    for name, text in (fw.get("files") or {}).items():
        (work / name).write_text(fill(text, vals, quote=False))
    common.log(f"{fw['name']}: {method}, {len(data)} "
               f"{'examples as ' + (fw.get('data_format') or 'messages') if method == 'sft' else 'prompts'}; "
               f"{fw.get('gpus', 1)} x {fw.get('gpu')}")
    script = "set -euo pipefail\n" + "\n".join(fill(x, vals, quote=True) for x in fw.get("setup") or []) + "\n" + \
        fill(fw["command"], vals, quote=True)
    env = {**os.environ, "OT_REWARD_SPEC": str(work / "spec.json"),
           "PYTHONPATH": os.pathsep.join(x for x in (str(HERE), os.environ.get("PYTHONPATH", "")) if x)}
    proc = subprocess.Popen(["bash", "-lc", script], cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1, start_new_session=True, env=env)
    stopped = [False]

    def watch() -> None:
        while proc.poll() is None:
            if common.stop_requested() and not stopped[0]:
                stopped[0] = True
                common.log("asked to stop early: interrupting the command so it saves")
                os.killpg(proc.pid, signal.SIGINT)
            time.sleep(5)

    threading.Thread(target=watch, daemon=True).start()
    n, total, last = 0, 0, ""
    for line in proc.stdout:
        line = line.rstrip("\n")
        print(line, flush=True)  # the framework's own output, passed on
        last = line or last
        if m := LOSS.search(line):
            if s := STEP.search(line):
                n, total = int(s.group(1)), int(s.group(2))
            else:
                n += 1
            extra = {"reward": float(r.group(1))} if (r := REWARD.search(line)) else {}
            common.step(n, total, float(m.group(1)), **extra)
    code = proc.wait()
    if code and not stopped[0]:
        raise RuntimeError(f"the command exited with {code}: {last[:300]}")
    src = adapter_dir(work / "out", fw.get("adapter_glob") or "**/adapter_config.json")
    Path(out).mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        (shutil.copytree if f.is_dir() else shutil.copy2)(f, Path(out) / f.name)
    common.finish(out, method=spec.get("method"), steps=n, stopped_early=stopped[0], framework=fw["name"])


if __name__ == "__main__":
    common.main(run)
