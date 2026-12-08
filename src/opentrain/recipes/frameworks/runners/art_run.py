"""ART on the GPU (openpipe-art 0.5.24, ``LocalBackend``): each step samples ``samples`` answers for
``prompts_per_step`` prompts through ART's own vLLM server, scores them with the dataset's grader and
trains the groups with ``backend.train``. The adapter is the last step's checkpoint. See ``frameworks/art.py``."""

from __future__ import annotations

import asyncio
import random
import shutil
from typing import Any

import common

ART_PATH = "/tmp/art"


def tokens_of(choice: Any) -> int:
    lp = getattr(choice, "logprobs", None)
    content = getattr(lp, "content", None) if lp is not None else None
    if content:
        return len(content)
    return len(getattr(getattr(choice, "message", None), "content", "") or "") // 4


async def train(spec: dict[str, Any], rows: list[dict[str, Any]], out: str) -> None:
    import art
    from art.local import LocalBackend
    from art.utils.output_dirs import get_model_dir, get_step_checkpoint_dir

    s = common.settings(spec)
    if spec["method"] != "rl":
        raise ValueError(f"ART here runs rl, not {spec['method']}")
    score = common.reward(spec)
    items = common.prompts(rows)
    steps, per_step, k = int(s["steps"]), int(s["prompts_per_step"]), int(s["samples"])
    rng = random.Random(int((spec.get("extra") or {}).get("seed", 0)))

    backend = LocalBackend(path=ART_PATH)
    model = art.TrainableModel(name=spec.get("name") or "opentrain", run_name=spec.get("name") or "opentrain",
                               project="opentrain", base_model=spec["base_model"])
    await model.register(backend)
    client = model.openai_client()
    common.log(f"ART LocalBackend up: {spec['base_model']}")

    async def group(x: dict[str, Any]):
        resp = await client.chat.completions.create(
            model=model.get_inference_name(), messages=x["prompt"], n=k, logprobs=True,
            max_tokens=int(s["max_new_tokens"]), temperature=float(s["temperature"]))
        trajs = [art.Trajectory(messages_and_choices=[*x["prompt"], ch],
                                reward=score(x["text"], ch.message.content or "", x["reference"], tokens_of(ch)))
                 for ch in resp.choices]
        return art.TrajectoryGroup(trajs)

    pool: list[dict[str, Any]] = []
    stopped = False
    done = 0
    for step in range(steps):
        if common.stop_requested():
            stopped = True
            common.log("asked to stop early: keeping the last step's adapter")
            break
        if len(pool) < per_step:
            pool += rng.sample(items, len(items))
        batch, pool = pool[:per_step], pool[per_step:]
        groups = await asyncio.gather(*(group(x) for x in batch))
        rewards = [t.reward for g in groups for t in g.trajectories]
        result = await backend.train(model, groups, learning_rate=float(spec["learning_rate"]))
        metrics = getattr(result, "metrics", None) or {}
        done = step + 1
        common.step(done, steps, metrics.get("loss"), reward=sum(rewards) / max(1, len(rewards)))
    if not done:
        raise RuntimeError("stopped before the first step: no adapter to keep")
    last = await model.get_step()
    ckpt = get_step_checkpoint_dir(get_model_dir(model, ART_PATH), last)
    shutil.copytree(ckpt, out, dirs_exist_ok=True)
    common.finish(out, method="rl", steps=done, art_step=last, stopped_early=stopped)


def run(spec: dict[str, Any], rows: list[dict[str, Any]], out: str) -> None:
    asyncio.run(train(spec, rows, out))


if __name__ == "__main__":
    common.main(run)
