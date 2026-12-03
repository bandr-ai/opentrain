"""SkyRL on the GPU(s) (skyrl-train 0.3.1): the prompts become a JSONL dataset for ``skyrl_env:Env``, the
config is SkyRL's own ``ppo_base_config`` with OpenTrain's settings as overrides, ``BasePPOExp`` runs it in
Ray with a tracker that reports each step to OpenTrain, and the adapter is the final checkpoint's
``policy/lora_adapter``. See ``frameworks/skyrl.py``."""

from __future__ import annotations

import glob
import json
import math
import os
import shutil
from pathlib import Path
from typing import Any

import common

WORK = Path("/tmp/skyrl")


def dataset(items: list[dict[str, Any]], path: Path) -> None:
    path.write_text("\n".join(json.dumps({"prompt": x["prompt"], "env_class": "opentrain",
                                          "reward_spec": {"method": "rule", "ground_truth": x["reference"]},
                                          "extra_info": {"text": x["text"]}}) for x in items) + "\n")


def overrides(spec: dict[str, Any], s: dict[str, Any], n_items: int, data: Path) -> list[str]:
    extra = spec.get("extra") or {}
    gpus = int(extra.get("gpus") or 1)
    per_step, rank = int(s["prompts_per_step"]), int(spec["lora_rank"])
    targets = common.lora_targets(spec)
    targets = targets if isinstance(targets, str) else "[" + ",".join(targets) + "]"
    epochs = max(1, math.ceil(int(s["steps"]) * per_step / max(1, n_items)))
    return [
        f"data.train_data=['{data}']", "data.val_data=[]",
        f"trainer.policy.model.path={spec['base_model']}",
        f"trainer.policy.model.lora.rank={rank}", f"trainer.policy.model.lora.alpha={2 * rank}",
        f"trainer.policy.model.lora.target_modules={targets}",
        f"trainer.policy.optimizer_config.lr={float(spec['learning_rate'])}",
        "trainer.strategy=fsdp2", "trainer.placement.colocate_all=true",
        f"trainer.placement.policy_num_gpus_per_node={gpus}", f"trainer.placement.ref_num_gpus_per_node={gpus}",
        "trainer.algorithm.advantage_estimator=grpo", "trainer.algorithm.use_kl_loss=false",
        f"trainer.epochs={epochs}", f"trainer.train_batch_size={per_step}",
        f"trainer.policy_mini_batch_size={per_step}", "trainer.micro_train_batch_size_per_gpu=1",
        "trainer.micro_forward_batch_size_per_gpu=1", "trainer.eval_interval=-1", "trainer.eval_before_train=false",
        f"trainer.ckpt_path={WORK / 'ckpt'}", "trainer.ckpt_interval=1000000",  # only the final checkpoint
        f"trainer.export_path={WORK / 'export'}", "trainer.hf_save_interval=-1", "trainer.resume_mode=none",
        "trainer.logger=console", "trainer.project_name=opentrain", f"trainer.run_name={spec.get('name') or 'opentrain'}",
        f"trainer.seed={int(extra.get('seed', 0))}",
        f"generator.n_samples_per_prompt={int(s['samples'])}", f"generator.num_inference_engines={gpus}",
        "generator.inference_engine_tensor_parallel_size=1", "generator.backend=vllm",
        f"generator.sampling_params.max_generate_length={int(s['max_new_tokens'])}",
        f"generator.sampling_params.temperature={float(s['temperature'])}",
        "environment.env_class=opentrain",
    ]


class Reporter:
    """SkyRL's tracker interface (``log(data, step)``): each training step as an OpenTrain step event."""

    def __init__(self, total: int):
        self.total = total

    def log(self, data: dict[str, Any], step: int, commit: bool = False) -> None:
        loss = next((v for k, v in data.items() if k.startswith("policy/") and k.endswith("loss")), None)
        if loss is None:
            return
        common.step(step, self.total, loss, reward=data.get("reward/avg_raw_reward"))

    def finish(self) -> None:
        pass


def latest_adapter() -> str:
    found = sorted(glob.glob(str(WORK / "ckpt" / "global_step_*" / "policy" / "lora_adapter")),
                   key=lambda p: int(p.split("global_step_")[1].split("/")[0]))
    if not found:
        raise RuntimeError(f"SkyRL left no LoRA adapter under {WORK / 'ckpt'}")
    return found[-1]


def run(spec: dict[str, Any], rows: list[dict[str, Any]], out: str) -> None:
    if spec["method"] != "rl":
        raise ValueError(f"SkyRL here runs rl, not {spec['method']}")
    s = common.settings(spec)
    common.reward(spec)  # refuse a grader the GPU cannot run before Ray starts
    items = common.prompts(rows)
    WORK.mkdir(parents=True, exist_ok=True)
    data = WORK / "train.jsonl"
    dataset(items, data)
    os.environ["OT_SPEC"] = str(WORK / "spec.json")
    (WORK / "spec.json").write_text(json.dumps(spec))

    import ray
    from hydra import compose, initialize_config_dir
    from skyrl_train.entrypoints.main_base import BasePPOExp, config_dir
    from skyrl_train.utils import validate_cfg
    from skyrl_train.utils.utils import initialize_ray

    with initialize_config_dir(config_dir=config_dir, version_base=None):
        cfg = compose(config_name="ppo_base_config", overrides=overrides(spec, s, len(items), data))
    validate_cfg(cfg)
    initialize_ray(cfg)
    total = int(cfg.trainer.epochs) * max(1, len(items) // int(s["prompts_per_step"]))

    @ray.remote(num_cpus=1)
    def entry(cfg):
        from skyrl_gym.envs import register

        register(id="opentrain", entry_point="skyrl_env:Env")

        class Exp(BasePPOExp):
            def get_tracker(self):
                return Reporter(total)

        Exp(cfg).run()

    common.log(f"SkyRL GRPO: {len(items)} prompts, {cfg.trainer.epochs} epoch(s), ~{total} steps")
    ray.get(entry.remote(cfg))
    shutil.copytree(latest_adapter(), out, dirs_exist_ok=True)
    common.finish(out, method="rl", steps=total)


if __name__ == "__main__":
    common.main(run)
