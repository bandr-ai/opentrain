"""The SkyRL environment for OpenTrain's prompts: one turn, scored by the dataset's grader (the same reward
every other loop uses). It runs inside SkyRL's Ray workers, which import it by name (``skyrl_env:Env``,
``/root`` on ``PYTHONPATH``); the job spec it needs is the file ``OT_SPEC`` names."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from skyrl_gym.envs.base_text_env import BaseTextEnv, BaseTextEnvStepOutput

_SCORE = []


def scorer():
    if not _SCORE:
        import common

        _SCORE.append(common.reward(json.loads(Path(os.environ["OT_SPEC"]).read_text())))
    return _SCORE[0]


class Env(BaseTextEnv):
    def __init__(self, env_config: Any = None, extras: dict[str, Any] | None = None):
        super().__init__()
        extras = extras or {}
        self.reference = str((extras.get("reward_spec") or {}).get("ground_truth") or "")
        self.text = str((extras.get("extra_info") or {}).get("text") or "")

    def step(self, action: str) -> BaseTextEnvStepOutput:
        reward = scorer()(self.text, action, self.reference, len(action) // 4)
        return BaseTextEnvStepOutput(observations=[], reward=reward, done=True, metadata={})
