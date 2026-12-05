"""Test the trained Countdown model against the untrained base on 16 new puzzles (seed 1, never trained on),
4 answers each, same settings as training. Free on the :free model. Writes compare.json.

    uv run --extra tinker python smoke/tinker-countdown/try.py tinker://.../sampler_weights/<job>
"""
import json
import os
import random
import sys
from pathlib import Path

import tinker

from opentrain.backends.tinker_worker import Prompter
from opentrain.graders import load_reward
from opentrain.plugs import TrainSpec

HERE = Path(__file__).parent
MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
sys.path.insert(0, str(HERE))
from make_data import SYSTEM, puzzle  # noqa: E402

if not os.environ.get("TINKER_API_KEY"):
    from opentrain.core import credentials

    os.environ["TINKER_API_KEY"] = (credentials.get("tinker") or {}).get("key", "")

trained = sys.argv[1]
reward = load_reward((HERE / "reward.py").read_text())
rng = random.Random(1)
tests = [puzzle(rng) for _ in range(16)]
prompter = Prompter(MODEL, None, TrainSpec(base_model=MODEL, data=HERE), print)
params = tinker.SamplingParams(max_tokens=1024, temperature=1.0, stop=prompter.stop())
service = tinker.ServiceClient()
clients = {"base": service.create_sampling_client(base_model=MODEL),
           "trained": service.create_sampling_client(model_path=trained)}
out = {"trained": trained, "puzzles": []}
futures = {}
for i, (nums, target, _) in enumerate(tests):
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Numbers: {', '.join(map(str, nums))}\nTarget: {target}"}]
    p = tinker.ModelInput.from_ints(prompter.prompt(msgs))
    for name, c in clients.items():
        futures[(i, name)] = c.sample(prompt=p, num_samples=4, sampling_params=params)
score = {"base": 0, "trained": 0}
for i, (nums, target, _) in enumerate(tests):
    row = {"numbers": nums, "target": target}
    ref = f"{target}|{','.join(map(str, nums))}"
    for name in clients:
        answers = [prompter.decode(list(s.tokens)) for s in futures[(i, name)].result().sequences]
        graded = [(reward("", a, ref), a) for a in answers]
        row[name] = [{"score": s, "why": why, "answer": a[-300:]} for (s, why), a in graded]
        score[name] += sum(s for (s, _), _ in graded)
    out["puzzles"].append(row)
    print(f"{nums} -> {target}:  base {sum(x['score'] for x in row['base']):.0f}/4  "
          f"trained {sum(x['score'] for x in row['trained']):.0f}/4")
out["accuracy"] = {k: v / (4 * len(tests)) for k, v in score.items()}
print("accuracy", out["accuracy"])
(HERE / "compare.json").write_text(json.dumps(out, indent=1))
