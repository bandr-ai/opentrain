"""A tiny RL run on Tinker's free model: Countdown, 5 steps x 4 puzzles x 4 samples. Free (Inkling 2 Mini
free tier: $0 per token, rate-limited, 64K context).

    uv run --extra tinker python smoke/tinker-countdown/run.py --dry-run   # estimate only
    uv run --extra tinker python smoke/tinker-countdown/run.py             # launch and follow
"""
import json
import os
import sys
import time
from pathlib import Path

from opentrain.backends.tinker import TinkerBackend
from opentrain.plugs import TrainSpec

HERE = Path(__file__).parent
MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"

if not os.environ.get("TINKER_API_KEY"):
    from opentrain.core import credentials

    os.environ["TINKER_API_KEY"] = (credentials.get("tinker") or {}).get("key", "")

spec = TrainSpec(
    base_model=MODEL, data=HERE / "countdown.jsonl", method="rl", name="countdown-free", learning_rate=4e-5,
    extra={"steps": 5, "prompts_per_step": 4, "samples": 4, "max_new_tokens": 1024, "temperature": 1.0,
           "grader": {"type": "python", "source": (HERE / "reward.py").read_text()}})
be = TinkerBackend(HERE / ".opentrain")
ok, why = be.available()
print(f"tinker: {why}")
usd = be.estimate(spec)
print(f"{MODEL}  rl  5 steps x 4 puzzles x 4 samples  estimate ${usd:.4f}")
if not ok or usd > 0 or "--dry-run" in sys.argv:
    sys.exit(0 if ok and usd == 0 else 1)

jid = be.launch(spec)
print(f"job {jid}  log {be.store.log_path(jid)}")
last = None
while True:
    st = be.status(jid)
    line = (st.state, st.detail, st.loss, st.reward)
    if line != last:
        print(f"  {time.strftime('%H:%M:%S')}  {st.state}  {st.detail}  loss={st.loss}  reward={st.reward}  ${st.cost_usd}")
        last = line
    if st.state in ("succeeded", "failed", "cancelled"):
        print(st.state, st.checkpoint or "")
        break
    time.sleep(10)
