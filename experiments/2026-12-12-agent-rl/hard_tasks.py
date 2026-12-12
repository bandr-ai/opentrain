import time
from pathlib import Path
from opentrain.data import synth
from opentrain.data.eval_pick import sealed_files
from opentrain.data.tasks import Store
synth.PAIR_SHARE = 1.0   # two bugs in one file, each caught by the tests
synth.ERROR_SHARE = 0.0  # name the failing tests only, no failure output
st = Path.home()/".opentrain/projects/coding-model-test-f07dacaa"
repo = Path.home()/"faa-work/repo"
before = set(Store(st).ids())
r = synth.generate(repo, st/"tmp"/"generated", limit=60, levels=(1,), minutes=25, seed=7,
                   exclude_files=sealed_files(st, str(repo)), state=st, store=Store(st),
                   say=lambda l: print(time.strftime("%H:%M:%S"), l, flush=True))
new = sorted(set(Store(st).ids()) - before)
print("HARD", len(new), r["dropped"], flush=True)
open("/private/tmp/claude-501/s/012180876707/scratchpad/hard_ids.txt","w").write(",".join(new))
