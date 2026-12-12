import sys, time, json
from pathlib import Path
from collections import Counter
from opentrain.data.tasks import Store
from opentrain.evals.sample import sample_harbor
from opentrain.recipes.backends import modal_backend
st=Path.home()/".opentrain/projects/coding-model-test-f07dacaa"
ids=open(sys.argv[1]).read().strip().split(",")
base="Qwen/Qwen3.5-4B"; gpu=modal_backend.serve_gpu(base,None)
try:
    ep=modal_backend.endpoint(base,gpu=gpu)
except modal_backend.ServerStopped:
    modal_backend.serving_start(base,gpu); ep=modal_backend.endpoint(base,gpu=gpu)
modal_backend.wait_ready(ep)
store=Store(st)
atts=sample_harbor([store.get(i) for i in ids],ep,4,st,where="docker",name="base-sample:Qwen/Qwen3.5-4B",concurrent=int(sys.argv[2]),base_model=base)
by={}
for a in atts:
    if a.passed is not None and not a.error: by.setdefault(a.task_id,[]).append(bool(a.passed))
c=Counter("always" if all(v) else "never" if not any(v) else "sometimes" for v in by.values())
print(time.strftime("%H:%M:%S"),"base sample done:",dict(c),"graded",sum(len(v) for v in by.values()),"of",len(atts),flush=True)
print(json.dumps({k:sum(v) for k,v in by.items()}))
