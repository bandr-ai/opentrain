"""Score a model on the held-out hard tasks: python score.py <label> <adapter job id or 'base'> [k]"""
import sys, time, json
from pathlib import Path
from opentrain.data.tasks import Store
from opentrain.evals.sample import sample_harbor
from opentrain.recipes.backends import modal_backend
from opentrain.recipes.backends.harbor_rl import graded, reward
st=Path.home()/".opentrain/projects/coding-model-test-f07dacaa"
S="/private/tmp/claude-501/s/012180876707/scratchpad"
label, adapter = sys.argv[1], sys.argv[2]; k=int(sys.argv[3]) if len(sys.argv)>3 else 4
ids=open(S+"/hard_eval.txt").read().strip().split(",")
base="Qwen/Qwen3.5-4B"; gpu=modal_backend.serve_gpu(base,None)
try: ep=modal_backend.endpoint(base, adapter=None if adapter=="base" else adapter, gpu=gpu)
except modal_backend.ServerStopped:
    modal_backend.serving_start(base,gpu); ep=modal_backend.endpoint(base, adapter=None if adapter=="base" else adapter, gpu=gpu)
modal_backend.wait_ready(ep)
store=Store(st); t=time.time()
atts=sample_harbor([store.get(i) for i in ids],ep,k,st,where="modal",name=f"score-{label}",concurrent=48,base_model=base)
g=[a for a in atts if graded(a)]; r=[reward(a) for a in g]
per={}
for a in g: per.setdefault(a.task_id,[]).append(reward(a))
solved=sum(1 for v in per.values() if max(v)>0)
out={"label":label,"adapter":adapter,"pass_rate":round(sum(r)/max(1,len(r)),3),"passed":int(sum(r)),"graded":len(r),
     "attempts":len(atts),"tasks_solved_at_least_once":solved,"tasks":len(per),"minutes":round((time.time()-t)/60,1)}
print(json.dumps(out)); open(S+f"/score_{label}.json","w").write(json.dumps({**out,"per_task":per}))
