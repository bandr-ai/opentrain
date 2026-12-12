"""Recipe A: SFT on the base's own passing attempts (RL step 0 of the hard run), on Modal."""
import json, sys, time
from pathlib import Path
from opentrain.evals.sample import load_attempts
from opentrain.kernel.plugs import TrainSpec
from opentrain.recipes.backends import modal_backend
from opentrain.recipes.backends.harbor_rl import transcript
from opentrain.recipes.scaffolds import get
st=Path.home()/".opentrain/projects/coding-model-test-f07dacaa"
S="/private/tmp/claude-501/s/012180876707/scratchpad"
train=set(open(S+"/hard_train.txt").read().strip().split(","))
since=float(sys.argv[1])
atts=[a for a in load_attempts(st, sorted(train)) if a.model.startswith("rl-step0") and (a.created or 0)>=since and a.passed and not a.error]
best={}
for a in atts:  # at most 2 passes per task, shortest first
    best.setdefault(a.task_id,[]).append(a)
rows=[]
for tid,v in best.items():
    for a in sorted(v,key=lambda x:len(x.messages or []))[:2]:
        m=transcript(a)
        if m: rows.append({"messages":m,"tools":get("pi").tools})
print("passes",len(atts),"tasks",len(best),"rows",len(rows),flush=True)
data=st/"tmp"/"recipe_a.jsonl"; data.write_text("".join(json.dumps(r)+"\n" for r in rows))
b=modal_backend.ModalBackend(st)
jid=b.launch(TrainSpec(base_model="Qwen/Qwen3.5-4B",data=data,method="sft",lora_rank=32,epochs=2,learning_rate=1e-4,
                       batch_size=8,max_tokens=8192,name="recipe-a",extra={"own_loop":True}))
while b.store.load(jid)["state"] not in ("succeeded","failed","cancelled"): time.sleep(10)
j=b.store.load(jid); print(json.dumps({"job":jid,"state":j["state"],"cost":j.get("cost_usd"),"error":j.get("error")}))
