import { useState } from "react";
import { NewDataset } from "./Data";
import { api } from "../api";
import type { Attempt, Job, ModelCard } from "../api";
import { useResource } from "../useResource";
import { money, pct, toastError } from "../ui";


export function Splits() {
  const [adding, setAdding] = useState(false);
  const [name, setName] = useState("");
  const coding = useResource<{built: {training:number; heldout:number}}>("/api/data");
  const datasets = useResource<{name:string; counts:{train:number; heldout:number}}[]>("/api/dataset");
  const rows = (datasets.data ?? []).map(d => ({name:d.name, train:d.counts.train, test:d.counts.heldout, link:"#/grid/"+encodeURIComponent(d.name), coding:false}));
  const built = coding.data?.built;
  if (built) rows.unshift({name:"Coding tasks", train:built.training, test:built.heldout, link:"#/tasks", coding:true});
  const active = rows.find(r => !r.coding && r.name === name);
  return <>
    {(coding.error || datasets.error) && <div role="alert">Some datasets could not load. <button className="rv-btn" onClick={() => { coding.reload(); datasets.reload(); }}>Retry</button></div>}
    <div className="ws-line">
      <span className="rv-muted">Training rows teach the model. Sealed rows measure its progress.</span>
      <button className="btn primary" onClick={() => setAdding(true)}>+ Import dataset</button>
    </div>
    {adding && <NewDataset allowAgent={false} onClose={() => setAdding(false)} onCreated={next => {
      setAdding(false);
      setName(next);
      datasets.reload();
    }} />}
    <div className="dataset-cards">
      {rows.map(r => {
        const total = r.train + r.test;
        const content = <>
          <span className="ws-line"><strong>{r.name}</strong><small>{total.toLocaleString()} {r.coding ? "tasks" : "rows"}</small></span>
          <span className="ws-bar"><i style={{width:(total ? 100*r.train/total : 0)+"%"}}/></span>
          <span className="ws-line"><span>{r.train} training</span><span>{r.test} sealed</span></span>
          <b>{r.coding ? "Review tasks →" : r.name === name ? "Hide rows ↑" : "Browse rows ↓"}</b>
        </>;
        return r.coding ? <a key={r.link} href={r.link}>{content}</a> :
          <button key={r.link} aria-expanded={r.name === name} onClick={() => setName(r.name === name ? "" : r.name)}>{content}</button>;
      })}
    </div>
    {!datasets.data && !datasets.error && <p>Loading datasets…</p>}
    {datasets.data?.length === 0 && <section className="ws-panel"><h2>No imported datasets yet</h2>
      <p>Upload a file or import a dataset from Hugging Face to browse its training rows here.</p>
      <div className="ws-line"><a href="#/traces/sessions">Review coding traces →</a></div>
    </section>}
    {active && <section className="ws-panel"><TrainingRows key={name} name={name} refresh={datasets.reload} /></section>}
  </>;
}

export function BeforeAfter({base,attempt:a}:{base:NonNullable<ModelCard["base"]>;attempt:Attempt}) {
  const shared = a.baseline_comparison;
  if (!shared?.tasks) return <p className="rv-muted">No tasks graded for both {base.name} and {a.name} yet.</p>;
  const change = 100*(shared.after-shared.before)/shared.tasks;
  const scores = [{name:base.name, passed:shared.before}, {name:a.name, passed:shared.after}];
  return <section className="ws-panel">
    <div className="ws-line"><h2>Before and after</h2><a href="#/experiments">Compare runs →</a></div>
    {scores.map((r,i) => <div className="ws-score" key={r.name}>
      <span>{i ? r.name : "Baseline · "+r.name}</span>
      <span className="ws-bar"><i style={{width:(100*r.passed/shared.tasks)+"%"}}/></span>
      <b>{pct(r.passed/shared.tasks)}</b><span>{r.passed} / {shared.tasks}</span>
    </div>)}
    <p className="rv-muted"><strong>{change > 0 ? "+" : ""}{+change.toFixed(1)} pp</strong>
      {" · "}{shared.fixed} fixed · {shared.regressed} regressed · {shared.tasks-shared.after-shared.regressed} still failing
      {" · "}{shared.tasks} tasks graded on both versions</p>
  </section>;
}

type Run = Job & {task_pool_hash?:string; run_id?:string; eval_hash?:string; split?:string; settings:Record<string,number|string>; metrics:Record<string,number>; method?:string; data_hash?:string};
type Version = {version:string; run_id?:string; base_model:string; dataset?:string; recipe_hash?:string;
  decision:string; trained_on:{data_hash?:string; method?:string; data_used?:{recipe?:string}}};

function record(r:Run,v?:Version) {
  const fields: Record<string,string|number|undefined> = {
    "Job":r.id, "Started":r.time?.created ? new Date(r.time.created*1000).toLocaleString() : undefined,
    "Status":r.state, "Type":r.kind, "Model":r.model || v?.base_model, "Version":r.version,
    "Run ID":r.run_id || v?.run_id, "Split":r.split, "Evaluation hash":r.eval_hash, "Dataset":r.dataset || v?.dataset,
    "Task pool hash":r.task_pool_hash, "Training data hash":r.data_hash || v?.trained_on.data_hash,
    "Recipe":v?.trained_on.data_used?.recipe, "Recipe hash":v?.recipe_hash,
    "Method":r.method || r.settings.method || v?.trained_on.method, "Provider":r.provider,
    "Cost":r.cost_usd == null ? undefined : money(r.cost_usd)+(r.cost_source==="estimate" ? " estimated" : ""),
    "Loss":r.loss ?? undefined, "Reward":r.reward ?? undefined, "Version decision":v?.decision,
  };
  for (const [k,val] of Object.entries({...r.settings,...r.metrics})) {
    if (k !== "method") fields[k.replaceAll("_"," ")] = val;
  }
  return fields;
}

export function Experiments() {
  const history = useResource<Run[]>("/api/experiments",{events:e=>e.type==="job.updated",poll:30000});
  const versions = useResource<{versions:Version[]}>("/api/versions",{events:e=>e.type==="job.updated"});
  const [ids,setIds] = useState<string[]>([]);
  const runs = history.data ?? [];
  const selected = ids.flatMap(id => runs.filter(r=>r.id===id));
  const records = selected.map(r=>record(r,versions.data?.versions.find(v=>v.version===r.version)));
  const keys = [...new Set(records.flatMap(r=>Object.keys(r)))];
  const pair = records.length===2;
  const mismatch = pair && ["Dataset","Task pool hash","Training data hash","Evaluation hash","Split","Type"].some(k=>records[0][k]!==records[1][k]);
  return <div className="rv-page"><div className="rv-wrap">
    <header className="rv-head"><span className="ws-kicker">Run history</span><h1>Experiments</h1>
      <p>Select a run to inspect its settings or two to compare them side by side.</p></header>
    {history.error && <button className="rv-btn" onClick={history.reload}>Retry loading runs</button>}
    {versions.error && <p>Version details unavailable.</p>}
    {!history.data && !history.error && <p>Loading runs…</p>}
    {history.data && !runs.length && <p className="ws-panel">No training, evaluation or sampling runs yet. <a href="#/">Start a model →</a></p>}
    {!!runs.length && <section className="ws-panel">
      <div className="ws-line"><h2>{runs.length} runs</h2><button className="rv-btn" disabled={!ids.length} onClick={()=>setIds([])}>Clear selection</button></div>
      <div className="ws-history">{runs.map(r=><label key={r.id} className="ws-run">
        <input type="checkbox" checked={ids.includes(r.id)} disabled={pair && !ids.includes(r.id)}
          onChange={e=>setIds(e.target.checked ? [...ids,r.id] : ids.filter(id=>id!==r.id))}/>
        <span><b>{r.title || r.id}</b><small>{r.kind} · {r.time?.created ? new Date(r.time.created*1000).toLocaleDateString() : ""} · {r.version || r.model || r.id}</small></span>
        <span>{r.state}</span><span>{r.cost_usd == null ? "—" : (r.cost_source==="estimate"?"~":"")+money(r.cost_usd)}</span>
      </label>)}</div>
    </section>}
    {!!records.length && <section className="ws-panel">
      <div className="ws-line"><h2>{pair ? "Run comparison" : "Run details"}</h2>
        <a download="opentrain-runs.json" href={"data:application/json;charset=utf-8,"+encodeURIComponent(JSON.stringify(selected.map((run,i)=>({run,fields:records[i]})),null,2))}>Export JSON ↓</a></div>
      <p className="rv-muted">{mismatch ? "Run types or data differ. Compare results with care. " : ""}A dash means the value was not recorded.</p>
      <table className="ws-table"><thead><tr><th>Field</th>{selected.map((r,i)=><th key={r.id}><a href={"#/jobs/"+encodeURIComponent(r.id)}>Run {i ? "B" : "A"} ↗</a></th>)}</tr></thead>
        <tbody>{keys.map(k=><tr key={k} className={pair && records[0][k]!==records[1][k] ? "diff" : ""}>
          <th>{k}</th>{records.map((r,i)=><td key={i}>{r[k] ?? "—"}</td>)}</tr>)}</tbody>
      </table>
    </section>}
  </div></div>;
}

type Sample = {id:string; messages:{role:string; content:string}[]; reference?:string};
function TrainingRows({name,refresh}:{name:string;refresh:()=>void}) {
  const [offset,setOffset] = useState(0);
  const [q,search] = useState("");
  const [busy,setBusy] = useState(false);
  const url = "/api/dataset/"+encodeURIComponent(name);
  const {data,error,reload} = useResource<{total:number;rows:Sample[]}>(url+"?limit=20&offset="+offset+"&q="+encodeURIComponent(q));
  async function remove(id:string) {
    if (!window.confirm("Permanently delete training row "+id+" from "+name+"?")) return;
    setBusy(true);
    try {
      await api.post(url+"/rows/delete",{ids:[id]});
      if (offset && data?.rows.length===1) setOffset(offset-20);
      else reload();
      refresh();
    } catch(e) { toastError(e); } finally { setBusy(false); }
  }
  return <>
    <div className="ws-line"><h2>{name} · Training rows</h2><a href={"#/grid/"+encodeURIComponent(name)}>Evaluation scores →</a></div>
    <input type="search" className="ws-search" aria-label="Search training rows" placeholder="Search messages or row IDs" value={q}
      onChange={e=>{search(e.target.value); setOffset(0);}}/>
    {error && <p role="alert">Could not load training rows. <button className="rv-btn" onClick={reload}>Retry</button></p>}
    {!data && !error && <p>Loading…</p>}
    {data?.rows.map(r=><details key={r.id} className="ws-example">
      <summary><code>{r.id}</code> {r.messages.find(m=>m.role==="user")?.content.slice(0,120) || "View messages"} <small>{r.messages.length} messages</small></summary>
      {r.messages.map((m,i)=><p key={i}><b>{m.role}</b> {m.content}</p>)}
      {r.reference && <p><b>Reference</b> {r.reference}</p>}
      <button disabled={busy} className="btn danger" onClick={()=>remove(r.id)}>Delete training row</button>
    </details>)}
    {data && <div className="ws-line"><button className="rv-btn" disabled={!offset} onClick={()=>setOffset(offset-20)}>Previous</button>
      {data.total ? (offset+1)+"–"+(offset+data.rows.length)+" of "+data.total : q ? "No matching rows" : "No training rows"}
      <button className="rv-btn" disabled={offset+20>=data.total} onClick={()=>setOffset(offset+20)}>Next</button></div>}
  </>;
}
