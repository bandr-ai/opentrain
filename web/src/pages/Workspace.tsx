import { displayTitle, sourceName } from "./names";
import { useState } from "react";
import { NewDataset } from "./Data";
import { api } from "../api";
import type { Attempt, Job, ModelCard } from "../api";
import { useResource } from "../useResource";
import { money, pct, toastError } from "../ui";


type Task = {task_id:string; repo?:string; preview?:string; family?:string};
type Sample = {id:string; messages:{role:string; content:string}[]; reference?:string};
type Source = {name:string; train:number; test:number; tasks?:Task[]};

export function Splits({project}:{project?:string} = {}) {
  const [adding, setAdding] = useState(false);
  const [selected, setSelected] = useState("");
  const coding = useResource<{built:{training:number; heldout:number}; tasks:Task[]}>("/api/data");
  const datasets = useResource<{name:string; counts:{train:number; heldout:number}}[]>("/api/dataset");
  const sources:Source[] = (datasets.data ?? []).map(d => ({name:d.name, train:d.counts.train, test:d.counts.heldout}));
  const built = coding.data?.built;
  if (built && (built.training || built.heldout)) {
    sources.push({name:"coding", train:built.training, test:built.heldout, tasks:coding.data?.tasks ?? []});
  }
  const key = (s:Source) => s.tasks ? "tasks" : "dataset/" + s.name;
  const active = sources.find(s => key(s) === selected) ?? sources[0];
  return <>
    {(coding.error || datasets.error) && <div role="alert">Some datasets could not load. <button className="rv-btn" onClick={() => { coding.reload(); datasets.reload(); }}>Retry</button></div>}
    <div className="ws-line source-tools">
      {active && <select aria-label="Dataset" className="ws-search" value={key(active)} onChange={e => setSelected(e.target.value)}>
        {sources.map(s => <option key={key(s)} value={key(s)}>{sourceName(project,s.name)} · {s.train} training · {s.test} sealed</option>)}
      </select>}
      <button className="btn primary" onClick={() => setAdding(true)}>+ Import dataset</button>
    </div>
    {adding && <NewDataset allowAgent={false} onClose={() => setAdding(false)} onCreated={next => {
      setAdding(false);
      setSelected("dataset/" + next);
      datasets.reload();
    }} />}
    {!active && <p className="rv-muted">{datasets.loading || coding.loading ? "Loading datasets…" : "No imported datasets yet"}</p>}
    {active && <RowBrowser key={key(active)} source={active} refresh={datasets.reload} />}
  </>;
}

function RowBrowser({source,refresh}:{source:Source;refresh:()=>void}) {
  const {name,tasks} = source;
  const [offset,setOffset] = useState(0);
  const [q,search] = useState("");
  const [repo,setRepo] = useState("");
  const [selected,select] = useState("");
  const [busy,setBusy] = useState(false);
  const url = "/api/dataset/"+encodeURIComponent(name);
  const {data,error,reload} = useResource<{total:number;rows:Sample[]}>(tasks ? null :
    url+"?limit=20&offset="+offset+"&q="+encodeURIComponent(q));
  const matches = tasks?.filter(t => (!repo || repo === t.repo) &&
    [t.task_id,t.preview,t.repo,t.family].some(v => v?.toLowerCase().includes(q.trim().toLowerCase())));
  const rows:Sample[] = matches ? matches.slice(offset,offset+20).map(t => ({
    id:t.task_id, messages:[{role:"Instruction",content:t.preview || t.family || t.task_id}],
  })) : data?.rows ?? [];
  const total = matches?.length ?? data?.total ?? 0;
  const row = rows.find(r => r.id === selected) ?? rows[0];
  const detail = useResource<{instruction:string;repo?:string;test_command?:string}>(
    tasks && row ? "/api/tasks/"+encodeURIComponent(row.id) : null);
  function reset() { select(""); setOffset(0); }
  async function remove(id:string) {
    if (!window.confirm("Permanently delete training row "+id+" from "+name+"?")) return;
    setBusy(true);
    try {
      await api.post(url+"/rows/delete",{ids:[id]});
      if (offset && rows.length===1) setOffset(offset-20);
      else reload();
      refresh();
    } catch(e) { toastError(e); } finally { setBusy(false); }
  }
  return <section className="row-browser">
    <div className="ws-line">
      <input type="search" className="ws-search" aria-label="Search training rows" placeholder={tasks ? "Search task previews or IDs" : "Search messages or row IDs"}
        value={q} onChange={e=>{search(e.target.value); reset();}}/>
      {tasks && <select className="ws-search" aria-label="Repository" value={repo} onChange={e=>{setRepo(e.target.value); reset();}}>
        <option value="">All repositories</option>
        {[...new Set(tasks.map(t=>t.repo).filter(Boolean))].sort().map(r=><option key={r}>{r}</option>)}
      </select>}
      <a href={tasks ? "#/tasks/coding" : "#/grid/"+encodeURIComponent(name)}>Evaluation scores →</a>
    </div>
    {error && <p role="alert">Could not load training rows. <button className="rv-btn" onClick={reload}>Retry</button></p>}
    {!row && !error && <p role="status">{!tasks && !data ? "Loading…" : q || repo ? "No matching rows" : "No training rows"}</p>}
    {row && <div className="row-panes">
      <div className="row-list">
        <div className="ws-line">
          <span>{offset+1}–{offset+rows.length} of {total}</span>
          <div>
            <button className="rv-btn" aria-label="Previous page" disabled={!offset || busy} onClick={()=>setOffset(offset-20)}>←</button>
            <button className="rv-btn" aria-label="Next page" disabled={offset+20>=total || busy} onClick={()=>setOffset(offset+20)}>→</button>
          </div>
        </div>
        <div className="row-options" key={JSON.stringify([offset,q,repo])}>
          {rows.map(r=><button key={r.id} aria-pressed={r.id===row.id} onClick={()=>select(r.id)}>
            <code>{r.id}</code>
            <span>{(r.messages.find(m=>m.role==="user") ?? r.messages[0])?.content || "Empty row"}</span>
          </button>)}
        </div>
      </div>
      <article key={row.id} className="row-detail">
        <div className="ws-line"><code>{row.id}</code>
          {tasks ? <a href={"#/tasks/coding/"+encodeURIComponent(row.id)}>Task files →</a> : <span>{row.messages.length} messages</span>}
        </div>
        {tasks ? <>
          {detail.error && <button className="rv-btn" onClick={detail.reload}>Retry task</button>}
          {detail.data && <><h3>{detail.data.repo || "Instruction"}</h3><p>{detail.data.instruction}</p>
            {detail.data.test_command && <><h3>Test command</h3><code>{detail.data.test_command}</code></>}</>}
          {!detail.data && !detail.error && <p>Loading task…</p>}
        </> : <>
          {row.messages.map((m,i)=><div key={i}><h3>{m.role}</h3><p>{m.content}</p></div>)}
          {row.reference && <><h3>Reference</h3><p>{row.reference}</p></>}
          <button disabled={busy} className="btn danger" onClick={()=>remove(row.id)}>Delete training row</button>
        </>}
      </article>
    </div>}
  </section>;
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
  const keys = [...new Set(records.flatMap(r=>Object.keys(r)))].filter(k => records.some(r => r[k] != null));
  const pair = records.length===2;
  const mismatch = pair && ["Dataset","Task pool hash","Training data hash","Evaluation hash","Split","Type"].some(k=>records[0][k]!==records[1][k]);
  return <div className="rv-page"><div className="rv-wrap experiments">
    <header className="ws-line">
      <h1>Experiments</h1>
      {!!runs.length && <div className="run-count">
        {ids.length > 0 && <button className="rv-btn" onClick={()=>setIds([])}>Clear selection</button>}
        {runs.length} {runs.length === 1 ? "run" : "runs"}
      </div>}
    </header>
    {history.error && <button className="rv-btn" onClick={history.reload}>Retry loading runs</button>}
    {versions.error && <p>Version details unavailable.</p>}
    {!history.data && !history.error && <p>Loading runs…</p>}
    {history.data && !runs.length && <p className="ws-panel">No training, evaluation or sampling runs yet. <a href="#/">Start a model →</a></p>}
    {!!runs.length && <section className="run-ledger" aria-label="Experiment runs">
      <div className="run-grid run-head" aria-hidden="true">
        <span /><span>Run</span><span>Model / version</span><span>Started</span><span>Status</span><span>Cost</span>
      </div>
      {runs.map(r => {
        const started = r.time?.created ? new Date(r.time.created * 1000) : null;
        const title = displayTitle(r.title, r.id);
        const model = r.version || r.model || "—";
        return <label key={r.id} className="run-grid ws-run">
          <input type="checkbox" checked={ids.includes(r.id)} disabled={pair && !ids.includes(r.id)}
            onChange={e=>setIds(e.target.checked ? [...ids,r.id] : ids.filter(id=>id!==r.id))}/>
          <span className="run-name"><b title={title}>{title}</b><small title={r.id}>{r.kind} · {r.id.slice(-8).replace(/^[-_]+/, "") || r.id}</small></span>
          <span className="run-model" title={model}>{model}</span>
          <span className="run-date" title={started?.toLocaleString()}>{started?.toLocaleDateString(undefined,{month:"short",day:"numeric"}) || "—"}
            <small>{started?.toLocaleTimeString(undefined,{hour:"2-digit", minute:"2-digit",hour12:false})}</small>
          </span>
          <span className="run-state" data-state={r.state}>{r.state}</span>
          <span className="run-cost">{r.cost_usd == null ? "—" : (r.cost_source==="estimate"?"≈":"")+money(r.cost_usd)}</span>
        </label>;
      })}
    </section>}
    {!!records.length && <section className="ws-panel">
      <div className="ws-line"><h2>{pair ? "Run comparison" : "Run details"}</h2>
        <a download="opentrain-runs.json" href={"data:application/json;charset=utf-8,"+encodeURIComponent(JSON.stringify(selected.map((run,i)=>({run,fields:records[i]})),null,2))}>Export JSON ↓</a></div>
      {mismatch && <p className="rv-muted">Run types or data differ. Compare results with care.</p>}
      <table className="ws-table"><thead><tr><th>Field</th>{selected.map((r,i)=><th key={r.id}><a href={"#/jobs/"+encodeURIComponent(r.id)}>Run {i ? "B" : "A"} ↗</a></th>)}</tr></thead>
        <tbody>{keys.map(k=><tr key={k} className={pair && records[0][k]!==records[1][k] ? "diff" : ""}>
          <th>{k}</th>{records.map((r,i)=><td key={i}>{r[k] ?? "—"}</td>)}</tr>)}</tbody>
      </table>
    </section>}
  </div></div>;
}
