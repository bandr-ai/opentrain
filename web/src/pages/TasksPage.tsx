import { useState } from "react";
import { useResource } from "../useResource";
import { shortName, useModels } from "./Climb";
import { fillComposer } from "./Composer";
import { Dock } from "./Dock";

// The tests each model is scored on. They are sealed: training never sees them, so a pass is a real pass.

export default function TasksPage({ model }: { model?: string }) {
  const res = useModels();
  const models = res.data?.models ?? [];
  const [about, setAbout] = useState("");
  const open = model ? models.find((m) => m.id === model) : undefined;
  if (model && res.data) {
    return (
      <div className="rv-page">
        <div className="rv-wrap">
          {open ? <SealedTasks id={open.id} name={open.name} /> : <p className="rv-muted">No model called {model}. <a href="#/tasks">All tasks</a></p>}
        </div>
        <Dock models={models} about={about || model} setAbout={setAbout} />
      </div>
    );
  }

  return (
    <div className="rv-page">
      <div className="rv-wrap">
        <header className="rv-head">
          <h1>Tasks</h1>
          <p>The tests your models are scored on. They are sealed: training never sees them, so a pass is a real pass.</p>
        </header>
        {res.data && !models.length && <p className="rv-muted">No sealed tasks yet. Ask the agent to build some from your history or a dataset.</p>}
        <div className="rv-card rv-list">
          {models.map((m) => {
            const scored = [...(m.base ? [m.base] : []), ...m.attempts];
            return (
              <div key={m.id} className="rv-list-row rv-taskset">
                <span className="rv-grow">
                  <span className="rv-model-name">{m.name}</span>
                  <span className="rv-muted rv-small">{m.tasks} {m.about}. {scored.length
                    ? `Scored ${scored.length} time${scored.length === 1 ? "" : "s"}.` : "Nothing scored on them yet."}</span>
                </span>
                <span className="rv-big">{m.tasks}<small> sealed</small></span>
                <span className="rv-row-actions">
                  <a className="rv-btn" href={m.kind === "dataset" ? `#/grid/${encodeURIComponent(m.id)}` : `#/tasks/${encodeURIComponent(m.id)}`}>
                    See the {m.tasks} task{m.tasks === 1 ? "" : "s"}</a>
                  <button className="rv-btn" onClick={() => { setAbout(m.id); fillComposer(`Add more sealed tasks to ${m.name} from `); }}>Add tasks</button>
                </span>
              </div>
            );
          })}
        </div>
        {models.some((m) => m.tasks > 0 && m.tasks < 50) && (
          <p className="rv-muted rv-small">Under about 50 sealed tasks, only large gains can be told apart from chance.
            More tasks make every verdict sharper.</p>
        )}
      </div>
      <Dock models={models} about={about} setAbout={setAbout} />
    </div>
  );
}

type Sealed = { model: string; columns: string[]; tasks: { id: string; repo: string | null; results: Record<string, boolean | null> }[] };

/** Every sealed task of one model, with pass or fail for each version scored on it. Ids and results only:
 *  what a task asks and how it is tested never reach the page, so they can never leak into training. */
function SealedTasks({ id, name }: { id: string; name: string }) {
  const res = useResource<Sealed>(`/api/models/${encodeURIComponent(id)}/tasks`, {
    events: (e) => e.type.startsWith("job."), poll: 30000,
  });
  const [repo, setRepo] = useState("");
  const data = res.data;
  const repos = data ? [...new Set(data.tasks.map((t) => t.repo || "other"))].sort() : [];
  const rows = data ? data.tasks.filter((t) => !repo || (t.repo || "other") === repo) : [];
  const cols = data?.columns ?? [];
  const passes = (c: string) => rows.filter((t) => t.results[c] === true).length;
  const scored = (c: string) => rows.filter((t) => t.results[c] != null).length;

  return (
    <>
      <header className="rv-head">
        <p className="rv-small"><a href="#/tasks">Tasks</a> / {name}</p>
        <h1>{name}: sealed tasks</h1>
        <p>{data ? `${data.tasks.length} tasks from ${repos.length} repo${repos.length === 1 ? "" : "s"}. ` : ""}
          Training never sees them, so only their names and results show here, never what they ask.</p>
      </header>
      {!data && <p className="rv-muted">{res.error ? "Could not load the tasks." : "Loading…"}</p>}
      {data && repos.length > 1 && (
        <div className="rv-filters">
          <button className={`rv-chip ${!repo ? "on" : ""}`} onClick={() => setRepo("")}>All {data.tasks.length}</button>
          {repos.map((r) => (
            <button key={r} className={`rv-chip ${repo === r ? "on" : ""}`} onClick={() => setRepo(r)}>
              {r} {data.tasks.filter((t) => (t.repo || "other") === r).length}</button>
          ))}
        </div>
      )}
      {data && (
        <div className="rv-card rv-sealed">
          <table className="table">
            <thead>
              <tr>
                <th>Task</th><th>Repo</th>
                {cols.map((c) => <th key={c} className="num" title={c}>{shortName(c)}</th>)}
              </tr>
            </thead>
            <tbody>
              {rows.map((t) => (
                <tr key={t.id}>
                  <td className="mono">{t.id}</td>
                  <td className="rv-muted">{t.repo || "—"}</td>
                  {cols.map((c) => {
                    const r = t.results[c];
                    return <td key={c} className={`num ${r ? "rv-good" : r === false ? "rv-bad" : "rv-faint"}`}>
                      {r ? "pass" : r === false ? "fail" : "not scored"}</td>;
                  })}
                </tr>
              ))}
            </tbody>
            {cols.length > 0 && (
              <tfoot>
                <tr>
                  <td colSpan={2} className="rv-muted">Passed</td>
                  {cols.map((c) => <td key={c} className="num"><b>{passes(c)}</b><span className="rv-muted"> of {scored(c)}</span></td>)}
                </tr>
              </tfoot>
            )}
          </table>
          {!cols.length && <p className="rv-muted rv-pad">Nothing scored on these yet. Ask the agent to score the base model.</p>}
        </div>
      )}
    </>
  );
}
