import type { Attempt, ModelCard, Recipe } from "../api";
import { useApp } from "../App";
import { useResource } from "../useResource";
import { ago } from "../ui";
import { Climb, current, dataLine, METHOD, shortName, useModels, useRecipes, VERDICT, verdictClass } from "./Climb";
import { BeforeAfter } from "./Workspace";
import { Dock } from "./Dock";

// One model: where it stands, its climb, every trained version with what it learned and lost against the best
// before it, the chats about it, and the chat bar (a new chat here is about this model).

type Change = { task_id: string; change: string };

export default function ModelPage({ id, version }: { id: string; version?: string }) {
  const { sessions } = useApp();
  const res = useModels();
  const models = res.data?.models ?? [];
  const m = models.find((x) => x.id === id);
  function selectVersion(name: string) {
    window.location.hash = "#/m/" + encodeURIComponent(id) + "/" + encodeURIComponent(name);
  }
  const dataRecipes = useRecipes().data?.data ?? [];

  if (!res.data) return <div className="rv-page"><div className="rv-wrap"><p className="rv-muted">Loading…</p></div></div>;
  if (!m) {
    return (
      <div className="rv-page"><div className="rv-wrap">
        <a className="rv-back" href="#/">&larr; Models</a>
        <h1>No model called {id}</h1>
        <p className="rv-muted">It may have been renamed or removed.</p>
      </div></div>
    );
  }

  const chats = sessions.filter((s) => !s.parent_id && s.metadata?.about === m.id);
  const active = current(m);
  const selected = version || active?.name;
  const picked = m.attempts.find(a => a.name === selected);
  const now = picked ?? (selected === m.base?.name ? m.base : active);

  return (
    <div className="rv-page">
      <div className="rv-wrap rv-wide">
        <div className="rv-model-head">
          <div className="rv-grow">
            <a className="rv-back" href="#/">&larr; Models</a>
            <h1>{m.name}</h1>
            <p className="rv-muted">
              <a href={m.kind === "dataset" ? `#/grid/${encodeURIComponent(m.id)}` : `#/tasks/${encodeURIComponent(m.id)}`}>{m.tasks} tasks</a></p>
          </div>
          <div className="rv-card rv-standing">
            <div className="rv-standing-top">
              <span className="rv-muted">{now ? shortName(now.name) : "Unscored"}{now && now.name === m.in_use && " · In use"}</span>
              <span className="rv-big">{now ? <>{now.passed}<small> of {now.tasks}</small></> : <small>Not scored yet</small>}</span>
            </div>
            <Climb m={m} wide />
          </div>
        </div>

        {picked && m.base && <BeforeAfter base={m.base} attempt={picked} />}
        <div className="rv-cols">
          <section className="rv-main">
            <h2>Chats about {m.name}</h2>
            {chats.length ? (
              <div className="rv-card rv-list">
                {chats.map((s) => (
                  <a key={s.id} className="rv-list-row rv-link" href={`#/c/${encodeURIComponent(s.id)}`}>
                    <span className="rv-grow">{s.title || "New chat"}</span>
                    <span className="rv-faint rv-small">{ago(s.time?.updated ?? s.time?.created)}</span>
                  </a>
                ))}
              </div>
            ) : (
              <p className="rv-muted">No chats yet.</p>
            )}
            {picked && <TrainedOn a={picked} recipes={dataRecipes} />}
            {picked && m.kind === "coding" && picked.vs && <Changes a={picked.vs} b={picked.name} />}
            {m.kind === "dataset" && m.attempts.length > 0 && (
              <p><a className="rv-btn" href={`#/grid/${encodeURIComponent(m.id)}`}>Every task against every model</a></p>
            )}
          </section>

          <aside className="rv-side">
            <div className="rv-card rv-list">
              <h2 className="rv-list-h">Trained versions</h2>
              {[...m.attempts].reverse().map((a) => (
                <AttemptRow key={a.name} a={a} on={picked?.name === a.name} inUse={a.name === m.in_use} onPick={() => selectVersion(a.name)} />
              ))}
              {m.base && (
                <div className="rv-list-row">
                  <span className="rv-grow"><button className="rv-btn" aria-pressed={!picked} onClick={() => selectVersion(m.base!.name)}>Base model</button></span>
                  <span className="rv-num">{m.base.passed}<small>/{m.base.tasks}</small></span>
                </div>
              )}
              {!m.attempts.length && !m.base && <p className="rv-muted rv-pad">Nothing scored yet.</p>}
            </div>
          </aside>
        </div>
      </div>
      <Dock models={models} about={m.id} placeholder={`Ask about ${m.name}, or tell the agent what to try`} />
    </div>
  );
}

function AttemptRow({ a, on, inUse, onPick }: { a: Attempt; on: boolean; inUse: boolean; onPick: () => void }) {
  return (
    <button className={`rv-list-row rv-attempt ${on ? "on" : ""}`} onClick={onPick}>
      <span className="rv-grow">
        <span>{a.name}{a.method ? <span className="rv-muted"> · {METHOD[a.method] || a.method}</span> : null}{inUse ? <span className="rv-good"> · in use</span> : null}</span>
        {a.data && <span className="rv-small rv-muted">Trained on {dataLine(a.data)}</span>}
        <span className={`rv-small ${verdictClass(a.verdict)}`}>
          {a.vs ? `${VERDICT[a.verdict || "same"]}: learned ${a.learned}, lost ${a.lost} against ${shortName(a.vs)}` : "The first scored version"}
        </span>
      </span>
      <span className="rv-num">{a.passed}<small>/{a.tasks}</small></span>
    </button>
  );
}

/** How one version was made, in plain words: its data recipe and what each step took out, then how it trained. */
function TrainedOn({ a, recipes }: { a: Attempt; recipes: Recipe[] }) {
  const named = recipes.find((r) => r.id === a.data?.recipe);
  if (!a.data && !a.method) return null;
  return (
    <div className="rv-card rv-pad rv-trained">
      <h2>How {shortName(a.name)} was made</h2>
      <p><b>Data.</b> {a.data
        ? <>{named ? named.name : "The agent's own mix"}. {dataLine(a.data).replace(/^./, (c) => c.toUpperCase())}.</>
        : <span className="rv-muted">Not recorded for this version.</span>}</p>
      {a.data && a.data.steps.length > 0 && (
        <ul className="rv-steps">
          {a.data.steps.map((s) => <li key={s.step}><span className="rv-num-s">−{s.dropped.toLocaleString()}</span> {s.why || s.step}</li>)}
        </ul>
      )}
      {a.data && (a.data.warnings || []).length > 0 && (
        <ul className="rv-steps">{(a.data.warnings || []).map((w) => <li key={w} className="err">{w}</li>)}</ul>
      )}
      <p><b>Training.</b> {a.method ? <>{METHOD[a.method] || a.method}{a.base_model ? <> on {a.base_model}</> : null}.</>
        : <span className="rv-muted">Not recorded for this version.</span>}</p>
    </div>
  );
}

/** What one version learned and lost against the best before it, task by task (coding tasks stay sealed: ids only). */
function Changes({ a, b }: { a: string; b: string }) {
  const r = useResource<{ rows: Change[] }>(`/api/evals?a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}`);
  const rows = r.data?.rows ?? [];
  const fixed = rows.filter((x) => x.change === "fixed"), lost = rows.filter((x) => x.change === "regressed");
  if (!r.data) return null;
  return (
    <div className="rv-card rv-pad">
      <h2>{shortName(b)} against {shortName(a)}, task by task</h2>
      <div className="rv-tasks">
        {rows.filter((x) => x.change !== "new" && x.change !== "dropped").map((x) => (
          <i key={x.task_id} title={`${x.task_id}: ${x.change}`} className={`rv-task ${x.change}`} />
        ))}
      </div>
      <p className="rv-small rv-muted">
        <i className="rv-key fixed" /> learned {fixed.length} <i className="rv-key regressed" /> lost {lost.length}{" "}
        <i className="rv-key pass" /> kept <i className="rv-key fail" /> still fails
      </p>
    </div>
  );
}

export type { ModelCard };
