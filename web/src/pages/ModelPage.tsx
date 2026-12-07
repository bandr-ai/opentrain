import { useState } from "react";
import type { Attempt, ModelCard } from "../api";
import { useApp } from "../App";
import { useResource } from "../useResource";
import { ago } from "../ui";
import { Climb, current, shortName, useModels, VERDICT, verdictClass } from "./Climb";
import { Dock } from "./Dock";

// One model: where it stands, its climb, every trained version with what it learned and lost against the best
// before it, the chats about it, and the chat bar (a new chat here is about this model).

type Change = { task_id: string; change: string };

export default function ModelPage({ id }: { id: string }) {
  const { sessions } = useApp();
  const res = useModels();
  const models = res.data?.models ?? [];
  const m = models.find((x) => x.id === id);
  const [sel, setSel] = useState<string | null>(null);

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

  const now = current(m);
  const inUse = m.in_use || m.best;
  const chats = sessions.filter((s) => !s.parent_id && s.metadata?.about === m.id);
  const picked = m.attempts.find((a) => a.name === (sel || m.best)) || m.attempts[m.attempts.length - 1];

  return (
    <div className="rv-page">
      <div className="rv-wrap rv-wide">
        <div className="rv-model-head">
          <div className="rv-grow">
            <a className="rv-back" href="#/">&larr; Models</a>
            <h1>{m.name}</h1>
            <p className="rv-muted">Scored on {m.tasks} {m.about}.{" "}
              <a href={m.kind === "dataset" ? `#/grid/${encodeURIComponent(m.id)}` : `#/tasks/${encodeURIComponent(m.id)}`}>See the tasks</a></p>
          </div>
          <div className="rv-card rv-standing">
            <div className="rv-standing-top">
              <span className="rv-muted">{inUse ? `${shortName(inUse)} ${m.in_use ? "in use" : "is the best so far"}` : "Base model"}</span>
              <span className="rv-big">{now ? <>{now.passed}<small> of {now.tasks}</small></> : <small>Not scored yet</small>}</span>
            </div>
            <Climb m={m} wide />
          </div>
        </div>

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
              <p className="rv-muted">No chats about {m.name} yet. Ask anything below, and the chat stays listed here.</p>
            )}
            {picked && m.kind === "coding" && picked.vs && <Changes a={picked.vs} b={picked.name} />}
            {m.kind === "dataset" && m.attempts.length > 0 && (
              <p><a className="rv-btn" href={`#/grid/${encodeURIComponent(m.id)}`}>Every task against every model</a></p>
            )}
          </section>

          <aside className="rv-side">
            <div className="rv-card rv-list">
              <h2 className="rv-list-h">Trained versions</h2>
              {[...m.attempts].reverse().map((a) => (
                <AttemptRow key={a.name} a={a} on={picked?.name === a.name} inUse={a.name === m.in_use} onPick={() => setSel(a.name)} />
              ))}
              {m.base && (
                <div className="rv-list-row">
                  <span className="rv-grow"><span>Base model</span><span className="rv-small rv-muted"> starting point</span></span>
                  <span className="rv-num">{m.base.passed}<small>/{m.base.tasks}</small></span>
                </div>
              )}
              {!m.attempts.length && !m.base && <p className="rv-muted rv-pad">Nothing scored yet.</p>}
            </div>
          </aside>
        </div>
      </div>
      <Dock models={models} about={m.id} placeholder={`Ask about ${m.name}, or tell the agent what to try`}
        suggestions={m.attempts.length ? ["What should I try next?", "Why did the last version do what it did?"]
          : ["Score the base model on these tasks", "What should I try first?"]} />
    </div>
  );
}

function AttemptRow({ a, on, inUse, onPick }: { a: Attempt; on: boolean; inUse: boolean; onPick: () => void }) {
  return (
    <button className={`rv-list-row rv-attempt ${on ? "on" : ""}`} onClick={onPick}>
      <span className="rv-grow">
        <span>{a.name}{a.method ? <span className="rv-muted"> · {a.method}</span> : null}{inUse ? <span className="rv-good"> · in use</span> : null}</span>
        <span className={`rv-small ${verdictClass(a.verdict)}`}>
          {a.vs ? `${VERDICT[a.verdict || "same"]}: learned ${a.learned}, lost ${a.lost} against ${shortName(a.vs)}` : "The first scored version"}
        </span>
      </span>
      <span className="rv-num">{a.passed}<small>/{a.tasks}</small></span>
    </button>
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
