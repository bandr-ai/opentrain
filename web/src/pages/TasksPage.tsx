import { useState } from "react";
import { useModels } from "./Climb";
import { fillComposer } from "./Composer";
import { Dock } from "./Dock";

// The tests each model is scored on. They are sealed: training never sees them, so a pass is a real pass.

export default function TasksPage() {
  const res = useModels();
  const models = res.data?.models ?? [];
  const [about, setAbout] = useState("");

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
                  {m.kind === "dataset"
                    ? <a className="rv-btn" href={`#/grid/${encodeURIComponent(m.id)}`}>Task by task</a>
                    : <a className="rv-btn" href={`#/m/${encodeURIComponent(m.id)}`}>Open the model</a>}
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
