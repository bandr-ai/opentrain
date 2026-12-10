import { useState } from "react";
import { SEALED_NOTE, usePerson, useResource } from "../useResource";
import { ago } from "../ui";
import { shortName, useModels } from "./Climb";
import { fillComposer } from "./Composer";
import { Dock } from "./Dock";

// Each model's tasks. Sealed tasks are what it is scored on: training never sees them, so a pass is a real pass.
// The agent sees only their names and results; the person's own browser (signed in by `opentrain web`) can open
// one in full. Training tasks are what it learns from, open in full (their Harbor folder: instruction,
// task.toml, tests, solution, environment).
//   #/tasks                             every model's task sets
//   #/tasks/<model>                     one model's sealed and training tasks
//   #/tasks/<model>/<task id>           one training task, file by file
//   #/tasks/<model>/sealed/<task id>    one sealed task, for the person only

export default function TasksPage({ model: arg }: { model?: string }) {
  const res = useModels();
  const models = res.data?.models ?? [];
  const [about, setAbout] = useState("");
  const [model, task] = arg ? [arg.split("/")[0], arg.split("/").slice(1).join("/")] : [undefined, ""];
  const open = model ? models.find((m) => m.id === model) : undefined;
  if (model && res.data) {
    return (
      <div className="rv-page">
        <div className="rv-wrap">
          {!open ? <p className="rv-muted">No model called {model}. <a href="#/tasks">All tasks</a></p>
            : task.startsWith("sealed/") ? <SealedTaskDetail model={open.id} name={open.name} id={task.slice(7)} />
            : task ? <TaskDetail model={open.id} name={open.name} id={task} />
              : <ModelTasks id={open.id} name={open.name} coding={open.kind === "coding"} />}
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
          <p>What each model is scored on and what it learns from. Scoring tasks are sealed: training never sees them,
            so a pass is a real pass.</p>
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

/** Every sealed task of one model, with pass or fail for each version scored on it. Ids and results only, unless
 *  this is the person's own browser: then each opens in full (the server refuses anyone else). */
function ModelTasks({ id, name, coding }: { id: string; name: string; coding: boolean }) {
  const [tab, setTab] = useState<"sealed" | "training">("sealed");
  const training = useResource<{ tasks: TrainingRow[] }>(coding ? "/api/data" : null, {
    events: (e) => e.type.startsWith("job."), poll: 60000,
  });
  const rows = training.data?.tasks ?? [];
  return (
    <>
      <header className="rv-head">
        <p className="rv-small"><a href="#/tasks">Tasks</a> / {name}</p>
        <h1>{name} tasks</h1>
      </header>
      {coding && (
        <div className="rv-filters rv-tabs" role="tablist">
          <button role="tab" aria-selected={tab === "sealed"} className={`rv-chip ${tab === "sealed" ? "on" : ""}`} onClick={() => setTab("sealed")}>
            Scored on (sealed)</button>
          <button role="tab" aria-selected={tab === "training"} className={`rv-chip ${tab === "training" ? "on" : ""}`} onClick={() => setTab("training")}>
            Learned from (training){training.data ? ` ${rows.length}` : ""}</button>
        </div>
      )}
      {tab === "sealed" ? <SealedTasks id={id} /> : <TrainingTasks model={id} rows={rows} loading={!training.data} />}
    </>
  );
}

type TrainingRow = {
  task_id: string; repo?: string | null; family?: string | null; created_at?: string | null; preview?: string;
  controls?: { reference?: boolean | null; noop?: boolean | null; wrong?: boolean | null; seconds?: number | null };
  attempts?: { count: number; passed: number } | null; error?: string;
};

const repoName = (r?: string | null) => (r ? r.replace(/\/+$/, "").split("/").pop() || r : "other");

/** The tasks training learns from: each one opens in full. */
function TrainingTasks({ model, rows, loading }: { model: string; rows: TrainingRow[]; loading: boolean }) {
  const [repo, setRepo] = useState("");
  const repos = [...new Set(rows.map((t) => repoName(t.repo)))].sort();
  const shown = rows.filter((t) => !repo || repoName(t.repo) === repo);
  if (loading) return <p className="rv-muted">Loading…</p>;
  if (!rows.length) return <p className="rv-muted">No training tasks yet. Ask the agent to mine some from your history.</p>;
  return (
    <>
      <p className="rv-muted rv-small rv-note">{rows.length} tasks the model trains on. Open one to read it in full, as the Harbor folder the
        agent runs: the instruction, task.toml, the tests that grade it, the reference solution and its environment.</p>
      {repos.length > 1 && (
        <div className="rv-filters">
          <button className={`rv-chip ${!repo ? "on" : ""}`} onClick={() => setRepo("")}>All {rows.length}</button>
          {repos.map((r) => <button key={r} className={`rv-chip ${repo === r ? "on" : ""}`} onClick={() => setRepo(r)}>
            {r} {rows.filter((t) => repoName(t.repo) === r).length}</button>)}
        </div>
      )}
      <div className="rv-card rv-list rv-train-list">
        {shown.map((t) => (
          <a key={t.task_id} className="rv-list-row rv-train-row" href={`#/tasks/${encodeURIComponent(model)}/${encodeURIComponent(t.task_id)}`}>
            <span className="rv-grow">
              <span className="rv-train-id">{t.task_id}</span>
              <span className="rv-muted rv-small rv-clip2">{(t.preview || "").replace(/\s+/g, " ").trim() || "No instruction"}</span>
            </span>
            <span className="rv-train-meta rv-small">
              <span className="rv-muted">{repoName(t.repo)}</span>
              <Checked c={t.controls} />
              {t.attempts ? <span className="rv-muted">{t.attempts.passed}/{t.attempts.count} attempts passed</span> : null}
            </span>
          </a>
        ))}
      </div>
    </>
  );
}

/** A task is checked when its reference solution passes its tests and doing nothing fails them. */
function Checked({ c }: { c?: TrainingRow["controls"] }) {
  if (!c) return <span className="rv-faint">not checked</span>;
  const ok = c.reference === true && c.noop === false;
  return <span className={ok ? "rv-good" : "rv-bad"} title={`reference ${c.reference ? "passes" : "fails"}, doing nothing ${c.noop ? "passes" : "fails"}`}>
    {ok ? "checked" : "check failed"}</span>;
}

type TaskFiles = TrainingRow & {
  test_command?: string | null; base_commit?: string | null;
  files: { path: string; size: number; text: string | null }[]; more_files: number;
};

const FILE_ORDER = ["instruction.md", "task.toml", "tests/", "solution/", "environment/"];
const rank = (p: string) => { const i = FILE_ORDER.findIndex((f) => p === f || p.startsWith(f)); return i === -1 ? FILE_ORDER.length : i; };
const kb = (n: number) => (n < 1024 ? `${n} B` : `${(n / 1024).toFixed(n < 10240 ? 1 : 0)} KB`);

/** One training task in full: what it asks, how it is checked, and every file of its Harbor folder. */
function TaskDetail({ model, name, id }: { model: string; name: string; id: string }) {
  const res = useResource<TaskFiles>(`/api/tasks/${encodeURIComponent(id)}/files`);
  const t = res.data;
  const files = t ? [...t.files].sort((a, b) => rank(a.path) - rank(b.path) || a.path.localeCompare(b.path)) : [];
  const instruction = files.find((f) => f.path === "instruction.md");
  const rest = files.filter((f) => f !== instruction);
  return (
    <>
      <header className="rv-head">
        <p className="rv-small"><a href="#/tasks">Tasks</a> / <a href={`#/tasks/${encodeURIComponent(model)}`}>{name}</a> / training</p>
        <h1 className="rv-task-title">{id}</h1>
      </header>
      {!t && <p className="rv-muted">{res.error ? "This task is not a training task, or it is gone. Sealed tasks never open here." : "Loading…"}</p>}
      {t && (
        <>
          <dl className="rv-task-meta">
            <div><dt>Repo</dt><dd>{t.repo || "—"}</dd></div>
            <div><dt>Starts from</dt><dd className="mono">{t.base_commit || "—"}</dd></div>
            <div><dt>Graded by</dt><dd className="mono">{t.test_command || "tests/test.sh"}</dd></div>
            <div><dt>Checked</dt><dd><Checked c={t.controls} />{t.controls?.seconds != null ? <span className="rv-muted"> · tests take {t.controls.seconds.toFixed(1)}s</span> : null}</dd></div>
            <div><dt>Attempts</dt><dd>{t.attempts ? `${t.attempts.passed} of ${t.attempts.count} passed` : "none yet"}</dd></div>
            {t.created_at && <div><dt>Mined</dt><dd>{ago(t.created_at)}</dd></div>}
          </dl>
          {instruction && (
            <section className="rv-card rv-pad rv-instruction">
              <h2>What it asks</h2>
              <pre>{instruction.text}</pre>
            </section>
          )}
          <section className="rv-files">
            <h2>Harbor folder</h2>
            {rest.map((f) => (
              <details key={f.path} className="rv-file" open={f.path === "task.toml" || f.path === "tests/test.sh"}>
                <summary><span className="mono">{f.path}</span><span className="rv-faint rv-small">{kb(f.size)}</span></summary>
                {f.text != null ? <pre>{f.text}</pre> : <p className="rv-faint rv-small rv-pad">Too large or not text, so not shown.</p>}
              </details>
            ))}
            {t.more_files > 0 && <p className="rv-faint rv-small">{t.more_files} more files not listed.</p>}
          </section>
        </>
      )}
    </>
  );
}

function SealedTasks({ id }: { id: string }) {
  const res = useResource<Sealed>(`/api/models/${encodeURIComponent(id)}/tasks`, {
    events: (e) => e.type.startsWith("job."), poll: 30000,
  });
  const person = usePerson();
  const [repo, setRepo] = useState("");
  const data = res.data;
  const repos = data ? [...new Set(data.tasks.map((t) => t.repo || "other"))].sort() : [];
  const rows = data ? data.tasks.filter((t) => !repo || (t.repo || "other") === repo) : [];
  const cols = data?.columns ?? [];
  const passes = (c: string) => rows.filter((t) => t.results[c] === true).length;
  const scored = (c: string) => rows.filter((t) => t.results[c] != null).length;

  return (
    <>
      <p className="rv-muted rv-small rv-note">{data ? `${data.tasks.length} tasks from ${repos.length} repo${repos.length === 1 ? "" : "s"}. ` : ""}
        The model is scored on these. Training never sees them, and the agent sees only their names and results.
        {person ? " Open one to read it: only you can." : <> To read one, open the app with <code>opentrain web</code> from your terminal: only that browser can.</>}</p>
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
                  <td className="mono">{person ? <a href={`#/tasks/${encodeURIComponent(id)}/sealed/${encodeURIComponent(t.id)}`}>{t.id}</a> : t.id}</td>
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

type SealedTask = {
  task_id: string; repo?: string | null; base_commit?: string | null; reference_commit?: string | null;
  created_at?: string | null; test_command?: string | null; test_files: string[]; instruction: string;
  verifier: string | null; controls: TrainingRow["controls"] | null; columns: string[];
  results: Record<string, { passed: boolean | null; seconds: number | null; tokens: number | null } | null>;
  attempts: { model: string | null; passed: boolean | null; seconds: number | null; tool_calls: number | null; steps: number;
    end_reason: string | null; error: string | null; patch: string }[];
};

const verdict = (p?: boolean | null) => (p ? "pass" : p === false ? "fail" : "not scored");
const tone = (p?: boolean | null) => (p ? "rv-good" : p === false ? "rv-bad" : "rv-faint");

/** One sealed task in full, for the person only: what it asks, how it is checked, and how each model did. */
function SealedTaskDetail({ model, name, id }: { model: string; name: string; id: string }) {
  const res = useResource<SealedTask>(`/api/sealed/tasks/${encodeURIComponent(id)}`);
  const t = res.data;
  const refused = (res.error as { status?: number } | null)?.status === 403;
  return (
    <>
      <header className="rv-head">
        <p className="rv-small"><a href="#/tasks">Tasks</a> / <a href={`#/tasks/${encodeURIComponent(model)}`}>{name}</a> / sealed</p>
        <h1 className="rv-task-title">{id}</h1>
      </header>
      <p className="rv-small rv-note"><b>{SEALED_NOTE}</b></p>
      {!t && <p className="rv-muted">{refused
        ? <>Sealed tasks open only in a browser signed in from your terminal. Run <code>opentrain web</code> and use the link it opens.</>
        : res.error ? "This sealed task is gone." : "Loading…"}</p>}
      {t && (
        <>
          <dl className="rv-task-meta">
            <div><dt>Repo</dt><dd>{t.repo || "—"}</dd></div>
            <div><dt>Starts from</dt><dd className="mono">{(t.base_commit || "").slice(0, 10) || "—"}</dd></div>
            <div><dt>Answer commit</dt><dd className="mono">{(t.reference_commit || "").slice(0, 10) || "—"}</dd></div>
            <div><dt>Graded by</dt><dd className="mono">{t.test_command || "tests/test.sh"}</dd></div>
            <div><dt>Checked</dt><dd><Checked c={t.controls ?? undefined} />{t.controls?.seconds != null ? <span className="rv-muted"> · tests take {t.controls.seconds.toFixed(1)}s</span> : null}</dd></div>
            {t.created_at && <div><dt>Work from</dt><dd>{ago(t.created_at)}</dd></div>}
          </dl>
          <section className="rv-card rv-pad rv-instruction">
            <h2>What it asks</h2>
            <pre>{t.instruction}</pre>
          </section>
          <div className="rv-card rv-sealed">
            <table className="table">
              <thead><tr><th>Model</th><th className="num">Result</th><th className="num">Time</th><th className="num">Tokens</th></tr></thead>
              <tbody>
                {t.columns.map((c) => {
                  const r = t.results[c];
                  return (
                    <tr key={c}>
                      <td className="mono" title={c}>{shortName(c)}</td>
                      <td className={`num ${tone(r?.passed)}`}>{verdict(r?.passed)}</td>
                      <td className="num rv-muted">{r?.seconds != null ? `${r.seconds.toFixed(0)}s` : "—"}</td>
                      <td className="num rv-muted">{r?.tokens != null ? r.tokens.toLocaleString() : "—"}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
            {!t.columns.length && <p className="rv-muted rv-pad">Nothing scored on this task yet.</p>}
          </div>
          <section className="rv-files">
            <h2>How it is checked</h2>
            {t.test_files.length > 0 && <p className="rv-muted rv-small">Test files: <span className="mono">{t.test_files.join(", ")}</span></p>}
            {t.verifier != null && (
              <details className="rv-file" open>
                <summary><span className="mono">tests/test.sh</span></summary>
                <pre>{t.verifier}</pre>
              </details>
            )}
          </section>
          {t.attempts.length > 0 && (
            <section className="rv-files">
              <h2>Attempts</h2>
              {t.attempts.map((a, i) => (
                <details key={i} className="rv-file">
                  <summary>
                    <span><span className="mono">{a.model || "model"}</span> <span className={tone(a.passed)}>{verdict(a.passed)}</span></span>
                    <span className="rv-faint rv-small">{[a.seconds != null ? `${a.seconds.toFixed(0)}s` : "", a.tool_calls != null ? `${a.tool_calls} tool calls` : "",
                      a.end_reason || ""].filter(Boolean).join(" · ")}</span>
                  </summary>
                  {a.error && <p className="rv-bad rv-small rv-pad">{a.error}</p>}
                  {a.patch ? <pre>{a.patch}</pre> : <p className="rv-faint rv-small rv-pad">It left no change.</p>}
                </details>
              ))}
            </section>
          )}
        </>
      )}
    </>
  );
}
