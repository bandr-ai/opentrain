import { useApp } from "../App";
import { measured } from "./Experiment";
import { useMemo, useState } from "react";
import { api } from "../api";
import { Empty, Markdown, Modal, Monkey, useAsync } from "../ui";
import { useResource } from "../useResource";
import { BarList, Histogram } from "./charts";
import { TabPages } from "./Artifacts";
import { RecipeCard, useRecipes } from "./Recipes";
import { TraceExamples } from "./TraceExamples";
import { Manifest } from "../evidence";
import { BeforeAfter, DataFlow, dataAnswer, Exclusions, FinalExamples, RecipeDetails } from "./DataFlow";

// A chat's Data tab: everything there is to learn from, before anything is trained. The tasks (and how each
// model did on them), the sealed tasks as counts only, this chat's training set example by example, and why
// trace examples were kept or held back.

type TaskItem = {
  id: string; repo: string; family?: string | null; instruction: string; test_command: string; created_at?: string | null;
  files: number; lines: number; rewritten: boolean; models: Record<string, { passed: number; tries: number; graded: number; ungraded: number }>;
};
type ChatData = {
  tasks: { training: number; sealed: number; items: TaskItem[]; repos: { repo: string; training: number; sealed: number }[] };
  training_set: null | { run_id: string | null; examples: number; from_traces: number; from_tasks: number;
    models: Record<string, number>; skipped: unknown[]; bytes: number; sizes: number[] };
  frozen: { folder: string; examples?: number }[];
  traces: { imported: number; kept: number; held_back: Record<string, number>; error?: string };
  datasets: { name: string; counts?: { train: number; heldout: number } }[];
  /** Whether this chat has started on data or training; until then the tab shows nothing of other chats. */
  chat?: { started: boolean };
  /** The built training set's manifest in full (`web.api.chat_manifest`). */
  manifest?: Manifest;
};
type RowShape = { index: number; ask: string; turns: number; tool_calls: number; chars: number; approx_tokens: number; source: string };
type FullRow = RowShape & { messages: { role: string; content: unknown; tool_calls?: { function?: { name?: string; arguments?: string } }[]; name?: string }[]; tools: string[] };
type TaskDetail = {
  id: string; repo: string; repo_name: string; instruction: string; base_commit: string; reference_commit: string;
  test_command: string; test_files: string[]; created_at?: string; patch: string; files: number; lines: number;
  controls: { valid: boolean; reason: string; seconds?: number } | null;
  attempts: { model: string; passed: boolean | null; seconds: number; tool_calls: number; tokens_in: number; tokens_out: number;
    end_reason?: string | null; error?: string | null; patch: string }[];
};

const k = (n: number) => (n >= 10000 ? `${Math.round(n / 1000)}k` : n >= 1000 ? `${(n / 1000).toFixed(1)}k` : String(n));
const model = (m: string) => m.replace(/^teacher:/, "").replace(/^base:/, "base · ").replace(/^.*\//, (x) => (m.startsWith("base:") ? "" : x));

export function ChatData({ sid }: { sid: string }) {
  const { jobs } = useApp();
  const sampling = jobs.filter((j) => j.session_id === sid && j.kind === "sample" && j.experiment);
  const { data, error } = useResource<ChatData>(`/api/session/${sid}/data`, {
    events: (e) => e.type === "job.updated" && e.data?.state && e.data.state !== "running", poll: 30000,
  });
  const recipes = useRecipes(sid);
  const [task, setTask] = useState<string | null>(null);
  const [row, setRow] = useState<number | null>(null);
  if (error && !data) return <div className="now"><Empty title="Could not load the data">{error.message}</Empty></div>;
  if (!data) return <div className="now"><p className="faint"><span className="spinner" /> reading the data…</p></div>;
  const t = data.tasks, ts = data.training_set, tr = data.traces;
  const nothing = !t.training && !t.sealed && !ts && !tr.imported && !data.datasets.length;
  if (data.chat && !data.chat.started) {
    const has = [t.training ? `${t.training} tasks (${t.sealed} sealed)` : "", tr.imported ? `${tr.imported} trace examples` : "",
      data.datasets.length ? `${data.datasets.length} dataset${data.datasets.length > 1 ? "s" : ""}` : ""].filter(Boolean);
    return (
      <div className="now tabpage">
        <header className="now-head">
          <h1>What this chat learns from</h1>
          <p className="faint small">This tab fills in as this chat works: its data recipe, the training set it builds, and the tasks it uses.</p>
        </header>
        <TabPages sid={sid} tab="data" />
      {sampling.slice(0, 3).map((j) => <section className="now-card" key={j.id}><h2>{j.title}</h2>
        <p>{measured(j)?.passed ?? 0} verified passing attempts · dataset eligibility is applied separately</p>
        <p className="small muted">These are candidates. The counts below are what went into the built training set.</p>
      </section>)}
        <div className="quiet"><Monkey size={56} mood="sleeping" />
          <p>Nothing here yet: this chat has not started on data.</p>
          {has.length > 0 && <p className="faint small">Your project already has {has.join(", ")} for it to use. <a href="#/traces">See your trace examples</a></p>}
        </div>
      </div>
    );
  }

  const m = data.manifest?.available && data.manifest.output ? data.manifest : null;
  const sampleCards = sampling.slice(0, 3).map((j) => <section className="now-card" key={j.id}><h2>{j.title}</h2>
    <p>{measured(j)?.passed ?? 0} verified passing attempts · dataset eligibility is applied separately</p>
    <p className="small muted">These are candidates. The counts below are what went into the built training set.</p>
  </section>);
  return (
    <div className="now tabpage">
      <header className="now-head">
        <h1>What this chat learns from</h1>
        {m ? <p className="ev-answer">{dataAnswer(m)}</p>
          : nothing ? <p className="ev-answer">No data yet. Ask the agent to read your coding history and make tasks from it.</p>
          : <p className="ev-answer">{ts ? `${ts.examples} training examples are built, but this build recorded no manifest of how they were made.` : "No training set built yet. The agent builds it once the plan reaches training; what it can use is below."}</p>}
      </header>
      {recipes?.data && Object.keys(recipes.data).length > 0 && <RecipeCard title="The data recipe the agent chose" part={recipes.data} empty="" />}
      <TabPages sid={sid} tab="data" />
      {sampleCards}
      {m && <>
        <DataFlow m={m} />
        <Exclusions m={m} />
        <BeforeAfter m={m} />
        <FinalExamples m={m} onOpen={m.output?.kind === "rl" ? undefined : setRow} />
      </>}
      {ts && (m ? <details className="df-sec df-details"><summary><h2>Every training example · {ts.examples}</h2><span className="disclosure-caret" aria-hidden="true">▸</span></summary>
        <TrainingSet sid={sid} ts={ts} onOpen={setRow} bare /></details> : <TrainingSet sid={sid} ts={ts} onOpen={setRow} />)}
      {m && <RecipeDetails m={m} />}
      {!nothing && (
        <>
          {tr.imported > 0 && <TraceExamples />}
          {tr.error && <p className="err small">{tr.error}</p>}

          {t.items.length > 0 && <Tasks data={t} onOpen={setTask} />}

          {data.datasets.length > 0 && (
            <section className="now-card">
              <h2 className="label">Datasets</h2>
              <table className="table"><tbody>
                {data.datasets.map((d) => (
                  <tr key={d.name}><td><a href={`#/data/${encodeURIComponent(d.name)}`} className="mono">{d.name}</a></td>
                    <td className="num faint">{d.counts ? `${d.counts.train} train · ${d.counts.heldout} sealed` : ""}</td></tr>
                ))}
              </tbody></table>
            </section>
          )}
        </>
      )}
      {task && <TaskModal id={task} onClose={() => setTask(null)} />}
      {row !== null && <RowModal sid={sid} index={row} onClose={() => setRow(null)} />}
    </div>
  );
}

function TrainingSet({ sid, ts, onOpen, bare }: { sid: string; ts: NonNullable<ChatData["training_set"]>; onOpen: (i: number) => void; bare?: boolean }) {
  const [offset, setOffset] = useState(0);
  const PAGE = 25;
  const { data } = useResource<{ total: number; rows: RowShape[] }>(`/api/session/${sid}/data/rows?offset=${offset}&limit=${PAGE}`);
  const total = ts.sizes.reduce((a, b) => a + b, 0);
  return (
    <section className="now-card">
      {!bare && <h2 className="label">This chat's training set</h2>}
      <p className="small muted">
        {ts.examples} examples, about {k(total)} tokens
        {Object.keys(ts.models).length > 0 && <> (solved by {Object.entries(ts.models).map(([m, n]) => `${model(m)} ${n}`).join(", ")})</>}.
      </p>
      <Histogram values={ts.sizes} label="example size, tokens" format={k} />
      <table className="table fixed">
        <colgroup><col style={{ width: 44 }} /><col /><col style={{ width: 64 }} /><col style={{ width: 64 }} /><col style={{ width: 70 }} /></colgroup>
        <thead><tr><th>#</th><th>What was asked</th><th className="num">turns</th><th className="num">tools</th><th className="num">tokens</th></tr></thead>
        <tbody>
          {(data?.rows || []).map((r) => (
            <tr key={r.index} className="click" onClick={() => onOpen(r.index)}>
              <td className="faint mono small">{r.index + 1}</td>
              <td className="clip"><span className={`tag ${r.source}`}>{r.source}</span> {r.ask || <span className="faint">no request text</span>}</td>
              <td className="num">{r.turns}</td><td className="num">{r.tool_calls}</td><td className="num">{k(r.approx_tokens)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {data && data.total > PAGE && (
        <div className="row pager">
          <span className="small muted grow">{offset + 1}–{Math.min(offset + PAGE, data.total)} of {data.total}</span>
          <button className="btn sm" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE))}>Previous</button>
          <button className="btn sm" disabled={offset + PAGE >= data.total} onClick={() => setOffset(offset + PAGE)}>Next</button>
        </div>
      )}
    </section>
  );
}

function Tasks({ data, onOpen }: { data: ChatData["tasks"]; onOpen: (id: string) => void }) {
  const [repo, setRepo] = useState("");
  const [show, setShow] = useState<"all" | "solved" | "unsolved" | "untried">("all");
  const models = useMemo(() => Array.from(new Set(data.items.flatMap((t) => Object.keys(t.models)))).sort(), [data.items]);
  const items = data.items.filter((t) => {
    if (repo && t.repo !== repo) return false;
    const tries = Object.values(t.models);
    const solved = tries.some((m) => m.passed > 0);
    return show === "all" || (show === "solved" ? solved : show === "unsolved" ? tries.length > 0 && !solved : tries.length === 0);
  });
  return (
    <section className="now-card">
      <h2 className="label">Tasks</h2>
      <p className="small muted">Each is a real change from your history with a test that checks it. Sealed tasks only score models: nobody trains on them, and what they ask stays hidden here too.</p>
      <BarList bars={data.repos.map((r) => ({ key: r.repo, label: <span className="mono">{r.repo}</span>, value: r.training + r.sealed,
        text: `${r.training} + ${r.sealed} sealed` }))} />
      <div className="row wrap filters">
        <select className="select" value={repo} onChange={(e) => setRepo(e.target.value)} aria-label="Repository">
          <option value="">every repo</option>
          {data.repos.map((r) => <option key={r.repo} value={r.repo}>{r.repo}</option>)}
        </select>
        <div className="seg" role="group" aria-label="Show">
          {(["all", "solved", "unsolved", "untried"] as const).map((s) => <button key={s} className={show === s ? "on" : ""} onClick={() => setShow(s)}>{s}</button>)}
        </div>
        <span className="faint small">{items.length} shown</span>
      </div>
      <table className="table fixed">
        <colgroup><col /><col style={{ width: 78 }} />{models.map((m) => <col key={m} style={{ width: 92 }} />)}</colgroup>
        <thead><tr><th>Task</th><th className="num" title="lines the reference answer changes">lines</th>{models.map((m) => <th key={m} className="num clip" title={m}>{model(m)}</th>)}</tr></thead>
        <tbody>
          {items.map((t) => (
            <tr key={t.id} className="click" onClick={() => onOpen(t.id)}>
              <td className="clip"><span className="faint mono small">{t.repo}</span> {t.instruction}</td>
              <td className="num faint">{t.lines}</td>
              {models.map((m) => {
                const r = t.models[m];
                return <td key={m} className="num">{r ? <span className={!r.graded ? "muted" : r.passed ? "ok" : "err"}>{r.passed}/{r.graded} graded{r.ungraded ? ` · ${r.ungraded} ungraded` : ""}</span> : <span className="faint">·</span>}</td>;
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}

export function TaskModal({ id, onClose }: { id: string; onClose: () => void }) {
  const { data, error } = useAsync(() => api.get<TaskDetail>(`/api/task/${encodeURIComponent(id)}`), [id]);
  return (
    <Modal wide title={data ? <span className="mono small">{data.repo_name} · {data.id.slice(-12)}</span> : "Task"} onClose={onClose}>
      {error && <p className="err">{error}</p>}
      {!data && !error && <p className="faint"><span className="spinner" /> loading…</p>}
      {data && (
        <div className="task-detail">
          <h3 className="label">What it asks</h3>
          <Markdown text={data.instruction} />
          <dl className="kv">
            <dt>Check</dt><dd className="mono small">{data.test_command}</dd>
            <dt>Test files</dt><dd className="mono small">{data.test_files.join(", ") || "—"}</dd>
            <dt>Reference</dt><dd className="small">{data.files} files, {data.lines} lines changed</dd>
            <dt>Controls</dt><dd className="small">{data.controls ? <span className={data.controls.valid ? "ok" : "err"}>{data.controls.reason}</span> : "—"}</dd>
            <dt>When</dt><dd className="small">{data.created_at || "—"}</dd>
          </dl>
          <details><summary className="label">The reference answer</summary><Diff text={data.patch} /></details>
          <h3 className="label" style={{ marginTop: 18 }}>Attempts</h3>
          {data.attempts.length === 0 ? <p className="faint small">No model has tried it yet.</p> : data.attempts.map((a, i) => (
            <details key={i} className="attempt">
              <summary>
                <span className={a.passed == null ? "muted" : a.passed ? "ok" : "err"}>{a.passed == null ? "ungraded" : a.passed ? "passed" : "failed"}</span> {model(a.model)}
                <span className="faint small"> · {Math.round(a.seconds)}s · {a.tool_calls} tool calls · {k(a.tokens_out)} tokens out{a.end_reason ? ` · ${a.end_reason}` : ""}</span>
              </summary>
              {a.error && <pre className="err small">{a.error}</pre>}
              {a.patch ? <Diff text={a.patch} /> : <p className="faint small">It changed nothing.</p>}
            </details>
          ))}
        </div>
      )}
    </Modal>
  );
}

function Diff({ text }: { text: string }) {
  return (
    <pre className="diff">
      {text.split("\n").map((l, i) => (
        <span key={i} className={l.startsWith("+++") || l.startsWith("---") || l.startsWith("diff ") ? "h" : l.startsWith("+") ? "a" : l.startsWith("-") ? "d" : l.startsWith("@@") ? "h" : ""}>{l}{"\n"}</span>
      ))}
    </pre>
  );
}

function RowModal({ sid, index, onClose }: { sid: string; index: number; onClose: () => void }) {
  const { data, error } = useAsync(() => api.get<FullRow>(`/api/session/${sid}/data/rows/${index}`), [sid, index]);
  const text = (c: unknown) => (typeof c === "string" ? c : Array.isArray(c) ? c.map((p) => (p as { text?: string })?.text || "").join(" ") : c == null ? "" : JSON.stringify(c));
  return (
    <Modal wide title={`Example ${index + 1}`} onClose={onClose}>
      {error && <p className="err">{error}</p>}
      {!data && !error && <p className="faint"><span className="spinner" /> loading…</p>}
      {data && (
        <>
          <p className="small muted">{data.turns} model turns, {data.tool_calls} tool calls, about {k(data.approx_tokens)} tokens. The model learns to write every assistant turn.</p>
          <div className="turns">
            {data.messages.map((m, i) => (
              <div key={i} className={`turn ${m.role}`}>
                <span className="role label">{m.role}{m.name ? ` · ${m.name}` : ""}</span>
                <div className="content">
                  {text(m.content) && <div className="pre">{text(m.content)}</div>}
                  {(m.tool_calls || []).map((c, j) => (
                    <div key={j} className="call mono small"><b>{c.function?.name}</b> {String(c.function?.arguments || "").slice(0, 1200)}</div>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </>
      )}
    </Modal>
  );
}
