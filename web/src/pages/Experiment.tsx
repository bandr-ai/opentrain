import { TaskModal } from "./ChatData";
import { useEffect, useState } from "react";
import { api, events, Job } from "../api";
import { dur, Icon, money, toast, toastError, useNow } from "../ui";
import { useJobTail } from "./JobPhase";
import { costText, JobEvidence } from "../evidence";

/** One presentation for the same experiment in Live, Runs, chat and detail. */
export function measured(job: Job) {
  const rows = job.experiment?.attempts;
  if (rows) {
    const count = (key: string) => rows.filter((r) => r.outcome === key).length;
    return { unit: "attempts" as const, passed: count("passed"), failed: count("failed"), ungraded: count("ungraded"),
      graded: count("passed") + count("failed"), expected: job.experiment!.expected,
      missing: count("unreported"), cancelled: count("cancelled") };
  }
  const r = job.result;
  if (r && typeof r.passed === "number") {
    // an eval's result counts graded tasks; a sampling job's counts attempts: the label says which
    const graded = job.kind === "eval" ? r.tasks : (r.attempts ?? 0) - (r.ungraded ?? 0);
    return { unit: job.kind === "eval" ? "tasks" as const : "attempts" as const, passed: r.passed, failed: graded - r.passed, graded, ungraded: r.ungraded ?? 0,
      expected: r.attempts ?? (r.tasks ?? 0) + (r.ungraded ?? 0), missing: 0, cancelled: 0 };
  }
  return null;
}

export function Outcome({ job }: { job: Job }) {
  const m = measured(job);
  if (!m) return <span className="muted">{job.kind === "train" ? "Score the trained model to see whether it improved" : "No measured result yet"}</span>;
  return <span className="experiment-outcome">
    <b>{m.graded ? `${m.passed}/${m.graded} graded ${m.unit} passed` : `No ${m.unit === "tasks" ? "task" : "attempt"} graded yet`}</b>
    {m.ungraded > 0 && <span> · {m.ungraded} ungraded</span>}
    {m.missing > 0 && <span> · {m.missing} unreported</span>}
    {m.cancelled > 0 && <span> · {m.cancelled} cancelled</span>}
  </span>;
}

export function experimentCost(job: Job) {
  const cs = (job as Job & JobEvidence).cost_status;
  if (cs) return costText(cs, money);
  if (job.cost_usd != null && job.cost_source) return `${job.cost_source === "estimate" ? "≈" : ""}${money(job.cost_usd)} · ${job.cost_source === "estimate" ? "estimated compute spend" : `${job.cost_source} recorded spend`}`;
  return job.estimate_usd ? `${money(job.estimate_usd)} planned · spend not recorded` : "Spend not recorded";
}

const LABEL: Record<string, string> = { queued: "Queued", preparing: "Preparing environment", solving: "Solving",
  verifying: "Verifying", finished: "Finished", cancelled: "Cancelled", unreported: "No final report" };

export function ExperimentCard({ job, compact = false }: { job: Job; compact?: boolean }) {
  const [connected, setConnected] = useState(events.connected);
  useEffect(() => events.onConnection(setConnected), []);
  const running = job.state === "running";
  const now = useNow(running);
  const exp = job.experiment;
  const [limit, setLimit] = useState(20);
  const [task, setTask] = useState<string | null>(null);
  const [showLogs, setShowLogs] = useState(false);
  const logs = useJobTail(job, showLogs);
  const rows = exp?.attempts ?? [];
  const complete = rows.filter((r) => r.stage === "finished").length;
  const active = rows.filter((r) => ["preparing", "solving", "verifying"].includes(r.stage)).length;
  const queued = rows.filter((r) => r.stage === "queued").length;
  const age = exp ? Math.max(0, now - exp.last_activity) : null;
  const stale = running && (!connected || (exp && now - exp.heartbeat > 20));
  const title = job.state === "succeeded" ? "Finished" : job.state === "failed" ? "Failed" : job.state === "cancelled" ? "Cancelled" : job.detail === "cancelling" ? "Stopping…" : "Running";
  const result = measured(job);
  if (compact) return <div className="job-reference">
    <Icon name="activity" /><div><a href={`#/jobs/${job.id}`}>{job.title}</a>
      {result && result.graded > 0 ? <Outcome job={job} /> : <span>{exp ? `${complete}/${exp.expected} finished` : title}</span>}</div>
    <a className="job-reference-open" href={`#/jobs/${job.id}`}>Results ↗</a>
  </div>;
  return <section className="experiment" aria-label={job.title}>
    <header className="experiment-head"><div><span className="experiment-kind">{job.kind === "eval" ? "Held-out evaluation" : "Training attempts"}</span><h2>{job.title}</h2></div>
      <span className={`experiment-state ${job.state === "failed" ? "is-error" : ""}`}>{title}</span></header>
    {exp ? <>
      <div className="experiment-numbers">
        <div role="group" aria-label={`${complete}/${exp.expected} attempts finished`}><strong>{complete}<small>/{exp.expected}</small></strong><span>Finished</span></div>
        <div role="group" aria-label={`${result!.passed}/${result!.graded} graded attempts passed`}><strong>{result!.graded ? result!.passed : "—"}<small>{result!.graded ? `/${result!.graded}` : ""}</small></strong><span>Graded passed</span></div>
        <div><strong>{active}</strong><span>Active <small>· {queued} queued</small></span></div>
      </div>
      <div className="attempt-map" role="img" aria-label={`${complete} finished, ${active} active, ${queued} queued`}>
        {rows.length <= 96 ? rows.map((r) => <span key={r.id} className={`attempt-mark mark-${r.stage === "finished" ? r.outcome : r.stage}`} title={`${r.task}: ${r.stage === "finished" ? r.outcome : LABEL[r.stage] || r.stage}`} />) :
          ["passed", "failed", "ungraded", "preparing", "solving", "verifying", "queued", "cancelled", "unreported"].map((state) => {
            const n = rows.filter((r) => (r.stage === "finished" ? r.outcome : r.stage) === state).length;
            return n ? <span key={state} className={`attempt-mark mark-${state}`} style={{ flex: n }} title={`${n} ${state}`} /> : null;
          })}
      </div>
      <div className="attempt-map-legend"><span><i className="mark-passed" />Passed</span><span><i className="mark-failed" />Failed</span><span><i className="mark-solving" />Working</span><span><i className="mark-queued" />Queued</span>
        {result!.ungraded > 0 && <span className="warn">{result!.ungraded} ungraded</span>}{result!.missing > 0 && <span className="warn">{result!.missing} unreported</span>}
      </div>
      <div className="experiment-attempts">
        {rows.slice(0, limit).map((r) => <details key={r.id} className="experiment-attempt">
          <summary><span className={`attempt-status mark-${r.stage === "finished" ? r.outcome : r.stage}`} aria-hidden="true">{r.outcome === "passed" ? "✓" : r.outcome === "failed" ? "×" : r.stage === "queued" ? "·" : "•"}</span>
            <span className="attempt-name">{r.task}<small>Attempt {r.attempt}</small></span>
            <span className="attempt-stage">{r.stage === "finished" ? r.outcome : LABEL[r.stage] || r.stage}</span>
            {running && !["queued", "finished", "cancelled", "unreported"].includes(r.stage) && <span className="attempt-age">{dur(Math.max(0, now - r.since))}</span>}
            <span className="disclosure-caret">▸</span>
          </summary>
          <div className="attempt-evidence"><p>{r.reason ? `Decided by: ${r.reason.replace(/_/g, " ")}.` : "No final verdict yet."}</p>
          {!exp.sealed && <button className="btn sm ghost" onClick={() => setTask(r.task)}>Inspect task & attempts ↗</button>}
          <span className="small muted">Observed {new Date(r.since * 1000).toLocaleTimeString()}</span></div>
        </details>)}
        {rows.length > limit && <button className="btn sm ghost" onClick={() => setLimit(limit + 50)}>Show {Math.min(50, rows.length - limit)} more attempts</button>}
      </div>
      {running && <p className={`experiment-freshness ${stale ? "warn" : "muted"}`}>
        {stale ? "Live updates lost" : age != null && age >= 60 ? "No recent progress" : "Live updates on"}
        {age != null && <> · last progress {dur(age)} ago</>}
      </p>}
    </> : <div className="activity-unknown"><span className="unknown-mark" aria-hidden="true">{job.state === "failed" ? "!" : "?"}</span>
      <div><h3>{job.state === "failed" ? "No result recorded" : "Progress unavailable"}</h3><p>{job.state === "failed" ? "The job failed before it recorded a result; its log below says why." : "This job does not report progress attempt by attempt."}</p></div></div>}
    <footer className="experiment-foot"><span>{job.time?.started ? `${dur((job.time.ended ?? now) - job.time.started)} elapsed` : ""}</span><span className="grow" />
      {!running && job.session_id && <button className="btn sm ghost" onClick={() => api.post(`/api/session/${job.session_id}/prompt`, {
        text: `Run job ${job.id} (${job.title}) again as a new job, keeping the earlier results. Read why it failed and check the approved plan and its estimate first.`,
        said: "",
      }).then(() => toast("Retry requested in the conversation")).catch(toastError)}>Request retry</button>}
      {running && <button className="btn sm ghost" disabled={job.detail === "cancelling" || !!job.stopping} title={job.stopping ? `Stopping ${job.stopping}` : "Stop: training ends at its next step and keeps its adapter where the trainer can (Modal); elsewhere it is cancelled"} onClick={() => api.post(`/api/job/${job.id}/cancel?keep=1`).catch(toastError)}>Stop</button>}
    </footer>
    <details className="experiment-diagnostics" onToggle={(e) => setShowLogs(e.currentTarget.open)}><summary>Run details & log</summary>
      <p>{experimentCost(job)}</p>{job.error && <p className="err">{job.error}</p>}
      <pre className="logs">{logs.lines.length ? logs.lines.join("\n") : "This job wrote no log lines."}</pre>
    </details>
    {task && <TaskModal id={task} onClose={() => setTask(null)} />}
  </section>;
}
