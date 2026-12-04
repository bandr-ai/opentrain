import { TaskModal } from "./ChatData";
import { useEffect, useState } from "react";
import { api, events, Job } from "../api";
import { dur, money, toast, toastError, useNow } from "../ui";
import { useJobTail } from "./JobPhase";

/** One presentation for the same experiment in Live, Runs, chat and detail. */
export function measured(job: Job) {
  const rows = job.experiment?.attempts;
  if (rows) {
    const count = (key: string) => rows.filter((r) => r.outcome === key).length;
    return { passed: count("passed"), failed: count("failed"), ungraded: count("ungraded"),
      graded: count("passed") + count("failed"), expected: job.experiment!.expected,
      missing: count("unreported"), cancelled: count("cancelled") };
  }
  const r = job.result;
  if (r && typeof r.passed === "number") {
    const graded = job.kind === "eval" ? r.tasks : (r.attempts ?? 0) - (r.ungraded ?? 0);
    return { passed: r.passed, failed: graded - r.passed, graded, ungraded: r.ungraded ?? 0,
      expected: r.attempts ?? (r.tasks ?? 0) + (r.ungraded ?? 0), missing: 0, cancelled: 0 };
  }
  return null;
}

export function Outcome({ job }: { job: Job }) {
  const m = measured(job);
  if (!m) return <span className="muted">{job.kind === "train" ? "Model improvement requires evaluation" : "No measured result yet"}</span>;
  return <span className="experiment-outcome">
    <b>{m.graded ? `${m.passed}/${m.graded} graded attempts passed` : "Model quality not measured"}</b>
    {m.ungraded > 0 && <span> · {m.ungraded} ungraded</span>}
    {m.missing > 0 && <span> · {m.missing} unreported</span>}
    {m.cancelled > 0 && <span> · {m.cancelled} cancelled</span>}
  </span>;
}

export function experimentCost(job: Job) {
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
  const title = job.state === "succeeded" ? "Execution completed" : job.state === "failed" ? "Execution failed" : job.state === "cancelled" ? "Cancelled" : job.detail === "cancelling" ? "Stopping…" : "Running";
  return <section className="experiment" aria-label={job.title}>
    <header className="experiment-head"><div><b>{job.title}</b><p className="small muted">{job.kind === "eval" ? "Measure the model on held-out tasks" : "Collect verified solutions for training"}</p></div>
      <span className="experiment-state">{title}</span></header>
    <Outcome job={job} />
    {exp ? <>
      <div className="experiment-counts">
        <span><b>{complete}/{exp.expected}</b> finished</span><span><b>{active}</b> active</span><span><b>{queued}</b> queued</span>
      </div>
      {running && <p className={`small ${stale ? "warn" : "muted"}`}>
        {stale ? "Telemetry unavailable · showing last observation" : age != null && age >= 60 ? "No recent progress reported" : "Receiving experiment updates"}
        {age != null && <> · Last progress {dur(age)} ago</>}
      </p>}
      {!compact && <div className="experiment-attempts">
        {rows.slice(0, limit).map((r) => <details key={r.id} className="experiment-attempt">
          <summary><span>{r.task} <span className="faint">· attempt {r.attempt}</span></span>
            <span>{r.stage === "finished" ? r.outcome : LABEL[r.stage] || r.stage}</span>
            {running && !["queued", "finished", "cancelled", "unreported"].includes(r.stage) && <span className="faint">{dur(Math.max(0, now - r.since))} in stage</span>}
          </summary>
          <p className="small muted">{r.reason ? `Evidence: ${r.reason.replace(/_/g, " ")}. ` : "Observed from runner lifecycle events. "}
            {exp.sealed ? "Held-out task contents remain sealed." : "Pass/fail comes from the task verifier, independently of runner completion."}</p>
          {!exp.sealed && <button className="btn sm ghost" onClick={() => setTask(r.task)}>Inspect task and saved attempts</button>}
          <p className="small faint">Stage observed {new Date(r.since * 1000).toLocaleTimeString()}</p>
        </details>)}
        {rows.length > limit && <button className="btn sm ghost" onClick={() => setLimit(limit + 50)}>Show more attempts ({rows.length - limit} remaining)</button>}
      </div>}
    </> : <p className="small muted">Detailed progress is unavailable for this run. No attempt stages have been inferred from its log.</p>}
    {job.error && <p className="err small">{job.error}</p>}
    {job.state !== "running" && job.kind === "sample" && <p className="small muted">Passing attempts are candidates for training. Retained examples and exclusions appear in Data after filtering.</p>}
    <footer className="experiment-foot"><span>{experimentCost(job)}</span>
      <span>{job.time?.started ? `${dur((job.time.ended ?? now) - job.time.started)} total` : ""}</span>
      <a href={exp ? `#/a/experiment-${encodeURIComponent(job.id.toLowerCase())}` : `#/jobs/${encodeURIComponent(job.id)}`}>View experiment</a>
      {!running && job.session_id && <button className="btn sm ghost" onClick={() => api.post(`/api/session/${job.session_id}/prompt`, {
        text: `Retry experiment ${job.id} (${job.title}) as a new execution, preserving the previous results. Check its recorded failure and the approved plan and budget before starting.`,
      }).then(() => toast("Retry requested in the conversation")).catch(toastError)}>Request retry</button>}
      {running && <button className="btn sm ghost" disabled={job.detail === "cancelling"} onClick={() => api.post(`/api/job/${job.id}/cancel`).catch(toastError)}>Cancel experiment</button>}
    </footer>
    {task && <TaskModal id={task} onClose={() => setTask(null)} />}
    {!compact && <details onToggle={(e) => setShowLogs(e.currentTarget.open)}>
      <summary className="small muted">Diagnostic log</summary>
      <pre className="logs">{logs.lines.length ? logs.lines.join("\n") : exp?.sealed ? "Only safe lifecycle evidence is exposed for held-out evaluation." : "No diagnostic lines received yet."}</pre>
    </details>}
  </section>;
}
