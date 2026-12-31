import { Job } from "../api";
import { api } from "../api";
import { dur, Icon, pct, reached, toastError, useNow } from "../ui";
import { useApp } from "../App";
import { modelName } from "./ModelPicker";
import { TrainCharts } from "./trainCharts";
import { experimentCost } from "./Experiment";

/** Unknown progress is a distinct state, never a moving progress bar or a guessed location/cost. */
export function ActivityCard({ job, compact = false }: { job: Job; compact?: boolean }) {
  const running = job.state === "running";
  const now = useNow(running);
  const { models } = useApp();
  const on = job.runs_on ? modelName(job.runs_on, models) : "";
  const monitor = job.kind === "command" && job.pid != null;
  const known = job.progress != null;
  const said = job.detail !== "cancelling" && job.detail;
  const elapsed = job.time?.started ? dur((job.time.ended ?? now) - job.time.started) : "";
  const status = job.detail === "cancelling" ? "Stopping" : running ? monitor ? "Following a process" : "Running" : job.state === "succeeded" ? "Completed" : job.state;
  if (compact) return <div className="job-reference">
    <Icon name={monitor ? "terminal" : "activity"} />
    <div><a href={`#/jobs/${job.id}`}>{job.title}</a><span title={job.runs_on}>{status}{on ? ` · ${on}` : ""}{known ? ` · ${reached(job)}` : ""}</span></div>
    <a className="job-reference-open" href={`#/jobs/${job.id}`}>Details ↗</a>
  </div>;
  return <article className="activity-card">
    <header><span className="activity-emblem"><Icon name={monitor ? "terminal" : "activity"} /></span>
      <div><h2>{monitor ? "Followed process" : job.title}</h2><span className="activity-status">{status}</span></div>
      <span className="activity-time">{elapsed}</span></header>
    {running && !known && <div className="activity-unknown">
      <span className="unknown-mark" aria-hidden="true">?</span><div><h3>{monitor ? "No task results here" : said || "Progress is not reported"}</h3>
        <p>{monitor ? "OpenTrain follows this process but cannot see which tasks it finished; its log shows how far it got." : said ? "How much of the run that is, it has not said." : "This run has not said how far along it is yet."}</p></div>
    </div>}
    {known && <div className="activity-measured"><strong>{pct(job.progress)}</strong><span>{job.progress_of ? `of ${job.progress_of}` : "reported progress"}</span>
      <div className="observed-progress" role="progressbar" aria-label={job.progress_of ? `Progress of ${job.progress_of}` : "Reported progress"} aria-valuenow={Math.round(job.progress! * 100)} aria-valuemin={0} aria-valuemax={100}><i style={{ width: `${job.progress! * 100}%` }} /></div></div>}
    {job.counts && <div className="activity-counts"><span><b>{job.counts.kept}</b> kept</span><span><b>{job.counts.tried}</b> tried</span><span><b>{Object.values(job.counts.dropped).reduce((a, b) => a + b, 0)}</b> excluded</span></div>}
    <TrainCharts job={job} />
    {job.error && <p className="err">{job.error}</p>}
    <footer><a href={`#/jobs/${job.id}`}>{monitor ? "Inspect process" : "Inspect run"} ↗</a>
      <span className="grow" />{running && <button className="btn sm ghost" disabled={job.detail === "cancelling" || !!job.stopping} title={job.stopping ? `Stopping ${job.stopping}` : "Stop: training ends at its next step and keeps its adapter where the trainer can (Modal); elsewhere it is cancelled"} onClick={() => api.post(`/api/job/${job.id}/cancel?keep=1`).catch(toastError)}>Stop</button>}</footer>
    <details className="activity-details"><summary>Technical details</summary>
      <dl><dt>Run</dt><dd>{job.title}</dd>{job.pid != null && <><dt>Tracked PID</dt><dd>{job.pid}</dd></>}
        {on && <><dt>Runs on</dt><dd>{on}</dd></>}
        {job.model && <><dt>Model</dt><dd>{job.model}</dd></>}
        <dt>Spend</dt><dd>{experimentCost(job)}</dd></dl>
    </details>
  </article>;
}
