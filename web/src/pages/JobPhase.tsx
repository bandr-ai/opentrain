import { Job } from "../api";
import { dur, money, useNow } from "../ui";
import { useResource } from "../useResource";

// A running job in plain words: which phase it is in (read from its newest log lines), how long it has run and
// what it has cost so far. The raw lines stay one click away, folded, so a Modal upload path is never the headline.

const LOG_TAIL = 20; // read back this far for a phase line; show only the newest few
const SHOWN = 5;

/** The phase a running job is in, from its newest log lines (newest first wins), else from its detail. */
function phaseOf(job: Job, lines: string[]): string {
  void lines; // logs are diagnostics, not lifecycle evidence
  if (job.detail && !looksRaw(job.detail)) return job.detail;
  if (job.kind === "train" && job.loss != null) return `Training · loss ${job.loss.toFixed(3)}`;
  return "Waiting for a progress report";
}

function looksRaw(s: string): boolean {
  return /https?:\/\//.test(s) || /waiting for the model to answer/i.test(s);
}

/** What a job has cost so far, and whether that is an estimate or Modal's bill. */
function costLine(job: Job): string {
  const est = job.estimate_usd ? ` of about ${money(job.estimate_usd)}` : "";
  if (!job.cost_usd) return job.estimate_usd ? `about ${money(job.estimate_usd)} planned` : "";
  if (job.cost_source === "modal") return `${money(job.cost_usd)} · billed by Modal`;
  return job.state === "running" ? `≈${money(job.cost_usd)} so far${est} (estimate)` : `≈${money(job.cost_usd)} (estimate)`;
}

const NO_LINES: string[] = [];

/** A job's newest `tail` log lines, refetched on its events and, while it runs, every `every` ms. Nothing is
 *  fetched when `enabled` is false or there is no job. */
export function useJobTail(job: Pick<Job, "id" | "state"> | undefined, enabled = true,
  { tail = LOG_TAIL, every = 3000 }: { tail?: number; every?: number } = {}) {
  const id = job?.id;
  const running = job?.state === "running";
  const logs = useResource<{ lines: string[] }>(enabled && id ? `/api/job/${encodeURIComponent(id)}/logs?tail=${tail}` : null, {
    events: (e) => e.type.startsWith("job.") && e.data?.id === id,
    poll: running ? every : false,
  });
  return { lines: logs.data?.lines ?? NO_LINES, loading: logs.loading };
}

/** Phase, elapsed time, cost: the one line that says how a running job is doing. */
export function JobPhaseLine({ job, lines }: { job: Job; lines: string[] }) {
  const running = job.state === "running";
  const now = useNow(running);
  const started = job.time?.started || job.time?.created;
  const elapsed = started ? (running ? now - started : job.time?.ended ? job.time.ended - started : null) : null;
  const cost = costLine(job);
  const p = job.progress;
  const left = running && elapsed && elapsed > 20 && p != null && p > 0.03 && p < 0.999 ? Math.round(elapsed * (1 - p) / p) : null;
  return (
    <div className="job-phase">
      {running ? <span className="job-phase-t">{phaseOf(job, lines)}</span> : (
        <span className="job-phase-t">
          <span className={job.state === "succeeded" ? "ok" : job.state === "failed" ? "err" : "muted"}>{job.state}</span>
          {job.detail && !looksRaw(job.detail) ? <span className="muted">: {job.detail}</span> : null}
        </span>
      )}
      <span className="job-phase-meta small">
        {elapsed !== null && elapsed > 0 && <span>{dur(Math.round(elapsed))}{running ? "" : " total"}</span>}
        {left != null && <span>about {dur(left)} left</span>}
        {cost && <span>{cost}</span>}
      </span>
    </div>
  );
}

/** The newest log lines: the last few always in view (a running or failed job), more one click away, and
 *  the full log one link away. */
export function JobLogFold({ job, lines, full = true, peekLines = 3 }: { job: Job; lines: string[]; full?: boolean; peekLines?: number }) {
  if (!lines.length && job.state !== "running") return null;
  const peek = lines.slice(-peekLines);
  const live = job.state === "running" || job.state === "failed";
  return (
    <div className="job-log">
      {live && <pre className="logs peek" aria-live={job.state === "running" ? "polite" : "off"}>{peek.length ? peek.join("\n") : "No log lines yet."}</pre>}
      {lines.length > (live ? peekLines : 0) && (
        <details className="now-log">
          <summary className="faint small">{live ? "more of the log" : "log"}</summary>
          <pre className="logs">{lines.slice(-Math.max(SHOWN, peekLines * 3)).join("\n")}</pre>
        </details>
      )}
      {full && <a className="small" href={`#/jobs/${encodeURIComponent(job.id)}`}>Full log</a>}
    </div>
  );
}
