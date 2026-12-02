import { Job } from "../api";
import { dur, money, useNow } from "../ui";
import { useResource } from "../useResource";

// A running job in plain words: which phase it is in (read from its newest log lines), how long it has run and
// what it has cost so far. The raw lines stay one click away, folded, so a Modal upload path is never the headline.

const LOG_TAIL = 20; // read back this far for a phase line; show only the newest few
const SHOWN = 5;

/** The phase a running job is in, from its newest log lines (newest first wins), else from its detail. */
export function phaseOf(job: Job, lines: string[]): string {
  for (let i = lines.length - 1; i >= 0; i--) {
    const p = phaseOfLine(lines[i]);
    if (p) return p;
  }
  const d = (job.detail || "").trim();
  if (d && !looksRaw(d)) return d;
  return job.kind === "train" ? "Starting the training run" : "Starting";
}

function phaseOfLine(raw: string): string | null {
  const line = raw.trim();
  if (!line) return null;
  let m = line.match(/\bstep (\d+)\s*\/\s*(\d+)/i);
  if (m && !/cancelled/i.test(line)) {
    const loss = line.match(/loss[=\s]+([\d.]+)/i);
    return `Training: step ${m[1]}/${m[2]}${loss ? `, loss ${Number(loss[1]).toFixed(3)}` : ""}`;
  }
  m = line.match(/\[(\d+)\s*\/\s*(\d+)\]/);
  if (m) return `Working: ${m[1]} of ${m[2]}`;
  if (/model ready/i.test(line)) return "Model ready: starting the work";
  m = line.match(/waiting for the model[^(]*\((\d+)s/i);
  if (m) return `Getting a GPU and loading the model (${minutes(Number(m[1]))})`;
  if (/waiting for the model/i.test(line)) return "Getting a GPU and loading the model";
  m = line.match(/container up(?: on ([^:]+))?/i);
  if (m) return `Training: container up${m[1] ? ` on ${m[1].trim()}` : ""}, starting`;
  if (/deploying/i.test(line)) return "Deploying the model server";
  if (/build(ing)? (the )?image|image build/i.test(line)) return "Building the container image";
  if (/upload/i.test(line)) return "Uploading files to the cluster";
  return null;
}

/** A log line, not something to show as the headline: a path, a Modal URL, a stack frame. */
function looksRaw(s: string): boolean {
  return /(^|\s)\/[\w.-]+\/[\w./-]+/.test(s) || /https?:\/\//.test(s) || /upload/i.test(s);
}

function minutes(s: number): string {
  return s < 60 ? `${s}s` : `${Math.round(s / 60)}m`;
}

/** What a job has cost so far, and whether that is an estimate or Modal's bill. */
export function costLine(job: Job): string {
  const est = job.estimate_usd ? ` of about ${money(job.estimate_usd)}` : "";
  if (!job.cost_usd) return job.estimate_usd ? `about ${money(job.estimate_usd)} planned` : "";
  if (job.cost_source === "modal") return `${money(job.cost_usd)} · billed by Modal`;
  return job.state === "running" ? `≈${money(job.cost_usd)} so far${est} (estimate)` : `≈${money(job.cost_usd)} (estimate)`;
}

/** The job's newest log lines, refetched on its events and, while it runs, every few seconds. Nothing is
 *  fetched when `enabled` is false. */
export function useJobTail(job: Job, enabled = true) {
  const running = job.state === "running";
  const logs = useResource<{ lines: string[] }>(enabled ? `/api/job/${encodeURIComponent(job.id)}/logs?tail=${LOG_TAIL}` : null, {
    events: (e) => e.type.startsWith("job.") && e.data?.id === job.id,
    poll: running ? 3000 : false,
  });
  return { lines: logs.data?.lines ?? [], loading: logs.loading };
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
