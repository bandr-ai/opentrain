import { api, Job, RunStep } from "../api";
import { dur, toastError, useNow } from "../ui";

// A recipe run (`run recipe`): one approval, then the platform scores the base, trains, scores the new version and
// gates it, with nobody chatting each step through. These views draw the run from its own job record (`run`): the
// steps the executor walks, never a second account of them.

export const isRun = (j: Job) => j.kind === "recipe_run";

/** The chat's recipe run that is going, if one is. */
export function runningRun(jobs: Job[], sid?: string | null): Job | undefined {
  return sid ? jobs.find((j) => isRun(j) && j.state === "running" && (j.chat_id ?? j.session_id) === sid) : undefined;
}

const MARK: Record<RunStep["state"], string> = { waiting: "○", running: "◐", done: "✓", reused: "↺", failed: "✗", cancelled: "–" };
const ENDED: Record<string, string> = { succeeded: "Recipe run finished", failed: "Recipe run stopped at a step", cancelled: "Recipe run stopped" };

function score(x?: number | null) {
  return typeof x === "number" ? x.toFixed(3) : "";
}

function said(s: RunStep): string {
  if (s.state === "reused") return s.version ? `reused ${s.version}` : `reused score ${score(s.score)}`;
  if (s.state === "failed") return (s.error || "failed").slice(0, 160);
  if (s.id === "train" && s.version) return s.version;
  if (s.id === "compare" && s.verdict) {
    if (s.verdict.practice) return "practice slice: the final is your call";
    return s.verdict.gate_would_pass ? "the gate would pass it" : "the gate would refuse it";
  }
  if (typeof s.score === "number") return `${score(s.score)}${s.rows ? ` on ${s.rows} rows` : ""}`;
  return s.state === "running" ? "running" : "";
}

function useElapsed(job: Job) {
  const on = job.state === "running";
  const now = useNow(on);
  const start = job.time?.started || job.time?.created || now;
  return dur(Math.max(0, (job.time?.ended ?? now) - start)) || "0s";
}

/** The run, step by step: in the chat where `run recipe` was called, and in Live while it goes. */
export function RunCard({ job }: { job: Job }) {
  const on = job.state === "running";
  const elapsed = useElapsed(job);
  const r = job.run;
  const steps = r?.steps || [];
  const b = steps.find((s) => s.id === "baseline")?.score, a = steps.find((s) => s.id === "eval")?.score;
  const page = steps.find((s) => s.id === "compare")?.page;
  return (
    <section className={`run-card ${on ? "on" : job.state}`} aria-label={on ? "Recipe run in progress" : ENDED[job.state] || "Recipe run"}>
      <header>
        <span className={`live-dot ${on ? "on" : job.state === "failed" ? "warn" : ""}`} aria-hidden="true" />
        <b>{on ? `Running the recipe${r?.dataset ? ` on ${r.dataset}` : ""}` : ENDED[job.state] || "Recipe run"}</b>
        {r?.method && <span className="faint">{r.method}</span>}
        <span className="run-time">{elapsed}</span>
        {on && <button type="button" className="btn sm ghost" disabled={job.detail === "cancelling"}
          onClick={() => api.post(`/api/job/${job.id}/cancel`).catch(toastError)}>{job.detail === "cancelling" ? "Stopping…" : "Stop"}</button>}
      </header>
      {steps.length > 0 && <ol className="run-steps">
        {steps.map((s) => (
          <li key={s.id} className={`run-${s.state}`}>
            <span className="run-mark" aria-hidden="true">{MARK[s.state] || "○"}</span>
            <span className="run-label">{s.label}</span>
            <span className="run-said">{said(s)}</span>
          </li>
        ))}
      </ol>}
      {typeof a === "number" && typeof b === "number" && <p className="run-result">
        <b>{score(b)} → {score(a)}</b> <span className="faint">({a - b >= 0 ? "+" : ""}{(a - b).toFixed(3)})</span>
        {page && <> · <a href={`#/a/${page}`}>Comparison</a></>}
      </p>}
      {on && <p className="run-note">One approval covers every step. The agent picks up when it ends or a step fails.</p>}
      {!on && job.state !== "succeeded" && job.error && <p className="run-note">{job.error.slice(0, 300)}</p>}
    </section>
  );
}

/** Above the message box while the agent waits for the run: the chat is not idle. */
export function RunWaiting({ job }: { job: Job }) {
  const elapsed = useElapsed(job);
  const now = job.run?.steps?.find((s) => s.state === "running");
  return (
    <div className="working research-waiting" role="status" aria-live="polite">
      <span className="working-dot" aria-hidden="true" />
      <div className="working-main"><div><b>Running the recipe</b><span className="faint"> · {elapsed}{now ? ` · ${now.label.toLowerCase()}` : ""}</span></div></div>
    </div>
  );
}
