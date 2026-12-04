import { ReactNode, useEffect, useState } from "react";
import { api, events, ExperimentAttempt, Job } from "../api";
import { dur, money, toastError, useNow } from "../ui";
import { SketchBox } from "../sketch";
import { Curve } from "./Board";

// The job running now, readable in one look: what it is, how far, what each attempt is doing this second,
// and whether updates are still arriving. Nothing to read twice and nothing to ask the agent.

type Cell = "queued" | "preparing" | "solving" | "verifying" | "passed" | "failed" | "ungraded" | "cancelled" | "unreported";

const CELL: Record<Cell, { label: string; mark: string }> = {
  passed: { label: "passed", mark: "✓" }, failed: { label: "failed", mark: "✕" }, ungraded: { label: "no verdict", mark: "?" },
  solving: { label: "solving", mark: "" }, verifying: { label: "grading", mark: "" }, preparing: { label: "starting", mark: "" },
  queued: { label: "waiting", mark: "" }, cancelled: { label: "stopped", mark: "–" }, unreported: { label: "no report", mark: "?" },
};
const ACTIVE = new Set<Cell>(["preparing", "solving", "verifying"]);
const LANE: { cell: Cell; label: string }[] = [{ cell: "preparing", label: "container" }, { cell: "solving", label: "model" }, { cell: "verifying", label: "tests" }];

/** Three stops every attempt passes through, the current one lit: a status you read by position, not by words. */
function Lane({ cell }: { cell: Cell }) {
  const at = LANE.findIndex((l) => l.cell === cell);
  return <span className="lr-lane" aria-label={`at ${LANE[at]?.label ?? cell}`}>
    {LANE.map((l, i) => <i key={l.cell} className={i < at ? "past" : i === at ? "here" : ""} title={l.label} />)}
  </span>;
}

type Row = ExperimentAttempt & { cell: Cell };

/** One line on what an attempt is doing this second, from the agent's own stream when there is one. */
function doingText(c: Row): ReactNode {
  const d = c.doing;
  if (c.cell === "verifying") return "running the tests";
  if (c.cell === "preparing") return d?.tool === "setup" ? "installing the agent in the container" : c.phase === "starting Docker" ? "starting the Docker container" : "getting ready";
  if (!d) return "model working";
  if (d.tool === "thinking") return "thinking…";
  if (d.tool === "done") return "finished, handing over to the tests";
  if (d.tool === "bash") return d.detail ? <><span className="lr-verb">running</span> <code>{d.detail}</code></> : "running a command";
  if (d.tool === "read") return d.detail ? <><span className="lr-verb">reading</span> <code>{d.detail}</code></> : "reading a file";
  if (d.tool === "edit" || d.tool === "write") return d.detail ? <><span className="lr-verb">editing</span> <code>{d.detail}</code></> : "editing a file";
  return d.detail ? <><span className="lr-verb">{d.tool}</span> <code>{d.detail}</code></> : `using ${d.tool}`;
}

const ORDER: Cell[] = ["passed", "failed", "ungraded", "verifying", "solving", "preparing", "queued", "cancelled", "unreported"];

const cellOf = (stage: string, outcome: string): Cell =>
  (stage === "finished" ? (outcome === "passed" || outcome === "failed" ? outcome : "ungraded") : stage) as Cell;

export function LiveRun({ job }: { job: Job }) {
  const [connected, setConnected] = useState(events.connected);
  useEffect(() => events.onConnection(setConnected), []);
  const running = job.state === "running";
  const now = useNow(running);
  const started = job.time?.started;
  const elapsed = started ? (job.time?.ended ?? now) - started : 0;
  const exp = job.experiment;

  const stop = running && <button className="btn sm ghost" disabled={job.detail === "cancelling"}
    onClick={() => api.post(`/api/job/${job.id}/cancel`).catch(toastError)}>{job.detail === "cancelling" ? "Stopping…" : "Stop"}</button>;

  const head = (
    <header className="lr-head">
      <span className={`lr-live ${running ? "on" : ""}`} aria-hidden="true" />
      <h2 className="sk-hand">{job.title}</h2>
      <span className="lr-clock">{dur(elapsed) || "0s"}</span>
      {stop}
    </header>
  );

  if (exp) {
    const cells = exp.attempts.map((a) => ({ ...a, cell: cellOf(a.stage, a.outcome) }));
    const n = (c: Cell) => cells.filter((x) => x.cell === c).length;
    const done = cells.filter((x) => ["passed", "failed", "ungraded", "cancelled", "unreported"].includes(x.cell)).length;
    const graded = n("passed") + n("failed");
    const quiet = running ? Math.max(0, now - exp.last_activity) : 0;
    const stale = running && (!connected || now - exp.heartbeat > 20);
    const busy = (["preparing", "solving", "verifying"] as Cell[]).filter((c) => n(c) > 0);
    return (
      <SketchBox seed={job.id} fill="var(--raised)" className="lr" as="section" aria-label={`${job.title}, running`}>
        {head}
        <div className="lr-figs">
          <div className="lr-fig lr-main"><b className="sk-hand">{done}<small>/{exp.expected}</small></b><span>done</span></div>
          <div className="lr-fig good"><b className="sk-hand">{n("passed")}</b><span>passed{graded ? ` of ${graded}` : ""}</span></div>
          <div className="lr-fig bad"><b className="sk-hand">{n("failed")}</b><span>failed</span></div>
          {running && <div className="lr-fig busy"><b className="sk-hand">{n("preparing") + n("solving") + n("verifying")}</b><span>working now</span></div>}
        </div>
        <div className={`lr-grid ${cells.length > 60 ? "dense" : ""}`} role="img"
          aria-label={ORDER.filter((c) => n(c)).map((c) => `${n(c)} ${CELL[c].label}`).join(", ")}>
          {cells.map((c) => <span key={c.id} className={`lr-cell c-${c.cell}`}
            title={`${c.task}${c.attempt > 1 ? ` · try ${c.attempt}` : ""}: ${CELL[c.cell].label}${running && ["preparing", "solving", "verifying"].includes(c.cell) ? ` for ${dur(Math.max(0, now - c.since))}` : ""}`}>
            {CELL[c.cell].mark}</span>)}
        </div>
        {running && cells.some((c) => ACTIVE.has(c.cell)) && (
          <ul className="lr-now" aria-label="Attempts in progress">
            {cells.filter((c) => ACTIVE.has(c.cell)).sort((a, b) => a.since - b.since).slice(0, 8).map((c) => (
              <li key={c.id} className={`lr-row c-${c.cell}`}>
                <Lane cell={c.cell} />
                <div className="lr-row-main">
                  <b>{c.task}{c.attempt > 1 ? <small> · try {c.attempt}</small> : null}</b>
                  <span className="lr-doing">{doingText(c)}</span>
                </div>
                <span className="lr-row-side">{c.doing?.steps ? <span className="lr-steps">{c.doing.steps} steps</span> : null}
                  <span className="lr-age">{dur(Math.max(0, now - c.since)) || "0s"}</span></span>
              </li>
            ))}
          </ul>
        )}
        <div className="lr-key">
          {ORDER.filter((c) => n(c)).map((c) => <span key={c}><i className={`lr-cell c-${c}`} />{n(c)} {CELL[c].label}</span>)}
        </div>
        {running && <p className={`lr-pulse ${stale || quiet > 180 ? "warn" : ""}`}>
          {stale ? "Updates stopped arriving" : busy.length ? busy.map((c) => `${n(c)} ${CELL[c].label}`).join(" · ") : n("queued") ? "waiting for a free slot" : "wrapping up"}
          <span>{stale ? "" : quiet < 5 ? " · updated just now" : ` · last change ${dur(quiet)} ago`}</span>
        </p>}
        {!running && <p className="lr-pulse">{job.state === "failed" ? job.error?.slice(0, 200) || "Stopped with an error" : job.state === "cancelled" ? "Stopped" : `Finished in ${dur(elapsed)}`}</p>}
        <Foot job={job} />
      </SketchBox>
    );
  }

  // no attempt data: training, mining, or a run that has not reported yet
  const known = job.progress != null;
  const curve = (job.curve?.length ?? 0) > 1 ? job.curve : (job.reward_curve?.length ?? 0) > 1 ? job.reward_curve : null;
  return (
    <SketchBox seed={job.id} fill="var(--raised)" className="lr" as="section" aria-label={job.title}>
      {head}
      {known ? (
        <div className="lr-bar-wrap">
          <b className="sk-hand lr-pct">{Math.round(job.progress! * 100)}%</b>
          <div className="lr-bar" role="progressbar" aria-valuenow={Math.round(job.progress! * 100)} aria-valuemin={0} aria-valuemax={100}>
            <i style={{ width: `${job.progress! * 100}%` }} /></div>
        </div>
      ) : (
        <p className="lr-pulse">{job.detail && job.detail !== "cancelling" ? job.detail : running ? "Started, no progress reported yet" : job.state}</p>
      )}
      {job.counts && <div className="lr-figs">
        <div className="lr-fig good"><b className="sk-hand">{job.counts.kept}</b><span>kept</span></div>
        <div className="lr-fig"><b className="sk-hand">{job.counts.tried}</b><span>tried</span></div>
        <div className="lr-fig bad"><b className="sk-hand">{Object.values(job.counts.dropped).reduce((a, b) => a + b, 0)}</b><span>dropped</span></div>
      </div>}
      {curve && <figure className="lr-curve"><Curve run={{ ...job, curve }} height={110} /><figcaption>{job.curve === curve ? "loss" : "reward"}</figcaption></figure>}
      {job.error && <p className="lr-pulse warn">{job.error.slice(0, 240)}</p>}
      <Foot job={job} />
    </SketchBox>
  );
}

function Foot({ job }: { job: Job }) {
  const cost = job.cost_usd != null ? `${job.cost_source === "estimate" ? "≈" : ""}${money(job.cost_usd)}` : job.estimate_usd ? `~${money(job.estimate_usd)} planned` : null;
  return (
    <footer className="lr-foot">
      {cost && <span className="sk-tag">{cost}</span>}
      {job.model && <span className="sk-tag">{job.model.split("/").pop()}</span>}
      <span className="grow" />
      <a href={`#/jobs/${encodeURIComponent(job.id)}`}>Full log ↗</a>
    </footer>
  );
}
