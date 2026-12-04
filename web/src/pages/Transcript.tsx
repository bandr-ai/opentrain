import { ExperimentCard } from "./Experiment";
import { useState } from "react";
import { api, Job, Message, Part } from "../api";
import { go } from "../App";
import { dur, Icon, Markdown, money, pct, Progress, toastError, useNow } from "../ui";
import { Curve } from "./Board";
import { ArtifactInline, artifactIdOf } from "./Artifacts";
import { useJobTail } from "./JobPhase";
import { aboutJob, Counters, JobFeed, PhaseTrack, stationLabel, unstamp, whereLabel } from "./LoopLive";

// The conversation as it reads: messages, the steps the agent took (folded once done), its jobs.

export function MessageView({ m, jobById, live = false }: { m: Message; jobById: Record<string, Job>; live?: boolean }) {
  const text = (ps: Part[]) => ps.filter((p) => p.type === "text").map((p) => p.text || "").join("\n");
  if (m.role === "user") return <div className="msg-user">{text(m.parts)}</div>;
  if (m.role === "synthetic") {
    return <SynthLine text={text(m.parts)} />;
  }
  if (m.role === "compaction") return <div className="msg-synth">Earlier messages were summarised to save context.</div>;
  const took = m.time?.completed && m.time?.created ? m.time.completed - m.time.created : null;
  return (
    <div className="msg-ai">
      {groupSteps(m.parts).map((g) => {
        if (Array.isArray(g)) return <Steps key={g[0].id} parts={g} />;
        const p = g;
        if (p.type === "text") return p.text ? <Answer key={p.id} text={p.text} /> : null;
        if (p.type === "reasoning") return p.text ? <Reasoning key={p.id} text={p.text} time={p.time} live={live && p.time?.end == null} /> : null;
        if (p.type === "tool" && p.tool) {
          if (p.tool.name === "propose") return <ProposalLine key={p.id} tool={p.tool} />;
          const aid = artifactIdOf(p.tool);
          if (aid) return <ArtifactInline key={p.id} id={aid} />;
          const jid = p.tool.metadata?.job_id;
          const job = jid ? jobById[jid] : undefined;
          return (
            <div key={p.id} className="job-backed-tool">
              {job && <JobToolDetails tool={p.tool} />}
              {!job && <ToolView tool={p.tool} />}
              {job && <JobCard job={job} />}
            </div>
          );
        }
        return null;
      })}
      {(m.finish || m.error) && (
        <div className="msg-meta">
          {took !== null && <span>{dur(took)}</span>}
          {m.cost ? <span>{money(m.cost)}{m.billing === "subscription" ? " (plan)" : ""}</span> : null}
          {m.finish === "interrupted" && <span className="badge warn">interrupted</span>}
          {m.error && m.finish !== "interrupted" && <span className="err">{m.error}</span>}
        </div>
      )}
    </div>
  );
}

/** A routine step: done, quick, no page, no job, nothing asked. These fold into one line. */
function quiet(p: Part): boolean {
  const t = p.tool;
  if (p.type !== "tool" || !t) return false;
  if (t.name === "propose" || t.name === "question" || artifactIdOf(t) || t.metadata?.job_id) return false;
  return t.state === "completed";
}

/** Runs of routine steps become one group; everything else stays as it is. */
function groupSteps(parts: Part[]): (Part | Part[])[] {
  const out: (Part | Part[])[] = [];
  for (const p of parts) {
    if (p.type === "tool" && p.tool && quiet(p)) {
      const last = out[out.length - 1];
      if (Array.isArray(last)) last.push(p); else out.push([p]);
    } else if (!(p.type === "text" && !p.text)) {
      out.push(p);
    }
  }
  return out;
}

// Routine steps fold as soon as they finish, including while the turn is still going. The line is a button
// that opens each step. A step that is still running is not in this group, so it stays visible on its own.
function Steps({ parts }: { parts: Part[] }) {
  const [open, setOpen] = useState(false);
  const names = Array.from(new Set(parts.map((p) => STEP_WORDS[p.tool!.name] || TOOL_LABELS[p.tool!.name] || p.tool!.name.replace(/_/g, " "))));
  if (open) {
    return (
      <div className="steps">
        <button type="button" className="steps-line" onClick={() => setOpen(false)} aria-expanded>
          <span className="steps-caret">▾</span> {parts.length} step{parts.length > 1 ? "s" : ""}</button>
        <div className="steps-list">{parts.map((p) => <ToolView key={p.id} tool={p.tool!} />)}</div>
      </div>
    );
  }
  return (
    <div className="steps">
      <button type="button" className="steps-line" onClick={() => setOpen(true)} aria-expanded={false}>
        <span className="steps-caret">▸</span>
        <span>{names.join(", ")}</span>
        <span className="faint">({parts.length} step{parts.length > 1 ? "s" : ""})</span>
      </button>
    </div>
  );
}

/** The assistant's words, with a small copy control that sits under the text so links in it still work. */
function Answer({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);
  const body = text.trim();
  if (!body) return null;
  return (
    <div className="msg-answer">
      <Markdown text={text} />
      <button type="button" className="msg-copy" aria-label="Copy answer" onClick={() => {
        const done = () => { setCopied(true); window.setTimeout(() => setCopied(false), 1500); };
        const clip = navigator.clipboard;
        if (clip?.writeText) clip.writeText(body).then(done).catch(() => {});
      }}>{copied ? "Copied" : "Copy"}</button>
    </div>
  );
}

/** The plain words for a routine step, as the person would say what happened. */
const STEP_WORDS: Record<string, string> = {
  skill: "read a playbook", status: "checked the project", students: "checked which models fit",
  traces_scan: "looked for your traces", traces: "read the traces", moments: "read what went wrong",
  themes_set: "named what went wrong", tasks_list: "listed the tasks", backends: "checked where to train",
  train_estimate: "priced the run", read: "read a file", grep: "searched files", glob: "listed files",
  datasets: "listed datasets", evals: "listed evals", artifacts: "listed pages", artifact_show: "opened a page",
};

/** A note from the harness (a job ended): one line, the rest on click. */
function SynthLine({ text: t }: { text: string }) {
  const [open, setOpen] = useState(false);
  const [first, ...rest] = t.split("\n");
  const head = first.replace(/\s*job_[A-Za-z0-9]+\s*/g, " ").replace(/\(\w+: /, "(").trim();
  return (
    <div className={`msg-synth ${rest.length ? "click" : ""}`} onClick={() => rest.length && setOpen(!open)}>
      <span>{head}</span>{rest.length > 0 && !open && <span className="link-ish"> Show details</span>}
      {open && <div className="synth-more">{rest.join("\n")}</div>}
    </div>
  );
}

function ProposalLine({ tool }: { tool: NonNullable<Part["tool"]> }) {
  const i = tool.input || {};
  const out = tool.state === "error" ? "skipped" : tool.state === "completed"
    ? (tool.output || "").startsWith("Approved") ? "approved" : "changed" : "waiting for you";
  const cls = out === "approved" ? "ok" : out === "skipped" ? "err" : out === "changed" ? "" : "warn";
  return (
    <div className="prop-line">
      <span className="faint">proposed</span> <b>{i.title}</b>
      {i.cost_usd ? <span className="faint"> (about {money(i.cost_usd)})</span> : null}
      <span className={`badge ${cls === "ok" ? "good" : cls === "err" ? "bad" : cls === "warn" ? "warn" : ""}`}>{out}</span>
    </div>
  );
}

/** Seconds the part actually ran. Missing timestamps stay unlabeled: a duration is never invented. */
function thoughtLabel(time: Part["time"] | undefined, live: boolean): string {
  const a = time?.created, b = time?.end;
  if (typeof a !== "number" || typeof b !== "number" || b < a) return live ? "Thinking" : "Thought";
  const s = b - a;
  if (s < 60) return `Thought for ${Math.round(s)}s`;
  return `Thought for ${dur(s)}`;
}

function Reasoning({ text, time, live }: { text: string; time?: Part["time"]; live: boolean }) {
  return (
    <details className="reasoning">
      <summary>{thoughtLabel(time, live)}</summary>
      <div className="reasoning-body">{text.trim()}</div>
    </details>
  );
}

const TOOL_LABELS: Record<string, string> = {
  dataset_import: "import data", dataset_add: "add rows", dataset_show: "look at data", dataset_edit: "edit dataset",
  dataset_label: "label with a teacher", dataset_eval: "evaluate", dataset_train: "train", dataset_promote: "gate",
  model_try: "try a model", datasets: "datasets", evals: "evals", status: "status", question: "ask you",
  train_estimate: "estimate cost", goal_set: "set goal", shell: "shell", read: "read", write: "write", edit: "edit",
};

function summary(t: NonNullable<Part["tool"]>) {
  if (t.title) return t.title;
  const a = t.input || {};
  for (const k of ["name", "model", "command", "path", "hf", "pattern", "url", "version", "job_id", "prompt", "goal"]) {
    if (a[k]) return String(a[k]);
  }
  return "";
}

function ToolView({ tool }: { tool: NonNullable<Part["tool"]> }) {
  const [open, setOpen] = useState(false);
  const took = tool.time?.end && tool.time?.start ? tool.time.end - tool.time.start : null;
  const running = tool.state === "running" || tool.state === "pending";
  const held = tool.state === "error" && heldForPlan(tool.error);
  const redirected = tool.state === "error" && /^(not run: you wrote first|set aside: you wrote while it ran)$/.test(tool.error || "");
  let out = tool.state === "error" ? tool.error || "error" : tool.output || (tool.metadata?.output as string) || "";
  try {
    if (out && (out.startsWith("{") || out.startsWith("["))) out = JSON.stringify(JSON.parse(out), null, 2);
  } catch { /* not JSON */ }
  return (
    <div className="tool">
      <button type="button" className="tool-head" aria-expanded={open} onClick={() => setOpen(!open)}>
        <span className={`tool-icon ${tool.state === "completed" ? "ok" : tool.state === "error" && !held && !redirected ? "bad" : ""}`}>
          {running ? <span className="spinner" /> : held || redirected ? null : <Icon name={tool.state === "error" ? "x" : "check"} />}
        </span>
        <span className="name">{TOOL_LABELS[tool.name] || tool.name.replace(/_/g, " ")}</span>
        <span className="sum">{summary(tool)}</span>
        {took !== null && <span className="t">{dur(took)}</span>}
      </button>
      {open && (
        <div className="tool-body">
          <div className="label">input</div>
          <pre>{JSON.stringify(tool.input, null, 2)}</pre>
          {(out || running) && <><div className="label">{tool.state === "error" ? "error" : "output"}</div>
            <pre className={tool.state === "error" ? "err" : ""}>{out || "running…"}</pre></>}
        </div>
      )}
      {!open && redirected && <div className="tool-held small">Set aside for your message</div>}
      {!open && held && <div className="tool-held small">Held until the plan is approved. Nothing ran and nothing was spent.</div>}
      {!open && tool.state === "error" && tool.error && !held && !redirected && (
        <div className="tool-body"><pre className="err">{tool.error.slice(0, 300)}</pre></div>
      )}
    </div>
  );
}

function JobToolDetails({ tool }: { tool: NonNullable<Part["tool"]> }) {
  return (
    <details className="job-tool-details">
      <summary>Tool inputs and output</summary>
      <ToolView tool={tool} />
    </details>
  );
}

/** A job as a card in the conversation: what it is in plain words, where it is (a phase track for model jobs,
 *  live counts for local ones), what it has cost, and the newest line it wrote. The raw log is one click away. */
export function JobCard({ job, lines }: { job: Job; lines?: string[] }) {
  return ["sample", "eval"].includes(job.kind) ? <ExperimentCard job={job} compact /> : <OtherJobCard job={job} lines={lines} />;
}

function OtherJobCard({ job, lines }: { job: Job; lines?: string[] }) {
  const running = job.state === "running";
  const tail = useJobTail(job, (running || job.state === "failed") && lines === undefined);
  const shown = lines ?? tail.lines;
  const now = useNow(running);
  const about = aboutJob(job);
  const station = stationLabel(about.station);
  const started = job.time?.started || job.time?.created;
  const elapsed = started ? Math.max(0, Math.round((running ? now : job.time?.ended || now) - started)) : null;
  const cancelling = running && job.detail === "cancelling";
  const last = [...shown].reverse().map(unstamp).find((l) => l.trim())
    ?.replace(/\s*\(\d+s so far\)/, "").replace(/^\[\d+\s*\/\s*\d+\]\s*/, "").replace(/ #\d+:/, ":");
  const spent = job.cost_usd ? `${job.cost_source === "modal" ? "" : "≈"}${money(job.cost_usd)}` : null;
  const state = cancelling ? "Stopping" : running ? "Running" : job.state === "succeeded" ? "Completed" : job.state;
  return (
    <section className={`jc jc-${job.state}${cancelling ? " jc-stopping" : ""}`}>
      <header className="jc-head">
        <span className="jc-dot" aria-hidden />
        <div className="jc-name">
          <b>{job.title}</b>
          <span>{station || `Runs on ${whereLabel(about.where)}`}</span>
        </div>
        <div className="jc-meta">
          <span className="jc-state">{state}</span>
          {elapsed != null && <span>{dur(elapsed)}</span>}
          <span className={`jc-cost ${about.cost === "free" ? "jc-free" : ""}`}>
            {about.cost === "free" ? "free" : spent ? `${spent}${job.estimate_usd ? ` of ~${money(job.estimate_usd)}` : " so far"}` : job.estimate_usd ? `~${money(job.estimate_usd)}` : ""}
          </span>
        </div>
      </header>
      <PhaseTrack job={job} lines={shown} />
      {job.counts && <Counters c={job.counts} />}
      {running && !phasesKnown(job) && !job.counts && job.progress != null && <Progress value={job.progress} />}
      {job.kind === "train" && (job.reward_curve?.length ?? 0) > 1 ? (
        <div className="curve-l"><span className="faint small">reward {job.reward != null ? pct(job.reward) : ""}</span>
          <Curve run={{ ...(job as any), curve: job.reward_curve }} height={56} /></div>
      ) : job.kind === "train" && (job.curve?.length ?? 0) > 1 && <Curve run={{ ...(job as any), curve: job.curve }} height={56} />}
      {job.counts ? (running && lines === undefined && <JobFeed job={job} lines={shown} peek={4} />)
        : running && last && !/waiting for the model to answer/i.test(last) && <p className="jc-last">{last}</p>}
      {job.kind === "train" && job.state === "succeeded" && <p className="small muted">Output generated{job.version ? `: ${job.version}` : ""}. Model improvement requires held-out evaluation.</p>}
      {job.error && job.state !== "succeeded" && <p className="jc-err">{job.error.slice(0, 400)}</p>}
      <footer className="jc-foot">
        {shown.length > 0 && lines === undefined && (
          <details className="jc-log">
            <summary>Show the log ({shown.length} line{shown.length === 1 ? "" : "s"})</summary>
            <pre>{shown.join("\n")}</pre>
          </details>
        )}
        <span className="grow" />
        <button className="jc-btn" onClick={() => go("jobs", job.id)}>Open job</button>
        {running && !cancelling && (
          <button className="jc-btn jc-cancel" onClick={() => api.post(`/api/job/${job.id}/cancel`).catch(toastError)}>Cancel</button>
        )}
      </footer>
    </section>
  );
}

const phasesKnown = (job: Job) => ["sample", "eval", "train"].includes(job.kind);


/** The plan check said no (no plan yet, not approved, or the step was dropped): not a failure, nothing ran. */
function heldForPlan(error?: string) {
  return !!error && /set this chat's plan first|plan is waiting for the person's approval|left in the approved plan|removed this step .* from the plan/.test(error);
}
