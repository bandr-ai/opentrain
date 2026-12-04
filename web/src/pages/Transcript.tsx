import { useState } from "react";
import { api, Job, Message, Part } from "../api";
import { go } from "../App";
import { dur, Icon, Markdown, money, pct, Progress, toastError } from "../ui";
import { Curve } from "./Board";
import { ArtifactInline, artifactIdOf } from "./Artifacts";
import { JobPhaseLine, useJobTail } from "./JobPhase";
import { Counters, JobFeed } from "./LoopLive";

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
        if (Array.isArray(g)) return <Steps key={g[0].id} parts={g} live={live} />;
        const p = g;
        if (p.type === "text") return p.text ? <Markdown key={p.id} text={p.text} /> : null;
        if (p.type === "reasoning") return p.text ? <Reasoning key={p.id} text={p.text} /> : null;
        if (p.type === "tool" && p.tool) {
          if (p.tool.name === "propose") return <ProposalLine key={p.id} tool={p.tool} />;
          const aid = artifactIdOf(p.tool);
          if (aid) return <ArtifactInline key={p.id} id={aid} />;
          const jid = p.tool.metadata?.job_id;
          const job = jid ? jobById[jid] : undefined;
          return (
            <div key={p.id} style={{ display: "grid", gap: 6 }}>
              <ToolView tool={p.tool} />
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

// While the turn runs, every step shows as it happens. Once the turn is done, its routine steps fold into one
// line that still says, in plain words, everything that was done; a click opens each step.
function Steps({ parts, live }: { parts: Part[]; live: boolean }) {
  const [open, setOpen] = useState<boolean | null>(null);
  const shown = open ?? live;
  const names = Array.from(new Set(parts.map((p) => STEP_WORDS[p.tool!.name] || TOOL_LABELS[p.tool!.name] || p.tool!.name.replace(/_/g, " "))));
  if (shown) {
    return (
      <div className="steps">
        {!live && <button className="steps-line" onClick={() => setOpen(false)} aria-expanded>
          <span className="steps-caret">▾</span> {parts.length} step{parts.length > 1 ? "s" : ""}</button>}
        <div className={live ? "steps-list live" : "steps-list"}>{parts.map((p) => <ToolView key={p.id} tool={p.tool!} />)}</div>
      </div>
    );
  }
  return (
    <div className="steps">
      <button className="steps-line" onClick={() => setOpen(true)} aria-expanded={false}>
        <span className="steps-caret">▸</span>
        <span>{names.join(", ")}</span>
        <span className="faint">({parts.length} step{parts.length > 1 ? "s" : ""})</span>
      </button>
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

function Reasoning({ text }: { text: string }) {
  const [open, setOpen] = useState(false);
  return <div className={`reasoning ${open ? "open" : ""}`} onClick={() => setOpen(!open)}>{text.trim()}</div>;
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
  let out = tool.state === "error" ? tool.error || "error" : tool.output || (tool.metadata?.output as string) || "";
  try {
    if (out && (out.startsWith("{") || out.startsWith("["))) out = JSON.stringify(JSON.parse(out), null, 2);
  } catch { /* not JSON */ }
  return (
    <div className="tool">
      <div className="tool-head" onClick={() => setOpen(!open)}>
        <span className={`tool-icon ${tool.state === "completed" ? "ok" : tool.state === "error" && !held ? "bad" : ""}`}>
          {running ? <span className="spinner" /> : held ? null : <Icon name={tool.state === "error" ? "x" : "check"} />}
        </span>
        <span className="name">{TOOL_LABELS[tool.name] || tool.name.replace(/_/g, " ")}</span>
        <span className="sum">{summary(tool)}</span>
        {took !== null && <span className="t">{dur(took)}</span>}
      </div>
      {open && (
        <div className="tool-body">
          <div className="label">input</div>
          <pre>{JSON.stringify(tool.input, null, 2)}</pre>
          {(out || running) && <><div className="label">{tool.state === "error" ? "error" : "output"}</div>
            <pre className={tool.state === "error" ? "err" : ""}>{out || "running…"}</pre></>}
        </div>
      )}
      {!open && held && <div className="tool-held small">Held until the plan is approved. Nothing ran and nothing was spent.</div>}
      {!open && tool.state === "error" && tool.error && !held && (
        <div className="tool-body"><pre className="err">{tool.error.slice(0, 300)}</pre></div>
      )}
    </div>
  );
}

/** A job as a card. A running one says its phase (from its newest log lines), elapsed time and cost, with the raw
 *  lines folded under it; pass `lines` when the caller already has the log (they are then not fetched or shown). */
export function JobCard({ job, lines }: { job: Job; lines?: string[] }) {
  const running = job.state === "running";
  const tail = useJobTail(job, (running || job.state === "failed") && lines === undefined);
  const shown = lines ?? tail.lines;
  const badge = { running: "accent", succeeded: "good", failed: "bad", cancelled: "" }[job.state];
  return (
    <div className="jobcard">
      <div className="top">
        <span className={`badge ${badge}`}>{job.kind}</span>
        <b className="grow">{job.title}</b>
        {running && (
          <button className="btn ghost sm" onClick={() => api.post(`/api/job/${job.id}/cancel`).catch(toastError)}>cancel</button>
        )}
        <button className="btn ghost sm" onClick={() => go("jobs", job.id)}>log</button>
      </div>
      <JobPhaseLine job={job} lines={shown} />
      {running && <Progress value={job.progress} />}
      {job.kind === "train" && (job.reward_curve?.length ?? 0) > 1 ? (
        <div className="curve-l"><span className="faint small">reward {job.reward != null ? pct(job.reward) : ""}</span>
          <Curve run={{ ...(job as any), curve: job.reward_curve }} height={56} /></div>
      ) : job.kind === "train" && (job.curve?.length ?? 0) > 1 && <Curve run={{ ...(job as any), curve: job.curve }} height={56} />}
      {job.error && job.state !== "succeeded" && <div className="small err">{job.error}</div>}
      {job.counts && <Counters c={job.counts} />}
      {(running || job.state === "failed") && lines === undefined && <JobFeed job={job} lines={shown} peek={4} />}
    </div>
  );
}


/** The plan check said no (no plan yet, not approved, or the step was dropped): not a failure, nothing ran. */
function heldForPlan(error?: string) {
  return !!error && /set this chat's plan first|plan is waiting for the person's approval|left in the approved plan|removed this step .* from the plan/.test(error);
}
