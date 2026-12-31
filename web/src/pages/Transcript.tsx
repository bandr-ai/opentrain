import { ActivityCard } from "./ActivityCard";
import { ExperimentCard } from "./Experiment";
import { useEffect, useState } from "react";
import { api, Job, Message, Part } from "../api";
import { dur, Icon, Markdown, money, OpenTrainMark, tokens } from "../ui";
import { ArtifactInline, artifactIdOf } from "./Artifacts";
import { splitCites } from "./Cite";
import { attachmentUrl, AutoMark, FileGlyph, short } from "./Composer";
import { isResearch, ResearchCard } from "./Research";

// The conversation as it reads: messages, the steps the agent took (folded once done), its jobs.

/** The images and other files a message attached (the server names each on a line of its own, then says how to
 *  open them), and the words the person wrote without those lines. */
function attachedFiles(t: string): { words: string; images: string[]; files: { path: string; name: string }[] } {
  const images: string[] = [];
  const files: { path: string; name: string }[] = [];
  const words = t.split("\n").filter((ln) => {
    const m = ln.match(/^\[Image attached: (.+)\]$/);
    if (m) { images.push(m[1]); return false; }
    const f = ln.match(/^\[File attached: ([^()]+?)(?: \((.+)\))?\]$/);
    if (f) { files.push({ path: f[1], name: f[2] || f[1].split("/").pop() || f[1] }); return false; }
    return !((images.length || files.length) && /^\(The person attached (this image|these images|this file|these files)/.test(ln));
  }).join("\n").trim();
  return { words, images, files };
}

export function MessageView({ m, jobById, live = false }: { m: Message; jobById: Record<string, Job>; live?: boolean }) {
  const text = (ps: Part[]) => ps.filter((p) => p.type === "text").map((p) => p.text || "").join("\n");
  if (m.hidden) return null;
  if (m.role === "user") {
    const { words: said, images, files } = attachedFiles(text(m.parts));
    const { words, cites } = splitCites(said);
    return (
      <div className="msg-user" aria-label="You wrote"><div>
        {images.length > 0 && <div className="msg-images">{images.map((p) => (
          <a key={p} href={attachmentUrl(p)} target="_blank" rel="noreferrer"><img src={attachmentUrl(p)} alt="Attached image" loading="lazy" /></a>
        ))}</div>}
        {files.length > 0 && <div className="msg-files">{files.map((f) => (
          <a key={f.path} className="msg-file" href={attachmentUrl(f.path)} title={`Download ${f.name}`}><FileGlyph /> {f.name}</a>
        ))}</div>}
        {(words || cites.length > 0) && <Markdown text={words} mine cites={cites} />}
      </div></div>
    );
  }
  if (m.role === "synthetic") {
    return <SynthLine text={text(m.parts)} />;
  }
  if (m.role === "compaction") return <div className="msg-synth">Earlier messages were summarised to save context.</div>;
  const took = m.time?.completed && m.time?.created ? m.time.completed - m.time.created : null;
  const words = text(m.parts).trim();
  return (
    <div className={`msg-ai${m.auto_report ? " ar-report" : ""}`}>
      {m.auto_report && <div className="ar-report-h"><AutoMark /> Autoresearch report
        {m.auto_report.minutes ? <span> · {short(m.auto_report.minutes)}</span> : null}</div>}
      <span className="msg-avatar" aria-hidden="true"><OpenTrainMark size={18} working={live} /></span>
      {groupSteps(m.parts).map((g) => {
        if (Array.isArray(g)) return <Steps key={g[0].id} parts={g} />;
        const p = g;
        if (p.type === "text") return p.text ? <Answer key={p.id} text={p.text} /> : null;
        if (p.type === "compaction") return (
          <div key={p.id} className="msg-synth">Earlier messages were summarised to save context
            {p.before ? ` (${tokens(p.before)}${p.after ? ` to ${tokens(p.after)}` : ""} tokens)` : ""}.</div>
        );
        if (p.type === "reasoning") return p.text ? <Reasoning key={p.id} text={p.text} time={p.time} live={live && p.time?.end == null} /> : null;
        if (p.type === "tool" && p.tool) {
          if (p.tool.name === "propose") return <ProposalLine key={p.id} tool={p.tool} />;
          const aid = artifactIdOf(p.tool);
          if (aid) return <ArtifactInline key={p.id} id={aid} />;
          const jid = p.tool.metadata?.job_id;
          const job = jid ? jobById[jid] : undefined;
          return (
            <div key={p.id} className="job-backed-tool">
              {job && <JobToolDetails tool={p.tool} part={p} />}
              {!job && <ToolView tool={p.tool} part={p} />}
              {job && <JobCard job={job} />}
            </div>
          );
        }
        return null;
      })}
      {(m.finish || m.error) && (
        <div className="msg-meta">
          {took !== null && <span>{dur(took)}</span>}
          {m.finish === "interrupted" && <span className="badge warn">interrupted</span>}
          {m.error && m.finish !== "interrupted" && <span className="err">{m.error}</span>}
          {words && <CopyButton text={words} />}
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
          <span className="row-icon"><Icon name="terminal" /></span><span className="row-label">{parts.length} step{parts.length > 1 ? "s" : ""}</span>
          <span className="steps-caret open">›</span></button>
        <div className="steps-list">{parts.map((p) => <ToolView key={p.id} tool={p.tool!} part={p} />)}</div>
      </div>
    );
  }
  return (
    <div className="steps">
      <button type="button" className="steps-line" onClick={() => setOpen(true)} aria-expanded={false}>
        <span className="row-icon"><Icon name="terminal" /></span><span className="row-label">{parts.length} step{parts.length > 1 ? "s" : ""}</span>
        <span className="steps-caret">›</span><span className="steps-description">{names.join(" · ")}</span>
      </button>
    </div>
  );
}

/** The assistant's words. */
function Answer({ text }: { text: string }) {
  if (!text.trim()) return null;
  return <div className="msg-answer"><Markdown text={text} /></div>;
}

function CopyButton({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);
  return <button type="button" className="msg-copy" aria-label="Copy the reply" onClick={() => {
    const clip = navigator.clipboard;
    if (clip?.writeText) clip.writeText(text).then(() => { setCopied(true); window.setTimeout(() => setCopied(false), 1500); }).catch(() => {});
  }}>{copied ? "Copied" : "Copy"}</button>;
}

/** The plain words for a routine step, as the person would say what happened. */
const STEP_WORDS: Record<string, string> = {
  skill: "read a playbook", status: "checked the project", students: "checked which models fit",
  traces_scan: "looked for your traces", traces: "read the traces", moments: "read what went wrong",
  themes_set: "named what went wrong", tasks_list: "listed the tasks", backends: "checked where to train",
  shell: "Ran commands", bash: "Ran commands", read: "Read files",
  train_estimate: "priced the run", grep: "searched files", glob: "listed files",
  datasets: "listed datasets", evals: "listed evals", artifacts: "listed pages", artifact_show: "opened a page",
};

/** A note from the harness, not from a person: a job ended, or a reminder to carry on with the plan.
 *  One quiet divider line in plain words; the original text on click. */
function SynthLine({ text: t }: { text: string }) {
  const [open, setOpen] = useState(false);
  const note = harnessNote(t);
  return (
    <div className={`msg-synth ${open ? "open" : ""}`}>
      <button type="button" className="synth-line" onClick={() => setOpen(!open)} aria-expanded={open}>
        <span className={`synth-icon ${note.tone}`}><Icon name={note.icon} /></span><span>{note.text}</span>
      </button>
      {open && <div className="synth-more">{t}</div>}
    </div>
  );
}

function harnessNote(t: string): { icon: string; text: string; tone: string } {
  if (t.startsWith("The plan was approved and has steps left")) return { icon: "activity", text: "Reminded the agent to keep going with the plan", tone: "" };
  const job = t.match(/^(?:Job|Run) \S+ \((\w+): ([^)]*)\) (\w+)\./);
  if (job) {
    const [, , title, state] = job;
    const m = t.match(/Measured outcome: (\d+)\/(\d+) graded attempts passed; (\d+) ungraded/);
    const result = m ? (+m[2] ? ` · ${m[1]} of ${m[2]} passed` : +m[3] ? ` · ${m[3]} without a verdict` : "") : "";
    const word = state === "succeeded" ? "finished" : state;
    return { icon: state === "failed" ? "x" : state === "succeeded" ? "check" : "activity", text: `${title} ${word}${result}`, tone: state === "failed" ? "bad" : state === "succeeded" ? "good" : "" };
  }
  return { icon: "activity", text: t.split("\n")[0].slice(0, 140), tone: "" };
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
      <summary><span className={`row-icon ${live ? "live" : ""}`}><Icon name="thought" /></span><span className="row-label">{thoughtLabel(time, live)}</span><span className="disclosure-caret">›</span></summary>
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

function ToolView({ tool, part }: { tool: NonNullable<Part["tool"]>; part?: Part }) {
  const [open, setOpen] = useState(false);
  // a long result was clipped for the agent and saved whole: opening the call shows all of it
  const [full, setFull] = useState<string | null>(null);
  const saved = !!tool.metadata?.full_output && !!part;
  useEffect(() => {
    if (!open || !saved || full !== null) return;
    api.get<{ output: string }>(`/api/session/${part!.session_id}/part/${part!.id}/output`)
      .then((r) => setFull(r.output)).catch(() => setFull(""));
  }, [open, saved, full, part]);
  const took = tool.time?.end && tool.time?.start ? tool.time.end - tool.time.start : null;
  const running = tool.state === "running" || tool.state === "pending";
  const held = tool.state === "error" && heldForPlan(tool.error);
  const redirected = tool.state === "error" && /^(not run: you wrote first|set aside: you wrote while it ran)$/.test(tool.error || "");
  let out = tool.state === "error" ? tool.error || "error" : full || tool.output || (tool.metadata?.output as string) || "";
  try {
    if (out && (out.startsWith("{") || out.startsWith("["))) out = JSON.stringify(JSON.parse(out), null, 2);
  } catch { /* not JSON */ }
  return (
    <div className="tool">
      <button type="button" className="tool-head" aria-expanded={open} onClick={() => setOpen(!open)}>
        <span className={`row-icon ${running ? "live" : ""}`}><Icon name={["read", "write", "edit", "glob", "grep"].includes(tool.name) ? "file" : "terminal"} /></span>
        <span className="name">{TOOL_LABELS[tool.name] || tool.name.replace(/_/g, " ")}</span>
        <span className={`disclosure-caret ${open ? "open" : ""}`}>›</span>
        <span className="sum">{summary(tool)}</span>
        {running && <span className="spinner" />}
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

function JobToolDetails({ tool, part }: { tool: NonNullable<Part["tool"]>; part?: Part }) {
  return (
    <details className="job-tool-details">
      <summary>Tool inputs and output</summary>
      <ToolView tool={tool} part={part} />
    </details>
  );
}

/** A job as a card in the conversation: what it is in plain words, where it is (a phase track for model jobs,
 *  live counts for local ones), what it has cost, and the newest line it wrote. The raw log is one click away. */
export function JobCard({ job }: { job: Job }) {
  if (isResearch(job)) return <ResearchCard job={job} />;
  return ["sample", "eval"].includes(job.kind) ? <ExperimentCard job={job} compact /> : <ActivityCard job={job} compact />;
}

/** The plan check said no (no plan yet, not approved, or the step was dropped): not a failure, nothing ran. */
function heldForPlan(error?: string) {
  return !!error && /set this chat's plan first|plan is waiting for the person's approval|left in the approved plan|removed this step .* from the plan/.test(error);
}
