import { ActivityCard } from "./ActivityCard";
import { ExperimentCard } from "./Experiment";
import { useEffect, useRef, useState } from "react";
import { Job } from "../api";
import { useApp } from "../App";
import { dur, money, pct } from "../ui";

// The chat's work as one loop you can read at a glance: a rail of stations (where in the loop each job sits),
// one card per job saying in plain words what it is doing, where it runs and whether it costs anything, live
// counters instead of a bare spinner, and a feed of what it just did. A strip on top says what the chat has
// used so far: model tokens, dollars, and the budget left.

type StationKey = "history" | "public" | "tasks" | "bugs" | "prove" | "practice" | "score" | "train";

const STATIONS: { key: StationKey; label: string }[] = [
  { key: "history", label: "Your history" },
  { key: "tasks", label: "Real tasks" },
  { key: "bugs", label: "Practice bugs" },
  { key: "public", label: "Public data" },
  { key: "prove", label: "Prove in Docker" },
  { key: "practice", label: "Practice runs" },
  { key: "train", label: "Train" },
  { key: "score", label: "Score" },
];

type Where = "laptop" | "docker" | "gpu" | "cloud";
type About = { station: StationKey | null; what: string; where: Where; cost: string };

const WHERE: Record<Where, string> = { laptop: "your laptop", docker: "Docker on your laptop", gpu: "a GPU on your trainer", cloud: "the internet" };
export const whereLabel = (w: Where) => WHERE[w];
export const stationLabel = (k: StationKey | null) => STATIONS.find((s) => s.key === k)?.label ?? null;

/** What a job is, in plain words: which station of the loop, what it does, where it runs, what it costs. */
export function aboutJob(job: Job): About {
  const t = job.title.toLowerCase();
  switch (job.kind) {
    case "import":
      if (/\w\/\w/.test(job.title)) {
        return { station: "public", where: "cloud", cost: "free",
          what: "Downloading public coding-agent runs from Hugging Face. They top up your own examples when you have only a few hundred." };
      }
      return { station: "history", where: "laptop", cost: "free",
        what: "Reading your past sessions from Claude Code, Codex and the other agents on this machine. Good ones become training examples." };
    case "mine":
      return { station: "tasks", where: "laptop", cost: "free",
        what: "Turning your real commits and sessions into tasks that your tests can grade. The newest ~30% are sealed: used only to score, never to train." };
    case "rewrite":
      return { station: "tasks", where: "cloud", cost: "your Claude plan",
        what: "Rewriting task instructions so they read like a request, not a diff." };
    case "generate":
      return { station: "bugs", where: "laptop", cost: "free",
        what: "Breaking one function at a time in a copy of the repo. A bug is kept only if the tests pass before it and fail with it. Fixing it becomes a practice task: training only, never scored." };
    case "prove":
      return { station: "prove", where: "docker", cost: "free",
        what: "Building each task's container and checking it: the known fix passes the tests and doing nothing fails." };
    case "sample":
      return { station: "practice", where: "gpu", cost: "GPU time",
        what: "The model tries tasks with the pi agent inside each task's container. Attempts that pass become training examples." };
    case "eval":
      return { station: "score", where: "gpu", cost: "GPU time",
        what: "The model tries the sealed tasks; their own tests decide pass or fail. This is the number that counts." };
    case "train":
      return { station: "train", where: "gpu", cost: "GPU time",
        what: "Fine-tuning a LoRA adapter on the training set. Loss should fall; only the sealed score says if it helped." };
    case "hack":
      return { station: null, where: "laptop", cost: "free", what: "Setting up Hack Hour." };
    default:
      return { station: t.includes("train") ? "train" : null, where: "laptop", cost: job.estimate_usd ? "money" : "free",
        what: job.detail || job.title };
  }
}

const BUG: Record<string, string> = {
  return_none: "returns None", off_by_one: "off by one", invert_if: "flipped an if", swap_arith: "swapped + / −",
  flip_compare: "flipped a < / >", flip_bool: "flipped True / False", drop_statement: "deleted a line",
};

type Feed = { key: string; ok?: boolean; head: string; tail?: string; raw?: boolean };

/** A log line, made readable when we know its shape. */
function feedLine(raw: string, i: number): Feed {
  const line = unstamp(raw);
  const m = line.match(/^kept (\S+): (\w+) in (\S+):(\S+), caught by (\d+) test/);
  if (m) return { key: `${i}:${m[1]}`, ok: true, head: `${BUG[m[2]] || m[2].replace(/_/g, " ")} in ${m[4]}()`, tail: `${m[3]} · caught by ${m[5]} test${m[5] === "1" ? "" : "s"}` };
  return { key: `${i}:${line}`, head: line, raw: true };
}

type Counts = { kept: number; tried: number; dropped: Record<string, number>; limit: number };

export function Counters({ c }: { c: Counts }) {
  const dropped = Object.values(c.dropped || {}).reduce((a, b) => a + b, 0);
  const top = Object.entries(c.dropped || {}).sort((a, b) => b[1] - a[1])[0];
  return (
    <div className="ctr">
      <div className="ctr-n good"><b>{c.kept}</b><span>kept of {c.limit} wanted</span></div>
      <div className="ctr-n"><b>{c.tried}</b><span>bugs tried</span></div>
      <div className="ctr-n" title={Object.entries(c.dropped || {}).map(([k, v]) => `${v} ${k}`).join(", ")}>
        <b>{dropped}</b><span>dropped{top ? `: ${top[0]}` : ""}</span>
      </div>
    </div>
  );
}

/** The job's newest log lines as a feed: known shapes made readable, new lines sliding in. */
export function JobFeed({ job, lines, peek = 6 }: { job: Job; lines: string[]; peek?: number }) {
  const running = job.state === "running";
  const tail = lines.slice(-peek);
  const feed = tail.flatMap((l, i) => (
    /waiting for the model to answer/i.test(unstamp(l)) ? [] : [feedLine(l, lines.length - tail.length + i)]
  ));
  if (!running && !feed.length) return null;
  return (
    <ul className="feed" aria-live={running ? "polite" : "off"}>
      {feed.length === 0 && <li className="feed-wait">Warming up: the first result shows here as soon as there is one.</li>}
      {feed.map((f) => (
        <li key={f.key} className={f.ok ? "ok" : ""}>
          <span className="feed-i" aria-hidden>{f.ok ? "✓" : "›"}</span>
          <span className={f.raw ? "feed-raw" : "feed-h"}>{f.head}</span>
          {f.tail && <span className="feed-t">{f.tail}</span>}
        </li>
      ))}
    </ul>
  );
}

/** One job, in plain words, with live numbers and a feed of what it just did. */
export function LoopJob({ job }: { job: Job; peek?: number }) {
  return ["sample", "eval"].includes(job.kind) ? <ExperimentCard job={job} /> : <ActivityCard job={job} />;
}

function k(n?: number) {
  if (!n) return "0";
  const short = (x: number, d: number) => x.toFixed(d).replace(/\.0$/, "");
  return n >= 1e6 ? `${short(n / 1e6, n >= 1e7 ? 0 : 1)}M` : n >= 1e3 ? `${short(n / 1e3, n >= 1e4 ? 0 : 1)}K` : `${n}`;
}

/** A bar drawn in text, like a terminal progress bar: filled blocks, then light shade for the rest. */
function Bar({ frac, hot, n = 20 }: { frac: number; hot?: boolean; n?: number }) {
  const on = Math.max(frac > 0 ? 1 : 0, Math.round(Math.min(1, frac) * n));
  return (
    <span className={`usage-bar${hot ? " hot" : ""}`} aria-hidden="true">
      <b>{"█".repeat(on)}</b>{"░".repeat(n - on)}
    </span>
  );
}

const SPIN = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏";

/** A terminal spinner while `on`: a braille frame that turns every 90ms. */
function Spinner({ on }: { on: boolean }) {
  const [i, setI] = useState(0);
  useEffect(() => {
    if (!on || window.matchMedia?.("(prefers-reduced-motion: reduce)").matches) return;
    const t = setInterval(() => setI((x) => (x + 1) % SPIN.length), 90);
    return () => clearInterval(t);
  }, [on]);
  return <span className="usage-spin" aria-hidden="true">{on ? SPIN[i] : "·"}</span>;
}

/** The chat at a glance, cell by cell: what the agent is doing, how full its context is, what its jobs spent and
 *  ran, and the budget left. Numbers in the mono face, meters drawn as text. */
export function UsageStrip({ sid, jobs }: { sid: string; jobs: Job[] }) {
  const { sessions, board, busy, needsYou, asks } = useApp();
  const s = sessions.find((x) => x.id === sid);
  const jobUsd = jobs.reduce((a, j) => a + (j.cost_usd || 0), 0);
  const b = board?.budget;
  const ctx = s?.context;
  const full = ctx?.window ? Math.min(1, ctx.used / ctx.window) : null;
  const pulse = useBump(ctx?.used || 0);
  const spent = b ? b.spent_usd + (b.reserved_usd || 0) : 0;
  const now = Date.now() / 1000;
  const compute = jobs.reduce((a, j) => a + (j.time?.started ? (j.time.ended || now) - j.time.started : 0), 0);
  const running = jobs.filter((j) => j.state === "running").length;
  const state = busy[sid] === "waiting" || needsYou.has(sid) ? "waiting" : busy[sid] && busy[sid] !== "idle" ? "working"
    : running ? "running" : "idle";
  const ask = asks.questions.find((q) => q.session_id === sid)?.questions.map((x) => x.question).join(" ")
    || asks.proposals.find((p) => p.session_id === sid)?.title;
  const STATUS = { waiting: ["Waiting on you", ask || "answer in the chat"], working: ["Working", "the agent is on it"],
    running: ["Running", `${running} job${running > 1 ? "s" : ""} in flight`], idle: ["Idle", "nothing happening"] }[state];
  return (
    <div className="usage" aria-label="What this chat is doing and has used">
      <div className={`usage-c usage-status st-${state}`}>
        <b><Spinner on={state === "working" || state === "running"} /> {STATUS[0]}</b>
        <span className="usage-line" title={STATUS[1]}>{STATUS[1]}</span>
      </div>
      <div className={`usage-c usage-wide ${pulse ? "bump" : ""}`}>
        <b>{full != null ? `${Math.round(full * 100)}%` : ctx ? k(ctx.used) : "0%"}</b>
        <Bar frac={full ?? 0} hot={full != null && full > 0.8} />
        <span>context{ctx ? (ctx.window ? ` · ${k(ctx.used)} / ${k(ctx.window)}` : " tokens") : " · nothing read yet"}
          {full != null && full > 0.8 ? " · older messages get summarised soon" : ""}</span>
      </div>
      <div className="usage-c">
        <b>{money(jobUsd)}</b>
        <span>{jobs.length ? `${jobs.length} job${jobs.length > 1 ? "s" : ""} · ${dur(Math.round(compute)) || "under a minute"}` : "no jobs yet"}
          {jobs.some((j) => !j.cost_source) ? " · some unrecorded" : ""}</span>
      </div>
      {b && (
        <div className="usage-c usage-wide">
          <b>{money(b.remaining_usd)}</b>
          {b.limit_usd ? <Bar frac={spent / b.limit_usd} /> : null}
          <span>left of {money(b.limit_usd)} budget</span>
        </div>
      )}
    </div>
  );
}

/** True for a moment whenever `v` grows: a number that just moved gets a brief highlight. */
function useBump(v: number) {
  const prev = useRef(v);
  const [on, setOn] = useState(false);
  useEffect(() => {
    if (v > prev.current) {
      setOn(true);
      const t = setTimeout(() => setOn(false), 600);
      prev.current = v;
      return () => clearTimeout(t);
    }
    prev.current = v;
  }, [v]);
  return on;
}

// Backend training reports progress directly; sampling/eval use structured trial events.
export const unstamp = (line: string) => line.replace(/^\d{2}:\d{2}:\d{2}\s+/, "");

export function PhaseTrack({ job }: { job: Job; lines: string[] }) {
  if (job.kind !== "train" || job.state !== "running") return null;
  return <div className="ptrack"><span className="jc-activity">{job.loss != null ? `Training · loss ${job.loss.toFixed(3)}` : "Waiting for backend progress"}
    {job.progress != null && <> · {pct(job.progress)} reported</>}</span></div>;
}
