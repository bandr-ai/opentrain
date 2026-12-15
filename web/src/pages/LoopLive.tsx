import { useEffect, useRef, useState } from "react";
import { ActivityCard } from "./ActivityCard";
import { ExperimentCard } from "./Experiment";
import { Job } from "../api";
import { useApp } from "../App";
import { money, pct } from "../ui";

// The chat's work as one loop you can read at a glance: a rail of stations (where in the loop each job sits),
// one card per job saying in plain words what it is doing, where it runs and whether it costs anything, live
// counters instead of a bare spinner, and a feed of what it just did. A strip on top says what the chat has
// used so far: model tokens, and GPU dollars against the optional GPU budget.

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
        what: "The model works on each task inside the task's container. Attempts that pass become training examples." };
    case "eval":
      return { station: "score", where: "gpu", cost: "GPU time",
        what: "The model tries the sealed tasks; their own tests decide pass or fail. This is the number that counts." };
    case "train":
      return { station: "train", where: "gpu", cost: "GPU time",
        what: "Fine-tuning a LoRA adapter on the training set. Loss should fall; only the sealed score says if it helped." };
    case "hack":
      return { station: null, where: "laptop", cost: "free", what: "Setting up your coding model." };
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

function k(n: number) {
  const short = (x: number, d: number) => x.toFixed(d).replace(/\.0$/, "");
  return n >= 1e6 ? `${short(n / 1e6, n >= 1e7 ? 0 : 1)}M` : n >= 1e3 ? `${short(n / 1e3, n >= 1e4 ? 0 : 1)}K` : `${n}`;
}

function Meter({ label, fraction }: { label: string; fraction: number | null }) {
  if (fraction == null) return null;
  const value = Math.max(0, Math.min(fraction, 1));
  const filled = Math.round(value * 20);
  return (
    <div className={value >= 0.8 ? "usage-segments hot" : "usage-segments"} role="meter"
      aria-label={label} aria-valuenow={Math.round(value * 100)} aria-valuemin={0} aria-valuemax={100}>
      {Array.from({ length: 20 }, (_, i) => <i key={i} className={i < filled ? "filled" : ""} />)}
    </div>
  );
}

/** A small ring: how full something is. */
function Ring({ fraction }: { fraction: number }) {
  const r = 6, c = 2 * Math.PI * r, v = Math.max(0, Math.min(fraction, 1));
  return (
    <svg className="usage-ring" viewBox="0 0 16 16" width="14" height="14" aria-hidden>
      <circle cx="8" cy="8" r={r} />
      <circle cx="8" cy="8" r={r} className="on" strokeDasharray={`${v * c} ${c}`} transform="rotate(-90 8 8)" />
    </svg>
  );
}

/** Budget (and context, once measured) as a small pill at the end of the tab row; a click opens the detail.
 *  Near a limit (80%) it turns amber, since running out should never hide behind a click. */
export function UsageStrip({ sid }: { sid: string }) {
  const { sessions, board } = useApp();
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const away = (e: MouseEvent) => { if (!box.current?.contains(e.target as Node)) setOpen(false); };
    const esc = (e: KeyboardEvent) => { if (e.key === "Escape") setOpen(false); };
    document.addEventListener("mousedown", away);
    document.addEventListener("keydown", esc);
    return () => { document.removeEventListener("mousedown", away); document.removeEventListener("keydown", esc); };
  }, [open]);
  const ctx = sessions.find((x) => x.id === sid)?.context;
  const b = board?.budget;
  const used = ctx && ctx.used > 0 ? ctx.used : null;
  const full = used && ctx?.window ? used / ctx.window : null;
  const reserved = b?.reserved_usd ?? 0;
  const capped = b != null && b.limit_usd != null && b.limit_usd > 0;
  const committed = capped ? (b.spent_usd + reserved) / (b.limit_usd as number) : null;
  const api = b?.api_usd ? ` · ${money(b.api_usd)} model APIs` : "";
  const hot = (full != null && full >= 0.8) || (committed != null && committed >= 0.8);
  const ctxText = full == null ? (used ? k(used) : "—") : full < 0.01 ? "<1%" : `${Math.round(full * 100)}%`;
  const gpuText = b ? (capped ? `${money(b.remaining_usd ?? 0)} left` : `${money(b.spent_usd + reserved)} GPU`) : "";
  if (!b && full == null) return null;
  return (
    <div className="usage-wrap" ref={box}>
      <button type="button" className={`usage-pill${hot ? " hot" : ""}`} aria-expanded={open} onClick={() => setOpen(!open)}
        title="GPU spend and context: click for the detail">
        {committed != null && <Ring fraction={committed} />}
        {b && <span>{gpuText}</span>}
        {full != null && <><span className="usage-sep" aria-hidden>·</span><Ring fraction={full} /><span>{ctxText}</span></>}
      </button>
      {open && (
        <div className="usage-pop chat-usage" role="group" aria-label="Context and GPU spend">
          <div className="usage-c">
            <div title="GPU time for training, serving and scoring. The agent's own model is not counted here.">
              GPU spend <b>{b ? (capped ? `${money(b.remaining_usd ?? 0)} left` : money(b.spent_usd + reserved)) : "—"}</b></div>
            <Meter label="GPU budget committed" fraction={committed} />
            <span>{b ? `${money(b.spent_usd)} spent${reserved ? ` · ${money(reserved)} reserved` : ""} · ${capped ? `${money(b.limit_usd as number)} cap` : "no cap set"}${api}` : "Unavailable"}</span>
          </div>
          <div className="usage-c">
            <div>Context <b>{ctxText}</b></div>
            <Meter label="Context used" fraction={full} />
            <span>{used ? (ctx?.window ? `${k(used)} / ${k(ctx.window)} tokens` : "tokens used") : "Not measured yet"}</span>
          </div>
        </div>
      )}
    </div>
  );
}

// Backend training reports progress directly; sampling/eval use structured trial events.
export const unstamp = (line: string) => line.replace(/^\d{2}:\d{2}:\d{2}\s+/, "");

export function PhaseTrack({ job }: { job: Job; lines: string[] }) {
  if (job.kind !== "train" || job.state !== "running") return null;
  return <div className="ptrack"><span className="jc-activity">{job.loss != null ? `Training · loss ${job.loss.toFixed(3)}` : "Waiting for the first progress report"}
    {job.progress != null && <> · {pct(job.progress)} reported</>}</span></div>;
}
