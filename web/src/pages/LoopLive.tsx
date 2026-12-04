import { useEffect, useRef, useState } from "react";
import { Job } from "../api";
import { useApp } from "../App";
import { dur, money, pct, useNow } from "../ui";
import { Curve } from "./Board";
import { costLine, phaseOf, useJobTail } from "./JobPhase";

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

type StationState = "idle" | "running" | "done" | "failed";

/** The loop as a rail: each station lit by the jobs of this chat that belong to it. */
export function LoopRail({ jobs }: { jobs: Job[] }) {
  const state = (k: StationKey): { s: StationState; n: number } => {
    const mine = jobs.filter((j) => aboutJob(j).station === k);
    if (mine.some((j) => j.state === "running")) return { s: "running", n: mine.filter((j) => j.state === "running").length };
    const last = [...mine].sort((a, b) => (b.time?.ended || 0) - (a.time?.ended || 0))[0];
    if (!last) return { s: "idle", n: 0 };
    return { s: last.state === "failed" ? "failed" : "done", n: 0 };
  };
  const shown = STATIONS.filter((st) => st.key !== "public" || jobs.some((j) => aboutJob(j).station === "public"));
  return (
    <ol className="rail" aria-label="Where this chat is in the loop">
      {shown.map((st, i) => {
        const { s, n } = state(st.key);
        const next = shown[i + 1] ? state(shown[i + 1].key).s : "idle";
        return (
          <li key={st.key} className={`rail-st rs-${s}`}>
            <span className="rail-node" aria-hidden>{s === "done" ? "✓" : s === "failed" ? "!" : ""}</span>
            {i < shown.length - 1 && <span className={`rail-track ${s === "done" && next !== "idle" ? "on" : ""} ${next === "running" ? "flow" : ""}`} aria-hidden />}
            <span className="rail-l">{st.label}{n > 1 ? <b> ×{n}</b> : null}</span>
            <span className="sr-only">{s}</span>
          </li>
        );
      })}
    </ol>
  );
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
  const feed = lines.slice(-peek).map((l, i) => feedLine(l, lines.length - peek + i));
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
export function LoopJob({ job, peek = 6 }: { job: Job; peek?: number }) {
  const { lines } = useJobTail(job);
  const about = aboutJob(job);
  const running = job.state === "running";
  const now = useNow(running);
  const started = job.time?.started || job.time?.created;
  const elapsed = started ? (running ? now - started : (job.time?.ended || now) - started) : null;
  const counts = job.counts;
  const cost = costLine(job);
  const label = STATIONS.find((s) => s.key === about.station)?.label;
  const p = job.progress;
  return (
    <article className={`lj lj-${job.state}`}>
      <header className="lj-head">
        {label && <span className="lj-chip">{label}</span>}
        <a className="lj-title" href={`#/jobs/${encodeURIComponent(job.id)}`}>{job.title}</a>
        <span className="lj-time">{elapsed ? dur(Math.round(elapsed)) : ""}{running ? "" : ` · ${job.state}`}</span>
      </header>
      <p className="lj-what">{about.what}</p>
      <div className="lj-tags">
        <span>runs on {WHERE[about.where]}</span>
        <span className={about.cost === "free" ? "free" : "paid"}>{about.cost === "free" ? "costs nothing" : cost || about.cost}</span>
        {running && !counts && !phasesFor(job) && <span>{phaseOf(job, lines)}</span>}
      </div>
      <PhaseTrack job={job} lines={lines} />
      {counts && <Counters c={counts} />}
      {running && !phasesFor(job) && (
        <div className={`lj-bar ${p == null ? "indet" : ""}`} role="progressbar" aria-valuenow={p == null ? undefined : Math.round(p * 100)}>
          <i style={{ width: `${Math.round((p ?? 0) * 100)}%` }} />
          {p != null && <span>{pct(p)}</span>}
        </div>
      )}
      {(job.loss != null || job.reward != null) && (
        <div className="lj-tags">{job.loss != null && <span>loss {job.loss.toFixed(3)}</span>}{job.reward != null && <span>reward {job.reward.toFixed(3)}</span>}</div>
      )}
      {((job.curve?.length ?? 0) > 1 || (job.reward_curve?.length ?? 0) > 1) && (
        <div className="now-curves">
          {job.curve && job.curve.length > 1 && <figure><Curve run={{ id: job.id, title: job.title, state: job.state, curve: job.curve }} height={90} /><figcaption>loss</figcaption></figure>}
          {job.reward_curve && job.reward_curve.length > 1 && <figure><Curve run={{ id: job.id, title: job.title, state: job.state, curve: job.reward_curve }} height={90} /><figcaption>reward</figcaption></figure>}
        </div>
      )}
      {job.error && job.state !== "succeeded" && <pre className="err small">{job.error.slice(0, 300)}</pre>}
      <JobFeed job={job} lines={lines} peek={peek} />
    </article>
  );
}

function k(n?: number) {
  if (!n) return "0";
  return n >= 1e6 ? `${(n / 1e6).toFixed(n >= 1e7 ? 0 : 1)}M` : n >= 1e3 ? `${(n / 1e3).toFixed(n >= 1e4 ? 0 : 1)}k` : `${n}`;
}

/** What this chat has used: the agent's own model tokens and dollars, the jobs' dollars, and the budget left. */
export function UsageStrip({ sid, jobs }: { sid: string; jobs: Job[] }) {
  const { sessions, board } = useApp();
  const s = sessions.find((x) => x.id === sid);
  const tok = s?.tokens || {};
  const jobUsd = jobs.reduce((a, j) => a + (j.cost_usd || 0), 0);
  const b = board?.budget;
  const used = b && b.limit_usd ? Math.min(1, (b.spent_usd + (b.reserved_usd || 0)) / b.limit_usd) : null;
  const pulse = useBump(tok.output || 0);
  return (
    <div className="usage" aria-label="What this chat has used">
      <div className={`usage-c ${pulse ? "bump" : ""}`}>
        <b>{k((tok.input || 0) + (tok.cache_read || 0))}</b>
        <span>tokens read{tok.cache_read ? ` (${pct(tok.cache_read / ((tok.input || 0) + tok.cache_read))} from cache)` : ""}</span>
      </div>
      <div className={`usage-c ${pulse ? "bump" : ""}`}><b>{k(tok.output)}</b><span>tokens written</span></div>
      <div className="usage-c"><b>{money(s?.cost)}</b><span>agent's model</span></div>
      <div className="usage-c"><b>{money(jobUsd)}</b><span>jobs (GPU, sampling)</span></div>
      {b && (
        <div className="usage-c usage-budget">
          <b>{money(b.remaining_usd)}</b>
          <span>left of {money(b.limit_usd)} budget</span>
          {used != null && <i className="usage-meter"><i style={{ width: `${Math.round(used * 100)}%` }} /></i>}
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

// ------------------------------------------------------------------ phase track
// A model job goes through the same few phases every time. Each phase is read from the job's own log lines
// (their HH:MM:SS stamps give when it began), so the track and its timer can't disagree with the log.

type Phase = { key: string; label: string; hint?: string; match: RegExp };

const MODEL_PHASES: Phase[] = [
  { key: "server", label: "Set up the server", match: /deploy/i,
    hint: "Deploying the model server on your trainer. The first time builds its image." },
  { key: "gpu", label: "Start the GPU", match: /waiting for the model|server starts|getting a gpu/i,
    hint: "A GPU is starting and loading the weights. The first start on an account downloads them, which can take 10 minutes or more; you pay for GPU time while it loads." },
  { key: "work", label: "Attempts", match: /model ready|\[\d+\s*\/\s*\d+\]|attempts \(|scoring .* on|sealed tasks/i,
    hint: "The model is working through the tasks; each one is graded by its own tests." },
];
const TRAIN_PHASES: Phase[] = [
  { key: "build", label: "Build the image", match: /build|image|upload/i, hint: "Packing the training set and building the training image." },
  { key: "gpu", label: "Start the GPU", match: /container up|waiting|loading/i, hint: "A GPU is starting and loading the base model." },
  { key: "work", label: "Training", match: /\bstep \d+\s*\/\s*\d+/i, hint: "Loss should fall. Only the sealed score says whether it helped." },
];

const STAMP = /^(\d{2}):(\d{2}):(\d{2})\s+/;

/** A log line's own time (HH:MM:SS, today, UTC: how the server stamps job logs), or null. */
function stampOf(line: string, now: number): number | null {
  const m = line.match(STAMP);
  if (!m) return null;
  const d = new Date(now * 1000);
  d.setUTCHours(+m[1], +m[2], +m[3], 0);
  let t = d.getTime() / 1000;
  if (t > now + 60) t -= 86400;
  return t;
}

export const unstamp = (line: string) => line.replace(STAMP, "");

function phasesFor(job: Job): Phase[] | null {
  if (job.kind === "sample" || job.kind === "eval") return MODEL_PHASES;
  if (job.kind === "train") return TRAIN_PHASES;
  return null;
}

/** Where a model job is: the index of its current phase and when that phase began. */
function phaseState(phases: Phase[], lines: string[], now: number) {
  let cur = -1;
  let since: number | null = null;
  for (const line of lines) {
    const text = unstamp(line);
    for (let i = phases.length - 1; i > cur; i--) {
      if (phases[i].match.test(text)) { cur = i; since = stampOf(line, now); break; }
    }
  }
  const work = [...lines].reverse().map((l) => unstamp(l).match(/\[(\d+)\s*\/\s*(\d+)\]|\bstep (\d+)\s*\/\s*(\d+)/i)).find(Boolean);
  const count = work ? { done: +(work[1] || work[3]), of: +(work[2] || work[4]) } : null;
  return { cur, since, count };
}

/** The phases of a model job as a track: done ones checked, the current one with its own timer. */
export function PhaseTrack({ job, lines }: { job: Job; lines: string[] }) {
  const running = job.state === "running";
  const now = useNow(running);
  const phases = phasesFor(job);
  if (!phases) return null;
  const { cur, since, count } = phaseState(phases, lines, now);
  const ended = job.state !== "running";
  const end = ended ? (job.state === "succeeded" ? phases.length : Math.max(cur, 0)) : cur;
  const current = !ended && cur >= 0 ? phases[cur] : null;
  return (
    <div className="ptrack">
      <ol className={`ptrack-steps ${ended ? `pt-${job.state}` : ""}`}>
        {phases.map((ph, i) => {
          const st = i < end ? "done" : i === end && !ended ? "now" : i === end && job.state !== "succeeded" ? "stop" : "next";
          return (
            <li key={ph.key} className={`pt-${st}`}>
              <span className="pt-bar" aria-hidden />
              <span className="pt-l">
                {ph.label}
                {st === "now" && ph.key === "work" && count ? <> · {count.done} of {count.of}</> : null}
                {st === "now" && since ? <span className="pt-t"> {dur(Math.max(0, Math.round(now - since)))}</span> : null}
              </span>
            </li>
          );
        })}
      </ol>
      {current?.hint && job.detail !== "cancelling" && <p className="pt-hint">{current.hint}</p>}
    </div>
  );
}
