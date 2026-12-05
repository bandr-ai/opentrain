import { useEffect, useMemo, useRef, useState } from "react";
import { Job } from "../api";
import { useResource } from "../useResource";

// The log of the job in front of you, on the Live page itself: newest lines at the bottom, times in a quiet
// column, passes and failures coloured, following along while you are at the bottom and holding still when
// you scroll up to read. The whole log stays one click away.

const TAIL = 200;
type Kind = "ok" | "bad" | "warn" | "";
type Line = { key: number; time: string; text: string; kind: Kind };

const STAMP = /^(\d{2}:\d{2}:\d{2})\s+(.*)$/;

function parse(raw: string, i: number): Line {
  const m = raw.match(STAMP);
  const text = (m ? m[2] : raw).replace(/\s+$/, "");
  const kind: Kind = /\b(error|failed|traceback|exception|fatal)\b/i.test(text) ? "bad"
    : /\b(warn|warning|retry|retrying|timed out|dropped)\b/i.test(text) ? "warn"
    : /^(kept|passed|done|finished|saved|✓)\b|\bpassed\b/i.test(text) ? "ok" : "";
  return { key: i, time: m ? m[1] : "", text, kind };
}

/** The job whose log is worth showing: a running one (the newest), else the one that ended last. */
export function logJob(jobs: Job[]): Job | undefined {
  const running = jobs.filter((j) => j.state === "running").sort((a, b) => (b.time?.started || 0) - (a.time?.started || 0));
  if (running.length) return running[0];
  return [...jobs].sort((a, b) => (b.time?.ended || 0) - (a.time?.ended || 0))[0];
}

export function LiveLog({ jobs }: { jobs: Job[] }) {
  const [pick, setPick] = useState<string | null>(null);
  const job = jobs.find((j) => j.id === pick) ?? logJob(jobs);
  const running = job?.state === "running";
  const res = useResource<{ lines: string[] }>(job ? `/api/job/${encodeURIComponent(job.id)}/logs?tail=${TAIL}` : null, {
    events: (e) => e.type.startsWith("job.") && e.data?.id === job?.id,
    poll: running ? 2000 : false,
  });
  const lines = useMemo(() => (res.data?.lines ?? []).map(parse).filter((l) => l.text), [res.data]);
  const body = useRef<HTMLDivElement>(null);
  const [follow, setFollow] = useState(true);

  useEffect(() => {
    const el = body.current;
    if (el && follow) el.scrollTop = el.scrollHeight;
  }, [lines, follow, job?.id]);

  if (!job) return null;
  const onScroll = () => {
    const el = body.current;
    if (el) setFollow(el.scrollHeight - el.scrollTop - el.clientHeight < 24);
  };
  const others = jobs.filter((j) => j.id !== job.id && j.state === "running");
  return (
    <section className="ll" aria-label="Log">
      <header className="ll-head">
        <span className={`ll-dot ${running ? "on" : ""}`} aria-hidden="true" />
        <h2>Log</h2>
        <span className="ll-job" title={job.title}>{job.title}</span>
        {others.length > 0 && (
          <select className="ll-pick" aria-label="Show the log of another running job" value={job.id} onChange={(e) => setPick(e.target.value)}>
            {[job, ...others].map((j) => <option key={j.id} value={j.id}>{j.title}</option>)}
          </select>
        )}
        <span className="grow" />
        {!follow && <button className="btn sm ghost" onClick={() => setFollow(true)}>Jump to latest ↓</button>}
        <a href={`#/jobs/${encodeURIComponent(job.id)}`}>Full log ↗</a>
      </header>
      <div className="ll-body" ref={body} onScroll={onScroll} role="log" aria-live={running ? "polite" : "off"}>
        {lines.length === 0 ? (
          <p className="ll-empty">{res.loading ? "Loading…" : running ? "Waiting for the first line…" : "This job wrote no log lines."}</p>
        ) : lines.map((l) => (
          <div key={l.key} className={`ll-row ${l.kind}`}>
            <time>{l.time}</time>
            <span>{l.text}</span>
          </div>
        ))}
      </div>
    </section>
  );
}
