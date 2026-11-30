import { useApp } from "../App";
import { pct } from "../ui";
import { kindLabel } from "./Artifacts";

// The run map: where the loop stands (each step a node with its state), the pages the work has made so far,
// and what is running. Clicking a node or a page opens it in the middle; the agent stays on the right.

export default function RunMap({ selected }: { selected: string }) {
  const { board, artifacts, jobs } = useApp();
  const running = jobs.filter((j) => j.state === "running");
  const asks = new Set((board?.proposals || []).map((p) => p.stage).filter(Boolean));
  return (
    <aside className="runmap" aria-label="Run map">
      <a className={`rm-now ${selected === "now" ? "on" : ""}`} href="#/now">
        <span className={`dot ${running.length ? "busy" : "good"}`} /> Now <span className="rm-sum">{running.length ? `${running.length} running` : "live"}</span>
      </a>
      <div className="rm-k">Run</div>
      <ol className="rm-steps">
        {(board?.stages || []).map((s) => (
          <li key={s.key}>
            <a className={`rm-node ${s.state} ${s.current ? "cur" : ""} ${selected === `s:${s.key}` ? "on" : ""}`}
              href={`#/s/${s.key}`} title={s.summary}>
              <span className="rm-dot" aria-hidden="true" />
              <span className="rm-text">
                <span className="rm-name">{s.label}{asks.has(s.key) && <span className="dot waiting" title="a step waits for your OK" />}</span>
                {s.summary && <span className="rm-sum">{s.summary}</span>}
              </span>
            </a>
          </li>
        ))}
        {!board && <li className="rm-sum">loading…</li>}
      </ol>

      <div className="rm-k">Pages {artifacts && artifacts.length > 0 && <a href="#/a">all</a>}</div>
      {artifacts && artifacts.length === 0 && <p className="rm-empty">The agent puts its work here: a data card, an eval, a run, a release.</p>}
      <div className="rm-pages">
        {(artifacts || []).slice(0, 12).map((a) => {
          const ask = a.decision && !a.decision.chosen;
          return (
            <a key={a.id} className={`rm-page ${selected === `a:${a.id}` ? "on" : ""}`} href={`#/a/${encodeURIComponent(a.id)}`}>
              <span className="rm-name">{a.title}</span>
              <span className="rm-sum">{kindLabel(a.kind)}{a.version > 1 ? ` · v${a.version}` : ""}{ask && <b className="rm-ask"> · needs you</b>}</span>
            </a>
          );
        })}
      </div>

      {running.length > 0 && <>
        <div className="rm-k">Running <a href="#/jobs">jobs</a></div>
        <div className="rm-pages">
          {running.map((j) => (
            <a key={j.id} className={`rm-page ${selected === "jobs" ? "on" : ""}`} href={`#/jobs/${j.id}`}>
              <span className="rm-name"><span className="dot busy" /> {j.title}</span>
              <span className="rm-sum">{j.progress != null ? pct(j.progress) : j.detail || j.kind}</span>
              {j.progress != null && <span className="rm-bar"><i style={{ width: `${Math.round(j.progress * 100)}%` }} /></span>}
            </a>
          ))}
        </div>
      </>}
    </aside>
  );
}
