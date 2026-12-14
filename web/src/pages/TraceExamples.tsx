import { useMemo, useState } from "react";
import { api } from "../api";
import { Modal, toastError, useAsync } from "../ui";
import { SEALED_NOTE, usePerson, useResource } from "../useResource";
import "./traceExamples.css";

// The person's own sessions as training data, best first. Every request has a score from 0 to 1 built from
// evidence the work was good (its lines are still in the repo, checks passed after the last edit, what they said
// next, no churn or loops); those at or above the line go in. Each row says why, and any one can be flipped in or
// out. Repaired rows are a corrected request with the path that worked after the correction. Work a sealed task
// came from is sealed too: only the person's own browser (signed in by `opentrain web`) can open it.

type Row = {
  copies?: number; key: string; score: number; reasons: string[]; in: boolean; why_out: string | null; choice: "in" | "out" | null;
  sealed: boolean; agent?: string; repo?: string | null; at?: string | null; repaired: { correction: string } | null;
  ask: string; turns: number; tool_calls: number;
};
type Review = { min_score: number; total: number; kept: number; dropped: Record<string, number>; rows: Row[] };
type Detail = Row & { messages: { role: string; content: unknown; tool_calls?: { function?: { name?: string; arguments?: string } }[] }[] };

type Show = "all" | "in" | "out" | "repaired" | "picked" | "sealed";
const PAGE = 40;

/** "+0.25 its lines survived" -> ["up", "its lines survived"]. */
function reason(r: string): { dir: "up" | "down" | "flat"; text: string; delta: number } {
  const m = r.match(/^([+−-])(\d+(?:\.\d+)?)\s+(.*)$/);
  if (!m) return { dir: "flat", text: r.replace(/^±\s*/, ""), delta: 0 };
  const d = Number(m[2]);
  return { dir: m[1] === "+" ? "up" : "down", text: m[3], delta: m[1] === "+" ? d : -d };
}

/** The reason that moved the score most: the one-line "why" for a row. */
function headline(r: Row): { dir: "up" | "down" | "flat"; text: string } {
  const rs = r.reasons.map(reason);
  const top = [...rs].sort((a, b) => Math.abs(b.delta) - Math.abs(a.delta))[0];
  return top && top.delta !== 0 ? top : { dir: "flat", text: "no evidence either way" };
}

const when = (at?: string | null) => {
  if (!at) return "";
  const d = new Date(at);
  return Number.isNaN(d.getTime()) ? "" : d.toLocaleDateString(undefined, { month: "short", day: "numeric" });
};

export function TraceExamples({ explorer = false }: { explorer?: boolean }) {
  const { data, reload, error } = useResource<Review>("/api/traces/examples", {
    events: (e) => e.type === "traces.updated" || (e.type === "job.updated" && e.data?.state === "succeeded"),
  });
  const pageSize = explorer ? PAGE : 6;
  const [show, setShow] = useState<Show | null>(null);
  const active = show ?? (explorer || !data?.kept ? "all" : "in");
  const [limit, setLimit] = useState(pageSize);
  const [open, setOpen] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const signedIn = usePerson();
  const person = !explorer && signedIn;
  const [filters, setFilters] = useState({query: "", repo: "", agent: "", from: "", to: "", copies: false});
  function change(next: Partial<typeof filters>) {
    setFilters({...filters, ...next});
    setLimit(pageSize);
  }

  const rows = useMemo(() => (data?.rows || []).filter(r => {
    if (filters.query && ![r.ask, r.key].some(value => value.toLowerCase().includes(filters.query.trim().toLowerCase()))) return false;
    if (filters.repo && filters.repo !== r.repo || filters.agent && filters.agent !== r.agent) return false;
    if (filters.copies && (r.copies ?? 0) < 2) return false;
    if (filters.from || filters.to) {
      const date = new Date(r.at || "");
      if (isNaN(date.getTime())) return false;
      const day = new Date(date.getTime() - date.getTimezoneOffset() * 60000).toISOString().slice(0,10);
      if (filters.from && day < filters.from || filters.to && day > filters.to) return false;
    }
    if (active === "sealed") return r.sealed;
    return active === "all" ? true : active === "in" ? r.in : active === "out" ? !r.in : active === "repaired" ? !!r.repaired : !!r.choice;
  }), [data, active, filters]);
  if (!data?.total) return explorer || error || !data ? <p className="rv-muted">{error ? "Could not load examples." : data ? "No examples yet. Import coding sessions from chat to review them here." : "Loading examples…"}</p> : null;

  const pick = async (r: Row, choice: "in" | "out" | null) => {
    setBusy(r.key);
    try { await api.post("/api/traces/override", { key: r.key, choice }); reload(); } catch (e) { toastError(e); } finally { setBusy(null); }
  };
  const sealed = data.rows.filter(r => r.sealed).length;
  const repaired = data.rows.filter((r) => r.repaired).length;
  const picked = data.rows.filter((r) => r.choice).length;

  return (
    <section className="now-card tx">
      {!explorer && <>
        <div className="trace-title">
          <h2>Project traces</h2>
          <a href="#/traces/sessions">Open explorer →</a>
        </div>
        <div className="trace-totals">
          <span><b>{data.total.toLocaleString()}</b>Imported</span>
          <span><b>{data.kept.toLocaleString()}</b>Eligible</span>
          <span><b>{(data.total - data.kept).toLocaleString()}</b>Excluded</span>
        </div>
        <div className="trace-ratio" aria-hidden="true"><i style={{width: 100*data.kept/data.total+"%"}} /></div>
        <details className="trace-distribution">
          <summary>Score distribution <span>Threshold {data.min_score}</span></summary>
          <ScoreStrip rows={data.rows} line={data.min_score} />
        </details>
        <div className="trace-controls">
          <input className="ws-search" type="search" aria-label="Search project traces" placeholder="Search traces" value={filters.query}
            onChange={e=>change({query:e.target.value})} />
          <select className="ws-search" aria-label="Filter traces" value={active} onChange={e=>{setShow(e.target.value as Show);setLimit(pageSize);}}>
            <option value="all">All ({data.total})</option>
            <option value="in">Eligible ({data.kept})</option>
            <option value="out">Excluded ({data.total - data.kept})</option>
            <option value="sealed">Sealed ({sealed})</option>
            <option value="repaired">Repaired ({repaired})</option>
            <option value="picked">Your picks ({picked})</option>
          </select>
        </div>
      </>}
      {explorer && <>
      <div className="tx-head">
        <h2 className="label">Coding traces</h2>
        <p className="small muted">
          <b className="tx-big">{data.kept}</b> of {data.total} selected for training. Threshold {data.min_score}.
        </p>
      </div>
      <ScoreStrip rows={data.rows} line={data.min_score} />
      <div className="ws-tools">
        <input className="ws-search" type="search" placeholder="Search requests or IDs" aria-label="Search coding traces" value={filters.query} onChange={e => change({query:e.target.value})} />
        {(["repo","agent"] as const).map(k => <label key={k}>{k === "repo" ? "Repository" : "Agent"}
          <select value={filters[k]} onChange={e => change({[k]: e.target.value})}>
            <option value="">All</option>
            {[...new Set(data.rows.map(r => r[k]).filter(Boolean))].sort().map(v => <option key={v}>{v}</option>)}
          </select></label>)}
        {(["from","to"] as const).map(k => <label key={k}>{k === "from" ? "From" : "Through"}
          <input type="date" value={filters[k]} onChange={e => change({[k]: e.target.value})} /></label>)}
        <label><span><input type="checkbox" checked={filters.copies} onChange={e => change({copies:e.target.checked})}/> Exact duplicates</span></label>
        <button className="rv-btn" onClick={() => {change({query:"", repo:"", agent:"", from:"", to:"", copies:false}); setShow("all");}}>Reset</button>
      </div>
      <div className="row wrap filters">
        <div className="seg" role="group" aria-label="Show">
          {([["all", `all ${data.total}`], ["in", `in ${data.kept}`], ["out", `out ${data.total - data.kept}`],
            ["repaired", `repaired ${repaired}`], ["picked", `your picks ${picked}`]] as [Show, string][]).map(([k, l]) => (
            <button key={k} className={active === k ? "on" : ""} onClick={() => { setShow(k); setLimit(pageSize); }}>{l}</button>
          ))}
        </div>
      </div>
      <p className="small muted" role="status">{rows.length} matching</p>
      </>}
      <ol className="tx-list">
        {rows.slice(0, limit).map((r) => {
          const h = headline(r);
          return (
            <li key={r.key} className={`tx-row ${r.in ? "is-in" : "is-out"}`}>
              <button className="tx-score" style={{ ["--s" as string]: r.score }} onClick={() => (!r.sealed || person) && setOpen(r.key)}
                title={r.reasons.join("\n")} aria-label={`score ${r.score.toFixed(2)}, open`} disabled={r.sealed && !person}>
                {r.score.toFixed(2)}
              </button>
              <div className="tx-main">
                <button className="tx-ask" onClick={() => (!r.sealed || person) && setOpen(r.key)} disabled={r.sealed && !person}
                  title={r.sealed ? explorer ? "Sealed for evaluation" : (person ? SEALED_NOTE : "Only a browser signed in by `opentrain web` can open it") : undefined}>
                  {(r.copies ?? 0) > 1 && <span className="tx-tag">{r.copies} copies</span>}
                  {r.repaired && <span className="tx-tag rep">repaired</span>}
                  {r.sealed ? <span className="faint">Sealed for evaluation</span> : r.ask || <span className="faint">no request text</span>}
                </button>
                <div className="tx-meta">
                  {explorer && <span className={`tx-why ${h.dir}`}>{h.dir === "up" ? "▲" : h.dir === "down" ? "▼" : "·"} {h.text}</span>}
                  <span className="faint">{[r.agent, r.repo, when(r.at), r.turns ? `${r.turns} turns` : ""].filter(Boolean).join(" · ")}</span>
                </div>
                {!r.in && !r.sealed && r.why_out && <div className="tx-out">{r.why_out}</div>}
              </div>
              {!r.sealed && (
                <div className="tx-pick seg" role="group" aria-label="Train on it">
                  <button className={r.choice === "in" ? "on in" : ""} disabled={busy === r.key} onClick={() => pick(r, r.choice === "in" ? null : "in")}
                    title="Train on it whatever its score">in</button>
                  <button className={!r.choice ? "on" : ""} disabled={busy === r.key} onClick={() => pick(r, null)}
                    title="Go by the score">auto</button>
                  <button className={r.choice === "out" ? "on out" : ""} disabled={busy === r.key} onClick={() => pick(r, r.choice === "out" ? null : "out")}
                    title="Leave it out">out</button>
                </div>
              )}
            </li>
          );
        })}
      </ol>
      {rows.length > limit && (
        <button className="btn sm tx-more" onClick={() => setLimit(limit + pageSize)}>Show {Math.min(pageSize, rows.length - limit)} more of {rows.length - limit}</button>
      )}
      {!rows.length && <p className="faint small">No traces match these filters.</p>}
      {open && <ExampleModal k={open} sealed={!!rows.find((r) => r.key === open)?.sealed} onClose={() => setOpen(null)} />}
    </section>
  );
}

/** Where the scores fall, ten buckets from 0 to 1, with the line that decides what goes in. */
function ScoreStrip({ rows, line }: { rows: Row[]; line: number }) {
  const bins = Array.from({ length: 10 }, () => ({ inn: 0, out: 0 }));
  for (const r of rows) {
    const b = bins[Math.min(9, Math.floor(r.score * 10))];
    if (r.in) b.inn += 1; else b.out += 1;
  }
  const max = Math.max(1, ...bins.map((b) => b.inn + b.out));
  return (
    <figure className="tx-strip" aria-label="How the scores fall">
      <div className="tx-bins">
        {bins.map((b, i) => (
          <div key={i} className="tx-bin" title={`${(i / 10).toFixed(1)}–${((i + 1) / 10).toFixed(1)}: ${b.inn} in, ${b.out} out`}>
            <i className="out" style={{ height: `${(b.out / max) * 100}%` }} />
            <i className="in" style={{ height: `${(b.inn / max) * 100}%` }} />
            {b.inn + b.out > 0 && <span>{b.inn + b.out}</span>}
          </div>
        ))}
        <span className="tx-line" style={{ left: `${line * 100}%` }}><em>≥ {line}</em></span>
      </div>
      <figcaption className="faint small"><span>0</span><span>1</span></figcaption>
    </figure>
  );
}

function ExampleModal({ k, sealed, onClose }: { k: string; sealed: boolean; onClose: () => void }) {
  const { data, error } = useAsync(() => api.get<Detail>(`/api/${sealed ? "sealed/traces" : "traces/examples"}/${encodeURIComponent(k)}`), [k, sealed]);
  const text = (c: unknown) => (typeof c === "string" ? c : Array.isArray(c) ? c.map((p) => (p as { text?: string })?.text || "").join(" ") : c == null ? "" : JSON.stringify(c));
  return (
    <Modal wide title={data ? `Score ${data.score.toFixed(2)} · ${data.in ? "goes in" : "left out"}` : "Trace example"} onClose={onClose}>
      {error && <p className="err">{error}</p>}
      {!data && !error && <p className="faint"><span className="spinner" /> loading…</p>}
      {data && (
        <>
          {sealed && <p className="small"><b>{SEALED_NOTE}</b></p>}
          <ul className="tx-reasons">
            {data.reasons.map((r, i) => {
              const x = reason(r);
              return <li key={i} className={x.dir}><b>{x.delta ? `${x.delta > 0 ? "+" : "−"}${Math.abs(x.delta).toFixed(2)}` : "±0"}</b> {x.text}</li>;
            })}
          </ul>
          {data.repaired && (
            <p className="small muted">Repaired: your request with the path that worked after you said “{String((data.repaired as { correction?: string }).correction || "")}”. The wrong turn and the correction are cut out.</p>
          )}
          <div className="turns">
            {data.messages.filter((m) => m.role !== "system").map((m, i) => (
              <div key={i} className={`turn ${m.role}`}>
                <span className="role label">{m.role}</span>
                <div className="content">
                  {text(m.content) && <div className="pre">{text(m.content)}</div>}
                  {(m.tool_calls || []).map((c, j) => (
                    <div key={j} className="call mono small"><b>{c.function?.name}</b> {String(c.function?.arguments || "").slice(0, 1200)}</div>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </>
      )}
    </Modal>
  );
}
