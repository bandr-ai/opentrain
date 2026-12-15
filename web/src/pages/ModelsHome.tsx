import { PendingDecision } from "./Artifacts";
import { displayTitle } from "./names";
import { useState } from "react";
import { useApp } from "../App";
import { ago, money } from "../ui";
import { current, useModels } from "./Climb";
import { fillComposer } from "./Composer";
import { Dock } from "./Dock";
import { ClimbHero, GlyphCaret, GlyphTable, GlyphTerminal } from "./Glyphs";
import { planPending } from "./Plan";

const TEMPLATES = [
  { key: "coding", title: "Import coding traces", Glyph: GlyphTerminal, hint: "Train on how you already work.",
    text: "Help me choose repositories and import coding traces for review. Show me the data before we plan training." },
  { key: "dataset", title: "Use a dataset", Glyph: GlyphTable, hint: "Bring prompts or examples you have.", text: "Help me choose or import a dataset for a new model." },
  { key: "describe", title: "Describe a model", Glyph: GlyphCaret, hint: "Say what it should do; the agent builds the data.", text: "Help me define a new model. Ask me what it should do and what data I have." },
];

const start = (kind: string, name: string, n: number) => kind === "coding"
  ? `Review my coding traces and suggest any additional imports. Keep my ${n} sealed tasks fixed and propose a baseline evaluation.`
  : `Start a model from ${name}: score the base model on its ${n} held-out rows, then plan a first post-training run.`;

export default function ModelsHome() {
  const { sessions, needsYou, plans, jobs, open, asks } = useApp();
  const running = jobs.filter((j) => j.state === "running");
  const res = useModels();
  const all = res.data?.models ?? [];
  // sealed tasks with nothing scored on them yet are not a model: home offers to start one from them instead
  const models = all.filter((m) => m.scored), ready = all.filter((m) => !m.scored);
  const [about, setAbout] = useState("");
  const [query, setQuery] = useState("");
  // nothing trained yet: the start cards are the page, under the hill
  const empty = !!res.data && !models.length;
  const hasVersions = models.some(m => m.attempts.length > 0);
  const term = query.trim().toLowerCase();
  const shown = models.flatMap(m => {
    const active = current(m);
    if (!term || m.name.toLowerCase().includes(term)) return [{m, version: active}];
    const candidates = [...(m.base ? [m.base] : []), ...m.attempts].reverse();
    const match = candidates.find(v => v.name.toLowerCase() === term)
      ?? candidates.find(v => v.name.toLowerCase().includes(term));
    return match ? [{m, version: match}] : [];
  });
  const recent = sessions.filter(s => !s.parent_id && !needsYou.has(s.id)).slice(0, 5);
  const decisionChats = new Set(open.map(a => a.session_id));
  const otherAsks = new Set([...asks.questions, ...asks.permissions, ...asks.proposals].map(a => a.session_id));
  const waiting = sessions.filter(s => !s.parent_id && needsYou.has(s.id) &&
    (!decisionChats.has(s.id) || otherAsks.has(s.id) || planPending(plans[s.id]))).slice(0, 4);

  return (
    <div className="rv-page rv-home">
      <div className="rv-wrap">
        <header className="ws-line">
          <h1>Models</h1>
          {(models.length > 1 || hasVersions) && <input type="search" className="ws-search" value={query}
            aria-label="Search models" placeholder="Search models or versions" onChange={e => setQuery(e.target.value)} />}
        </header>
        {res.error && <div role="alert">Couldn’t load models. <button className="rv-btn" onClick={res.reload}>Retry</button></div>}
        {!res.data && !res.error && <p role="status">Loading models…</p>}
        {!!open.length && <div className="decision-stack" aria-live="polite">
          {open.map(page => <PendingDecision key={page.id} page={page}
            chat={displayTitle(sessions.find(s => s.id === page.session_id)?.title, "Open chat")} />)}
        </div>}
        {empty && <div className="home-hero">
          <ClimbHero />
          <p>Every run is scored on tasks it never trained on. Only improvements are kept.</p>
        </div>}
        <section className={"model-actions" + (empty ? " big" : "")} aria-label="Start a model">
            {TEMPLATES.map(({ key, title, hint, Glyph, text }) => (
              <button key={key} onClick={() => { setAbout(""); fillComposer(text); }}>
                <Glyph size={empty ? 26 : 19} />
                {empty ? <span><strong>{title}</strong><small>{hint}</small></span> : title}
              </button>
            ))}
        </section>
        {!!models.length && <section aria-label="Models">
          <div className="model-entry model-columns"><span>Model</span><span>Version</span><span>Tasks passed</span></div>
          {!shown.length && <p role="status">No matching models</p>}
          {shown.map(({m, version}) => {
            const suffix = version && term ? "/" + encodeURIComponent(version.name) : "";
            const href = "#/m/" + encodeURIComponent(m.id) + suffix;
            return <a key={href} className="model-entry" href={href}>
              <strong>{m.name}</strong>
              <span className="rv-muted">{version?.name === "base" ? "Base" : version?.name || "—"}</span>
              <span className="model-result">
                {version && version.tasks > 0 ? <>
                  <span className="ws-bar"><i style={{width: 100 * version.passed / version.tasks + "%"}} /></span>
                  {version.passed} / {version.tasks}
                </> : "Unscored"}
              </span>
              <span aria-hidden="true">→</span>
            </a>;
          })}
        </section>}
        {!!ready.length && <section>
          <h2>Ready for evaluation</h2>
          {ready.map(m => <div key={m.id} className="home-item">
            <span>{m.name} <small className="rv-muted"> · {m.tasks} sealed tasks</small></span>
            <button className="rv-btn" onClick={() => { setAbout(m.id); fillComposer(start(m.kind, m.id, m.tasks)); }}>
              Draft evaluation
            </button>
          </div>)}
        </section>}

        {waiting.length > 0 && (
          <section className="attention" aria-label="Needs attention">
            <h2>Needs attention</h2>
            {waiting.map(s => {
              const plan = plans[s.id];
              const review = planPending(plan);
              const title = displayTitle(s.title, "Untitled chat");
              return <a key={s.id} className="attention-row" href={`#/c/${encodeURIComponent(s.id)}`}>
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinejoin="round" aria-hidden="true">
                  <path d="M5 4h14a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H9l-6 4V6a2 2 0 0 1 2-2Z" />
                  <path d="M7 9h10M7 13h6" />
                </svg>
                <span title={title}>{title}</span>
                {review && <small>Est. {money(plan!.estimate_usd)}</small>}
                <strong>{review ? "Review plan" : "Reply"} →</strong>
              </a>;
            })}
          </section>
        )}

        {running.length > 0 && (
          <a className="rv-running" href={running.length === 1 ? `#/jobs/${encodeURIComponent(running[0].id)}` : "#/jobs"}>
            <span className="dot busy" aria-hidden="true" />
            <span className="rv-grow">{running.length === 1 ? running[0].title || "1 job running" : `${running.length} jobs running`}</span>
            <span className="rv-muted rv-small">Watch it in Jobs →</span>
          </a>
        )}

        {!!recent.length && <section>
          <h2>Recent chats</h2>
          {recent.map(s => <a key={s.id} className="home-item" href={`#/c/${encodeURIComponent(s.id)}`}>
            <span>{displayTitle(s.title, "Untitled chat")}</span>
            <small className="rv-muted">{ago(s.time?.updated ?? s.time?.created)}</small>
          </a>)}
        </section>}
      </div>
      <Dock models={all} about={about} />
    </div>
  );
}
