import { displayTitle } from "./names";
import { useState } from "react";
import { useApp } from "../App";
import { ago, money } from "../ui";
import { current, shortName, useModels } from "./Climb";
import { fillComposer } from "./Composer";
import { Dock } from "./Dock";
import type { ModelCard } from "../api";
import { BaseCamp, ClimbDither, HomeArt, ModelHill, TableArt, TileArt } from "./HomeArt";
import { planPending } from "./Plan";

const TEMPLATES = [
  { key: "coding", title: "Import coding traces", art: "trace" as const, hint: "Your coding-agent sessions become the training data. The model learns from work you already did.",
    text: "Help me choose repositories and import coding traces for review. Show me the data before we plan training." },
  { key: "dataset", title: "Use a dataset", art: "dataset" as const, hint: "Bring prompts or examples you have.", text: "Help me choose or import a dataset for a new model." },
  { key: "describe", title: "Describe a model", art: "swirl" as const, hint: "Say what it should do; the agent builds the data.", text: "Help me define a new model. Ask me what it should do and what data I have." },
];

const start = (kind: string, name: string, n: number) => kind === "coding"
  ? `Review my coding traces and suggest any additional imports. Keep my ${n} sealed tasks fixed and propose a baseline evaluation.`
  : `Start a model from ${name}: score the base model on its ${n} held-out rows, then plan a first post-training run.`;

/** One way to start, on the empty home: its picture moves while the card is hovered or focused. */
function StartCard({ title, hint, art, tall, onPick }: {
  title: string; hint: string; art: "trace" | "dataset" | "swirl"; tall: boolean; onPick: () => void;
}) {
  const [live, setLive] = useState(false);
  return (
    <button className={tall ? "tall" : ""} onClick={onPick} onMouseEnter={() => setLive(true)}
      onMouseLeave={() => setLive(false)} onFocus={() => setLive(true)} onBlur={() => setLive(false)}>
      <span className="home-pic">{art === "swirl"
        ? <HomeArt shape="swirl" live={live} scale={tall ? 0.55 : 0.7} />
        : art === "trace" ? <TileArt live={live} /> : <TableArt live={live} />}</span>
      <span className="home-words"><strong>{title}</strong><small>{hint}</small></span>
    </button>
  );
}

/** A model on home: its climb from the base through every version, and what speaks for it now. */
function ModelTile({ m, version, href, shader }: {
  m: ModelCard; version: { name: string; passed: number; tasks: number } | null; href: string; shader: boolean;
}) {
  const base = m.base;
  const gain = version && base && version.name !== base.name ? version.passed - base.passed : null;
  const steps = [...(base ? [{ ...base, name: "base" }] : []), ...m.attempts];
  const said = steps.map(s => `${s.name === "base" ? "base" : s.name} ${s.passed} of ${s.tasks}`).join(", ");
  return (
    <a className="model-tile" href={href}>
      <span className="model-tile-pic">
        <ModelHill steps={steps} flag={version?.name === base?.name ? "base" : version?.name} shader={shader}
          label={`${m.name}: ${said}`} />
      </span>
      <span className="model-tile-words">
        <span className="model-tile-head">
          <strong title={m.name}>{m.name}</strong>
          <span className="model-tile-version">{version?.name === "base" ? "Base" : version ? shortName(version.name) : "Unscored"}</span>
        </span>
        {version && version.tasks > 0 ? <>
          <span className="model-tile-score"><b>{version.passed}</b> / {version.tasks} tasks passed</span>
          <span className="ws-bar" aria-hidden="true"><i style={{ width: 100 * version.passed / version.tasks + "%" }} /></span>
          <small>{gain === null ? `${m.attempts.length ? m.attempts.length + " versions" : "No trained version yet"}`
            : `Base ${base!.passed} / ${base!.tasks} · ${gain >= 0 ? "+" : ""}${gain} tasks`}</small>
        </> : <small>Not scored yet</small>}
      </span>
    </a>
  );
}

// cards whose hill is drawn by the shader (a WebGL canvas each, and a browser keeps only so many); the rest draw it in SVG
const SHADED = 8;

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
  // what waits on the person: a decision a chat's page asks (answered in that chat, where its card is), then the chats
  // waiting on a reply or a plan. Home lists them; it does not carry the decision cards themselves.
  const decisions = open.filter(a => a.session_id && a.decision && !a.decision.chosen);
  const waiting = sessions.filter(s => !s.parent_id && needsYou.has(s.id) &&
    (!decisionChats.has(s.id) || otherAsks.has(s.id) || planPending(plans[s.id]))).slice(0, 4);
  // the three start cards are the whole page only when there is nothing else on it; once there are models, sealed
  // tasks, chats or jobs to get back to, one wide "Describe a model" card under the hill stands in for them
  const bare = empty && !ready.length && !recent.length && !waiting.length && !running.length && !open.length;
  const describe = TEMPLATES.find(t => t.key === "describe")!;

  return (
    <div className={"rv-page rv-home" + (bare ? " is-empty" : "")}>
      <div className="rv-wrap">
        <div className="home-hero">
          <h1>What should your model<br />get better at?</h1>
          <ClimbDither />
        </div>
        {bare && <section className="home-bento" aria-label="Start a model">
          {TEMPLATES.map(({ key, ...t }, i) => <StartCard key={key} {...t} tall={i === 0}
            onPick={() => { setAbout(""); fillComposer(t.text); }} />)}
        </section>}
        {res.error && <div role="alert">Couldn’t load models. <button className="rv-btn" onClick={res.reload}>Retry</button></div>}
        {!res.data && !res.error && <p role="status">Loading models…</p>}

        {(decisions.length > 0 || waiting.length > 0) && (
          <section className="attention" aria-label="Needs attention">
            <h2>Needs attention</h2>
            {decisions.map(a => {
              const chat = displayTitle(sessions.find(s => s.id === a.session_id)?.title, "Open chat");
              return <a key={a.id} className="attention-row" href={`#/c/${encodeURIComponent(a.session_id || "")}`}>
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                  <path d="M12 3 3 7.5l9 4.5 9-4.5L12 3Z" /><path d="m3 12 9 4.5 9-4.5M3 16.5 12 21l9-4.5" />
                </svg>
                <span title={chat}><b>{a.decision!.question || a.title}</b> <small>{chat}</small></span>
                <strong>Decide →</strong>
              </a>;
            })}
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

        {!!models.length && <section className="home-models" aria-label="Your models">
          <div className="home-models-head">
            <h2>Your models</h2>
            {models.length >= 5 && <input type="search" className="ws-search" value={query}
              aria-label="Search models" placeholder="Search models or versions" onChange={e => setQuery(e.target.value)} />}
          </div>
          {!shown.length && <p role="status">No matching models</p>}
          <div className="model-tiles">
            {shown.map(({m, version}, i) => {
              const suffix = version && term ? "/" + encodeURIComponent(version.name) : "";
              const href = "#/m/" + encodeURIComponent(m.id) + suffix;
              return <ModelTile key={href} m={m} version={version} href={href} shader={i < SHADED} />;
            })}
          </div>
        </section>}

        {!!ready.length && <section aria-label="Ready for evaluation">
          <h2>Ready for evaluation</h2>
          <div className="model-tiles">
            {ready.map(m => <button key={m.id} type="button" className="model-tile is-camp"
              onClick={() => { setAbout(m.id); fillComposer(start(m.kind, m.id, m.tasks)); }}>
              <span className="model-tile-pic"><BaseCamp /></span>
              <span className="model-tile-words">
                <span className="model-tile-head"><strong title={m.name}>{m.name}</strong></span>
                <span className="model-tile-score"><b>{m.tasks}</b> sealed tasks, nothing scored yet</span>
                <small>Draft its first evaluation →</small>
              </span>
            </button>)}
          </div>
        </section>}

        {!!res.data && !bare && <section className="home-bento is-wide" aria-label="Start a model">
          <StartCard {...describe} tall={false} onPick={() => { setAbout(""); fillComposer(describe.text); }} />
        </section>}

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
