import { useState } from "react";
import { useApp } from "../App";
import { ago, money } from "../ui";
import { caption, Climb, current, useModels } from "./Climb";
import { fillComposer } from "./Composer";
import { Dock } from "./Dock";
import { ClimbHero, GlyphCaret, GlyphClimb, GlyphTable, GlyphTerminal } from "./Glyphs";
import { planPending } from "./Plan";

// Home: every model the project is building, each as its climb on its own sealed tasks, what is waiting on the
// person, one line saying what is running (the live view is on Jobs), and the chat bar. Starting a new model is a chat.

// The starts: Hack Hour (a coding model from the person's history in an hour), coding on their own terms, a
// dataset, or a description. Each one only fills the chat bar. A start names the goal, never training settings
// (rounds, method, backend): the agent and its Hack Hour skill choose those and show them in the plan.
const TEMPLATES = [
  { key: "hack", title: "Hack Hour", line: "Build a coding gym from your repos, train Qwen3.5-4B on it and compare scores.",
    Glyph: GlyphClimb, text: "Run Hack Hour on my coding history with Qwen3.5-4B. Show me the plan, then compare the original and trained models on the same held-out tasks." },
  { key: "coding", title: "Coding, my way", line: "Choose which repos to learn from and what you want your coding agent to do better.", Glyph: GlyphTerminal,
    text: "Help me train a coding model on my own work. Start with this project and its coding sessions. Identify recurring problems, recommend a training approach, and show how we’ll measure improvement on held-out tasks. Ask only if a missing detail would change the plan." },
  { key: "dataset", title: "From a dataset", line: "Bring examples and a way to check answers.", Glyph: GlyphTable, text: "Make a new model from this dataset: " },
  { key: "describe", title: "Describe it", line: "Say what it should get better at. The agent works out the rest.", Glyph: GlyphCaret, text: "Make a new model that " },
];

const start = (kind: string, name: string, n: number) => kind === "coding"
  ? `Run Hack Hour on my coding history with Qwen3.5-4B. Keep my ${n} sealed tasks fixed as the held-out split, show me the plan, then compare the original and trained models on that split.`
  : `Start a model from ${name}: score the base model on its ${n} held-out rows, then plan a first post-training run.`;

export default function ModelsHome() {
  const { sessions, needsYou, plans, jobs } = useApp();
  const running = jobs.filter((j) => j.state === "running");
  const res = useModels();
  const all = res.data?.models ?? [];
  // sealed tasks with nothing scored on them yet are not a model: home offers to start one from them instead
  const models = all.filter((m) => m.scored), ready = all.filter((m) => !m.scored);
  const [about, setAbout] = useState("");
  // on a home with no model yet, sealed coding tasks are the "Coding" starter itself (ready to score), not a banner above it
  const codingReady = !models.length ? ready.find((m) => m.kind === "coding") : undefined;
  const readyRows = ready.filter((m) => m !== codingReady);
  const waiting = sessions.filter((s) => !s.parent_id && needsYou.has(s.id)).slice(0, 4);
  const climbed = models.filter((m) => m.base && m.best && m.best !== m.base.name).length;

  return (
    <div className="rv-page rv-home">
      <div className="rv-wrap">
        <header className="rv-head rv-hero">
          <div className="rv-hero-text">
            <h1>Your models</h1>
            <p>{!res.data ? "Loading…" : models.length
              ? `${models.length} model${models.length === 1 ? "" : "s"}. ${climbed} ${climbed === 1 ? "has" : "have"} climbed past ${climbed === 1 ? "its" : "their"} base model. Each line is the score on that model's own sealed tasks.`
              : "No models yet. Pick a start below, or just tell the agent what it should get better at."}</p>
          </div>
          {res.data && <ClimbHero />}
        </header>

        {readyRows.length > 0 && (
          <section className="rv-card rv-list">
            {readyRows.map((m) => (
              <div key={m.id} className="rv-list-row">
                <span className="rv-grow"><b>{m.tasks} sealed tasks{m.kind === "coding" ? " from your coding history" : ` from ${m.name}`}</b>
                  <span className="rv-muted">Ready to score on. Nothing is trained on them yet, so there is no model.</span></span>
                <button className="rv-btn" onClick={() => { setAbout(m.id); fillComposer(start(m.kind, m.name, m.tasks)); }}>
                  Start your {m.kind === "coding" ? "coding" : m.name} model
                </button>
              </div>
            ))}
          </section>
        )}

        {waiting.length > 0 && (
          <section className="rv-card rv-list">
            {waiting.map((s) => {
              const plan = plans[s.id];
              return (
                <div key={s.id} className="rv-list-row">
                  <span className="rv-grow"><b>{s.title || "A chat"}</b>{" "}
                    <span className="rv-muted">{planPending(plan)
                      ? `has a plan ready to approve: ${plan!.steps.length} step${plan!.steps.length === 1 ? "" : "s"}, about ${money(plan!.estimate_usd)}.`
                      : "is waiting on your answer."}</span></span>
                  <a className="rv-btn" href={`#/c/${encodeURIComponent(s.id)}`}>Open chat</a>
                </div>
              );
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

        {models.length > 0 && <div className="rv-starts">
          {models.map((m) => {
            const now = current(m);
            const recent = sessions.find((s) => !s.parent_id && s.metadata?.about === m.id);
            return (
              <a key={m.id} className="rv-start rv-model" href={`#/m/${encodeURIComponent(m.id)}`}>
                <span className="rv-model-name">{m.name}</span>
                <span className="rv-muted rv-small">{m.tasks} {m.about}</span>
                <span className="rv-big">{now ? <>{now.passed}<small> of {now.tasks} pass</small></> : <small>Not scored yet</small>}</span>
                <Climb m={m} />
                <span className="rv-muted rv-small">{caption(m)}</span>
                {recent && <span className="rv-faint rv-small">Last chat: {recent.title || "untitled"}, {ago(recent.time?.updated ?? recent.time?.created)}</span>}
              </a>
            );
          })}
          <button className="rv-start" onClick={() => fillComposer("Make a new model that ")}>
            <span className="rv-start-ico"><GlyphClimb size={26} /></span>
            <span className="rv-start-title">New model</span>
            <span className="rv-muted rv-small">Say what it should get better at. The agent works out the rest.</span>
            <span className="rv-start-go">Start <span aria-hidden="true">→</span></span>
          </button>
        </div>}

        {!models.length && res.data && (
          <section className="rv-starts" aria-label="Start a model">
            {TEMPLATES.map(({ key, title, line, Glyph, text }) => {
              const sealed = key === "hack" ? codingReady : undefined;
              return (
                <button key={key} className="rv-start"
                  onClick={() => sealed ? (setAbout(sealed.id), fillComposer(start(sealed.kind, sealed.name, sealed.tasks))) : fillComposer(text)}>
                  <span className="rv-start-ico"><Glyph size={26} /></span>
                  <span className="rv-start-title">{title}</span>
                  <span className="rv-muted rv-small">{line}</span>
                  <span className="rv-start-go">Start <span aria-hidden="true">→</span></span>
                </button>
              );
            })}
          </section>
        )}

      </div>
      <Dock models={all} about={about} />
    </div>
  );
}
