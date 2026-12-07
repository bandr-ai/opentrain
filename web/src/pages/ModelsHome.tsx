import { useState } from "react";
import { useApp } from "../App";
import { ago, money } from "../ui";
import { caption, Climb, current, useModels } from "./Climb";
import { fillComposer } from "./Composer";
import { Dock } from "./Dock";
import { planPending } from "./Plan";

// Home: every model the project is building, each as its climb on its own sealed tasks, what is waiting on the
// person, one line saying what is running (the live view is on Jobs), and the chat bar. Starting a new model is a chat.

const TEMPLATES: [string, string, string][] = [
  ["Coding, from my history", "Reads your coding sessions and seals tasks from them.",
    "Build my own coding model from my coding history: seal tasks from it, score the base model, post-train it, and score it again on the same tasks."],
  ["From a dataset", "Bring examples and a way to check answers.", "Make a new model from this dataset: "],
  ["Describe it", "Say what it should get better at. The agent works out the rest.", "Make a new model that "],
];

export default function ModelsHome() {
  const { sessions, needsYou, plans, jobs } = useApp();
  const running = jobs.filter((j) => j.state === "running");
  const res = useModels();
  const models = res.data?.models ?? [];
  const [about, setAbout] = useState("");
  const waiting = sessions.filter((s) => !s.parent_id && needsYou.has(s.id)).slice(0, 4);
  const climbed = models.filter((m) => m.base && m.best && m.best !== m.base.name).length;

  return (
    <div className="rv-page">
      <div className="rv-wrap">
        <header className="rv-head">
          <h1>Your models</h1>
          <p>{!res.data ? "Loading…" : models.length
            ? `${models.length} model${models.length === 1 ? "" : "s"}. ${climbed} ${climbed === 1 ? "has" : "have"} climbed past ${climbed === 1 ? "its" : "their"} base model. Each line is the score on that model's own sealed tasks.`
            : "Nothing yet. Start one below: say what it should get better at."}</p>
        </header>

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

        <div className="rv-grid">
          {models.map((m) => {
            const now = current(m);
            const recent = sessions.find((s) => !s.parent_id && s.metadata?.about === m.id);
            return (
              <a key={m.id} className="rv-card rv-model" href={`#/m/${encodeURIComponent(m.id)}`}>
                <span className="rv-model-name">{m.name}</span>
                <span className="rv-muted rv-small">{m.tasks} {m.about}</span>
                <span className="rv-big">{now ? <>{now.passed}<small> of {now.tasks} pass</small></> : <small>Not scored yet</small>}</span>
                <Climb m={m} />
                <span className="rv-muted rv-small">{caption(m)}</span>
                {recent && <span className="rv-faint rv-small">Last chat: {recent.title || "untitled"}, {ago(recent.time?.updated ?? recent.time?.created)}</span>}
              </a>
            );
          })}
          <button className="rv-card rv-model rv-new" onClick={() => fillComposer("Make a new model that ")}>
            <span className="rv-model-name">New model</span>
            <span className="rv-muted rv-small">Say what it should get better at. Coding from your own history is ready-made.</span>
          </button>
        </div>

        {!models.length && res.data && (
          <section className="rv-templates">
            {TEMPLATES.map(([t, line, text]) => (
              <button key={t} className="rv-card rv-template" onClick={() => fillComposer(text)}>
                <b>{t}</b><span className="rv-muted rv-small">{line}</span>
              </button>
            ))}
          </section>
        )}
      </div>
      <Dock models={models} about={about} setAbout={setAbout}
        suggestions={models.length ? ["Where do things stand?", "What should I try next?"] : undefined} />
    </div>
  );
}
