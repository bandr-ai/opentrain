import { workKind } from "../kinds";
import { useApp } from "../App";
import { money } from "../ui";
import { fillComposer } from "./Composer";
import { Dock } from "./Dock";
import { displayTitle } from "./names";
import { planPending } from "./Plan";

// Home is where a chat starts: the question, the box, and what is waiting or running. A chat's work is in that chat,
// and the chats are in the sidebar, so neither is listed here again.

const STARTERS = [
  { title: "Train on my data", text: "I have data for this (I'll drop the file in or point to it). Check how good it is, then plan the training: " },
  { title: "Learn from my coding sessions", text: "Look through my coding-agent sessions on this machine, show me what you find, and suggest what a model could learn from them." },
  { title: "Improve an open model", text: "Find the best public data and make this model better at it. Model: Qwen/Qwen3.5-4B. Use case: " },
  { title: "Compare models", text: "Compare a few models on my examples, including a small cheap one, and tell me which is good enough and what each costs: " },
];

export default function ModelsHome() {
  const { sessions, needsYou, plans, jobs, open } = useApp();
  const chat = (id?: string | null) => sessions.find((s) => s.id === id);
  // a run a subagent started is its chat's
  const rootOf = (id?: string | null) => { let s = chat(id); while (s?.parent_id && chat(s.parent_id)) s = chat(s.parent_id); return s; };
  const name = (id?: string | null) => displayTitle(rootOf(id)?.title, "Untitled chat");
  const waiting = sessions.filter((s) => !s.parent_id && needsYou.has(s.id)).map((s) => {
    const plan = plans[s.id], asks = open.find((a) => a.session_id === s.id && a.decision && !a.decision.chosen);
    return { id: s.id, says: asks ? asks.decision!.question || asks.title : planPending(plan) ? `A plan to approve${plan!.estimate_usd ? `, about ${money(plan!.estimate_usd)}` : ""}` : "Waiting for your reply" };
  });
  const running = jobs.filter((j) => j.state === "running");

  return (
    <div className="rv-page home">
      <div className="home-in">
        <h1>What should your model get better at?</h1>
        <Dock models={[]} about="" placeholder="Describe it, or drop in a file" />
        <div className="home-starts" aria-label="Ways to start">
          {STARTERS.map((s) => <button key={s.title} type="button" onClick={() => fillComposer(s.text)}>{s.title}</button>)}
        </div>
        {sessions.length === 0 && <p className="home-learn">New to training models? <a href="https://bandr.ai/learn/" target="_blank" rel="noreferrer">Start here</a></p>}
        {(waiting.length > 0 || running.length > 0) && <div className="home-now">
          {waiting.length > 0 && <section aria-label="Needs you"><h2>Needs you</h2>
            {waiting.map((w) => <a key={w.id} href={`#/c/${encodeURIComponent(w.id)}`}>
              <i className="is-need" aria-hidden="true" /><span>{name(w.id)}</span><small>{w.says}</small></a>)}
          </section>}
          {running.length > 0 && <section aria-label="Running now"><h2>Running now</h2>
            {running.map((j) => { const c = rootOf(j.session_id);
              return <a key={j.id} href={c ? `#/c/${encodeURIComponent(c.id)}` : `#/jobs/${encodeURIComponent(j.id)}`}>
                <i className="is-on" aria-hidden="true" /><span>{j.title || workKind(j)}</span>
                <small>{[c && name(c.id), j.progress ? `${Math.round(j.progress * 100)}%` : ""].filter(Boolean).join(" · ")}</small></a>; })}
          </section>}
        </div>}
      </div>
    </div>
  );
}
