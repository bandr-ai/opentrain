import { useState } from "react";
import { api, Board, Session } from "../api";
import { go, useApp } from "../App";
import { ago, money, Monkey } from "../ui";
import { Composer, fillComposer, send, useCommands } from "./Composer";
import { RunningNow } from "./Live";
import { planPending } from "./Plan";

// Home: where the app opens. One box to start a chat, one line on where things stand, your recent chats.
// Nothing else: the details live in the chats and the pages the agent makes.

const STARTERS: [string, string][] = [
  ["Build my own coding model", "Build my own coding model from my coding history: score the base model on my own sealed tasks, post-train it with SFT and RL, then score it again on the same tasks."],
  ["Fix what my coding agent gets wrong", "Look through my coding-agent traces, tell me what keeps going wrong, and train a small model that gets it right."],
  ["Where do things stand?", "In a few lines: what data, tasks and models this project has, what was tried, and the best next step."],
];

/** Where the project stands, in one plain sentence. */
function statusLine(b: Board): string {
  const c = b.coding;
  const trained = b.versions.length;
  const have = c && (c.examples || c.tasks)
    ? `So far: ${c.examples ? `${c.examples} examples to learn from` : ""}${c.examples && c.tasks ? " and " : ""}${c.tasks ? `${c.tasks} tasks to test on` : ""}, from your coding history.`
    : "Nothing collected yet: start a chat and the agent reads your coding history first.";
  const model = trained ? ` ${trained} model${trained > 1 ? "s" : ""} trained.` : c && (c.examples || c.tasks) ? " No model trained yet." : "";
  return have + model;
}

export default function Home() {
  const { sessions, busy, reloadSessions, board, open, needsYou, plans, jobs } = useApp();
  const busyAny = jobs.some((j) => j.state === "running") || Object.values(busy).some((s) => s && s !== "idle" && s !== "waiting");
  const commands = useCommands();
  const [model, setModel] = useState("");
  const chats = sessions.filter((s) => !s.parent_id).slice(0, 6);

  const start = async (text: string) => {
    const s = await api.post<Session>("/api/session", model ? { model } : {});
    await send(s.id, text, commands);
    reloadSessions();
    go("c", s.id);
  };

  return (
    <div className="home">
      <section className="home-hero">
        <Monkey size={48} mood={busyAny ? "working" : "idle"} />
        <h1>What should your model get better at?</h1>
        <div className="home-composer">
          <Composer onSend={start} model={model} setModel={setModel} commands={commands}
            placeholder="Say it in your own words" />
        </div>
        {board && <p className="home-status">{statusLine(board)}</p>}
        <div className="home-starters">
          {STARTERS.map(([t, text]) => (
            <button key={t} className="chip" onClick={() => fillComposer(text)}>{t}</button>
          ))}
        </div>
      </section>

      {chats.length > 0 && (
        <section className="home-sec">
          <h2>Recent chats</h2>
          <div className="home-chats">
            {chats.map((s) => {
              const page = open.find((a) => a.session_id === s.id);
              const plan = plans[s.id];
              const st = needsYou.has(s.id) ? "waiting" : busy[s.id];
              return (
                <a key={s.id} className={`home-chat ${st === "waiting" ? "needs" : ""}`} href={`#/c/${encodeURIComponent(s.id)}`}>
                  <span className="row"><span className={`dot ${st === "waiting" ? "waiting" : st && st !== "idle" ? "busy" : ""}`} />
                    <span className="faint small">{st === "waiting" ? "waiting for you" : st && st !== "idle" ? "working" : ago(s.time?.updated ?? s.time?.created)}</span></span>
                  <b>{s.title || "New chat"}</b>
                  {planPending(plan) ? (
                    <span className="small home-ask">Plan to approve: {plan.steps.length} step{plan.steps.length > 1 ? "s" : ""}, about {money(plan.estimate_usd)}</span>
                  ) : page && <span className="small home-ask">{page.decision?.question}{page.decision?.approves?.cost_usd ? ` · about ${money(page.decision.approves.cost_usd)}` : ""}</span>}
                </a>
              );
            })}
          </div>
        </section>
      )}

      <RunningNow />
    </div>
  );
}
