import { useState } from "react";
import { api, Session } from "../api";
import { go, useApp } from "../App";
import { ago } from "../ui";
import { Composer, fillComposer, send, TracesPanel, useCommands } from "./Agent";
import { ProjectGlance } from "./Live";

// Home: where the app opens. Start a new chat (it gets its own link), go back to one, and see the project live.

const STARTERS: [string, string][] = [
  ["A small model that does my coding", "Make me a small model that does my coding work, from my coding-agent traces on this machine and the repos they touched. Show me what you find first."],
  ["Fix what my coding agent keeps getting wrong", "Look through my coding-agent traces, tell me what keeps going wrong, and train a small model that gets it right."],
  ["Measure a model on my tasks", "Score the base model on my held-out coding tasks and tell me where it fails."],
  ["Where do things stand?", "In a few lines: what data, tasks and models this project has, what was tried, and the best next step."],
];

export default function Home() {
  const { sessions, busy, reloadSessions } = useApp();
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
        <h1>What should your model get better at?</h1>
        <div className="home-composer">
          <Composer onSend={start} model={model} setModel={setModel} commands={commands}
            placeholder="Say it in your own words. Each chat gets its own page and link." />
        </div>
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
              const st = busy[s.id];
              return (
                <a key={s.id} className="home-chat" href={`#/c/${encodeURIComponent(s.id)}`}>
                  <span className="row"><span className={`dot ${st === "waiting" ? "waiting" : st && st !== "idle" ? "busy" : ""}`} />
                    <span className="faint small">{st === "waiting" ? "waiting for you" : st && st !== "idle" ? "working" : ago(s.time?.updated ?? s.time?.created)}</span></span>
                  <b>{s.title || "New chat"}</b>
                </a>
              );
            })}
          </div>
        </section>
      )}

      <section className="home-sec">
        <h2>This project, live</h2>
        <TracesPanel />
        <ProjectGlance />
      </section>
    </div>
  );
}
