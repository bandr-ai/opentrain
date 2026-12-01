import { useState } from "react";
import { api } from "../api";
import { go, useApp } from "../App";
import { toastError } from "../ui";

// The sidebar: home, a new chat, and every chat with its own link (#/c/<id>), newest first, each with a dot
// that says whether it is working, waiting for you, or idle.

export default function Sidebar({ current, onPick }: { current: string; onPick?: () => void }) {
  const { sessions, busy, jobs, open, reloadSessions } = useApp();
  const deciding = new Set(open.map((a) => a.session_id));
  const [confirm, setConfirm] = useState<string | null>(null);
  const chats = sessions.filter((s) => !s.parent_id);
  const running = jobs.filter((j) => j.state === "running").length;

  const remove = async (id: string) => {
    try {
      await api.del(`/api/session/${id}`);
      if (current === `c:${id}`) go("");
      reloadSessions();
    } catch (e) { toastError(e); }
    setConfirm(null);
  };

  return (
    <aside className="side" aria-label="Chats">
      <a className="side-new" href="#/" onClick={() => { onPick?.(); setTimeout(() => document.getElementById("composer")?.focus(), 50); }}>
        New chat
      </a>
      <a className={`side-link ${current === "home" ? "on" : ""}`} href="#/" onClick={onPick}>
        Home{running > 0 && <span className="side-badge">{running} running</span>}
      </a>

      <div className="side-k">Chats</div>
      {chats.length === 0 && <p className="side-empty">No chats yet. Start one from Home.</p>}
      <nav className="side-chats">
        {chats.map((s) => {
          const st = busy[s.id];
          const on = current === `c:${s.id}`;
          return (
            <div key={s.id} className={`side-chat ${on ? "on" : ""}`}>
              <a href={`#/c/${encodeURIComponent(s.id)}`} onClick={onPick} title={s.title || "new chat"}>
                <span className="side-t">{s.title || "New chat"}</span>
                {st === "waiting" || deciding.has(s.id) ? <span className="side-state waiting">needs you</span>
                  : st && st !== "idle" ? <span className="side-state busy">working</span> : null}
              </a>
              {confirm === s.id ? (
                <span className="side-confirm">
                  <button className="btn sm danger" onClick={() => remove(s.id)}>Delete</button>
                  <button className="btn sm ghost" onClick={() => setConfirm(null)}>Keep</button>
                </span>
              ) : (
                <button className="side-x" title="Delete this chat" aria-label="Delete this chat" onClick={() => setConfirm(s.id)}>×</button>
              )}
            </div>
          );
        })}
      </nav>

      <div className="side-foot">
        <a className={current === "jobs" ? "on" : ""} href="#/jobs" onClick={onPick}>Jobs</a>
        <a className={current === "a" ? "on" : ""} href="#/a" onClick={onPick}>All pages</a>
        <a className={current === "settings" ? "on" : ""} href="#/settings" onClick={onPick}>Settings</a>
      </div>
    </aside>
  );
}
