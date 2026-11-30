import { useCallback, useEffect, useMemo, useState } from "react";
import { useApp } from "../App";
import { AgentPanel } from "./Agent";
import Artifacts, { kindLabel } from "./Artifacts";
import { ChatLive } from "./Live";

// One chat, at its own link (#/c/<id>): the conversation on the left, and beside it what the chat is doing
// live plus every page it has made, each a tab. A page the agent makes opens by itself.

export default function ChatView({ sid }: { sid: string }) {
  const { artifacts } = useApp();
  const [fromChat, setFromChat] = useState<string[]>([]);
  const [tab, setTab] = useState<string>("live");
  const [pane, setPane] = useState<"chat" | "panel">("chat");

  useEffect(() => { setTab("live"); setFromChat([]); setPane("chat"); }, [sid]);

  const pages = useMemo(() => {
    const ids = [...fromChat, ...(artifacts || []).filter((a) => a.session_id === sid).map((a) => a.id)];
    const uniq = Array.from(new Set(ids));
    return uniq.map((id) => (artifacts || []).find((a) => a.id === id)).filter((a): a is NonNullable<typeof a> => !!a);
  }, [fromChat, artifacts, sid]);

  const onPages = useCallback((ids: string[]) => {
    setFromChat((cur) => (cur.join(" ") === ids.join(" ") ? cur : ids));
  }, []);
  const onOpen = useCallback((id: string) => { setTab(id); setPane("panel"); }, []);
  const open = tab === "live" || pages.some((p) => p.id === tab) ? tab : "live";

  return (
    <div className={`chat-split show-${pane}`}>
      <nav className="chat-panes" aria-label="Show">
        <button className={pane === "chat" ? "on" : ""} onClick={() => setPane("chat")}>Chat</button>
        <button className={pane === "panel" ? "on" : ""} onClick={() => setPane("panel")}>Live{pages.length ? ` · ${pages.length} page${pages.length > 1 ? "s" : ""}` : ""}</button>
      </nav>
      <section className="chat-col"><AgentPanel onPages={onPages} onOpen={onOpen} /></section>
      <section className="panel-col">
        <div className="ptabs" role="tablist">
          <button role="tab" aria-selected={open === "live"} className={open === "live" ? "on" : ""} onClick={() => setTab("live")}>
            <span className="dot good" /> Live
          </button>
          {pages.map((a) => (
            <button key={a.id} role="tab" aria-selected={open === a.id} className={open === a.id ? "on" : ""} onClick={() => setTab(a.id)} title={a.title}>
              <span className="ptab-k">{kindLabel(a.kind)}</span> {a.title}
              {a.decision && !a.decision.chosen && <span className="dot waiting" />}
            </button>
          ))}
        </div>
        <div className="panel-body">{open === "live" ? <ChatLive sid={sid} /> : <Artifacts id={open} />}</div>
      </section>
    </div>
  );
}
