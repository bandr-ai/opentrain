import { CSSProperties, KeyboardEvent, PointerEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { PLAN_PAGES, store, stored, useApp } from "../App";
import { AgentPanel } from "./Agent";
import Artifacts from "./Artifacts";
import { ChatLive } from "./Live";
import { ChatData } from "./ChatData";
import { ChatMetrics } from "./ChatMetrics";
import { PlanView } from "./Plan";
import { ChatRuns } from "./ChatRuns";

/** The chat's own tabs, always there; the pages the agent makes follow them. */
const FIXED = [["live", "Live"], ["plan", "Plan"], ["data", "Data"], ["metrics", "Metrics"], ["runs", "Runs"]] as const;
const isFixed = (t: string) => FIXED.some(([id]) => id === t);

// One chat, at its own link (#/c/<id>): the conversation on the left, and beside it what the chat is doing
// live plus every page it has made, each a tab. A page the agent makes opens by itself. The app mounts one per
// chat (keyed by its id), so tabs and panes never carry over from another chat.

export default function ChatView({ sid }: { sid: string }) {
  const { artifacts, needsYou } = useApp();
  const [fromChat, setFromChat] = useState<string[]>([]);
  const [tab, setTab] = useState<string>("live");
  // a job's page (one per train or score run) is listed in Runs: it takes a tab only while it is the one open
  const [jobPage, setJobPage] = useState<string | null>(null);
  const [pane, setPane] = useState<"chat" | "panel">("chat");

  const pages = useMemo(() => {
    const ids = [...fromChat, ...(artifacts || []).filter((a) => a.session_id === sid).map((a) => a.id)];
    const uniq = Array.from(new Set(ids));
    // a page the agent put in one of the chat's tabs shows inside that tab, not as a tab of its own
    return uniq.map((id) => (artifacts || []).find((a) => a.id === id)).filter((a): a is NonNullable<typeof a> => !!a && !a.tab && a.kind !== "canonical_plan"
      && (a.kind !== "experiment" || a.id === jobPage));
  }, [fromChat, artifacts, sid, jobPage]);

  const onPages = useCallback((ids: string[]) => {
    setFromChat((cur) => (cur.join(" ") === ids.join(" ") ? cur : ids));
  }, []);
  const onOpen = useCallback((id: string) => {
    const a = (artifacts || []).find((x) => x.id === id);
    if (a?.kind === "experiment") setJobPage(id);
    setTab(a?.tab || id);
    setPane("panel");
  }, [artifacts]);
  const open = isFixed(tab) || pages.some((p) => p.id === tab) ? tab : "live";

  // the Live panel's "Waiting on you" jumps to the question in the chat: on a narrow screen that means showing it
  useEffect(() => {
    const show = () => setPane("chat");
    window.addEventListener("opentrain:show-chat", show);
    return () => window.removeEventListener("opentrain:show-chat", show);
  }, []);

  const split = useSplit();
  const waiting = needsYou.has(sid);

  return (
    <div ref={split.ref} className={`chat-split show-${pane} ${split.width ? "sized" : ""}`} style={split.style}>
      <nav className="chat-panes" aria-label="Show">
        <button className={pane === "chat" ? "on" : ""} onClick={() => setPane("chat")}>Chat</button>
        <button className={pane === "panel" ? "on" : ""} onClick={() => setPane("panel")}>
          {pages.length ? `Live, data, runs and ${pages.length} page${pages.length > 1 ? "s" : ""}` : "Live, data and runs"}{waiting && <> <span className="dot waiting" /></>}
        </button>
      </nav>
      <section className="chat-col"><AgentPanel onPages={onPages} onOpen={onOpen} /></section>
      <div className={`split-handle ${split.dragging ? "drag" : ""}`} role="separator" aria-orientation="vertical"
        aria-label="Resize the chat and the live panel" aria-valuenow={split.width ?? undefined} tabIndex={0}
        title="Drag to resize; double-click to reset" {...split.handle} />
      <section className="panel-col">
        <div className="ptabs" role="tablist">
          {FIXED.map(([id, label]) => (
            <button key={id} role="tab" aria-selected={open === id} className={`fixed ${open === id ? "on" : ""}`} onClick={() => setTab(id)}>
              {label}{id === "live" && waiting && <span className="dot waiting" />}
            </button>
          ))}
          {pages.length > 0 && <span className="ptabs-sep" aria-hidden="true" />}
          {pages.map((a) => (
            <button key={a.id} role="tab" aria-selected={open === a.id} className={open === a.id ? "on" : ""} onClick={() => setTab(a.id)} title={a.title}>
              {a.title}
              {a.decision && !a.decision.chosen && !PLAN_PAGES.has(a.kind) && <span className="dot waiting" />}
            </button>
          ))}
        </div>
        <div className="panel-body">{open === "live" ? <ChatLive sid={sid} onPlan={() => setTab("plan")} /> : open === "data" ? <ChatData sid={sid} />
          : open === "plan" ? <PlanView sid={sid} /> : open === "metrics" ? <ChatMetrics sid={sid} /> : open === "runs" ? <ChatRuns sid={sid} /> : <Artifacts key={open} id={open} />}</div>
      </section>
    </div>
  );
}

const MIN = 320; // neither side narrower than this
const HANDLE = 6;
const KEY = "ot.chatWidth";

/** The chat column's width, set by dragging the divider (or arrow keys on it) and remembered; null: the default
 *  split. The grid keeps both sides at least MIN wide whatever the window does. */
function useSplit() {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState<number | null>(() => {
    const v = Number(stored(KEY));
    return Number.isFinite(v) && v >= MIN ? v : null;
  });
  const [dragging, setDragging] = useState(false);
  const clamp = (w: number) => {
    const total = ref.current?.clientWidth ?? 0;
    return Math.round(Math.max(MIN, Math.min(w, total - MIN - HANDLE)));
  };
  const save = (w: number | null) => store(KEY, w ? String(w) : null);
  const left = () => ref.current?.getBoundingClientRect().left ?? 0;
  const current = () => width ?? (ref.current?.querySelector<HTMLElement>(".chat-col")?.offsetWidth || MIN);

  const handle = {
    onPointerDown: (e: PointerEvent<HTMLDivElement>) => {
      if (e.button !== 0) return;
      e.preventDefault();
      e.currentTarget.setPointerCapture(e.pointerId);
      document.body.classList.add("resizing");
      setDragging(true);
    },
    onPointerMove: (e: PointerEvent<HTMLDivElement>) => {
      if (!e.currentTarget.hasPointerCapture(e.pointerId)) return;
      setWidth(clamp(e.clientX - left()));
    },
    onPointerUp: (e: PointerEvent<HTMLDivElement>) => {
      if (!e.currentTarget.hasPointerCapture(e.pointerId)) return;
      e.currentTarget.releasePointerCapture(e.pointerId);
      const w = clamp(e.clientX - left());
      setWidth(w);
      save(w);
    },
    onLostPointerCapture: () => {
      document.body.classList.remove("resizing");
      setDragging(false);
    },
    onDoubleClick: () => { setWidth(null); save(null); },
    onKeyDown: (e: KeyboardEvent<HTMLDivElement>) => {
      if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
      e.preventDefault();
      const w = clamp(current() + (e.key === "ArrowLeft" ? -32 : 32));
      setWidth(w);
      save(w);
    },
  };
  const style = width ? ({ "--chat-w": `${width}px` } as CSSProperties) : undefined;
  return { ref, width, dragging, handle, style };
}
