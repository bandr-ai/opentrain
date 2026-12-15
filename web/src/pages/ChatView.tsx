import { CSSProperties, KeyboardEvent, PointerEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { PLAN_PAGES, store, stored, useApp } from "../App";
import { useMedia } from "../ui";
import { AgentPanel } from "./Agent";
import Artifacts from "./Artifacts";
import { UsageStrip } from "./LoopLive";
import { ChatLive } from "./Live";
import { ChatData } from "./ChatData";
import { ChatMetrics } from "./ChatMetrics";
import { PlanView } from "./Plan";
import { ChatRuns } from "./ChatRuns";

/** The chat's own tabs, always there; the pages the agent makes follow them. */
const FIXED = [["live", "Live"], ["plan", "Plan"], ["data", "Data"], ["metrics", "Metrics"], ["runs", "Runs"]] as const;
const isFixed = (t: string) => FIXED.some(([id]) => id === t);

// One chat, at its own link (#/c/<id>): the conversation on the left, and beside it what the chat is doing
// live plus every page it has made, each a tab. The first page a chat makes opens by itself, and only while you
// are on Live; any later page, or one made while you read another tab, marks its tab "new" instead of moving
// you. On a narrow screen nothing ever switches you away from the chat. The app mounts one per chat (keyed by
// its id), so tabs and panes never carry over from another chat.

/** Pages that are the chat's own records, not pages the agent made for you to read. */
const RECORD_KINDS = new Set(["canonical_plan", "experiment"]);

export default function ChatView({ sid }: { sid: string }) {
  const { artifacts, needsYou } = useApp();
  const [fromChat, setFromChat] = useState<string[]>([]);
  const [tab, setTabState] = useState<string>("live");
  const [collapsed, setCollapsed] = useState(false);
  const [pane, setPane] = useState<"chat" | "panel">("chat");
  // tabs holding a page made since you last looked at them
  const [fresh, setFresh] = useState<Set<string>>(() => new Set());
  const narrow = useMedia(NARROW);

  const pages = useMemo(() => {
    const ids = [...fromChat, ...(artifacts || []).filter((a) => a.session_id === sid).map((a) => a.id)];
    const uniq = Array.from(new Set(ids));
    // Plans and job-backed experiments already have dedicated views in Plan and Runs.
    return uniq.map((id) => (artifacts || []).find((a) => a.id === id)).filter((a): a is NonNullable<typeof a> => !!a && !a.tab && !RECORD_KINDS.has(a.kind));
  }, [fromChat, artifacts, sid]);

  const setTab = useCallback((t: string) => {
    setTabState(t);
    setFresh((f) => (f.has(t) ? new Set([...f].filter((x) => x !== t)) : f));
  }, []);
  const onPages = useCallback((ids: string[]) => {
    setFromChat((cur) => (cur.join(" ") === ids.join(" ") ? cur : ids));
  }, []);
  // A page the agent just made. Whether it may open is decided as it arrives (the chat's first page, never one
  // seen before); where it goes (its tab) once the page list has it, which can be a moment later.
  const now = useRef({ artifacts, fromChat });
  now.current = { artifacts, fromChat };
  const seen = useRef(new Set<string>());
  const [arrived, setArrived] = useState<{ id: string; first: boolean }[]>([]);
  const onOpen = useCallback((id: string) => {
    if (seen.current.has(id)) return; // a new version of a page already announced: it updates in place
    seen.current.add(id);
    const { artifacts: list, fromChat: said } = now.current;
    const others = new Set([...said, ...(list || []).filter((x) => x.session_id === sid && !RECORD_KINDS.has(x.kind)).map((x) => x.id)]);
    others.delete(id);
    setArrived((q) => [...q, { id, first: others.size === 0 }]);
  }, [sid]);
  useEffect(() => {
    if (!arrived.length || !artifacts) return;
    const ready = arrived.filter((x) => artifacts.some((a) => a.id === x.id));
    if (!ready.length) return;
    setArrived((q) => q.filter((x) => !ready.includes(x)));
    const hidden = narrow && pane === "chat"; // on a narrow screen reading the chat: the panel is out of sight
    const mark = (t: string) => setFresh((f) => (f.has(t) ? f : new Set([...f, t])));
    for (const x of ready) {
      const page = artifacts.find((a) => a.id === x.id);
      if (!page || RECORD_KINDS.has(page.kind)) continue;
      const target = page.tab || x.id;
      if (x.first && tab === "live") { setTab(target); if (hidden) mark(target); } // the chat's first page, on Live
      else if (target !== tab || hidden) mark(target);
    }
  }, [arrived, artifacts, tab, setTab, narrow, pane]);
  const open = isFixed(tab) || pages.some((p) => p.id === tab) ? tab : "live";
  // a tab's "new" clears once you actually see it
  useEffect(() => {
    if (!narrow || pane === "panel") setFresh((f) => (f.has(open) ? new Set([...f].filter((x) => x !== open)) : f));
  }, [narrow, pane, open]);

  // the Live panel's "Waiting on you" jumps to the question in the chat: on a narrow screen that means showing it
  useEffect(() => {
    const show = () => setPane("chat");
    window.addEventListener("opentrain:show-chat", show);
    return () => window.removeEventListener("opentrain:show-chat", show);
  }, []);

  const split = useSplit();
  const waiting = needsYou.has(sid);
  const tabIds = [...FIXED.map(([id]) => id as string), ...pages.map((p) => p.id)];
  const tabKeys = rovingKeys(tabIds, open, setTab, (id) => `ptab-${id}`);
  const paneKeys = rovingKeys(["chat", "panel"], pane, (p) => setPane(p as "chat" | "panel"), (p) => `pane-${p}`);
  const newHere = [...fresh].some((t) => tabIds.includes(t));
  const panelLabel = pages.length ? `Live & details · ${pages.length} page${pages.length > 1 ? "s" : ""}` : "Live & details";
  const NEW = <span className="tab-new" aria-hidden="true">new</span>;

  return (
    <div ref={split.ref} className={`chat-split show-${pane} ${collapsed ? "chat-only" : ""} ${split.width ? "sized" : ""}`} style={split.style}>
      <nav className="chat-panes" aria-label="Show" role="tablist" onKeyDown={paneKeys}>
        <button id="pane-chat" role="tab" aria-selected={pane === "chat"} aria-controls="pane-chat-body" tabIndex={pane === "chat" ? 0 : -1}
          className={pane === "chat" ? "on" : ""} onClick={() => setPane("chat")}>Chat</button>
        <button id="pane-panel" role="tab" aria-selected={pane === "panel"} aria-controls="pane-panel-body" tabIndex={pane === "panel" ? 0 : -1}
          className={pane === "panel" ? "on" : ""} onClick={() => setPane("panel")}
          title={[waiting && "A decision is waiting on you", newHere && "A new page arrived"].filter(Boolean).join(" · ") || undefined}>
          {panelLabel}{waiting && <> <span className="dot waiting" /></>}{newHere && pane !== "panel" && NEW}
        </button>
      </nav>
      <section id="pane-chat-body" className="chat-col" {...(narrow ? { role: "tabpanel", "aria-labelledby": "pane-chat" } : {})}>
        <AgentPanel collapsed={collapsed} togglePanel={() => setCollapsed(!collapsed)} onPages={onPages} onOpen={onOpen} />
      </section>
      <div className={`split-handle ${split.dragging ? "drag" : ""}`} role="separator" aria-orientation="vertical"
        aria-label="Resize the chat and the live panel" aria-valuenow={split.width ?? undefined} tabIndex={0}
        title="Drag to resize; double-click to reset" {...split.handle} />
      <section id="pane-panel-body" className="panel-col" {...(narrow ? { role: "tabpanel", "aria-labelledby": "pane-panel" } : {})}>
        <div className="ptabs-row">
        <div className="ptabs" role="tablist" aria-label="Chat panels" onKeyDown={tabKeys}>
          {FIXED.map(([id, label]) => (
            <button key={id} id={`ptab-${id}`} role="tab" aria-selected={open === id} aria-controls="ptab-panel" tabIndex={open === id ? 0 : -1}
              className={`fixed ${open === id ? "on" : ""}`} onClick={() => setTab(id)}
              title={fresh.has(id) ? "A new page arrived here" : undefined}>
              {label}{id === "live" && waiting && <span className="dot waiting" />}{fresh.has(id) && NEW}
            </button>
          ))}
          {pages.length > 0 && <span className="ptabs-sep" aria-hidden="true" />}
          {pages.map((a) => (
            <button key={a.id} id={`ptab-${a.id}`} role="tab" aria-selected={open === a.id} aria-controls="ptab-panel" tabIndex={open === a.id ? 0 : -1}
              className={open === a.id ? "on" : ""} onClick={() => setTab(a.id)} title={a.title}>
              {a.title}
              {a.decision && !a.decision.chosen && !PLAN_PAGES.has(a.kind) && <span className="dot waiting" />}
              {fresh.has(a.id) && NEW}
            </button>
          ))}
        </div>
        <UsageStrip sid={sid} />
        </div>
        <div className="panel-body" id="ptab-panel" role="tabpanel" aria-labelledby={`ptab-${open}`}>
          {open === "live" ? <ChatLive sid={sid} onPlan={() => setTab("plan")} /> : open === "data" ? <ChatData sid={sid} />
            : open === "plan" ? <PlanView sid={sid} /> : open === "metrics" ? <ChatMetrics sid={sid} /> : open === "runs" ? <ChatRuns sid={sid} /> : <Artifacts key={open} id={open} />}
        </div>
      </section>
    </div>
  );
}

/** Same breakpoint as the stylesheet's two-pane switch. */
const NARROW = "(max-width: 1100px)";

/** Arrow keys (and Home/End) move between a tablist's tabs, selecting and focusing the next one. */
function rovingKeys(ids: string[], current: string, select: (id: string) => void, domId: (id: string) => string) {
  return (e: KeyboardEvent<HTMLElement>) => {
    const from = ids.findIndex((id) => domId(id) === (e.target as HTMLElement).id); // the focused tab
    const i = from >= 0 ? from : ids.indexOf(current);
    let j: number;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") j = (i + 1) % ids.length;
    else if (e.key === "ArrowLeft" || e.key === "ArrowUp") j = (i - 1 + ids.length) % ids.length;
    else if (e.key === "Home") j = 0;
    else if (e.key === "End") j = ids.length - 1;
    else return;
    if ((e.target as HTMLElement).getAttribute("role") !== "tab") return;
    e.preventDefault();
    select(ids[j]);
    document.getElementById(domId(ids[j]))?.focus();
  };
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
