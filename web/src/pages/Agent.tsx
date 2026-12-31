import { workKind } from "../kinds";
import { displayTitle } from "./names";
import { memo, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { api, apiAt, ApiError, events, Job, Message, Session } from "../api";
import { useApp } from "../App";
import { go, stillHere } from "../place";
import { toastError } from "../ui";
import { useResource } from "../useResource";
import { artifactIdOf, PendingDecision } from "./Artifacts";
import { PermissionAsk, ProposalCard, QuestionAsk } from "./Asks";
import { AgentHello } from "./AgentHello";
import { Composer, send, SentFile, useAutoMinutesDefault, useAutonomousDefault, useCommands } from "./Composer";
import { JobCard, MessageView } from "./Transcript";
import { CiteSelection } from "./Cite";
import { Working } from "./Working";
import { ResearchWaiting, runningResearch } from "./Research";

// The agent sits beside the board: it does the work, proposes one step at a time, and you steer it.
//   Agent.tsx       the panel: one chat's conversation, live
//   Transcript.tsx  messages, steps, jobs · Composer.tsx  the box you type in · Asks.tsx  what waits on you

function merge<T extends Record<string, any>>(base: T, patch: Record<string, any>): T {
  const out: Record<string, any> = { ...base };
  for (const [k, v] of Object.entries(patch)) {
    if (v === null) delete out[k];
    else if (v && typeof v === "object" && !Array.isArray(v) && out[k] && typeof out[k] === "object" && !Array.isArray(out[k]))
      out[k] = merge(out[k], v);
    else out[k] = v;
  }
  return out as T;
}

// ------------------------------------------------------------------ the panel

/** A message re-renders only when it, the jobs or its live flag change: a change elsewhere in the app (another
 *  chat renamed, a page saved) re-renders the panel but not the whole transcript. */
const MessageRow = memo(MessageView);

/** One chat's conversation. `onPages` hears every page (artifact) the chat has made; `onOpen` one just made. */
export function AgentPanel({ onPages, onOpen, collapsed, togglePanel, panel = true, fresh = false }: { collapsed: boolean; panel?: boolean; fresh?: boolean; togglePanel: () => void; onPages?: (ids: string[]) => void; onOpen?: (id: string) => void }) {
  const { sid, setSid, busy, jobs, models, open, asks, reloadAsks, reloadSessions } = useApp();
  // Both load per chat and drop anything still on its way from the chat before, so switching chats never
  // shows the old one's messages; on reconnect they load again to catch up on what was missed.
  const sessionRes = useResource<Session>(sid ? `/api/session/${sid}` : null);
  const messagesRes = useResource<Message[]>(sid ? `/api/session/${sid}/message` : null);
  const session = sessionRes.data ?? null;
  const messages = useMemo(() => messagesRes.data ?? [], [messagesRes.data]);
  const { mutate: patchSession } = sessionRes;
  const { mutate: patchMessages } = messagesRes;
  const decisions = open.filter(a => a.session_id === sid);
  const perms = asks.permissions.filter((p) => p.session_id === sid);
  const questions = asks.questions.filter((q) => q.session_id === sid);
  const proposals = asks.proposals.filter((p) => p.session_id === sid);
  const [model, setModel] = useState("");
  const [effort, setEffort] = useState("");
  const commands = useCommands();
  const scroller = useRef<HTMLDivElement>(null);
  // artifacts already in the conversation when it loaded; any made after that open beside the chat
  const opened = useRef<Set<string> | null>(null);
  const stick = useRef(true);
  const [away, setAway] = useState(false);
  const modelOf = useRef<string | null>(null);

  // a chat that does not exist (deleted, a stale link): go home. Only ever for the chat on screen.
  const gone = sessionRes.error instanceof ApiError && sessionRes.error.status === 404;
  useEffect(() => { if (gone) setSid(null); }, [gone, setSid]);

  // the model picker starts on the chat's model, once per chat
  useEffect(() => {
    const s = sessionRes.data;
    if (s && modelOf.current !== s.id) {
      modelOf.current = s.id;
      setModel(typeof s.model === "string" ? s.model : "");
      setEffort(s.effort || "");
    }
  }, [sessionRes.data]);

  useEffect(() => { stick.current = true; setAway(false); opened.current = null; }, [sid]);

  useEffect(() => {
    if (!sid || !messagesRes.data) return; // still loading the history
    if (!opened.current) {
      opened.current = new Set(messagesRes.data.flatMap((m) => m.parts.map((p) => (p.tool ? artifactIdOf(p.tool) && p.id : null))
        .filter((x): x is string => !!x)));
      return;
    }
    for (const m of messagesRes.data) for (const p of m.parts) {
      const aid = p.tool ? artifactIdOf(p.tool) : null;
      if (aid && !opened.current.has(p.id)) { opened.current.add(p.id); if (onOpen) onOpen(aid); else go("a", aid); }
    }
  }, [sid, messagesRes.data, onOpen]);

  // every page this chat has made, for the tabs beside it
  const pageKey = messages.flatMap((m) => m.parts.map((p) => (p.tool ? artifactIdOf(p.tool) : null)).filter(Boolean)).join(" ");
  useEffect(() => { onPages?.(pageKey ? Array.from(new Set(pageKey.split(" "))) : []); }, [pageKey, onPages]);

  useEffect(() => events.on((e) => {
    const d = e.data || {};
    if (!sid) return;
    if (d.session_id !== sid && !(e.type.startsWith("session.") && d.id === sid)) return;
    switch (e.type) {
      case "session.updated":
        patchSession((s) => merge(s, d));
        break;
      case "message.created":
        patchMessages((ms) => (ms.some((m) => m.id === d.id) ? ms : [...ms, { ...d, parts: [] }]));
        break;
      case "message.updated":
        patchMessages((ms) => ms.map((m) => (m.id === d.id ? { ...merge(m, d), parts: m.parts } : m)));
        break;
      case "part.created":
        patchMessages((ms) => ms.map((m) => (m.id === d.message_id ? { ...m, parts: [...m.parts.filter((p) => p.id !== d.id), d] } : m)));
        break;
      case "part.updated":
        patchMessages((ms) => ms.map((m) => (m.id === d.message_id || m.parts.some((p) => p.id === d.id)
          ? { ...m, parts: m.parts.map((p) => (p.id === d.id ? merge(p, d) : p)) } : m)));
        break;
      case "part.deleted":
        patchMessages((ms) => ms.map((m) => ({ ...m, parts: m.parts.filter((p) => p.id !== d.id) })));
        break;
      case "part.delta":
        patchMessages((ms) => ms.map((m) => (m.id === d.message_id
          ? { ...m, parts: m.parts.map((p) => (p.id === d.part_id ? { ...p, [d.field]: ((p as any)[d.field] || "") + d.delta } : p)) }
          : m)));
        break;
    }
  }), [sid, patchSession, patchMessages]);

  useLayoutEffect(() => {
    const el = scroller.current;
    if (el && stick.current) el.scrollTop = el.scrollHeight;
  });

  const state = (sid && busy[sid]) || (session as any)?.status || "idle";
  const isBusy = !!sid && state !== "idle";
  const jobById = useMemo(() => Object.fromEntries(jobs.map((j) => [j.id, j])), [jobs]);
  // jobs a tool call in the conversation already shows inline; the rest get a card at the end
  const shownJobs = new Set<string>(messages.flatMap((m) => m.parts.map((p) => p.tool?.metadata?.job_id)
    .filter((j): j is string => typeof j === "string" && !!jobById[j])));
  const sessionJobs = jobs.filter((j) => j.session_id === sid && j.state === "running");
  // the agent ended its turn to wait for OpenTrain's research: the chat is waiting, not idle
  const researching = runningResearch(jobs, sid);
  // after Stop, until the chat works again: how many subagents it stopped, and which jobs go on
  const [stopped, setStopped] = useState<{ sid: string; subagents: number } | null>(null);
  useEffect(() => { if (isBusy) setStopped(null); }, [isBusy]);
  const stop = (id: string) => api.post<{ subagents: number }>(`/api/session/${id}/interrupt`, { stop_subagents: true })
    .then((r) => setStopped({ sid: id, subagents: r.subagents })).catch(toastError);

  // autonomous mode: the chat's own setting once it exists, the remembered default before
  const [autoDefault, setAutoDefault] = useAutonomousDefault();
  const autonomous = sid ? !!session?.metadata?.autonomous : autoDefault;
  // and how long it works: the chat's own limit once it exists, the remembered choice before
  const [minutesDefault, setMinutesDefault] = useAutoMinutesDefault();
  const chatMinutes = (session?.metadata?.auto_minutes as number | undefined) ?? null;
  const autoMinutes = sid ? chatMinutes : minutesDefault;
  const autoUntil = sid ? (session?.metadata?.auto_until as number | undefined) ?? null : null;
  const auto = sid ? { on: autonomous, minutes: autoMinutes, until: autoUntil, cut: !!session?.metadata?.auto_cut,
    reporting: !!session?.metadata?.auto_reporting } : undefined;
  // a run with a time limit is still on between its turns: it wakes by itself, until it is stopped or its time is up
  const runOn = !!sid && ((autonomous && !!autoMinutes && !!autoUntil && !session?.metadata?.auto_held)
    || !!session?.metadata?.auto_reporting);
  const postAuto = (body: { on: boolean; minutes?: number | null }) => {
    if (!sid) return;
    patchSession((s) => ({ ...s, metadata: { ...(s.metadata || {}), autonomous: body.on,
      ...("minutes" in body ? { auto_minutes: body.minutes, auto_until: body.minutes ? Date.now() / 1000 + body.minutes * 60 : null } : {}) } }));
    api.post(`/api/session/${sid}/autonomous`, body).then(() => { reloadAsks(); sessionRes.reload(); })
      .catch((e) => { toastError(e); sessionRes.reload(); });
  };
  const setAutonomous = (on: boolean) => {
    if (!sid) { setAutoDefault(on); return; }
    // turned on: the clock starts now, with the chat's limit (or the remembered choice)
    postAuto(on ? { on, minutes: chatMinutes ?? minutesDefault } : { on });
  };
  const setAutoMinutes = (m: number | null) => {
    setMinutesDefault(m);
    postAuto({ on: true, minutes: m });
  };

  // only an effort the picked model takes is sent: one left from another model would be refused
  const setHelpers = (model: string, effort: string) => {
    const takes = models.find((m) => m.ref === (model || session?.model))?.efforts;
    const now = { helper_model: model, helper_effort: takes?.includes(effort) ? effort : "" };
    patchSession((s) => (s?.id === sid ? { ...s, ...now } : s)); // at once: an effort picked right after the model goes with that model
    const here = apiAt();
    void here.patch(`/api/session/${sid}`, now).catch((e) => { toastError(e);
      void here.get<Session>(`/api/session/${sid}`).then((s) => patchSession((was) => (was?.id === s.id ? merge(was, s) : was))).catch(() => {}); });
  };

  const onSend = async (text: string, files: SentFile[] = [], force = false) => {
    let id = sid;
    const here = apiAt(), still = stillHere();
    if (!id) {
      const s = await here.post<Session>("/api/session", {
        ...(model ? { model } : {}), ...(effort ? { effort } : {}),
        ...(autoDefault ? { metadata: { autonomous: true, ...(minutesDefault ? { auto_minutes: minutesDefault } : {}) } } : {}),
      });
      id = s.id;
      if (still()) setSid(id);
    } else if ((model && model !== session?.model) || effort !== (session?.effort || "")) {
      await here.patch(`/api/session/${id}`, { ...(model ? { model } : {}), effort });
    }
    stick.current = true;
    await send(id, text, commands, files, force, here);
    reloadSessions();
  };

  return (
    <aside className="agent">
      <div className="agent-head">
        <span className={`dot ${isBusy ? (state === "waiting" ? "waiting" : "busy") : ""}`} />
        <span className="agent-title-t">{displayTitle(session?.title, sid ? "…" : "New chat")}</span>
        {panel && <button type="button" className="toggle-details" aria-controls="pane-panel-body" aria-expanded={!collapsed}
          onClick={togglePanel}>{collapsed ? "Show Live" : "Hide Live"}{collapsed && fresh && <span className="tab-new">new</span>}</button>}
      </div>
      <div className="conversation-view">
      <div className="agent-scroll" ref={scroller} onScroll={(e) => {
        const el = e.currentTarget;
        stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 64;
        setAway(!stick.current);
      }}>
        <div className="agent-convo">
          {!sid && <AgentHello />}
          {messages.map((m, i) => <MessageRow key={m.id} m={m} jobById={jobById}
            live={isBusy && i === messages.length - 1} />)}
          {sessionJobs.filter((j) => !shownJobs.has(j.id)).map((j) => <JobCard key={j.id} job={j} />)}
        </div>
      </div>
      {away && <button type="button" className="latest-message" onClick={() => {
        const el = scroller.current;
        if (el) el.scrollTop = el.scrollHeight;
        stick.current = true;
        setAway(false);
      }}>Latest ↓</button>}
      <CiteSelection root={scroller} />
      </div>
      <div className="agent-foot">
        {decisions.length > 0 && <div className="decision-stack" aria-live="polite">
          {decisions.map(page => <PendingDecision key={page.id} page={page} />)}
        </div>}
        {proposals.map((p) => <ProposalCard key={p.id} p={p} onDone={reloadAsks} />)}
        {perms.map((p) => <PermissionAsk key={p.id} p={p} onDone={reloadAsks} />)}
        {questions.map((q) => <QuestionAsk key={q.id} q={q} onDone={reloadAsks} />)}
        {isBusy && state !== "waiting" && <Working messages={messages} />}
        {!isBusy && researching && <ResearchWaiting job={researching} />}
        {stopped?.sid === sid && !isBusy && <StopNote subagents={stopped.subagents} running={sessionJobs.filter((j) => j.kind !== "subagent")} />}
        <Composer key={sid ?? ""} onSend={onSend} model={model} setModel={setModel} effort={effort} setEffort={setEffort} commands={commands}
          autonomous={autonomous} setAutonomous={setAutonomous}
          autoMinutes={autoMinutes} autoUntil={autoUntil} setAutoMinutes={setAutoMinutes} auto={auto}
          helpers={{ model: session?.helper_model || "", effort: session?.helper_effort || "" }} setHelpers={setHelpers}
          redirect={isBusy && state !== "waiting"} waiting={state === "waiting"}
          onStop={sid && (isBusy || runOn) ? () => { void stop(sid); } : undefined}
          placeholder={state === "waiting" ? "Type your answer…" : isBusy ? "Message the agent…" : sid ? "Reply…" : "what should the model get better at?"} />
      </div>
    </aside>
  );
}

/** What the person's Stop left running: it stops the agent and its subagents, never a training run or a GPU. */
function StopNote({ subagents, running }: { subagents: number; running: Job[] }) {
  return (
    <div className="msg-synth" role="status">
      <span>Stopped the agent{subagents ? ` and ${subagents} subagent${subagents === 1 ? "" : "s"}` : ""}.
        {running.length > 0 && " Still running: "}
        {running.map((j, i) => <span key={j.id}>{i > 0 && "; "}{workKind(j)}: {j.title}{j.detail ? ` (${j.detail})` : ""} · <button type="button" className="btn sm ghost"
          onClick={() => api.post(`/api/job/${j.id}/cancel?keep=1`).catch(toastError)}>stop it</button></span>)}
      </span>
    </div>
  );
}
