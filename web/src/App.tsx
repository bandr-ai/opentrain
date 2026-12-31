import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { api, Board, events, Job, ModelRow, Permission, Plan, Proposal, Question, ServerEvent, Session, Status } from "./api";
import { currentDirectory, go, Route, usePlace, chatHref, inChat } from "./place";
import { useResource } from "./useResource";
import Search from "./pages/Search";
import Sidebar from "./pages/Sidebar";
import { useSidebar } from "./sidebarData";
import ModelsHome from "./pages/ModelsHome";
import { planPending } from "./pages/Plan";
import ModelPage from "./pages/ModelPage";
import TasksPage from "./pages/TasksPage";
import RecipesPage from "./pages/RecipesPage";
import ChatView from "./pages/ChatView";
import { Boundary, Icon, money, onVisible, OpenTrainMark, pageHidden, same, throttle, Toasts, useMedia } from "./ui";
import BoardPage, { DropZone } from "./pages/Board";
import GridPage from "./pages/Grid";
import { EvalDetail } from "./pages/Evals";
import Jobs from "./pages/Jobs";
import Artifacts, { Artifact } from "./pages/Artifacts";
import Settings from "./pages/Settings";
import TermsPage, { TermsPrompt, TermsStatus } from "./pages/Terms";
import { Experiments, Splits } from "./pages/Workspace";
import { TraceExamples } from "./pages/TraceExamples";
import { armAudio, hear, resetSoundWatch } from "./sounds";

// ------------------------------------------------------------------ routing (hash)
//
// Like a chat app: chats on the left, each at its own link; Home is where the app opens.
//
//   #/            home: every model, its climb on its sealed tasks, what waits on you, the chat bar
//   #/m/<id>      one model: its climb, its trained versions, the chats about it
//   #/tasks       the sealed tasks each model is scored on · #/recipes ways to make a model better
//   #/c/<sid>     one chat: its conversation, and beside it what it is doing live and every page it made
//   #/s/<stage>   one stage page (goal data grade baseline train prove ship)
//   #/grid/<ds>   every held-out row against every model
//   #/evals/<id>  one eval · #/jobs[/<id>] jobs · #/settings
//   #/a[/<id>]    artifacts: the pages that lead each step (data card, eval comparison, ...)
//   #/data/<ds>   the data stage on that dataset · #/traces your scored trace examples · #/chat/<sid> (older links) opens that chat

// ------------------------------------------------------------------ shared state

type AppState = {
  status: Status | null;
  board: Board | null;
  sessions: Session[];
  busy: Record<string, string>;
  models: ModelRow[];
  defaultModel: string;
  jobs: Job[];
  artifacts: Artifact[] | null;
  /** Pages whose decision is still the person's to make (a plan to approve, a version to ship). */
  open: Artifact[];
  /** What the agents are waiting on, across the project: questions, permission requests, proposed steps. */
  asks: Asks;
  reloadAsks: () => void;
  /** Each chat's plan (null: it has none), loaded for the recent chats and kept up by plan events. */
  plans: Record<string, Plan | null>;
  /** Show a plan as the server just returned it (after the approval), before the next load. */
  savedPlan: (p: Plan) => void;
  /** Chats that wait on the person: a question, a permission request, a proposed step, a plan to approve or a
   *  page decision. */
  needsYou: Set<string>;
  /** What the open chat has spent, the one number every part of the screen shows. */
  spent: number;
  sid: string | null;
  setSid: (s: string | null) => void;
  setDataset: (d: string) => void;
  reloadStatus: () => void;
  reloadBoard: () => void;
  reloadSessions: () => void;
  reloadModels: () => void;
  reloadArtifacts: () => void;
  /** Show a page as the server just returned it (after a decision), before the next load. */
  savedArtifact: (a: Artifact) => void;
};

export type Asks = { questions: Question[]; permissions: Permission[]; proposals: Proposal[] };

const Ctx = createContext<AppState>(null as unknown as AppState);
export const useApp = () => useContext(Ctx);

export function stored(key: string): string | null {
  try { return localStorage.getItem(key); } catch { return null; }
}
export function store(key: string, v: string | null) {
  try { if (v) localStorage.setItem(key, v); else localStorage.removeItem(key); } catch { /* private mode */ }
}

/** The app's frame: the sidebar, which stays as it is wherever the tab goes, and the project the tab is on. */
export default function App() {
  const { route, visit } = usePlace();
  const [authError, setAuthError] = useState(false);
  const [menu, setMenu] = useState(false);
  const [searching, setSearching] = useState(false);
  // the chat list on the left: shown unless closed (remembered); on a narrow window it is the menu instead
  const [sideOpen, setSideOpen] = useState(() => stored("ot.side") !== "closed");
  useEffect(() => { store("ot.side", sideOpen ? null : "closed"); }, [sideOpen]);
  const narrow = useMedia(NARROW);
  const toggleSide = useCallback(() => {
    if (window.matchMedia(NARROW).matches) setMenu((m) => !m);
    else setSideOpen((o) => !o);
  }, []);
  const side = useSidebar();
  const stale = useStale();
  const [top, setTop] = useState<HTMLElement | null>(null);
  useEffect(() => { events.start(); }, []);
  useEffect(() => { setMenu(false); }, [visit, route.page, route.arg]);
  useEffect(() => {
    const f = (e: globalThis.KeyboardEvent) => {
      if (!(e.metaKey || e.ctrlKey) || e.altKey || e.shiftKey) return;
      const key = e.key.toLowerCase();
      // in the chat box Cmd/Ctrl+B makes bold instead
      if (key === "b" && !(e.target as HTMLElement).closest?.("#composer")) toggleSide();
      else if (key === "k") setSearching((on) => !on);
      else return;
      e.preventDefault();
    };
    window.addEventListener("keydown", f);
    return () => window.removeEventListener("keydown", f);
  }, [toggleSide]);

  if (authError) {
    return (
      <div className="empty" style={{ paddingTop: "20vh" }}>
        <h2>Sign in from your terminal</h2>
        <p>This browser is not signed in to OpenTrain yet. In your project folder, run the command you started OpenTrain with, like <code>uvx opentrain-cli web</code>. It opens this page signed in.</p>
      </div>
    );
  }
  return (
    <div className="app">
      <div className="top-slot" ref={setTop} />
      {stale && (
        <div className="stale-bar small">
          {stale === "restart" ? (
            <>OpenTrain was updated after this server started, so it is running old code. Restart it to get the
              new version: <code>opentrain stop</code> then <code>opentrain web</code>.</>
          ) : (
            <>This page is out of date. <button className="btn sm primary" onClick={() => window.location.reload()}>Reload</button></>
          )}
        </div>
      )}
      <div className={`workspace ${menu ? "menu-open" : ""} ${sideOpen ? "" : "side-closed"}`}>
        <Boundary resetKey="side"><Sidebar shown={sideOpen && !narrow} side={side} route={route} onPick={() => setMenu(false)} onSearch={() => setSearching(true)} /></Boundary>
        <Workspace key={visit} route={route} top={top} name={side.here?.name} sideShown={narrow ? menu : sideOpen}
          toggleSide={toggleSide} onAuthError={() => setAuthError(true)} />
      </div>
      {searching && <Search side={side} onClose={() => setSearching(false)} />}
      <Toasts />
    </div>
  );
}

/** One project: everything loaded for it and the page that is open. Another project mounts a new one, so nothing of
 *  one project is ever shown under another. Its title line is drawn into the frame's (`top`). */
function Workspace({ route, top, name, sideShown: shown, toggleSide, onAuthError }: {
  route: Route; top: HTMLElement | null; name?: string; sideShown: boolean; toggleSide: () => void; onAuthError: () => void;
}) {
  const [status, setStatus] = useState<Status | null>(null);
  const [datasetKey] = useState(() => `ot.dataset:${currentDirectory() || ""}`);  // each project's own
  const [dataset, setDatasetState] = useState<string | null>(stored(datasetKey));
  const [sessions, setSessions] = useState<Session[]>([]);
  const [busy, setBusy] = useState<Record<string, string>>({});
  const [models, setModels] = useState<ModelRow[]>([]);
  const [defaultModel, setDefaultModel] = useState("");
  const [connected, setConnected] = useState(events.connected);
  const refused = useRef(onAuthError);
  refused.current = onAuthError;

  // the open chat is the one in the link
  const chat = inChat(route), sid = chat?.sid ?? null;
  const query = new URLSearchParams();
  if (dataset) query.set("dataset", dataset);
  if (sid) query.set("session_id", sid);
  const { data: board = null, reload: reloadBoard, error: boardError } = useResource<Board>(
    query.size ? `/api/board?${query}` : "/api/board",
  );
  useEffect(() => {
    if (boardError && "status" in boardError && boardError.status === 401) refused.current();
  }, [boardError]);
  const sidRef = useRef(sid);
  sidRef.current = sid;
  const setSid = useCallback((s: string | null) => { if (s) go("c", s); else go(""); }, []);
  const setDataset = useCallback((d: string) => { setDatasetState(d); store(datasetKey, d); }, [datasetKey]);

  useEffect(() => {  // older links
    if (route.page === "chat" || route.page === "now") {
      window.location.replace(route.page === "chat" && route.arg && route.arg !== "new" ? `#/c/${encodeURIComponent(route.arg)}` : "#/");
    } else if (route.page === "data" && route.arg) {
      setDataset(route.arg);
      window.location.replace("#/s/data");
    }
  }, [route, setDataset]);

  useEffect(() => {
    const f = (e: globalThis.KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (e.metaKey || e.ctrlKey || e.altKey || t.closest("input, textarea, select, [contenteditable]")) return;
      if (e.key === "/" || e.key === "c") document.getElementById("composer")?.focus();
      else if (e.key === "g" && board?.dataset) go("grid", board.dataset);
      else return;
      e.preventDefault();
    };
    window.addEventListener("keydown", f);
    return () => window.removeEventListener("keydown", f);
  }, [board?.dataset]);

  const reloadStatus = useCallback(() => {
    api.get<Status>("/api/status").then(keep(setStatus)).catch((e) => e?.status === 401 && refused.current());
  }, []);
  const sessionsAsked = useRef(0), sessionsShown = useRef(0);
  const reloadSessions = useCallback(() => {
    const n = ++sessionsAsked.current;
    api.get<Session[]>("/api/session").then((s) => {
      if (n < sessionsShown.current) return; // a newer answer already landed
      sessionsShown.current = n;
      keep(setSessions)([...s].sort((a, b) => (b.time?.updated ?? b.time?.created ?? 0) - (a.time?.updated ?? a.time?.created ?? 0)));
      // the server's word on who is working: a turn that ended while the stream was down does not stay "working"
      keep(setBusy)(Object.fromEntries(s.filter((x) => x.status && x.status !== "idle").map((x) => [x.id, x.status!])));
    }).catch(() => {});
  }, []);
  const reloadModels = useCallback(() => {
    api.get<{ models: ModelRow[]; default: string }>("/api/model").then((m) => {
      keep(setModels)(m.models);
      setDefaultModel(m.default);
    }).catch(() => {});
  }, []);
  // Jobs: reloaded on their events, and every few seconds anyway. An event missed or a request that failed must
  // never leave Live showing a job that is over, and a quiet job is only quiet if the app has just looked.
  const jobList = useResource<Job[]>("/api/job", { poll: 10_000 });
  const jobs = jobList.data ?? NO_JOBS;
  const reloadJobs = jobList.reload;
  // Pages: reloaded when the server says one was saved or decided (artifact.saved / artifact.decided) and when a
  // tool finishes; a slow poll (paused in a hidden tab) and the reload on reconnect catch anything missed.
  const arts = useResource<Artifact[]>("/api/artifacts", { events: madeAPage, poll: 30_000 });
  const artifacts = arts.data ?? (arts.error ? NO_ARTIFACTS : null);
  const reloadArtifacts = arts.reload;
  const { mutate: patchArtifacts } = arts;
  const savedArtifact = useCallback((a: Artifact) => {
    const { blocks: _blocks, ...row } = a;
    patchArtifacts((list) => list.map((x) => (x.id === a.id ? { ...x, ...row } : x)));
    reloadArtifacts();
  }, [patchArtifacts, reloadArtifacts]);
  // What waits on the person, loaded at start (so a reload still shows it) and again on each of its events.
  const questions = useResource<Question[]>("/api/question", { events: (e) => e.type.startsWith("question."), poll: 15_000 });
  const permissions = useResource<Permission[]>("/api/permission", { events: (e) => e.type.startsWith("permission."), poll: 15_000 });
  const proposals = useResource<Proposal[]>("/api/proposal", { events: (e) => e.type.startsWith("proposal."), poll: 15_000 });
  const asks = useMemo<Asks>(() => ({
    questions: questions.data ?? [], permissions: permissions.data ?? [], proposals: proposals.data ?? [],
  }), [questions.data, permissions.data, proposals.data]);
  const reloadQuestions = questions.reload, reloadPermissions = permissions.reload, reloadProposals = proposals.reload;
  const reloadAsks = useCallback(() => {
    reloadQuestions();
    reloadPermissions();
    reloadProposals();
  }, [reloadQuestions, reloadPermissions, reloadProposals]);

  const { plans, savedPlan } = usePlans(sessions);


  useEffect(() => {
    reloadStatus();
    reloadSessions();
    reloadModels();
    const offc = events.onConnection((c) => {
      setConnected(c);
      if (c) {
        reloadStatus();
        reloadSessions();
      }
    });
    const t = setInterval(() => { if (!pageHidden()) reloadSessions(); }, 15_000);
    return () => { offc(); clearInterval(t); };
  }, [reloadStatus, reloadSessions, reloadModels]);

  useEffect(() => {
    const st = throttle(reloadStatus, 1500);
    const bd = throttle(reloadBoard, 700);
    const ss = throttle(reloadSessions, 800);
    const js = throttle(reloadJobs, 500);
    return events.on((e) => {
      if (e.type === "session.status") {
        setBusy((b) => {
          if ((b[e.data.session_id] ?? "idle") === e.data.status) return b;
          const n = { ...b };
          if (e.data.status === "idle") delete n[e.data.session_id];
          else n[e.data.session_id] = e.data.status;
          return n;
        });
      }
      if (e.type.startsWith("session.")) ss();
      if (e.type.startsWith("job.")) { js(); st(); bd(); }
      if (e.type.startsWith("proposal.")) bd();
      if (e.type === "part.updated" && e.data?.tool?.state === "completed") bd(); // a tool may have changed data
      if (e.type === "trainfile.created" || e.type.startsWith("approval.")) { st(); bd(); }
    });
  }, [reloadStatus, reloadBoard, reloadSessions, reloadJobs]);

  // Reply and needs-you sounds. A gesture unlocks audio; a dropped connection forgets the open turn
  // so a late idle (history, reconnect) does not chime. The chat on screen is read when the event arrives.
  useEffect(() => {
    const arm = () => armAudio();
    window.addEventListener("pointerdown", arm);
    window.addEventListener("keydown", arm);
    const off = events.on((e) => hear(e, sidRef.current));
    const offc = events.onConnection((c) => { if (!c) resetSoundWatch(); });
    return () => {
      window.removeEventListener("pointerdown", arm);
      window.removeEventListener("keydown", arm);
      off();
      offc();
    };
  }, []);

  const open = useMemo(() => openDecisions(artifacts), [artifacts]);
  const chatSpend = useMemo(() => (sid ? spendOf(sid, jobs, sessions, board?.spend?.total_usd) : null), [sid, jobs, sessions, board]);
  const spent = chatSpend?.usd ?? board?.spend?.total_usd ?? 0;
  // Everything that waits on the person, in one place: a chat asking something, a page with a decision.
  const needsYou = useMemo(() => new Set([
    ...Object.entries(busy).filter(([, s]) => s === "waiting").map(([id]) => id),
    ...asks.questions.map((q) => q.session_id),
    ...asks.permissions.map((p) => p.session_id),
    ...asks.proposals.map((p) => p.session_id),
    ...Object.values(plans).filter((p): p is Plan => planPending(p) && sessions.some((s) => s.id === p.session_id))
      .map((p) => p.session_id),
    ...open.map((a) => a.session_id || ""),
  ]), [busy, asks, open, plans, sessions]);
  const state = useMemo(
    () => ({ status, board, sessions, busy, models, defaultModel, jobs, artifacts, open, asks, reloadAsks, plans, savedPlan, needsYou, spent, sid, setSid, setDataset, reloadStatus, reloadBoard, reloadSessions, reloadModels, reloadArtifacts, savedArtifact }),
    [status, board, sessions, busy, models, defaultModel, jobs, artifacts, open, asks, reloadAsks, plans, savedPlan, needsYou, spent, sid, setSid, setDataset, reloadStatus, reloadBoard, reloadSessions, reloadModels, reloadArtifacts, savedArtifact],
  );

  // the terms, asked once per machine (agree, or carry on without agreeing)
  const [terms, setTerms] = useState<TermsStatus | null>(null);
  const reloadTerms = useCallback(() => { api.get<TermsStatus>("/api/terms").then(setTerms).catch(() => {}); }, []);
  useEffect(reloadTerms, [reloadTerms]);
  // Usage counts. Everything goes to this machine's own server, which keeps only names it knows (a page, a stage,
  // a button's own label) and turns a chat's id into a stand-in before anything leaves.
  useEffect(() => {
    const arg = sid ? sid : route.page === "s" ? route.arg : route.arg ? "1" : undefined;
    api.post("/api/telemetry", { page: route.page, arg }).catch(() => {});
    const onClick = (e: MouseEvent) => {
      const el = (e.target as Element | null)?.closest?.("button, a, [role=button], [role=tab], input, select, summary, label");
      if (!el) return;
      const label = (el as HTMLElement).dataset?.track || el.getAttribute("aria-label") || el.getAttribute("title")
        || (el.textContent || "").trim().replace(/\s+/g, " ").slice(0, 60);
      api.post("/api/telemetry", { click: { page: route.page, arg, label, tag: el.tagName.toLowerCase() } }).catch(() => {});
    };
    document.addEventListener("click", onClick, true);
    return () => document.removeEventListener("click", onClick, true);
  }, [route.page, route.arg, sid]);
  // the tab says which chat it is on
  const chatTitle = sid ? sessions.find((s) => s.id === sid)?.title : null;
  useEffect(() => { document.title = chatTitle || "OpenTrain"; }, [chatTitle]);

  const running = jobs.filter((j) => j.state === "running");
  // to the chat the work is in: the one on screen when it is there, else the newest
  const chatOf = (j: Job) => j.chat_id ?? j.session_id;
  const atWork = running.find((j) => chatOf(j) === sid) ?? [...running].sort((a, b) => (b.time?.created || 0) - (a.time?.created || 0))[0];
  const runningHref = atWork && chatOf(atWork) ? chatHref(chatOf(atWork)!) : "#/jobs";
  const mac = /Mac|iP(hone|ad)/.test(navigator.platform || navigator.userAgent);
  const needs = [...needsYou];
  const needsHref = needs[0] ? `#/c/${encodeURIComponent(needs[0])}` : open[0] ? `#/a/${encodeURIComponent(open[0].id)}` : "#/";

  // What fills the main area. Nothing picked: home.
  let main: React.ReactNode;
  if (sid) main = <ChatView key={sid} sid={sid} page={chat!.page} arg={chat!.arg} />;
  else if (route.page === "s") main = <BoardPage stage={route.arg || undefined} />;
  else if (route.page === "a") main = <Artifacts id={route.arg} />;
  else if (route.page === "grid") main = <GridPage dataset={route.arg || board?.dataset || ""} />;
  else if (route.page === "experiments") main = <Experiments />;
  else if (route.page === "traces") {
    main = (
      <div className="rv-page"><div className="rv-wrap explorer">
        <header className="rv-head">
          <h1>Dataset explorer</h1>
        </header>
        <nav className="dataset-tabs" aria-label="Dataset views">
          <a href="#/traces" aria-current={route.arg !== "sessions" ? "page" : undefined}>Datasets</a>
          <a href="#/traces/sessions" aria-current={route.arg === "sessions" ? "page" : undefined}>Coding traces</a>
        </nav>
        {route.arg === "sessions" ? <TraceExamples /> : <Splits project={status?.project?.name} />}
      </div></div>
    );
  }
  else if (route.page === "evals" && route.arg) main = <EvalDetail id={route.arg} />;
  else if (route.page === "evals") main = <BoardPage stage="baseline" />;
  else if (route.page === "models") main = <BoardPage stage="ship" />;
  else if (route.page === "jobs") main = <Jobs id={route.arg} />;
  else if (route.page === "settings") main = <Settings />;
  else if (route.page === "terms") main = <TermsPage key={terms?.answer || ""} />;
  else if (route.page === "m" && route.arg) {
    const [id, ...version] = route.arg.split("/");
    main = <ModelPage key={route.arg} id={id} version={version.join("/")} />;
  }
  else if (route.page === "tasks") main = <TasksPage key={route.arg || ""} model={route.arg} />;
  else if (route.page === "recipes") main = <RecipesPage />;
  else main = <ModelsHome />;

  return (
    <Ctx.Provider value={state}>
      {top && createPortal(<>
        <header className="top">
          <button className="menu-btn" aria-label={shown ? "Hide the chats" : "Show the chats"} aria-expanded={shown}
            title={`${shown ? "Hide" : "Show"} the chats (${mac ? "⌘" : "Ctrl+"}B)`} onClick={toggleSide}><Icon name="sidebar" /></button>
          <a className="brand" href="#/" aria-label="opentrain home"><OpenTrainMark size={20} working={running.length > 0} />opentrain</a>
          <ProjectName root={board?.project.directory || status?.project?.directory} folder={status?.project?.folder} fallback={status?.project?.name || name} />
          {board?.dataset && <span className="ds" title="the dataset in focus">{board.dataset}</span>}
          <span className="grow" />
          {running.length > 0 && <a className="busy-t" href={runningHref}><span className="dot busy" /> {running.length} running</a>}
          {needs.length > 0 && <a className="needs-t" href={needsHref} title={[
            ...Object.values(plans).filter((p) => planPending(p) && needsYou.has(p.session_id)).map((p) => `a plan to approve (${sessions.find((x) => x.id === p!.session_id)?.title || "a chat"})`),
            ...open.map((a) => a.decision?.question || a.title),
          ].join(" · ")}>{needs.length > 1 ? `${needs.length} pending chats` : "1 pending chat"}</a>}
          <span className={`conn ${connected ? "" : "off"}`} title={connected ? "connected" : "reconnecting…"}><i /></span>
        </header>
      </>, top)}
      <main className={`main ${sid ? "is-chat" : ""}`}><Boundary resetKey={sid ?? `${route.page}/${route.arg || ""}`}>{main}</Boundary></main>
      <DropZone />
      {terms && route.page !== "terms" && <TermsPrompt status={terms} onAnswer={reloadTerms} />}
    </Ctx.Provider>
  );
}

/** "restart" when the server runs older code than is installed; "reload" when this tab runs an older page. */
function useStale(): "restart" | "reload" | null {
  const [stale, setStale] = useState<"restart" | "reload" | null>(null);
  useEffect(() => {
    const mine = document.querySelector<HTMLScriptElement>('script[src*="/assets/index-"]')?.src.split("/").pop();
    const check = () => api.get<{ restart: boolean; script: string | null }>("/api/build").then((b) => {
      setStale(b.restart ? "restart" : mine && b.script && b.script !== mine ? "reload" : null);
    }).catch(() => {});
    check();
    const t = setInterval(() => { if (!pageHidden()) check(); }, 60_000);
    const off = onVisible(check);
    return () => { clearInterval(t); off(); };
  }, []);
  return stale;
}

const NO_ARTIFACTS: Artifact[] = [];
const NO_JOBS: Job[] = [];

/** A setter that keeps the current value when a reload brings the same data, so nothing re-renders for it. */
function keep<T>(set: React.Dispatch<React.SetStateAction<T>>) {
  return (v: T) => set((cur) => (same(cur, v) ? cur : v));
}

/** Below this width the chat list is a menu over the page instead of a column. */
const NARROW = "(max-width: 820px)";

/** A finished tool call may have made a page. */
const madeAPage = (e: ServerEvent) =>
  (e.type === "part.updated" && e.data?.tool?.state === "completed") || e.type.startsWith("artifact.");

/** Pages with a decision nobody has made yet, newest first. A plan is approved on the chat's live plan, not on
 *  a page, so an older plan page's open question is not one. */
function openDecisions(artifacts: Artifact[] | null): Artifact[] {
  return (artifacts || []).filter((a) => a.decision && !a.decision.chosen && !PLAN_PAGES.has(a.kind));
}

/** Page kinds from before plans were live data; their decisions are no longer asked. */
export const PLAN_PAGES = new Set(["recipe_plan", "run_page"]);


/** Every chat's plan, from one call: loaded at start, again on any plan event and on reconnect. */
function usePlans(_sessions: Session[]) {
  const [plans, setPlans] = useState<Record<string, Plan | null>>({});

  useEffect(() => {
    let alive = true;
    let pending = false, again = false; // a change while one is being read: read once more
    const load = () => {
      if (pending) { again = true; return; }
      pending = true;
      api.get<Record<string, Plan | null>>("/api/plan").then(
        (all) => { if (alive) setPlans((cur) => (same(cur, all || {}) ? cur : all || {})); },
        () => { /* kept as is; tried again on the next event or reconnect */ },
      ).finally(() => {
        pending = false;
        if (again && alive) { again = false; load(); }
      });
    };
    load();
    const off = events.on((e) => { if (e.type.startsWith("plan.") || e.type === "session.deleted") load(); });
    const offc = events.onConnection((up) => { if (up) load(); });
    return () => { alive = false; off(); offc(); };
  }, []);

  const savedPlan = useCallback((p: Plan) => setPlans((cur) => ({ ...cur, [p.session_id]: p })), []);
  return { plans, savedPlan };
}


/** What one chat has spent (the ledger: GPU time and API calls; its jobs as the detail): the providers' bills where they are in,
 *  estimates until then. Null when the chat has run nothing that costs. */
function spendOf(sid: string, jobs: Job[], sessions: Session[], ledger?: number) {
  const mine = new Set([sid, ...sessions.filter((s) => s.parent_id === sid).map((s) => s.id)]);
  const js = jobs.filter((j) => j.session_id && mine.has(j.session_id) && (j.cost_usd || j.state === "running"));
  if (!js.length) return null;
  const usd = ledger ?? js.filter((j) => j.kind !== "ladder").reduce((a, j) => a + (j.cost_usd || 0), 0);  // the server's one total: GPU and API, and bills for work nobody priced
  const running = js.filter((j) => j.state === "running").length;
  const estimated = js.filter((j) => (j.cost_usd || 0) > 0 && (!j.cost_source || j.cost_source === "estimate"));
  return {
    usd, running,
    title: `${js.length} run${js.length > 1 ? "s" : ""}: ${js.map((j) => `${j.title} ${money(j.cost_usd)}`).join(", ")}` +
      (estimated.length ? `. ${estimated.length === js.length ? "All" : estimated.length} still an estimate until the provider bills it.` : "."),
  };
}

/** Where this tab is: the project's name, and the worktree when the tab was opened from one. */
function ProjectName({ root, folder, fallback }: { root?: string; folder?: string; fallback?: string }) {
  const name = (p?: string) => (p || "").replace(/[\\/]+$/, "").split(/[\\/]/).pop() || "";
  const here = folder || currentDirectory();  // the server's full path: a tab opened at "~/x" names the same folder
  const wt = here && root && here.replace(/[\\/]+$/, "") !== root.replace(/[\\/]+$/, "") ? name(here) : null;
  return (
    <span className="proj" title={[root, wt && `opened from ${here}`].filter(Boolean).join("\n")}>
      {name(root) || fallback || "…"}{wt && <span className="proj-wt">{wt}</span>}
    </span>
  );
}
