// The OpenTrain server's HTTP API and its live event stream. The browser is signed in by a
// one-time pairing link (`opentrain web`), which sets a cookie; every call is same-origin.

import { currentDirectory, onMove } from "./place";

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

/** A server URL for this tab's project: for links, frames and the event stream, which cannot send headers. */
export function withDir(url: string): string {
  const directory = currentDirectory();
  if (!directory) return url;
  return `${url}${url.includes("?") ? "&" : "?"}directory=${encodeURIComponent(directory)}`;
}

async function call<T>(directory: string | null, method: string, path: string, body?: unknown, signal?: AbortSignal): Promise<T> {
  const headers: Record<string, string> = body === undefined ? {} : { "Content-Type": "application/json" };
  // URL-encoded: a header must be ASCII, and a project path may not be (the server decodes it)
  if (directory) headers["X-OpenTrain-Directory"] = encodeURIComponent(directory);
  const res = await fetch(path, {
    method,
    credentials: "same-origin",
    headers,
    body: body === undefined ? undefined : JSON.stringify(body),
    signal,
  });
  const text = await res.text();
  let data: any;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = { error: text };
  }
  if (!res.ok) {
    const msg = (data && (data.error?.message || data.error || data.message)) || `${res.status} ${res.statusText}`;
    throw new ApiError(res.status, typeof msg === "string" ? msg : JSON.stringify(msg));
  }
  return data as T;
}

const client = (directory: () => string | null) => ({
  get: <T,>(p: string, opts?: { signal?: AbortSignal }) => call<T>(directory(), "GET", p, undefined, opts?.signal),
  post: <T,>(p: string, b: unknown = {}) => call<T>(directory(), "POST", p, b),
  patch: <T,>(p: string, b: unknown) => call<T>(directory(), "PATCH", p, b),
  del: <T,>(p: string) => call<T>(directory(), "DELETE", p),
});
export type Api = ReturnType<typeof client>;

/** Calls on the project this tab is on. */
export const api = client(currentDirectory);

/** Calls on one project, whichever the tab is on by the time they are made. Anything that makes a call, waits and
 *  makes another starts with `apiAt()`: the person may open another project meanwhile, and the second call still
 *  belongs to the first one's project. */
export function apiAt(directory = currentDirectory()): Api {
  return client(() => directory);
}

// ------------------------------------------------------------------ types

export type Part = {
  id: string;
  type: "text" | "reasoning" | "tool" | "compaction" | string;
  /** compaction: the tokens the engine held before and after it summarised older messages. */
  before?: number;
  after?: number;
  message_id: string;
  session_id: string;
  text?: string;
  time?: { created?: number; start?: number; end?: number };
  tool?: {
    name: string;
    call_id: string;
    state: "pending" | "running" | "completed" | "error";
    input: Record<string, any>;
    output?: string;
    error?: string;
    title?: string;
    metadata?: Record<string, any>;
    time?: { start?: number; end?: number };
  };
};

export type Message = {
  id: string;
  session_id: string;
  role: "user" | "assistant" | "synthetic" | "compaction";
  /** autonomous mode's own prompt to the agent (turned on, keep going, write the report): not shown */
  hidden?: boolean;
  agent?: string;
  model?: string;
  finish?: string;
  error?: string;
  cost?: number;
  billing?: string;
  tokens?: { input?: number; output?: number; cache_read?: number };
  time?: { created?: number; completed?: number };
  parts: Part[];
  /** The final report of an Autoresearch run cut off at its time limit. */
  auto_report?: { minutes?: number | null };
};

export type Session = {
  status?: string;
  id: string;
  title?: string;
  agent?: string;
  model?: string;
  /** The effort this chat asks its model for; empty for the provider's own. */
  effort?: string;
  parent_id?: string;
  /** The folder the chat was started in: the project's main checkout, or one of its worktrees. */
  directory?: string;
  /** What the agent's own model has used in this chat. */
  cost?: number;
  tokens?: { input?: number; output?: number; cache_read?: number };
  /** How full the agent's context is: what its latest model call read, out of the size near which older messages are
   *  summarised. None while the chat's model has not said. */
  context?: { used: number; window?: number | null };
  time?: { created?: number; updated?: number };
  metadata?: Record<string, any>;
};

export type ExperimentAttempt = {
  id: string; task: string; attempt: number; stage: string; since: number;
  outcome: string; reason?: string;
  /** Lifecycle step in words: "starting Docker", "model working", "running the tests". */
  phase?: string;
  /** What the model is doing right now, read live from the agent's own stream. No detail on sealed runs. */
  doing?: { tool: string; detail?: string | null; steps?: number | null; at: number };
};
type Experiment = {
  version: number; revision: number; sealed: boolean; expected: number;
  started: number; ended?: number; last_activity: number; heartbeat: number; attempts: ExperimentAttempt[];
};
export type Job = {
  pid?: number;
  stopping?: string;  // asked to end at its next step and keep its adapter
  model?: string;
  provider?: string;
  workdir?: string;
  moved_at?: number;
  /** When a running job last showed progress (a log line, a step, an attempt), as the server saw it. */
  active_at?: number | null;
  id: string;
  session_id?: string;
  /** The chat it shows in: its own, or the one that started its subagent. */
  chat_id?: string;
  kind: string;
  /** The job that started it (a ladder's steps). */
  under?: string;
  title: string;
  state: "running" | "succeeded" | "failed" | "cancelled";
  progress?: number | null;
  /** The phase `progress` counts, when the job named one; whether other phases follow is not known. */
  progress_of?: string | null;
  experiment?: Experiment;
  detail?: string;
  cost_usd?: number;
  /** Where cost_usd comes from: "estimate" while it runs, "modal" once Modal's own bill is in. */
  cost_source?: "estimate" | "modal" | string | null;
  estimate_usd?: number;
  version?: string;
  /** The plan step it ran for. */
  plan_step_id?: string;
  dataset?: string;
  error?: string;
  /** Why it failed, as the server read it from the output when it ended: a kind and the line that says so. */
  failure?: { kind?: string; evidence?: string } | null;
  result?: any;
  loss?: number | null;
  curve?: Pt[];
  reward?: number | null;
  reward_curve?: Pt[];
  /** Other numbers the method reports as it trains (val_loss, kl, signal, length, solved, kept; best/candidate for GEPA). */
  series?: Record<string, Pt[]>;
  /** The graphs the agent designed for it (kernel/views.py); /api/job/{id}/graphs draws them. */
  views?: { kind?: string }[];
  method?: string;
  epochs?: number | null;
  steps_seen?: { total?: number; first?: [number, number]; last?: [number, number] } | null;
  /** Running counts some local jobs report (generated bugs: kept, tried, dropped by reason). */
  counts?: { kept: number; tried: number; dropped: Record<string, number>; limit: number };
  time?: { created?: number; started?: number; ended?: number };
  /** OpenTrain's research (`recipe design`): plans and training wait for the recipe it files. */
  recipe_design?: boolean;
  /** How far that research is, recorded by the job itself. */
  research?: { phase?: string; said?: string; reads?: number; questions?: ResearchQuestion[];
    recipe?: { session?: string; last?: string } };
};

export type ResearchQuestion = { id: string; question: string; state: "working" | "done" | "failed"; session?: string;
  last?: string; reads?: number };

/** Where in a run a reading was taken; each is a possible x axis. `t` is seconds since the job started. */
export type At = { step?: number; epoch?: number; round?: number; candidate?: number; t?: number };
/** A chart point: [progress 0..1, value, where]. Older jobs have no `where`. */
export type Pt = [number, number, At?];

export type Permission = {
  id: string;
  session_id: string;
  agent: string;
  action: string;
  resources: string[];
  metadata: Record<string, any>;
  status: string;
};

export type Question = {
  id: string;
  session_id: string;
  questions: { question: string; options: string[]; multiple?: boolean; recommended?: string;
    /** A key request: a secure field whose value goes to the key store, never to the chat or the agent. */
    secret?: { service: string; why: string; env?: string; url?: string } }[];
  time?: { created?: number; deadline?: number };
};

export type DatasetSummary = {
  name: string;
  description?: string;
  counts: { train: number; heldout: number; labelled: number };
  grader: string;
  system?: string;
  sources: Record<string, any>[];
  latest_scores: Record<string, { eval: string; score: number; pass_rate: number; rows: number }>;
  updated?: number;
};

export type Row = { id: string; messages: { role: string; content: string }[]; meta?: Record<string, any> };

export type EvalSummary = {
  id: string;
  dataset: string;
  target: string;
  split: "heldout" | "train";
  time: number;
  summary: {
    rows: number;
    passed: number;
    mean_score: number;
    pass_rate: number;
    errors: number;
    median_seconds: number | null;
    cost_usd: number;
  };
};

export type EvalRow = {
  id: string;
  score: number;
  passed: boolean;
  seconds?: number;
  tokens?: number;
  error?: string;
  prompt?: string;
  reference?: string;
  answer?: string;
  reason?: string;
};

export type Version = {
  version: string;
  base_model: string;
  backend: string;
  checkpoint: string;
  decision: string;
  created_at: string;
  dataset?: string | null;
  scores?: Record<string, any>;
};

export type ModelRow = {
  ref: string;
  name: string;
  provider: string;
  provider_name: string;
  connected: boolean;
  context?: number;
  input_price?: number;
  output_price?: number;
  /** How hard it can be asked to think, least first; empty when it has no such setting. */
  efforts?: string[];
  /** The one its provider uses when none is picked, where the provider says. */
  effort_default?: string;
};

/** Dollars spent, from the ledger: running work counts at its estimate until it settles. Never a cap. */
export type Spend = { gpu_usd: number; api_usd: number; total_usd: number; running_usd: number };

export type Status = {
  trainfile: string;
  policy: Record<string, any>;
  spend: { chat: Spend | null; project: Spend } | null;
  datasets: DatasetSummary[];
  coding_tasks: { training: number; heldout: number };
  live: { version: string | null; base_model?: string };
  jobs_running: Job[];
  sandbox: string;
  project: { name: string; directory: string; folder?: string };
};

// ------------------------------------------------------------------ a chat's plan

type PlanStepState = "planned" | "ready" | "skipped" | "running" | "succeeded" | "failed" | "cancelled";

export type PlanStep = {
  runs_cost_usd?: number;  // what the step cost over all its runs (reruns included)
  runs?: number;
  parallel_group?: string;
  id: string;
  /** A rerun added after approval: the planned step it runs again. */
  of?: string;
  /** Every job that ran for this step, oldest first. The step's own state, times and result are what they come to,
   *  worked out by the server (`standing` in kernel/plan.py): never work it out again here. */
  all_runs?: { job_id: string; state: PlanStepState; title: string; verified?: boolean }[];
  /** A job on no step yet, not a step: it is in the plan's `others` while it runs. */
  unfiled?: boolean;
  /** Still to do: the nearest step before it that is not done. */
  waits_for?: string;
  /** Done, but this step before it has run again since. */
  behind?: string;
  /** To do again: its last run came to nothing, and a step before it was run again since. */
  last_try?: "failed" | "cancelled";
  kind: string;
  label: string;
  note?: string;
  /** Which parts of the filed recipe design a command step runs (method, data, eval). */
  implements?: string[];
  method?: string;
  data?: string[];
  /** The models it uses, first the one it trains. */
  models?: { id: string }[];
  estimate_usd?: number;
  minutes?: number | null;
  skipped?: boolean;
  job_id?: string | null;
  state: PlanStepState;
  /** False: its job ended without its outcome being seen, and the agent has not said what it came to. */
  verified?: boolean;
  /** How such a step stands, in words, also once the agent has judged it. */
  check?: string;
  cost_usd?: number | null;
  cost_source?: "estimate" | "modal" | null;
  result?: string | null;
  error?: string | null;
  /** What the agent expected, before the step ran, to do after each kind of result: a note, not a rule. */
  then?: { if: string; next: string }[];
  started?: number | null;
  ended?: number | null;
  /** The data review's verdict, on each step that trains on the data. */
  review?: DataReview;
};

/** A separate agent's look at the training data before paid training; it never blocks the plan. */
export type DataReview = {
  state: "running" | "done" | "failed";
  verdict?: "ready" | "not_ready" | "cant_tell";
  numbers?: string[];
  change?: string;
  why?: string;
  session_id?: string;
  text: string;
};

export type Plan = {
  /** How far it got: its kept steps, and how many are done, failed and running. */
  progress?: { steps: number; done: number; failed: number; running: number };
  /** What runs in this chat beside the plan's steps; `fits`: the steps it could be for, when that is not known yet. */
  others?: { job_id: string; title: string; started: number | null; fits: { id: string; label: string }[] }[];
  /** Training and scoring runs since the approval that are on none of its steps. */
  beyond?: { job_id: string; title: string }[];
  artifact_id?: string | null;
  revision?: number;
  approvals?: { revision: number; at: number; goal: string; steps: PlanStep[]; differs?: { items?: { part: string; design: string; plan: string }[]; why: string } | null }[];
  id: string;
  session_id: string;
  recipe?: string | null;
  approved: boolean;
  /** It has something for the person to approve: not when a yes in the chat already started all of it. */
  waiting?: boolean;
  approved_at?: number | null;
  /** Who approved it: the person, or OpenTrain itself in autonomous mode. */
  approved_by?: "person" | "autonomous" | null;
  estimate_usd: number;
  spent_usd: number;
  steps: PlanStep[];
  /** What the person wants, folding in every correction so far. */
  goal?: string;
  /** On a revised plan: what changed and why. */
  change?: string;
  /** The spec as short rows: what calls the model, what it learns from, what it must fit, what good enough is. */
  brief?: { for?: string; data?: string; limits?: string; done?: string };
  /** What the agent took for granted; each one a click for the person to correct. */
  assumes?: string[];
  /** How the steps differ from the chat's filed recipe design, and the agent's reason. */
  differs?: { items: { part: string; design: string; plan: string }[]; why: string } | null;
  /** What the steps need (a trainer, Docker, room for containers), checked when the plan was set and again on approval. */
  readiness?: Readiness | null;
};

export type Need = { name: string; state: "ready" | "later" | "you" | "unknown"; detail: string; fix?: string; containers?: number };
export type Readiness = {
  checked_at: number;
  steps: { step: string; needs: Need[] }[];
  set_up_later: Need[]; needs_you: Need[]; unknown: Need[];
  room?: Need | null;
};

// ------------------------------------------------------------------ live events

export type Proposal = {
  id: string;
  session_id: string;
  title: string;
  why: string;
  cost_usd: number;
  minutes?: number | null;
  needs: string[];
  stage?: string | null;
  dataset?: string | null;
  status: string;
  agent?: string;
};

export type StageKey = "goal" | "data" | "grade" | "baseline" | "train" | "prove" | "ship";
export type Stage = { key: StageKey; label: string; state: "done" | "running" | "todo"; summary: string; current: boolean };

export type ScoreRow = {
  target: string;
  kind: "model" | "version";
  eval: string;
  score: number;
  pass_rate: number;
  passed: number;
  rows: number;
  errors: number;
  median_seconds?: number | null;
  cost_usd: number;
  cost_per_1k: number;
  live: boolean;
  time: number;
};

export type TrainRun = {
  id: string;
  title: string;
  state: string;
  progress?: number | null;
  detail?: string;
  cost_usd?: number;
  estimate_usd?: number | null;
  loss?: number | null;
  curve?: [number, number][] | null;
  version?: string | null;
  error?: string | null;
  backend?: string;
  time?: { created?: number; started?: number; ended?: number };
};

type Gate = {
  promote: boolean;
  reasons: string[];
  rows?: number;
  candidate?: string;
  baseline?: string;
  candidate_score?: number;
  baseline_score?: number;
  fixed?: string[];
  regressed?: string[];
};

export type Board = {
  project: { name: string; directory: string };
  goal: string;
  trainfile: boolean;
  policy: { trainer: string; base_model: string };
  // What this chat's work has spent (GPU time and API calls by jobs; never the agent's own model), and the project's.
  spend: Spend & { project_usd: number };
  datasets: DatasetSummary[];
  dataset: string | null;
  focus: DatasetSummary | null;
  stages: Stage[];
  current: StageKey;
  scoreboard: ScoreRow[];
  versions: { version: string; base_model: string; backend: string; decision: string; created_at: string; live: boolean }[];
  live: { version: string | null; dataset: string | null };
  training: TrainRun[];
  gate: Gate | null;
  running: { id: string; kind: string; title: string; progress?: number | null; progress_of?: string | null; detail?: string; dataset?: string; target?: string }[];
  proposals: Proposal[];
  coding?: { tasks: number; heldout: number; examples: number };
};

type GridCell = { passed: boolean; score: number; error?: string | null; answer?: string | null; reason?: string | null };
type GridRow = { id: string; cells: Record<string, GridCell>; disagree: boolean; prompt?: string; reference?: string | null };
export type Grid = { dataset: string; columns: ScoreRow[]; rows: GridRow[]; revealed: boolean };

/** `elsewhere`: something changed in a project this tab is not on (only that it did, never what). */
export type ServerEvent = { type: string; data: any; time: number; seq?: number; elsewhere?: boolean };
type Listener = (e: ServerEvent) => void;

class EventHub {
  private listeners = new Set<Listener>();
  private everywhere = new Set<Listener>();
  private source: EventSource | null = null;
  connected = false;
  private connListeners = new Set<(c: boolean) => void>();

  private lastSeen = 0;
  private retry: number | undefined;

  start() {
    if (this.source) return;
    // one stream at a time: a retry still waiting, or a stream still open, never outlives the one opened now
    const open = () => {
      clearTimeout(this.retry);
      this.source?.close();
      const es = new EventSource(withDir("/api/event?others=1"), { withCredentials: true });
      this.source = es;
      this.lastSeen = Date.now();
      es.onopen = () => { this.lastSeen = Date.now(); this.setConnected(true); };
      es.onerror = () => {
        if (es !== this.source) return;
        this.setConnected(false);
        if (es.readyState === EventSource.CLOSED) {
          this.source = null;
          this.retry = window.setTimeout(open, 2000);
        }
      };
      // the server names each event; EventSource needs a listener per name, so catch them all
      const forward = (m: MessageEvent) => { if (es === this.source) this.dispatch(m.data); };
      es.onmessage = forward;
      for (const t of KNOWN_TYPES) es.addEventListener(t, forward as EventListener);
    };
    // A connection can die without closing (a network drop, a laptop asleep): the server sends a heartbeat
    // every 15 s, so 40 s of silence, or the browser coming back online, means open a fresh stream. Going
    // disconnected then connected makes every view reload what it shows.
    const reopen = () => {
      this.setConnected(false);
      open();
    };
    setInterval(() => { if (this.source && Date.now() - this.lastSeen > 40000) reopen(); }, 5000);
    window.addEventListener("online", () => reopen());
    onMove(reopen);
    open();
  }

  private setConnected(c: boolean) {
    if (c === this.connected) return;
    this.connected = c;
    this.connListeners.forEach((l) => l(c));
  }

  private dispatch(raw: string) {
    this.lastSeen = Date.now();
    try {
      const e = JSON.parse(raw) as ServerEvent;
      this.everywhere.forEach((l) => l(e));
      if (!e.elsewhere) this.listeners.forEach((l) => l(e));
    } catch {
      /* heartbeat or junk */
    }
  }

  /** This project's events. */
  on(l: Listener) {
    this.listeners.add(l);
    return () => void this.listeners.delete(l);
  }

  /** Every project's: the other ones' only say that something changed there (`elsewhere`). */
  onAny(l: Listener) {
    this.everywhere.add(l);
    return () => void this.everywhere.delete(l);
  }

  onConnection(l: (c: boolean) => void) {
    this.connListeners.add(l);
    return () => void this.connListeners.delete(l);
  }
}

const KINDS = ["session", "message", "part", "inbox", "job", "todo", "approval", "question", "permission", "proposal", "artifact", "plan"];
const KNOWN_TYPES = [
  "server.connected",
  "server.heartbeat",
  "part.delta",
  "session.status",
  "trainfile.created",
  "todo.updated",
  "artifact.saved",
  "artifact.decided",
  ...KINDS.flatMap((k) => [`${k}.created`, `${k}.updated`, `${k}.deleted`]),
];

export const events = new EventHub();

// ------------------------------------------------------------------ models (the home page)

/** better: a clear win on the tasks that changed; close: within what chance explains; same: nothing changed. */
export type Verdict = "better" | "worse" | "close" | "same";
/** What a version's training set was: examples per source, what each step took out, the proven recipe it followed. */
export type DataUsed = {
  examples: number | null; sources: Record<string, number>; recipe: string | null;
  steps: { step: string; dropped: number; why: string }[];
  warnings?: string[];
};
export type Recipe = { id: string; name?: string; what: string; proven?: string | null };
/** A recipe designed for a goal, from any project, with how it did when a scored run trained from it. */
export type DesignedRecipe = {
  id: string; goal: string; kind?: string; base_model?: string; size_b?: number | null; method?: string;
  settings?: Record<string, unknown>; datasets: string[]; sources: number; result?: string | null;
  replaces?: string | null; replaced_by?: string | null; project?: string; page?: string; here: boolean; saved_at?: number;
  version?: number; projects?: string[];
  variants?: { id: string; changes: Record<string, unknown>; result?: string | null; page?: string | null; version?: number }[];
};
export type Attempt = {
  baseline_comparison?: {tasks:number; before:number; after:number; fixed:number; regressed:number};
  name: string; time?: string; base_model?: string; method?: string | null; data?: DataUsed | null; live: boolean;
  passed: number; tasks: number; vs?: string | null; learned?: number; lost?: number; verdict?: Verdict;
};
export type ModelCard = {
  id: string; kind: "coding" | "dataset"; name: string; about: string; tasks: number;
  base: { name: string; passed: number; tasks: number } | null;
  attempts: Attempt[]; best: string | null; in_use: string | null;
  /** false until the base model or a trained version is scored on these tasks: then it is only tasks, not a model yet */
  scored: boolean;
};
