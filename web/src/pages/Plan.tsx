import { useEffect, useMemo, useRef, useState } from "react";
import { api, DataReview, Need, Plan, PlanStep, Readiness, ServerEvent } from "../api";
import { useApp } from "../App";
import { dur, money, toast, toastError, useNow } from "../ui";
import { useResource } from "../useResource";
import { fillComposer } from "./Composer";
import { standing } from "./liveOrder";

// The chat's plan, live: the recipe's steps in order, what each costs (estimated, or as billed), how far it got.
// Before approval each step can be dropped and one button runs the rest; after it, each step follows its job.

const STATE_LABEL: Record<string, string> = {
  planned: "planned", ready: "ready", skipped: "dropped", running: "running",
  succeeded: "done", failed: "failed", cancelled: "cancelled",
};

const ACTIVE = new Set(["running"]);
const FINISHED = new Set(["succeeded", "failed", "cancelled"]);

/** Where a step stands, in the states the plan map shows. */
export type Station = { id: string; label: string; state: "done" | "failed" | "running" | "todo" | "skipped" };

/** Whether a chat's plan waits for the person's go-ahead. */
export const planPending = (p: Plan | null | undefined): p is Plan => !!p && !p.approved && p.steps.length > 0;

/** The plan's live data for one chat: loaded, refetched on its plan and job events and, while a step runs, every
 *  few seconds (a running job's cost and log move without events). */
export function usePlan(sid: string) {
  const { plans, savedPlan } = useApp();
  const jobIds = useRef(new Set<string>());
  const [live, setLive] = useState(false);
  const res = useResource<Plan | null>(`/api/session/${encodeURIComponent(sid)}/plan`, {
    events: (e: ServerEvent) => {
      if (e.type.startsWith("plan.")) return !e.data?.session_id || e.data.session_id === sid;
      if (!e.type.startsWith("job.")) return false;
      return e.type === "job.created" || jobIds.current.has(e.data?.id) || e.data?.session_id === sid;
    },
    poll: live ? 4000 : 15_000, // a plan that starts waiting shows even if its event was missed
  });
  const plan = res.data !== undefined ? res.data : plans[sid];
  const running = !!plan?.steps.some((s) => ACTIVE.has(s.state));
  useEffect(() => { setLive(running); }, [running]);
  useEffect(() => {
    jobIds.current = new Set((plan?.steps || []).map((s) => s.job_id).filter((x): x is string => !!x));
  }, [plan]);
  // the app's list of plans (what counts as "needs you") follows what this view loaded
  useEffect(() => { if (res.data) savedPlan(res.data); }, [res.data, savedPlan]);
  return { plan, loading: res.loading && plan === undefined, error: res.error, set: (p: Plan) => { res.mutate(() => p); savedPlan(p); } };
}

export function PlanView({ sid }: { sid: string }) {
  const { plan, loading, set } = usePlan(sid);
  const [dropped, setDropped] = useState<Set<string>>(new Set());
  const [busy, setBusy] = useState(false);
  const anyRunning = !!plan?.steps.some((s) => ACTIVE.has(s.state));
  const now = useNow(anyRunning);

  // a replaced plan starts with every step kept
  const planKey = plan ? `${plan.id}:${plan.steps.map((s) => s.id).join(",")}` : "";
  useEffect(() => { setDropped(new Set()); }, [planKey]);

  const totals = useMemo(() => {
    const steps = plan?.steps || [];
    let billed = 0, estimated = 0;
    for (const s of steps) {
      if (!s.cost_usd) continue;
      if (s.cost_source === "modal") billed += s.cost_usd; else estimated += s.cost_usd;
    }
    const keep = steps.filter((s) => !s.skipped && !dropped.has(s.id));
    return { billed, estimated, keep, keepUsd: keep.reduce((a, s) => a + (s.estimate_usd || 0), 0) };
  }, [plan, dropped]);

  if (loading) return <section className="plan-view"><p className="faint small">Loading the plan…</p></section>;
  if (!plan) {
    return (
      <p className="rv-muted">No plan yet.</p>
    );
  }

  const pending = !plan.approved;
  const toggle = (id: string) => setDropped((cur) => {
    const n = new Set(cur);
    if (n.has(id)) n.delete(id); else n.add(id);
    return n;
  });

  const approve = async () => {
    setBusy(true);
    try {
      const skip = plan.steps.filter((s) => dropped.has(s.id)).map((s) => s.id);
      const p = await api.post<Plan>(`/api/session/${encodeURIComponent(sid)}/plan/approve`, { skip });
      set(p);
      const labels = p.steps.filter((s) => s.skipped).map((s) => s.label);
      await api.post(`/api/session/${encodeURIComponent(sid)}/prompt`, {
        text: `Plan approved. Dropped: ${labels.length ? labels.join("; ") : "none"}. Run the approved steps.`, decided: true,
        said: "", approved: p.steps.filter((s) => !s.skipped).map((s) => s.label),
      }).catch(() => toast("Plan approved; the agent will see it next time it looks."));
    } catch (e) { toastError(e); } finally { setBusy(false); }
  };

  const spent = totals.billed + totals.estimated;
  const groups = groupSteps(plan.steps);
  const minutes = plan.steps.filter((s) => !s.skipped && !dropped.has(s.id)).reduce((a, s) => a + (s.minutes || 0), 0);
  const parallel = groups.filter(({ step }) => step.parallel_group && !step.skipped && !dropped.has(step.id));
  const [headline, ...restGoal] = splitGoal(plan.goal || plan.recipe || "The plan");
  const done = groups.filter((g) => FINISHED.has(g.step.state) || g.step.state === "skipped").length;
  return (
    <section className={`plan-view ${pending ? "is-pending" : ""}`} aria-label="The plan">
      <header className="plan-card">
        <div className="plan-top">
          <h2 className="plan-title">{headline}</h2>
          <span className="plan-nums">{pending
            ? <>
                <span>Estimated cost <b>{money(totals.keepUsd)}</b></span>
                {minutes > 0 && <span>{parallel.length > 1 ? "Total step time" : "Est. time"} <b>{hours(minutes)}</b></span>}
              </>
            : <>{done}/{groups.length} · {money(spent || plan.spent_usd)} of {money(plan.estimate_usd)}
              {plan.approved_by === "autonomous" && <span className="plan-auto" title="Autonomous mode was on: OpenTrain approved this plan itself"> · approved automatically</span>}</>}</span>
        </div>
        <Brief plan={plan} rest={restGoal.join(" ")} pending={pending} />
      </header>

      {plan.readiness && (plan.readiness.needs_you.length > 0 || plan.readiness.set_up_later.length > 0)
        && <Setup r={plan.readiness} approved={plan.approved} />}

      <ol className="plan-card plan-steps">
        {groups.map((g, i) => (
          <StepRow parallel={!!g.step.parallel_group && parallel.some(({ step }) => step.id !== g.step.id && step.parallel_group === g.step.parallel_group)}
            key={g.step.id} group={g} n={i + 1} now={now} pending={pending}
            kept={!dropped.has(g.step.id)} onToggle={() => toggle(g.step.id)} disabled={busy}
            needs={plan.readiness?.steps.find((x) => x.step === g.step.id)?.needs} />
        ))}
      </ol>

      {pending && (
        <div className="plan-go">
          <button className="btn primary plan-go-btn" disabled={busy || totals.keep.length === 0} onClick={approve}>
            {busy ? "Approving…" : `Approve & run · est. ${money(totals.keepUsd)}`}
          </button>
          {dropped.size > 0 && <span className="small muted">
            {totals.keep.length === 0 ? "Select at least one step." : `${dropped.size} excluded`}
          </span>}
        </div>
      )}
      {(plan.approvals?.length ?? 0) > 0 && <details className="plan-history"><summary>Approval history · revision {plan.revision}</summary>
        {plan.approvals!.map((a) => <div key={`${a.revision}:${a.at}`} className="small"><b>Revision {a.revision}</b> · {new Date(a.at * 1000).toLocaleString()}
          <ul>{a.steps.map((s) => <li key={s.id}>{s.label}{s.skipped ? " · dropped" : ""}</li>)}</ul></div>)}
      </details>}
    </section>
  );
}

const BRIEF_ROWS = [
  ["done", "Target", <><circle cx="10" cy="10" r="8"/><circle cx="10" cy="10" r="4.5"/><circle cx="10" cy="10" r="1" fill="currentColor"/></>],
  ["for", "Use case", <path d="M3 6h14l-3-3m3 11H3l3 3"/>],
  ["data", "Training data", <><ellipse cx="10" cy="5" rx="7" ry="3"/><path d="M3 5v10a7 3 0 0 0 14 0V5M3 10a7 3 0 0 0 14 0"/></>],
  ["limits", "Constraints", <><path d="M2 6h3m4 0h9M2 14h9m4 0h3"/><circle cx="7" cy="6" r="2"/><circle cx="13" cy="14" r="2"/></>],
] as const;

function Brief({ plan, rest, pending }: { plan: Plan; rest: string; pending: boolean }) {
  const rows = BRIEF_ROWS.filter(([k]) => plan.brief?.[k]);
  const assumptions = plan.assumes || [];
  const differs = plan.differs?.items || [];
  if (!rows.length && !assumptions.length && !differs.length && !plan.change && !rest && !plan.recipe) return null;
  return (
    <div className="plan-body">
      {rows.length > 0 && <dl className="plan-facts">
        {rows.map(([key, label, icon]) => (
          <div key={key} className={key === "done" ? "plan-target" : undefined}>
            <dt>
              <svg aria-hidden="true" width="16" height="16" viewBox="0 0 20 20" fill="none" stroke="currentColor"
                strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">{icon}</svg>
              {label}
            </dt>
            <dd>{plan.brief![key]}</dd>
          </div>
        ))}
      </dl>}
      {plan.change && <div><h3>What changed</h3><p>{plan.change}</p></div>}
      {differs.length > 0 && <div className="plan-differs"><h3>Differs from the recipe design</h3>
        <ul>{differs.map((d) => <li key={d.part}><b>{d.part}</b>: {d.design} in the design, {d.plan} in the plan</li>)}</ul>
        <p className="small muted">{plan.differs!.why ? `Why: ${plan.differs!.why}` : "No reason given"}</p>
      </div>}
      {assumptions.length > 0 && <section className="plan-review">
        <h3>{pending ? "Review before approving" : "Assumptions"} <span>{assumptions.length}</span></h3>
        <ul>{assumptions.map((a, i) => <li key={i}>
          {pending ? <button type="button" className="plan-assume"
            onClick={() => fillComposer(`Not quite: "${a}". Actually, `)}>
            <span>{a}</span><strong>Edit</strong></button> : <p>{a}</p>}
        </li>)}</ul>
      </section>}
      {(rest || plan.recipe) && <details className="plan-more">
        <summary>{rest ? "Full brief" : "Recipe details"}</summary>
        {rest && <p>{rest}</p>}
        {plan.recipe && <p className="plan-recipe">Recipe <code>{plan.recipe}</code></p>}
      </details>}
    </div>
  );
}

/** A planned step and the extra runs of the same kind started after it (re-runs, retries), shown as dots on it, not as more steps. */
export type StepGroup = { step: PlanStep; runs: PlanStep[] };

const isExtraRun = (s: PlanStep) => !s.then?.length && !s.minutes && !s.estimate_usd && !!s.job_id;

export function groupSteps(steps: PlanStep[]): StepGroup[] {
  const out: StepGroup[] = [];
  for (const s of steps) {
    const home = s.of ? out.find((g) => g.step.id === s.of) : !s.parallel_group && isExtraRun(s) ? out.find((g) => !g.step.parallel_group && g.step.kind === s.kind) : undefined;
    if (home) home.runs.push(s); else out.push({ step: s, runs: [] });
  }
  return out;
}

/** Where a step stands, in the four states a picture can show. A finished step with no measured pass is still "done": the result line says what it measured. */
export function stationOf(s: PlanStep): Station["state"] {
  if (s.state === "skipped" || s.skipped) return "skipped";
  if (s.state === "running") return "running";
  if (s.state === "failed") return "failed";
  if (s.state === "succeeded") return "done";
  return "todo";
}

/** The plan's title and the rest of its brief. The title is the goal's first sentence when that is short; a
 *  long one is cut at its first clause, or at a word near 80 characters, and the whole goal goes under the brief. */
function splitGoal(goal: string): string[] {
  const g = goal.trim();
  // a goal written as a title line, then what it means: the first line is the headline, never run into the next
  const nl = g.match(/^([^\n]{3,120})\n+([\s\S]+)$/);
  if (nl) return [nl[1].trim().replace(/[.:;]$/, ""), nl[2].trim()];
  const m = g.match(/^(.{8,100}?[.:;!?])\s+(.*)$/s);
  if (m) return [m[1].replace(/[.:;]$/, ""), m[2]];
  if (g.length <= 100) return [g.replace(/[.:;]$/, "")];
  const clause = g.slice(0, 90).match(/^(.{20,}?)\s*[,(—–-]\s/);
  const head = clause ? clause[1] : g.slice(0, 80).replace(/\s+\S*$/, "") + "…";
  return [head, g];
}

function hours(min: number) {
  return min < 60 ? `${min}m` : `${Math.floor(min / 60)}h${min % 60 ? ` ${min % 60}m` : ""}`;
}

const NEED_LABEL: Record<Need["state"], string> = {
  ready: "ready", later: "set up after you approve", you: "needs you", unknown: "checked before the step",
};

/** What the plan needs, in one place: what is there, what the agent sets up itself after the go-ahead, and the
 *  few things only the person can give. Checked when the plan was made; nothing is installed before approval. */
function Setup({ r, approved }: { r: Readiness; approved: boolean }) {
  const later = r.set_up_later, you = r.needs_you;
  return (
    <div className="plan-setup">
      {you.length > 0 && <p><b>Needs you</b>{you.map((n) => <span key={n.name}> · {n.name}: {n.fix || n.detail}</span>)}</p>}
      {later.length > 0 && <p><b>{approved ? "Setting up" : "Sets up after you approve"}</b> {later.map((n) => n.fix || n.name).join(", ")}. No need to do it yourself.</p>}

    </div>
  );
}

const MARK: Record<Station["state"], string> = { done: "✓", failed: "✕", skipped: "–", running: "▸", todo: "" };

/** One step, one line, like the Live card: tick (while the plan waits) or its state, the label, and on the right
 *  its price and time, or how long it has run. What it printed, its needs and its rules sit below, quietly. */
function StepRow({ group, n, now, pending, kept, onToggle, disabled, needs, parallel }: {
  parallel: boolean;
  group: StepGroup; n: number; now: number; pending: boolean; kept: boolean; onToggle: () => void; disabled: boolean;
  needs?: Need[];
}) {
  // the step as planned, with the state, times and outcome of the run it stands at
  const at = standing(group.step, group.runs);
  const s = { ...group.step, state: at.state, job_id: at.job_id, started: at.started, ended: at.ended, error: at.error,
    result: at.result, cost_usd: at.cost_usd, cost_source: at.cost_source };
  const others = [group.step, ...group.runs].filter((r) => r !== at && r.job_id);
  const state = pending && !kept ? "skipped" : s.state;
  const st = state === "skipped" ? "skipped" : stationOf(s);
  const running = ACTIVE.has(state);
  const finished = FINISHED.has(state);
  const elapsed = s.started ? (running ? now - s.started : s.ended ? s.ended - s.started : null) : null;
  const failed = finished && !!s.error && state !== "succeeded";
  const out = failed ? s.error : (finished || running) ? s.result : null;
  // what it cost beside what was approved, so a step that went over shows it
  // what the step cost over all its runs (reruns included) beside what was approved, so going over shows
  const spent = Math.max(s.runs_cost_usd ?? 0, s.cost_usd ?? 0);
  const spentText = spent && (running || finished || (s.runs ?? 0) > 1) ? `${s.cost_source === "modal" ? "" : "≈"}${money(spent)}` : "";
  const over = !!(spent && s.estimate_usd && spent > s.estimate_usd * 1.05);
  const reruns = (s.runs ?? 0) > 1 ? ` · ${s.runs} runs` : "";
  const cost = spentText ? (s.estimate_usd ? `${spentText} of est ${money(s.estimate_usd)}${over ? " · over" : ""}${reruns}` : `${spentText}${reruns}`)
    : s.estimate_usd ? `est ${money(s.estimate_usd)}` : "";
  const time = elapsed !== null ? dur(elapsed) : s.minutes ? hours(s.minutes) : "";
  const shown = (needs || []).filter((x) => x.name !== "room" && x.state !== "ready");
  return (
    <li className={`pstep st-${st}`}>
      <div className="pstep-top">
        {pending
          ? <input type="checkbox" checked={kept} onChange={onToggle} disabled={disabled} aria-label={`${kept ? "Drop" : "Keep"} ${s.label}`} />
          : <span className="pstep-mark" title={STATE_LABEL[state] || state}>{MARK[st] || n}</span>}
        <span className="pstep-n">{n}</span>
        <span className="pstep-label">{s.label}
          {s.implements && s.implements.length > 0 && <small className="plan-parallel">Runs the design's {s.implements.join(", ")}</small>}
          {parallel && state !== "skipped" && <small className="plan-parallel">Planned in parallel · {s.parallel_group}</small>}
        </span>
        <span className={`pstep-nums${over ? " over" : ""}`} title={costText(s, running, finished)}>{[cost, time].filter(Boolean).join(" · ") || STATE_LABEL[state]}</span>
      </div>
      {(out || shown.length > 0 || others.length > 0 || s.job_id || s.note || s.review || (s.then?.length ?? 0) > 0) && (
        <div className="pstep-sub">
          {out && <p className={failed ? "err" : ""}>{out.slice(0, 220)}</p>}
          {s.review && <Review r={s.review} />}
          {!finished && shown.length > 0 && <p>{shown.map((x) => `${x.name}: ${NEED_LABEL[x.state]}`).join(" · ")}</p>}
          <div className="pstep-links">
            {others.length > 0 && <span className="plan-runs" aria-label={`${others.length} more runs`}>
              {others.map((r) => <a key={r.id} href={r.job_id ? `#/jobs/${encodeURIComponent(r.job_id)}` : undefined}
                className={`plan-run st-${stationOf(r)}`} title={`${STATE_LABEL[r.state] || r.state}${r.result ? `: ${r.result}` : ""}`} />)}
              <span>+{others.length} run{others.length > 1 ? "s" : ""}</span>
            </span>}
            {s.job_id && <a href={`#/jobs/${encodeURIComponent(s.job_id)}`}>log ↗</a>}
            {(s.note || (s.then?.length ?? 0) > 0) && <details className="pstep-more"><summary>details</summary>
              {s.note && <p>{s.note}</p>}
              {s.then && s.then.length > 0 && <ul>{s.then.map((r) => <li key={r.if}>{r.if} <b>→ {r.next}</b></li>)}</ul>}
            </details>}
          </div>
        </div>
      )}
    </li>
  );
}

const REVIEW_LABEL: Record<string, string> = { ready: "Data ready", not_ready: "Data not ready", cant_tell: "Data: can't tell" };

/** The data review beside a training step: its verdict, its numbers and what to change. It blocks nothing. */
function Review({ r }: { r: DataReview }) {
  if (r.state !== "done") return <p className="pstep-review muted">{r.text}</p>;
  return (
    <details className={`pstep-review rv-${r.verdict}`}>
      <summary><b>{REVIEW_LABEL[r.verdict || "cant_tell"]}</b>{r.change ? ` · ${r.change}` : ""}</summary>
      {(r.numbers?.length ?? 0) > 0 && <ul>{r.numbers!.map((x, i) => <li key={i}>{x}</li>)}</ul>}
      {r.session_id && <a href={`#/c/${encodeURIComponent(r.session_id)}`}>the review ↗</a>}
    </details>
  );
}

function costText(s: PlanStep, running: boolean, finished: boolean): string {
  const est = s.estimate_usd ? `about ${money(s.estimate_usd)}` : "no cost estimate";
  if (s.cost_usd && s.cost_source === "modal") return `${money(s.cost_usd)} · billed by Modal`;
  if (running) return s.cost_usd ? `≈${money(s.cost_usd)} so far${s.estimate_usd ? ` of ${est}` : ""}` : `${est}, starting`;
  if (finished && s.cost_usd) return `≈${money(s.cost_usd)} (estimate)`;
  if (finished) return s.estimate_usd ? `${est} planned · spend not recorded` : "spend not recorded";
  return est;
}
