import { useEffect, useMemo, useRef, useState } from "react";
import { api, Need, Plan, PlanStep, Readiness, ServerEvent } from "../api";
import { useApp } from "../App";
import { dur, money, toast, toastError, useNow } from "../ui";
import { useResource } from "../useResource";
import { fillComposer } from "./Composer";
import { SketchArrow, SketchBox, SketchDot, Station, STATION_FILL } from "../sketch";

// The chat's plan, live: the recipe's steps in order, what each costs (estimated, or as billed), how far it got.
// Before approval each step can be dropped and one button runs the rest; after it, each step follows its job.

const STATE_LABEL: Record<string, string> = {
  planned: "planned", ready: "ready", skipped: "dropped", running: "running",
  succeeded: "done", failed: "failed", cancelled: "cancelled",
};

const ACTIVE = new Set(["running"]);
const FINISHED = new Set(["succeeded", "failed", "cancelled"]);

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
    poll: live ? 4000 : false,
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

  if (loading) return <section className="sk-plan"><p className="faint small">Loading the plan…</p></section>;
  if (!plan) {
    return (
      <SketchBox seed={`${sid}:noplan`} dashed as="section" className="sk-empty">
        <h2 className="sk-hand">No plan yet</h2>
        <p>Before anything paid or long runs, the steps show up here with their price, for you to approve.</p>
      </SketchBox>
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
      }).catch(() => toast("Plan approved; the agent will see it next time it looks."));
    } catch (e) { toastError(e); } finally { setBusy(false); }
  };

  const spent = totals.billed + totals.estimated;
  const groups = groupSteps(plan.steps);
  const minutes = plan.steps.filter((s) => !s.skipped && !dropped.has(s.id)).reduce((a, s) => a + (s.minutes || 0), 0);
  const [headline, ...restGoal] = splitGoal(plan.goal || plan.recipe || "The plan");
  const done = groups.filter((g) => FINISHED.has(g.step.state) || g.step.state === "skipped").length;
  return (
    <section className={`sk-plan ${pending ? "is-pending" : ""}`} aria-label="The plan">
      <header className="sk-plan-head">
        <span className="sk-kicker">{pending ? <><span className="dot waiting" />Waiting for your go-ahead</> : plan.approved ? `Approved · ${done} of ${groups.length} steps through` : "Plan"}</span>
        <h2 className="sk-hand sk-title">{headline}</h2>
        <div className="sk-figures">
          <Figure value={money(pending ? totals.keepUsd : plan.estimate_usd)} label="planned" />
          {!pending && <Figure value={money(spent || plan.spent_usd)} label={plan.steps.some((s) => s.job_id && !s.cost_source) ? "spent · some unrecorded" : "spent"} />}
          {minutes > 0 && <Figure value={hours(minutes)} label="of work" />}
        </div>
        {plan.change && <p className="sk-changed" title={plan.change}><b>Changed</b> {plan.change}</p>}
        <Brief plan={plan} rest={restGoal.join(" ")} pending={pending} />
      </header>

      {plan.readiness && (plan.readiness.needs_you.length > 0 || plan.readiness.set_up_later.length > 0)
        && <Setup r={plan.readiness} approved={plan.approved} />}

      <ol className="sk-steps">
        {groups.map((g, i) => (
          <StepCard key={g.step.id} group={g} n={i + 1} now={now} pending={pending} last={i === groups.length - 1}
            kept={!dropped.has(g.step.id)} onToggle={() => toggle(g.step.id)} disabled={busy}
            needs={plan.readiness?.steps.find((x) => x.step === g.step.id)?.needs} />
        ))}
      </ol>

      {pending && (
        <div className="sk-go">
          <button className="btn primary sk-go-btn" disabled={busy || totals.keep.length === 0} onClick={approve}>
            {busy ? "Approving…" : `Run it · about ${money(totals.keepUsd)}`}
          </button>
          <span className="faint small">
            {totals.keep.length === 0 ? "Keep at least one step." : dropped.size ? `${dropped.size} dropped. ` : "Untick a step to drop it. "}Nothing paid runs before this.
          </span>
        </div>
      )}
      {(plan.approvals?.length ?? 0) > 0 && <details className="sk-more"><summary>Approval history · revision {plan.revision}</summary>
        {plan.approvals!.map((a) => <div key={`${a.revision}:${a.at}`} className="small"><b>Revision {a.revision}</b> · {new Date(a.at * 1000).toLocaleString()}
          <ul>{a.steps.map((s) => <li key={s.id}>{s.label}{s.skipped ? " · dropped" : ""}</li>)}</ul></div>)}
      </details>}
    </section>
  );
}

const BRIEF_ROWS = [["for", "Used by"], ["data", "Learns from"], ["limits", "Must fit"], ["done", "Good enough"]] as const;

/** The spec under the title, as rows to read at a glance, and what the agent assumed: while the plan waits, each
 *  assumption is a click that starts the correction in the chat. A plan without rows shows its brief as text. */
function Brief({ plan, rest, pending }: { plan: Plan; rest: string; pending: boolean }) {
  const rows = BRIEF_ROWS.filter(([k]) => plan.brief?.[k]);
  const assumes = plan.assumes || [];
  if (!rows.length && !assumes.length) {
    return rest || plan.recipe ? <details className="sk-more"><summary>Full brief</summary>
      {plan.recipe && <p className="small muted">Recipe: {plan.recipe}</p>}{rest && <p>{rest}</p>}</details> : null;
  }
  return (
    <dl className="sk-brief">
      {rows.map(([k, label]) => <div key={k}><dt>{label}</dt><dd>{plan.brief![k]}</dd></div>)}
      {assumes.length > 0 && <div><dt>Assuming</dt><dd className="sk-assumes">
        {assumes.map((a) => pending
          ? <button key={a} type="button" className="sk-assume" title="Not right? Correct it in the chat"
              onClick={() => fillComposer(`Not quite: "${a}". Actually, `)}>{a}<span aria-hidden="true">✎</span></button>
          : <span key={a} className="sk-assume">{a}</span>)}
      </dd></div>}
      {(rest || plan.recipe) && <details className="sk-more"><summary>Full brief</summary>
        {plan.recipe && <p className="small muted">Recipe: {plan.recipe}</p>}{rest && <p>{rest}</p>}</details>}
    </dl>
  );
}

function Figure({ value, label }: { value: string; label: string }) {
  return <div className="sk-fig"><b className="sk-hand">{value}</b><span>{label}</span></div>;
}

/** A planned step and the extra runs of the same kind started after it (re-runs, retries), shown as dots on it, not as more steps. */
export type StepGroup = { step: PlanStep; runs: PlanStep[] };

const isExtraRun = (s: PlanStep) => !s.then?.length && !s.minutes && !s.estimate_usd && !!s.job_id;

export function groupSteps(steps: PlanStep[]): StepGroup[] {
  const out: StepGroup[] = [];
  for (const s of steps) {
    const home = isExtraRun(s) ? out.find((g) => g.step.kind === s.kind) : undefined;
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

const KIND_FILL: Record<string, string> = {
  sample_base: "var(--sk-yellow)", sample_version: "var(--sk-yellow)", eval: "var(--sk-pink)", train: "var(--sk-orange)", other: "var(--sk-blue)",
};
const fillOf = (kind: string) => KIND_FILL[kind] || "var(--sk-blue)";

/** The plan's title and the rest of its brief. The title is the goal's first sentence when that is short; a
 *  long one is cut at its first clause, or at a word near 80 characters, and the whole goal goes under the brief. */
function splitGoal(goal: string): string[] {
  const g = goal.trim();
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
    <div className="sk-setup">
      {you.length > 0 && <p><b>Needs you</b>{you.map((n) => <span key={n.name}> · {n.name}: {n.fix || n.detail}</span>)}</p>}
      {later.length > 0 && <p><b>{approved ? "Setting up" : "Sets up after you approve"}</b> {later.map((n) => n.fix || n.name).join(", ")}. No need to do it yourself.</p>}

    </div>
  );
}

function StepCard({ group, n, now, pending, kept, onToggle, disabled, last, needs }: {
  group: StepGroup; n: number; now: number; pending: boolean; kept: boolean; onToggle: () => void; disabled: boolean; last: boolean;
  needs?: Need[];
}) {
  const s = group.step;
  const state = pending && !kept ? "skipped" : s.state;
  const st = state === "skipped" ? "skipped" : stationOf(s);
  const running = ACTIVE.has(state);
  const finished = FINISHED.has(state);
  const elapsed = s.started ? (running ? now - s.started : s.ended ? s.ended - s.started : null) : null;
  const out = finished && s.error && state !== "succeeded" ? s.error : (finished || running) ? s.result : null;
  return (
    <li className={`sk-step st-${st}`}>
      <SketchBox seed={s.id} fill={fillOf(s.kind)} dashed={st === "skipped"} className="sk-card">
        <div className="sk-card-top">
          <SketchDot seed={`${s.id}:n`} fill={STATION_FILL[st]} dashed={st === "skipped"} title={STATE_LABEL[state] || state}>
            {st === "done" ? "✓" : st === "failed" ? "✕" : n}
          </SketchDot>
          {pending ? (
            <label className="sk-pick">
              <input type="checkbox" checked={kept} onChange={onToggle} disabled={disabled} aria-label={`${kept ? "Drop" : "Keep"} ${s.label}`} />
              <b className="sk-hand">{s.label}</b>
            </label>
          ) : <b className="sk-hand">{s.label}</b>}
          <span className={`sk-state st-${st}`}>{running && elapsed !== null ? dur(elapsed) : STATE_LABEL[state] || state}</span>
        </div>
        <div className="sk-tags">
          <span className="sk-tag">{costText(s, running, finished)}</span>
          {!s.started && s.minutes ? <span className="sk-tag">~{hours(s.minutes)}</span> : null}
          {finished && elapsed !== null && <span className="sk-tag">took {dur(elapsed)}</span>}
          {group.runs.length > 0 && <span className="sk-runs" aria-label={`${group.runs.length} more runs`}>
            {group.runs.map((r) => <a key={r.id} href={r.job_id ? `#/jobs/${encodeURIComponent(r.job_id)}` : undefined}
              className={`sk-run st-${stationOf(r)}`} title={`${STATE_LABEL[r.state] || r.state}${r.result ? `: ${r.result}` : ""}`} />)}
            <span>{group.runs.length} more run{group.runs.length > 1 ? "s" : ""}</span>
          </span>}
          {s.job_id && <a className="sk-link" href={`#/jobs/${encodeURIComponent(s.job_id)}`}>log ↗</a>}
        </div>
        {!finished && needs && needs.some((x) => x.name !== "room") && (
          <div className="sk-needs">{needs.filter((x) => x.name !== "room").map((x) => (
            <span key={x.name} className={`sk-need need-${x.state}`} title={x.detail}>{x.name}: {NEED_LABEL[x.state]}</span>
          ))}</div>
        )}
        {out && <p className={`sk-out ${finished && s.error && state !== "succeeded" ? "err" : ""}`}>{out.slice(0, 220)}</p>}
        {(s.note || (s.then && s.then.length > 0)) && (
          <details className="sk-then"><summary>Details</summary>
            {s.note && <p className="sk-detail">{s.note}</p>}
            {s.then && s.then.length > 0 && <ul>{s.then.map((r) => <li key={r.if}><span>{r.if}</span><b>→ {r.next}</b></li>)}</ul>}
          </details>
        )}
      </SketchBox>
      {!last && <SketchArrow seed={`${s.id}:a`} dashed={st === "skipped"} />}
    </li>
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
