import { useEffect, useMemo, useRef, useState } from "react";
import { api, Plan, PlanStep, ServerEvent } from "../api";
import { useApp } from "../App";
import { dur, money, toast, toastError, useNow } from "../ui";
import { useResource } from "../useResource";

// The chat's plan, live: the recipe's steps in order, what each costs (estimated, or as billed), how far it got.
// Before approval each step can be dropped and one button runs the rest; after it, each step follows its job.

const STATE_LABEL: Record<string, string> = {
  planned: "planned", ready: "ready", skipped: "dropped", running: "running",
  succeeded: "execution completed", failed: "failed", cancelled: "cancelled",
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

  if (loading) return <section className="now-card plan"><p className="faint small">Loading the plan…</p></section>;
  if (!plan) {
    return (
      <section className="now-card plan plan-none">
        <h2>The plan</h2>
        <p className="faint small">No plan yet. Before anything paid or long runs, the agent sets its steps here for you to approve.</p>
      </section>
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
  return (
    <section className={`now-card plan ${pending ? "plan-pending" : ""}`} aria-label="The plan">
      <header className="plan-head">
        <h2>{pending && <span className="dot waiting" />}{pending ? "The plan: waiting for your go-ahead" : "The plan"}
          {plan.recipe && <span className="plan-recipe">{plan.recipe}</span>}</h2>
        <dl className="plan-totals">
          <div><dt>Estimated</dt><dd>{money(pending ? totals.keepUsd : plan.estimate_usd)}</dd></div>
          <div><dt>Known spend</dt><dd>{money(spent || plan.spent_usd)}{plan.steps.some((s) => s.job_id && !s.cost_source) && <span className="small muted"> · some costs unrecorded</span>}</dd></div>
          {spent > 0 && (
            <div className="plan-split small">
              {totals.billed > 0 && <span>{money(totals.billed)} billed by Modal</span>}
              {totals.billed > 0 && totals.estimated > 0 && <span> · </span>}
              {totals.estimated > 0 && <span>≈{money(totals.estimated)} estimated, not billed yet</span>}
            </div>
          )}
        </dl>
      </header>
      {plan.revision && <p className="small faint">Revision {plan.revision}{plan.approved ? " · approved" : " · awaiting approval"}</p>}
      {(plan.approvals?.length ?? 0) > 0 && <details><summary className="small muted">Approval history</summary>
        {plan.approvals!.map((a) => <div key={`${a.revision}:${a.at}`}><b>Revision {a.revision}</b> · {new Date(a.at * 1000).toLocaleString()}
          <p>{a.goal}</p><ul>{a.steps.map((s) => <li key={s.id}>{s.label}{s.skipped ? " · dropped" : ""}</li>)}</ul></div>)}
      </details>}
      {plan.goal && <p className="plan-goal">{plan.goal}</p>}
      {plan.change && <p className="small faint plan-change">Changed: {plan.change}</p>}

      <ol className="plan-steps">
        {plan.steps.map((s, i) => (
          <StepRow key={s.id} step={s} n={i + 1} now={now} pending={pending}
            kept={!dropped.has(s.id)} onToggle={() => toggle(s.id)} disabled={busy} />
        ))}
      </ol>

      {pending && (
        <div className="plan-go">
          <button className="btn primary" disabled={busy || totals.keep.length === 0} onClick={approve}>
            {busy ? "Approving…" : `Run the plan (about ${money(totals.keepUsd)})`}
          </button>
          <span className="faint small">
            {totals.keep.length === 0 ? "Keep at least one step." :
              dropped.size ? `${dropped.size} step${dropped.size > 1 ? "s" : ""} dropped. ` : "Untick a step to drop it. "}
            Nothing paid runs before this.
          </span>
        </div>
      )}
    </section>
  );
}

function StepRow({ step: s, n, now, pending, kept, onToggle, disabled }: {
  step: PlanStep; n: number; now: number; pending: boolean; kept: boolean; onToggle: () => void; disabled: boolean;
}) {
  const state = pending && !kept ? "skipped" : s.state;
  const running = ACTIVE.has(state);
  const finished = FINISHED.has(state);
  const elapsed = s.started ? (running ? now - s.started : s.ended ? s.ended - s.started : null) : null;
  return (
    <li className={`plan-step st-${state}`}>
      <span className="plan-n" aria-hidden="true">{n}</span>
      <div className="plan-body">
        <div className="plan-line">
          {pending ? (
            <label className="plan-pick">
              <input type="checkbox" checked={kept} onChange={onToggle} disabled={disabled}
                aria-label={`${kept ? "Drop" : "Keep"} ${s.label}`} />
              <b>{s.label}</b>
            </label>
          ) : <b>{s.label}</b>}
          <span className={`plan-chip st-${state}`}>{STATE_LABEL[state] || state}</span>
        </div>
        {s.note && <div className="small muted">{s.note}</div>}
        <div className="small faint plan-meta">
          <span>{costText(s, running, finished)}</span>
          {running && elapsed !== null && <span>{dur(elapsed)} so far</span>}
          {finished && elapsed !== null && <span>took {dur(elapsed)}</span>}
          {!s.started && s.minutes ? <span>about {s.minutes} min</span> : null}
          {s.job_id && <a href={`#/jobs/${encodeURIComponent(s.job_id)}`}>job log</a>}
        </div>
        {s.then && s.then.length > 0 && (
          <ul className="plan-then" aria-label="What the result decides">
            {s.then.map((r) => <li key={r.if}><span className="plan-if">If {r.if}</span><span className="plan-next">{r.next}</span></li>)}
          </ul>
        )}
        {finished && s.error && state !== "succeeded" && <div className="small err plan-out">{s.error.slice(0, 300)}</div>}
        {(finished || running) && s.result && !(s.error && state !== "succeeded") && <div className="small plan-out">{s.result}</div>}
      </div>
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
