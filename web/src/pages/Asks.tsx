import { useState } from "react";
import { api, Permission, Proposal, Question } from "../api";
import { money, toastError, useNow } from "../ui";

// What the agent waits on you for: a proposed next step, a permission, a question.

// ------------------------------------------------------------------ the next step

export function ProposalCard({ p, onDone, compact }: { p: Proposal; onDone?: () => void; compact?: boolean }) {
  const [busy, setBusy] = useState(false);
  const [changing, setChanging] = useState(false);
  const [text, setText] = useState("");
  const reply = async (reply: "approve" | "change" | "skip", message?: string) => {
    setBusy(true);
    try {
      await api.post(`/api/session/${p.session_id}/proposal/${p.id}/reply`, { reply, ...(message ? { message } : {}) });
      onDone?.();
    } catch (e) {
      toastError(e);
    } finally {
      setBusy(false);
    }
  };
  const cost = p.cost_usd ? `~${money(p.cost_usd)}` : "free";
  return (
    <div className={`next ${compact ? "compact" : ""}`}>
      <div className="next-k">next step{p.stage ? ` · ${p.stage}` : ""}</div>
      <div className="next-t">{p.title}</div>
      {p.why && <div className="next-why">{p.why}</div>}
      <div className="next-meta">
        <span>{cost}</span>
        {p.minutes ? <span>~{p.minutes < 1 ? "<1" : Math.round(p.minutes)} min</span> : null}
        {p.needs.map((n) => <span key={n} className="need">{NEEDS[n] || n}</span>)}
      </div>
      {changing ? (
        <div className="next-change">
          <input className="input" autoFocus placeholder="what should be different?" value={text}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => { if (e.key === "Enter" && text.trim() && !busy) reply("change", text.trim()); if (e.key === "Escape") setChanging(false); }} />
          <button className="btn sm primary" disabled={!text.trim() || busy} onClick={() => reply("change", text.trim())}>send</button>
        </div>
      ) : (
        <div className="next-btns">
          <button className="btn primary" disabled={busy} onClick={() => reply("approve")}>Approve{p.cost_usd ? ` (${cost})` : ""}</button>
          <button className="btn" disabled={busy} onClick={() => setChanging(true)}>Change</button>
          <button className="btn ghost" disabled={busy} onClick={() => reply("skip")}>Skip</button>
        </div>
      )}
    </div>
  );
}

const NEEDS: Record<string, string> = {
  spend: "spends", upload: "uploads data", "job.start": "starts training", promote: "changes what's live",
  serve: "serves a model", webfetch: "fetches from the web",
};

function describe(p: Permission) {
  const r = p.resources.join(", ");
  const md = p.metadata || {};
  switch (p.action) {
    case "spend": return <>spend <b>{r}</b>{md.chat_spend_usd != null && <> (this chat has spent {money(md.chat_spend_usd)})</>}</>;
    case "upload": return <>upload <b>{md.what || "data"}</b> to <b>{r}</b></>;
    case "job.start": return <>start training on <b>{r}</b>{md.base_model && <> with {md.base_model}</>}</>;
    case "shell": return <>run <code>{md.command || r}</code></>;
    case "edit": case "write": return <>{p.action} <code>{r}</code></>;
    case "promote": return <>make <b>{r}</b> the live model</>;
    case "serve": return <>serve <b>{r}</b></>;
    case "webfetch": return <>fetch <b>{r}</b></>;
    default: return <>{p.action} <b>{r}</b></>;
  }
}

export function PermissionAsk({ p, onDone }: { p: Permission; onDone: () => void }) {
  const [busy, setBusy] = useState(false);
  const reply = async (r: "once" | "always" | "reject") => {
    setBusy(true);
    try {
      await api.post(`/api/session/${p.session_id}/permission/${p.id}/reply`, { reply: r });
    } catch (e) {
      toastError(e);
    } finally {
      setBusy(false); // a failed reply leaves the buttons usable to try again
    }
    onDone();
  };
  return (
    <div className="ask">
      <h3>Wants to {describe(p)}</h3>
      {p.metadata?.command && p.action === "shell" && p.metadata.description && <div className="what muted">{p.metadata.description}</div>}
      {p.metadata?.why && <div className="what muted">{p.metadata.why}</div>}
      <div className="row">
        <button className="btn primary sm" disabled={busy} onClick={() => reply("once")}>Allow</button>
        {p.action !== "spend" && <button className="btn sm" disabled={busy} onClick={() => reply("always")}>Always</button>}
        <button className="btn sm ghost" disabled={busy} onClick={() => reply("reject")}>Reject</button>
      </div>
    </div>
  );
}

/** Seconds left until the agent goes on without an answer, ticking. */
function useCountdown(deadline?: number) {
  const now = useNow(!!deadline);
  return deadline ? Math.max(0, Math.round(deadline - now)) : null;
}

const mmss = (s: number) => `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;

// A question the agent cannot answer itself. One click answers a single-choice question; the recommended
// option is marked, and if nobody picks in time the agent goes on with it, so nothing waits on you for long.
export function QuestionAsk({ q, onDone }: { q: Question; onDone: () => void }) {
  if (q.questions[0]?.secret) return <KeyAsk q={q} onDone={onDone} />;
  return <ChoiceAsk q={q} onDone={onDone} />;
}

/** The agent needs a key: a password field, saved straight to the key store (never shown in the chat). */
function KeyAsk({ q, onDone }: { q: Question; onDone: () => void }) {
  const s = q.questions[0].secret!;
  const [key, setKey] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const save = async () => {
    setBusy(true);
    setErr(null);
    try {
      await api.post(`/api/session/${q.session_id}/question/${q.id}/key`, { key });
      setKey("");
      onDone();
    } catch (e) { setErr(e instanceof Error ? e.message : String(e)); } finally { setBusy(false); }
  };
  const skip = async () => {
    setBusy(true);
    try { await api.post(`/api/session/${q.session_id}/question/${q.id}/reply`, { reject: true }); } catch (e) { toastError(e); }
    finally { setBusy(false); onDone(); }
  };
  return (
    <form className="ask key-ask" onSubmit={(e) => { e.preventDefault(); if (key.trim() && !busy) save(); }} aria-label="The agent needs a key">
      <h3>{q.questions[0].question}</h3>
      {s.why && <p className="small muted">{s.why}</p>}
      <div className="row">
        <input className="input mono" type="password" autoFocus autoComplete="off" spellCheck={false} placeholder="paste the key"
          value={key} onChange={(e) => setKey(e.target.value)} aria-label="API key" />
        <button className="btn primary sm" type="submit" disabled={!key.trim() || busy}>{busy ? "Saving…" : "Save key"}</button>
      </div>
      {err && <p className="small err">{err}</p>}
      <p className="small faint">
        Stored on this machine only; the agent never sees it.{s.url && <> <a href={s.url} target="_blank" rel="noreferrer">Get a key</a>.</>}
        {" "}<button type="button" className="link-ish small" onClick={skip} disabled={busy}>Not now</button>
      </p>
    </form>
  );
}

function ChoiceAsk({ q, onDone }: { q: Question; onDone: () => void }) {
  const [answers, setAnswers] = useState<string[][]>(q.questions.map(() => []));
  const [other, setOther] = useState<string[]>(q.questions.map(() => ""));
  const [typing, setTyping] = useState<boolean[]>(q.questions.map(() => false));
  const [busy, setBusy] = useState(false);
  const left = useCountdown(q.time?.deadline);
  const single = q.questions.length === 1 && !q.questions[0].multiple;
  const submit = async (final: string[][] | null) => {
    setBusy(true);
    try {
      await api.post(`/api/session/${q.session_id}/question/${q.id}/reply`, final === null ? { reject: true } : { answers: final });
    } catch (e) {
      toastError(e);
    } finally {
      setBusy(false);
    }
    onDone();
  };
  const collect = () => answers.map((a, i) => (other[i].trim() ? [...a, other[i].trim()] : a));
  const answered = answers.filter((a, i) => a.length || other[i].trim()).length;
  const ready = answered === q.questions.length;
  const rec = q.questions.map((qq) => qq.recommended || qq.options[0]);
  return (
    <div className="ask questionnaire" role="group" aria-label="The agent needs an answer">
      <div className="question-head">
        <strong>{single ? "Choose an answer" : "Your answers"}</strong>
        {!single && <span role="status">{answered} of {q.questions.length} answered</span>}
        {left !== null && <span className="ask-left">Using recommendations {left > 0 ? `in ${mmss(left)}` : "now"}</span>}
      </div>
      {q.questions.map((qq, i) => (
        <fieldset key={i} disabled={busy}>
          <legend>
            {q.questions.length > 1 && <span className="question-number">{i + 1}</span>}
            {qq.question}
          </legend>
          {qq.multiple && <div className="question-hint">Select all that apply</div>}
          {qq.options.map((o) => {
            const on = answers[i].includes(o);
            return (
              <button key={o} className="answer-option" aria-pressed={single ? undefined : on}
                onClick={() => {
                  if (single) { submit([[o]]); return; }
                  if (!qq.multiple && typing[i]) {
                    setOther((a) => a.map((x, j) => j === i ? "" : x));
                    setTyping((a) => a.map((x, j) => j === i ? false : x));
                  }
                  setAnswers((a) => a.map((x, j) => (j !== i ? x : qq.multiple ? (on ? x.filter((y) => y !== o) : [...x, o]) : [o])));
                }}>
                <span aria-hidden="true" className={qq.multiple ? "answer-box" : "answer-circle"} />
                <span className="answer-label">{o}</span>
                {o === rec[i] && <span className="rec-tag">Recommended</span>}
              </button>
            );
          })}
          {!typing[i] ? (
            <button className="answer-other" onClick={() => setTyping((t) => t.map((x, j) => j === i || x))}>
              <span aria-hidden="true">+</span> Something else
            </button>
          ) : (
            <input className="input" autoFocus aria-label={`Custom answer for ${qq.question}`} placeholder="Write your own answer" value={other[i]}
              onChange={(e) => {
                const value = e.target.value;
                if (!qq.multiple && value.trim()) setAnswers((a) => a.map((x, j) => j === i ? [] : x));
                setOther((a) => a.map((x, j) => j === i ? value : x));
              }}
              onKeyDown={(e) => { if (e.key === "Enter" && !e.nativeEvent.isComposing && ready && !busy) submit(collect()); }} />
          )}
        </fieldset>
      ))}
      <div className="question-actions">
        {rec.every(Boolean) && <button className="btn ghost sm" disabled={busy} onClick={() => submit(rec.map((r) => [r]))}>Use recommendations</button>}
        <button className="btn ghost sm" disabled={busy} onClick={() => submit(null)}>Let the agent decide</button>
        {(!single || typing.some(Boolean)) && <button className="btn primary sm" disabled={!ready || busy} onClick={() => submit(collect())}>Submit {q.questions.length > 1 ? "answers" : "answer"}</button>}
      </div>
    </div>
  );
}
