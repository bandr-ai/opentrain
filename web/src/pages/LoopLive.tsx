import { useEffect, useRef, useState } from "react";
import { useApp } from "../App";
import { money, tokens } from "../ui";

// A strip on top of the chat says what it has used so far: model tokens, and what its work has spent (GPU time and
// API calls by jobs; never the agent's own model). Spend is shown, never capped.

function Meter({ label, fraction }: { label: string; fraction: number | null }) {
  if (fraction == null) return null;
  const value = Math.max(0, Math.min(fraction, 1));
  const filled = Math.round(value * 20);
  return (
    <div className={value >= 0.8 ? "usage-segments hot" : "usage-segments"} role="meter"
      aria-label={label} aria-valuenow={Math.round(value * 100)} aria-valuemin={0} aria-valuemax={100}>
      {Array.from({ length: 20 }, (_, i) => <i key={i} className={i < filled ? "filled" : ""} />)}
    </div>
  );
}

/** A small ring: how full something is. */
function Ring({ fraction }: { fraction: number }) {
  const r = 6, c = 2 * Math.PI * r, v = Math.max(0, Math.min(fraction, 1));
  return (
    <svg className="usage-ring" viewBox="0 0 16 16" width="14" height="14" aria-hidden>
      <circle cx="8" cy="8" r={r} />
      <circle cx="8" cy="8" r={r} className="on" strokeDasharray={`${v * c} ${c}`} transform="rotate(-90 8 8)" />
    </svg>
  );
}

/** This chat's spend (and context, once measured) as a small pill at the end of the tab row; a click opens the
 *  detail. Near the context limit (80%) it turns amber, since running out should never hide behind a click. */
export function UsageStrip({ sid }: { sid: string }) {
  const { sessions, board } = useApp();
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const away = (e: MouseEvent) => { if (!box.current?.contains(e.target as Node)) setOpen(false); };
    const esc = (e: KeyboardEvent) => { if (e.key === "Escape") setOpen(false); };
    document.addEventListener("mousedown", away);
    document.addEventListener("keydown", esc);
    return () => { document.removeEventListener("mousedown", away); document.removeEventListener("keydown", esc); };
  }, [open]);
  const ctx = sessions.find((x) => x.id === sid)?.context;
  const b = board?.spend;
  const used = ctx && ctx.used > 0 ? ctx.used : null;
  const full = used && ctx?.window ? used / ctx.window : null;
  const hot = full != null && full >= 0.8;
  const ctxText = full == null ? (used ? tokens(used) : "—") : full < 0.01 ? "<1%" : `${Math.round(full * 100)}%`;
  const recorded = b?.unmetered_usd ? "recorded" : "spent";
  const forecast = b?.remaining_usd ? `about ${money(b.remaining_usd)} more to finish${b.unmetered_usd ? " metered work" : ""}` : "";
  const spentText = b ? [`${money(b.spent_usd)} ${recorded}`, forecast].filter(Boolean).join(" · ") : "";
  const parts = b ? [`${money(b.spent_gpu_usd)} GPU`, `${money(b.spent_api_usd)} model APIs`, forecast,
    b.unmetered_usd ? `${money(b.unmetered_usd)} reserved without a live cost reading` : ""].filter(Boolean).join(" · ") : "";
  if (!b && full == null) return null;
  return (
    <div className="usage-wrap" ref={box}>
      <button type="button" className={`usage-pill${hot ? " hot" : ""}`} aria-expanded={open} onClick={() => setOpen(!open)}
        title="This chat's spend and context: click for the detail">
        {b && <span>{spentText}</span>}
        {full != null && <>{b && <span className="usage-sep" aria-hidden>·</span>}<Ring fraction={full} /><span>{ctxText}</span></>}
      </button>
      {open && (
        <div className="usage-pop chat-usage" role="group" aria-label="Context and spend">
          <div className="usage-c">
            <div title="GPU time for training, serving and scoring, and the API calls it makes. The agent's own model is not counted here. Never capped: only you stop paid work.">
              This chat: <b>{b ? money(b.spent_usd) : "—"}</b> {recorded} so far</div>
            <span>{b ? parts : "Unavailable"}</span>
          </div>
          <div className="usage-c">
            <div>Context <b>{ctxText}</b></div>
            <Meter label="Context used" fraction={full} />
            <span>{used ? (ctx?.window ? `${tokens(used)} / ${tokens(ctx.window)} tokens` : "tokens used") : "Not measured yet"}</span>
          </div>
        </div>
      )}
    </div>
  );
}
