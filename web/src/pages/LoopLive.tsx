import { useEffect, useRef, useState } from "react";
import { useApp } from "../App";
import { money } from "../ui";

// A strip on top of the chat says what it has used so far: model tokens, and GPU dollars against the optional
// GPU budget.

function k(n: number) {
  const short = (x: number, d: number) => x.toFixed(d).replace(/\.0$/, "");
  return n >= 1e6 ? `${short(n / 1e6, n >= 1e7 ? 0 : 1)}M` : n >= 1e3 ? `${short(n / 1e3, n >= 1e4 ? 0 : 1)}K` : `${n}`;
}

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

/** Budget (and context, once measured) as a small pill at the end of the tab row; a click opens the detail.
 *  Near a limit (80%) it turns amber, since running out should never hide behind a click. */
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
  const b = board?.budget;
  const used = ctx && ctx.used > 0 ? ctx.used : null;
  const full = used && ctx?.window ? used / ctx.window : null;
  const reserved = b?.reserved_usd ?? 0;
  const capped = b != null && b.limit_usd != null && b.limit_usd > 0;
  const committed = capped ? (b.spent_usd + reserved) / (b.limit_usd as number) : null;
  const api = b?.api_usd ? ` · ${money(b.api_usd)} model APIs` : "";
  const hot = (full != null && full >= 0.8) || (committed != null && committed >= 0.8);
  const ctxText = full == null ? (used ? k(used) : "—") : full < 0.01 ? "<1%" : `${Math.round(full * 100)}%`;
  const gpuText = b ? (capped ? `${money(b.remaining_usd ?? 0)} left` : `${money(b.spent_usd + reserved)} GPU`) : "";
  if (!b && full == null) return null;
  return (
    <div className="usage-wrap" ref={box}>
      <button type="button" className={`usage-pill${hot ? " hot" : ""}`} aria-expanded={open} onClick={() => setOpen(!open)}
        title="GPU spend and context: click for the detail">
        {committed != null && <Ring fraction={committed} />}
        {b && <span>{gpuText}</span>}
        {full != null && <><span className="usage-sep" aria-hidden>·</span><Ring fraction={full} /><span>{ctxText}</span></>}
      </button>
      {open && (
        <div className="usage-pop chat-usage" role="group" aria-label="Context and GPU spend">
          <div className="usage-c">
            <div title="GPU time for training, serving and scoring. The agent's own model is not counted here.">
              GPU spend <b>{b ? (capped ? `${money(b.remaining_usd ?? 0)} left` : money(b.spent_usd + reserved)) : "—"}</b></div>
            <Meter label="GPU budget committed" fraction={committed} />
            <span>{b ? `${money(b.spent_usd)} spent${reserved ? ` · ${money(reserved)} reserved` : ""} · ${capped ? `${money(b.limit_usd as number)} cap` : "no cap set"}${api}` : "Unavailable"}</span>
          </div>
          <div className="usage-c">
            <div>Context <b>{ctxText}</b></div>
            <Meter label="Context used" fraction={full} />
            <span>{used ? (ctx?.window ? `${k(used)} / ${k(ctx.window)} tokens` : "tokens used") : "Not measured yet"}</span>
          </div>
        </div>
      )}
    </div>
  );
}
