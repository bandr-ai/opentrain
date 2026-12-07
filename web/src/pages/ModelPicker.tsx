import { useEffect, useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent as ReactKey } from "react";
import { createPortal } from "react-dom";
import type { ModelRow } from "../api";

// The model menu: a provider rail and that provider's models. Same shape as a two-pane picker
// (click Claude, see Claude), drawn with OpenTrain's square paper and the orange mark.

export type ModelChoice = { value: string; label: string };
export type ModelGroup = { id: string; label: string; options: ModelChoice[] };

const ORDER = ["claude-code", "codex", "cursor", "anthropic", "openai", "fireworks", "openrouter", "together", "groq", "ollama", "lmstudio", "vllm"];
const SHORT: Record<string, string> = {
  "claude-code": "Claude", codex: "Codex", cursor: "Cursor", anthropic: "Anthropic", openai: "OpenAI",
  fireworks: "Fireworks", openrouter: "OpenRouter", together: "Together", groq: "Groq",
  ollama: "Ollama", lmstudio: "LM Studio", vllm: "vLLM",
};

function providerLabel(id: string, name: string) {
  return SHORT[id] || name.replace(/ \(.*\)$/, "");
}

/** Composer label: drop the "(your login…)" and don't repeat the provider. */
function shortModel(who: string, name: string) {
  let n = name.replace(/\s*\([^)]*\)/g, "").trim();
  if (who) n = n.replace(new RegExp("^" + who.replace(/[.*+?^${}()|[\]\\]/g, "\\$&") + "\\s*", "i"), "");
  return n.replace(/^Code\s*(?:·|-)?\s*/i, "").replace(/^[·-]\s*/, "").trim();
}

export function modelGroups(models: ModelRow[], keep: string[], extra: ModelGroup[] = []): ModelGroup[] {
  const shown = models.filter((m) => m.connected || keep.includes(m.ref));
  const by = new Map<string, ModelRow[]>();
  for (const m of shown) {
    const list = by.get(m.provider) || [];
    list.push(m);
    by.set(m.provider, list);
  }
  const ids = [...by.keys()].sort((a, b) => {
    const ia = ORDER.indexOf(a);
    const ib = ORDER.indexOf(b);
    if (ia === -1 && ib === -1) return providerLabel(a, by.get(a)![0].provider_name).localeCompare(providerLabel(b, by.get(b)![0].provider_name));
    if (ia === -1) return 1;
    if (ib === -1) return -1;
    return ia - ib;
  });
  const fromModels = ids.map((id) => ({
    id,
    label: providerLabel(id, by.get(id)![0].provider_name),
    options: by.get(id)!.map((m) => ({ value: m.ref, label: m.name })),
  }));
  return [...extra.filter((g) => g.options.length), ...fromModels];
}

type Row = ModelChoice & { who: string };

export function ModelPicker({ value, onChange, models, fallback = "", extra, variant = "field", customLabel, title, className }: {
  value: string; onChange: (ref: string) => void; models: ModelRow[];
  /** The ref shown, and marked, while value is empty. */
  fallback?: string; extra?: ModelGroup[];
  variant?: "quiet" | "field";
  /** A last row, for a model that is not in the list. Its value is "__custom". */
  customLabel?: string; title?: string; className?: string;
}) {
  const root = useRef<HTMLDivElement>(null);
  const pop = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const search = useRef<HTMLInputElement>(null);
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [active, setActive] = useState("");
  const [hi, setHi] = useState(0);
  // Opening upward pins the bottom edge to the trigger: the menu is fit-content, often shorter than its max height.
  const [box, setBox] = useState<{ left: number; top?: number; bottom?: number; width: number; height: number } | null>(null);
  const shown = value || fallback;
  const groups = useMemo(() => modelGroups(models, [value, fallback].filter(Boolean), extra), [models, value, fallback, extra]);

  const place = () => {
    const el = trigger.current;
    if (!el) return;
    const r = el.getBoundingClientRect();
    const width = Math.min(440, window.innerWidth - 16);
    const left = Math.min(Math.max(8, r.left), window.innerWidth - width - 8);
    const below = window.innerHeight - r.bottom - 8;
    const above = r.top - 8;
    const up = below < 220 && above > below;
    const height = Math.max(160, Math.min(340, (up ? above : below) - 6));
    if (up) setBox({ left, bottom: Math.max(8, window.innerHeight - r.top + 6), width, height });
    else setBox({ left, top: Math.max(8, Math.min(r.bottom + 6, window.innerHeight - height - 8)), width, height });
  };

  useLayoutEffect(() => {
    if (!open) return;
    place();
    const on = () => place();
    window.addEventListener("resize", on);
    window.addEventListener("scroll", on, true);
    return () => { window.removeEventListener("resize", on); window.removeEventListener("scroll", on, true); };
  }, [open]);

  useEffect(() => {
    if (!open) return;
    // The menu is positioned after the first layout, so the search field exists on the next frame.
    const frame = requestAnimationFrame(() => search.current?.focus());
    const onDoc = (e: MouseEvent) => {
      const t = e.target as Node;
      if (!root.current?.contains(t) && !pop.current?.contains(t)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") { setOpen(false); trigger.current?.focus(); } };
    document.addEventListener("mousedown", onDoc);
    document.addEventListener("keydown", onKey);
    return () => {
      cancelAnimationFrame(frame);
      document.removeEventListener("mousedown", onDoc);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  const q = query.trim().toLowerCase();
  const group = groups.find((g) => g.id === active) || groups[0];
  const rows: Row[] = q
    ? groups.flatMap((g) => g.options.filter((o) => `${o.label} ${o.value}`.toLowerCase().includes(q)).map((o) => ({ ...o, who: g.label })))
    : (group?.options || []).map((o) => ({ ...o, who: "" }));
  const custom = Boolean(customLabel) && !q;
  const count = rows.length + (custom ? 1 : 0);
  const hiClamped = count ? Math.min(hi, count - 1) : 0;

  const pickGroup = (id: string) => { setActive(id); setQuery(""); setHi(0); search.current?.focus(); };
  const choose = (ref: string) => { onChange(ref); setOpen(false); trigger.current?.focus(); };
  const openMenu = () => {
    const g = groups.find((x) => x.options.some((o) => o.value === shown)) || groups[0];
    setActive(g?.id || "");
    setQuery("");
    const idx = g?.options.findIndex((o) => o.value === shown) ?? 0;
    setHi(Math.max(0, idx));
    setOpen(true);
  };

  const onSearchKey = (e: ReactKey<HTMLInputElement>) => {
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      if (!count) return;
      setHi((h) => {
        const cur = Math.min(h, count - 1);
        return e.key === "ArrowDown" ? (cur + 1) % count : (cur - 1 + count) % count;
      });
      return;
    }
    if ((e.key === "ArrowLeft" || e.key === "ArrowRight") && groups.length > 1 && (e.key === "ArrowLeft" ? e.currentTarget.selectionStart === 0 : !q)) {
      e.preventDefault();
      const i = Math.max(0, groups.findIndex((g) => g.id === (group?.id || "")));
      const dir = e.key === "ArrowRight" ? 1 : -1;
      pickGroup(groups[(i + dir + groups.length) % groups.length].id);
      return;
    }
    if (e.key === "Enter" && count) {
      e.preventDefault();
      if (custom && hiClamped === rows.length) choose("__custom");
      else if (rows[hiClamped]) choose(rows[hiClamped].value);
    }
  };

  const placed = Boolean(box);
  useEffect(() => {
    if (!open || !placed) return;
    pop.current?.querySelector(".mp-opt.hi")?.scrollIntoView({ block: "nearest" });
  }, [open, placed, hiClamped, q, active]);

  const current = groups.flatMap((g) => g.options.map((o) => ({ ...o, who: g.label }))).find((o) => o.value === shown);
  const triggerName = value === "__custom" && customLabel ? customLabel : current?.label || (value || "Choose a model");
  const triggerWho = value === "__custom" ? "" : current?.who || "";
  const quiet = variant === "quiet";
  const shownName = quiet ? (shortModel(triggerWho, triggerName) || triggerWho || triggerName) : triggerName;
  const shownWho = quiet && shownName.toLowerCase() === triggerWho.toLowerCase() ? "" : triggerWho;

  return (
    <div ref={root} className={`mp ${quiet ? "mp-quiet" : "mp-field"}${className ? ` ${className}` : ""}`}>
      <button type="button" ref={trigger} className="mp-trigger" title={title || triggerName} aria-haspopup="dialog" aria-expanded={open}
        onClick={() => (open ? setOpen(false) : openMenu())}>
        <span className="mp-trigger-text">
          {shownWho && <span className="mp-who">{shownWho}</span>}
          <span className="mp-name">{shownName}</span>
        </span>
        {variant === "field" && !value && fallback && current && <span className="mp-default">default</span>}
        <span className="mp-caret" aria-hidden="true">▾</span>
      </button>
      {open && box && createPortal(
        <div ref={pop} className="mp-pop" role="dialog" aria-label="Models" style={{ left: box.left, top: box.top, bottom: box.bottom, width: box.width, maxHeight: box.height }}>
          {groups.length > 0 && (
            <div className="mp-rail" role="tablist" aria-label="Providers">
              {groups.map((g) => (
                <button type="button" key={g.id} role="tab" aria-selected={g.id === group?.id} className={`mp-prov${g.id === group?.id ? " on" : ""}`}
                  onClick={() => pickGroup(g.id)}>{g.label}</button>
              ))}
            </div>
          )}
          <div className="mp-main">
            <input ref={search} className="mp-search" placeholder="Search models" value={query} aria-label="Search models"
              onChange={(e) => { setQuery(e.target.value); setHi(0); }} onKeyDown={onSearchKey} />
            <div className="mp-list" role="listbox" aria-label={q ? "Matching models" : group?.label || "Models"}>
              {rows.map((o, i) => (
                <button type="button" key={`${o.who}:${o.value}`} role="option" aria-selected={o.value === shown}
                  className={`mp-opt${o.value === shown ? " on" : ""}${i === hiClamped ? " hi" : ""}`}
                  onMouseEnter={() => setHi(i)} onClick={() => choose(o.value)}>
                  <span className="mp-mark" aria-hidden="true" />
                  <span className="mp-opt-name">{o.label}</span>
                  {o.who && <span className="mp-opt-who">{o.who}</span>}
                </button>
              ))}
              {custom && (
                <button type="button" role="option" className={`mp-opt${value === "__custom" ? " on" : ""}${hiClamped === rows.length ? " hi" : ""}`}
                  onMouseEnter={() => setHi(rows.length)} onClick={() => choose("__custom")}>
                  <span className="mp-mark" aria-hidden="true" />
                  <span className="mp-opt-name">{customLabel}</span>
                </button>
              )}
              {!count && <p className="mp-empty">{groups.length ? "No models" : "Connect a provider in Settings."}</p>}
            </div>
          </div>
        </div>,
        document.body,
      )}
    </div>
  );
}
