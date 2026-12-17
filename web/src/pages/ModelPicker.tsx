import { Fragment, useEffect, useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent as ReactKey } from "react";
import { createPortal } from "react-dom";
import type { ModelRow } from "../api";
import { store, stored } from "../App";
import { type Logo, maker, modelLogo, providerLogo } from "./providerLogos";

// The model menu: a rail of where models run (Favourites, Claude Code, Codex, Cursor…) and that place's models,
// each with its maker's logo and its full name; search runs across all of them.

type ModelChoice = { value: string; label: string; provider?: string; context?: number; inp?: number; out?: number };
export type ModelGroup = { id: string; label: string; options: ModelChoice[] };

const ORDER = ["claude-code", "codex", "cursor", "anthropic", "openai", "fireworks", "openrouter", "together", "groq", "ollama", "lmstudio", "vllm"];
const SHORT: Record<string, string> = {
  "claude-code": "Claude Code", codex: "Codex", cursor: "Cursor", anthropic: "Anthropic", openai: "OpenAI",
  fireworks: "Fireworks", openrouter: "OpenRouter", together: "Together", groq: "Groq",
  ollama: "Ollama", lmstudio: "LM Studio", vllm: "vLLM",
};

function providerLabel(id: string, name: string) {
  return SHORT[id] || name.replace(/ \(.*\)$/, "");
}

/** The version in a model name, for picking the newest of a family: "Claude Opus 5.5" -> [5, 5]. */
function version(name: string): number[] {
  const m = name.match(/(\d+(?:\.\d+)*)\s*$/);
  return m ? m[1].split(".").map(Number) : [];
}
function newer(a: number[], b: number[]) {
  for (let i = 0; i < Math.max(a.length, b.length); i++) if ((a[i] || 0) !== (b[i] || 0)) return (a[i] || 0) > (b[i] || 0);
  return false;
}

/** A model's full name, as its maker calls it: "Codex · GPT-6.3-Astra (your login)" -> "GPT-6.3-Astra".
 *  Claude Code's aliases ("opus") name the newest model of that family: "Claude Opus 5.5". */
function prettyName(m: ModelRow, all: ModelRow[]): string {
  if (m.ref.endsWith("/default")) return "Default";
  if (m.provider === "claude-code") {
    const family = m.ref.split("/")[1];
    let best: ModelRow | undefined;
    for (const x of all)
      if (x.provider === "anthropic" && x.name.toLowerCase().includes(family) && (!best || newer(version(x.name), version(best.name)))) best = x;
    if (best) return best.name;
    return `Claude ${family.charAt(0).toUpperCase()}${family.slice(1)}`;
  }
  return m.name.replace(/[\u200b-\u200d\ufeff]/g, "").replace(/\s*\((?:your|NO ZDR)[^)]*\)/gi, "")
    .replace(/^[^·]*·\s*/, "").trim() || m.name;
}

function modelGroups(models: ModelRow[], keep: string[], extra: ModelGroup[] = []): ModelGroup[] {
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
    options: by.get(id)!.map((m) => ({ value: m.ref, label: prettyName(m, models), provider: m.provider, context: m.context, inp: m.input_price, out: m.output_price })),
  }));
  return [...extra.filter((g) => g.options.length), ...fromModels];
}

type Row = ModelChoice & { who: string };

// ------------------------------------------------------------------ favourites

const FAV_KEY = "opentrain.favouriteModels";
const favListeners = new Set<() => void>();
function readFavs(): string[] {
  try { const v = JSON.parse(stored(FAV_KEY) || "[]"); return Array.isArray(v) ? v.filter((x) => typeof x === "string") : []; }
  catch { return []; }
}
/** The models starred in the picker, remembered in this browser. */
export function useFavourites(): [string[], (ref: string) => void] {
  const [favs, setFavs] = useState(readFavs);
  useEffect(() => {
    const on = () => setFavs(readFavs());
    favListeners.add(on);
    return () => { favListeners.delete(on); };
  }, []);
  const toggle = (ref: string) => {
    const cur = readFavs();
    const next = cur.includes(ref) ? cur.filter((r) => r !== ref) : [...cur, ref];
    store(FAV_KEY, next.length ? JSON.stringify(next) : null);
    favListeners.forEach((f) => f());
  };
  return [favs, toggle];
}

/** "Default" is whatever a CLI picks on its own, which tells nobody anything; a chat runs on a named model.
 *  For an empty or "…/default" choice: the first connected favourite, else the first named model of that provider. */
export function concreteModel(ref: string, models: ModelRow[], favs: string[]): string {
  if (ref && !ref.endsWith("/default")) return ref;
  const named = models.filter((m) => m.connected && !m.ref.endsWith("/default"));
  const fav = favs.find((f) => named.some((m) => m.ref === f));
  if (fav) return fav;
  const provider = ref ? ref.split("/")[0] : "";
  return (named.find((m) => m.provider === provider) || named[0])?.ref || ref;
}

/** A logo, or the first letter where there is none. */
function Mark({ logo, letter, className = "mp-icon" }: { logo?: Logo; letter: string; className?: string }) {
  if (logo)
    return <svg className={className} viewBox={logo.vb} aria-hidden="true" fill={logo.mono ? "currentColor" : undefined}
      dangerouslySetInnerHTML={{ __html: logo.svg }} />;
  return <span className={`${className} mp-icon-letter`} aria-hidden="true">{letter.charAt(0).toUpperCase()}</span>;
}

const StarIcon = ({ on }: { on: boolean }) => (
  <svg viewBox="0 0 24 24" aria-hidden="true" className="mp-star-svg">
    <path d="M12 3.2l2.6 5.5 6 .8-4.4 4.2 1.1 6-5.3-2.9-5.3 2.9 1.1-6L3.4 9.5l6-.8z"
      fill={on ? "currentColor" : "none"} stroke="currentColor" strokeWidth="1.6" strokeLinejoin="round" />
  </svg>
);
const Check = () => (
  <svg viewBox="0 0 16 16" aria-hidden="true" className="mp-check"><path d="M3.5 8.5l3 3 6-7" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" /></svg>
);
const Chevron = () => (
  <svg viewBox="0 0 16 16" aria-hidden="true" className="mp-caret"><path d="M4.5 6.5L8 10l3.5-3.5" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" /></svg>
);
const SearchIcon = () => (
  <svg viewBox="0 0 16 16" aria-hidden="true" className="mp-search-icon"><circle cx="7" cy="7" r="4.5" fill="none" stroke="currentColor" strokeWidth="1.5" /><path d="M10.5 10.5L14 14" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" /></svg>
);

export function ModelPicker({ value, onChange, models, fallback = "", extra, variant = "field", customLabel, title, className, named }: {
  value: string; onChange: (ref: string) => void; models: ModelRow[];
  /** The ref shown, and marked, while value is empty. */
  fallback?: string; extra?: ModelGroup[];
  variant?: "quiet" | "field";
  /** A last row, for a model that is not in the list. Its value is "__custom". */
  customLabel?: string; title?: string; className?: string;
  /** Named models only: no "…/default" rows, and a Favourites tab with a star on every row. */
  named?: boolean;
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
  const [favs, toggleFav] = useFavourites();
  const groups = useMemo(() => {
    const all = modelGroups(models, [value, fallback].filter(Boolean), extra);
    if (!named) return all;
    const plain = all.map((g) => ({ ...g, options: g.options.filter((o) => !o.value.endsWith("/default")) })).filter((g) => g.options.length);
    const opts = plain.flatMap((g) => g.options);
    const fav = favs.map((f) => opts.find((o) => o.value === f)).filter((o): o is ModelChoice => Boolean(o));
    return fav.length ? [{ id: "__fav", label: "★ Favourites", options: fav }, ...plain] : plain;
  }, [models, value, fallback, extra, named, favs]);

  const place = () => {
    const el = trigger.current;
    if (!el) return;
    const r = el.getBoundingClientRect();
    const width = Math.min(460, window.innerWidth - 16);
    // a trigger on the right half opens the menu toward the left, its right edge under the trigger's
    const start = r.left + r.width / 2 > window.innerWidth / 2 ? r.right - width : r.left;
    const left = Math.min(Math.max(8, start), window.innerWidth - width - 8);
    const below = window.innerHeight - r.bottom - 8;
    const above = r.top - 8;
    const up = below < 220 && above > below;
    const height = Math.max(200, Math.min(460, (up ? above : below) - 6));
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
  const plainRows: Row[] = q
    ? groups.filter((g) => g.id !== "__fav").flatMap((g) => g.options.filter((o) => `${o.label} ${o.value} ${g.label}`.toLowerCase().includes(q)).map((o) => ({ ...o, who: g.label })))
    : (group?.options || []).map((o) => ({ ...o, who: group?.id === "__fav" ? groups.find((g) => g.id !== "__fav" && g.options.some((x) => x.value === o.value))?.label || "" : "" }));
  // one place serving several makers' models (Cursor: Claude, GPT, Grok…) is split into a section per maker,
  // in the order the makers first appear; the rows are sorted the same way, so the arrow keys follow the sections
  const makerOf = (o: Row) => maker(o.label)?.label || "Other";
  const sectioned = !q && group?.id !== "__fav" && new Set(plainRows.map(makerOf)).size > 1;
  const rows: Row[] = sectioned ? (() => {
    const order: string[] = [];
    for (const r of plainRows) if (!order.includes(makerOf(r))) order.push(makerOf(r));
    return order.flatMap((m) => plainRows.filter((r) => makerOf(r) === m));
  })() : plainRows;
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

  const current = groups.filter((g) => g.id !== "__fav").flatMap((g) => g.options.map((o) => ({ ...o, who: g.label }))).find((o) => o.value === shown);
  const triggerName = value === "__custom" && customLabel ? customLabel : current?.label || (value || "Choose a model");
  const triggerWho = value === "__custom" ? "" : current?.who || "";
  const quiet = variant === "quiet";
  const shownProvider = models.find((m) => m.ref === shown)?.provider || "";
  const isFav = (ref: string) => favs.includes(ref);
  const chips = groups.length > 1 ? groups : [];

  return (
    <div ref={root} className={`mp ${quiet ? "mp-quiet" : "mp-field"}${className ? ` ${className}` : ""}`}>
      <button type="button" ref={trigger} className="mp-trigger" title={title || triggerName} aria-haspopup="dialog" aria-expanded={open}
        onClick={() => (open ? setOpen(false) : openMenu())}>
        <span className="mp-trigger-text">
          {quiet && shownProvider && <Mark logo={modelLogo(triggerName, shownProvider)} letter={triggerWho || triggerName} />}
          {!quiet && triggerWho && <span className="mp-who">{triggerWho}</span>}
          <span className="mp-name">{triggerName}</span>
        </span>
        {variant === "field" && !value && fallback && current && <span className="mp-default">default</span>}
        <Chevron />
      </button>
      {open && box && createPortal(
        <div ref={pop} className="mp-pop" role="dialog" aria-label="Models" style={{ left: box.left, top: box.top, bottom: box.bottom, width: box.width, maxHeight: box.height }}>
          {chips.length > 0 && (
            <div className="mp-rail" role="tablist" aria-label="Where the model runs">
              {chips.map((g) => {
                const on = !q && g.id === group?.id;
                const fav = g.id === "__fav";
                return (
                  <button type="button" key={g.id} role="tab" aria-selected={on} aria-label={fav ? "Favourites" : g.label}
                    title={fav ? "Favourites" : `${g.label} · ${g.options.length}`} className={`mp-prov${on ? " on" : ""}`} onClick={() => pickGroup(g.id)}>
                    {fav ? <span className="mp-rail-star"><StarIcon on /></span>
                      : <Mark logo={providerLogo(g.id)} letter={g.label} className="mp-rail-icon" />}
                  </button>
                );
              })}
            </div>
          )}
          <div className="mp-main">
            <label className="mp-searchbox">
              <SearchIcon />
              <input ref={search} className="mp-search" placeholder="Search models" value={query} aria-label="Search models"
                onChange={(e) => { setQuery(e.target.value); setHi(0); }} onKeyDown={onSearchKey} />
              {q && <button type="button" className="mp-clear" aria-label="Clear search" onClick={() => { setQuery(""); search.current?.focus(); }}>×</button>}
            </label>
            <div className="mp-list" role="listbox" aria-label={q ? "Matching models" : group?.label || "Models"}>
              {!sectioned && <div className="mp-sec">{q ? `${rows.length} ${rows.length === 1 ? "match" : "matches"}` : group?.id === "__fav" ? "Favourites" : group?.label}</div>}
              {rows.map((o, i) => {
                const sec = sectioned && (i === 0 || makerOf(rows[i - 1]) !== makerOf(o)) ? makerOf(o) : null;
                const on = o.value === shown;
                return (
                  <Fragment key={`${o.who}:${o.value}`}>
                    {sec && <div className="mp-sec">{sec}</div>}
                    <button type="button" role="option" aria-selected={on}
                      className={`mp-opt${on ? " on" : ""}${i === hiClamped ? " hi" : ""}`}
                      onMouseEnter={() => setHi(i)} onClick={() => choose(o.value)}>
                      <Mark logo={modelLogo(o.label, o.provider || "")} letter={o.label} />
                      <span className="mp-opt-name">{o.label}</span>
                      {o.who && <span className="mp-opt-who">{o.who}</span>}
                      <span className="mp-opt-end">
                        {named && <span role="button" tabIndex={-1} className={`mp-star${isFav(o.value) ? " on" : ""}`}
                          title={isFav(o.value) ? "Remove from favourites" : "Add to favourites"}
                          onClick={(e) => { e.stopPropagation(); toggleFav(o.value); }}><StarIcon on={isFav(o.value)} /></span>}
                        {on ? <Check /> : <span className="mp-check" />}
                      </span>
                    </button>
                  </Fragment>
                );
              })}
              {custom && (
                <button type="button" role="option" className={`mp-opt${value === "__custom" ? " on" : ""}${hiClamped === rows.length ? " hi" : ""}`}
                  onMouseEnter={() => setHi(rows.length)} onClick={() => choose("__custom")}>
                  <span className="mp-icon mp-icon-letter" aria-hidden="true">+</span>
                  <span className="mp-opt-name">{customLabel}</span>
                  <span className="mp-opt-end">{value === "__custom" ? <Check /> : <span className="mp-check" />}</span>
                </button>
              )}
              {!count && <p className="mp-empty">{groups.length ? <>Nothing matches “{query.trim()}”</> : "Connect a provider in Settings."}</p>}
            </div>
            <div className="mp-foot"><kbd>↑</kbd><kbd>↓</kbd> move <kbd>↵</kbd> pick {named && <><StarIcon on={false} /> favourite</>}<span className="grow" /><kbd>esc</kbd></div>
          </div>
        </div>,
        document.body,
      )}
    </div>
  );
}
