import { CSSProperties, RefObject, useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";

// Citing the agent: select words it wrote, Cite, add a comment if you like, and the passage sits in your message
// as a chip where you put it. The agent gets a marker at that spot ([quote 1]) and, after your words, each passage
// with a little of the text around it and your comment.

export type Cite = { text: string; comment: string; before: string; after: string };

let citeTarget: ((c: Cite, send: boolean) => void) | null = null;
/** The chat box on screen takes citations here (one box at a time). */
export function setCiteTarget(fn: typeof citeTarget) { citeTarget = fn; }
/** Put a citation in the chat box at its cursor; `send` sends the message straight away. False with no box. */
export function citeInComposer(c: Cite, send = false): boolean {
  if (!citeTarget) return false;
  citeTarget(c, send);
  return true;
}

const OPEN = "<quoted_from_agent>", CLOSE = "</quoted_from_agent>";
const LEAD = "The person cited these passages from your earlier replies. [quote N] in their message marks where each "
  + "one belongs; a comment, when there is one, is theirs about that passage; before and after are the words around it.";

/** The message as sent: the person's words (with [quote N] markers), then the passages they cited. */
export function withCites(text: string, cites: Cite[]): string {
  if (!cites.length) return text;
  const list = cites.map((c, i) => ({ n: i + 1, text: c.text, ...(c.comment.trim() ? { comment: c.comment.trim() } : {}),
    before: c.before, after: c.after }));
  const block = `${OPEN}\n${LEAD}\n${JSON.stringify(list, null, 2)}\n${CLOSE}`;
  return text ? `${text}\n\n${block}` : block;
}

/** A sent message back into the person's words and the passages they cited (none when it cites nothing). */
export function splitCites(t: string): { words: string; cites: Cite[] } {
  const m = t.match(/\n*<quoted_from_agent>\n[^\n]*\n([\s\S]*?)\n<\/quoted_from_agent>/);
  if (!m || m.index === undefined) return { words: t, cites: [] };
  try {
    const list = JSON.parse(m[1]);
    if (!Array.isArray(list)) return { words: t, cites: [] };
    const cites = list.map((c) => ({ text: String(c.text ?? ""), comment: String(c.comment ?? ""),
      before: String(c.before ?? ""), after: String(c.after ?? "") }));
    return { words: (t.slice(0, m.index) + t.slice(m.index + m[0].length)).trim(), cites };
  } catch {
    return { words: t, cites: [] };
  }
}

/** Two closing quote marks: the mark of a citation. */
export function CiteGlyph({ size = 14 }: { size?: number }) {
  return (
    <svg className="cite-glyph" width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"
      strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M4 7h5v5c0 3-1.6 5-4.5 5.5" /><path d="M14 7h5v5c0 3-1.6 5-4.5 5.5" />
    </svg>
  );
}

const MAC = typeof navigator !== "undefined" && /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent);

/** The comment for a citation: Enter saves, ⌘/Ctrl+Enter sends, Escape cancels. */
export function CommentBox({ initial = "", onSave, onCancel, onSend, style }: {
  initial?: string; onSave: (comment: string) => void; onCancel: () => void; onSend?: (comment: string) => void;
  style?: CSSProperties;
}) {
  const [v, setV] = useState(initial);
  return (
    <div className="cite-box" role="dialog" aria-label="Comment on the citation" style={style}
      onMouseDown={(e) => e.stopPropagation()}>
      <textarea autoFocus value={v} rows={3} placeholder="Add an optional comment…" aria-label="Comment"
        onChange={(e) => setV(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Escape") { e.preventDefault(); onCancel(); return; }
          if (e.key !== "Enter" || e.nativeEvent.isComposing) return;
          if (e.metaKey || e.ctrlKey) { if (onSend) { e.preventDefault(); onSend(v); } return; }
          if (!e.shiftKey) { e.preventDefault(); onSave(v); }
        }} />
      <div className="cite-box-a">
        <button type="button" className="btn sm ghost" onClick={onCancel}>Cancel</button>
        <button type="button" className="btn sm primary" onClick={() => onSave(v)}>Save <kbd>↵</kbd></button>
        {onSend && <button type="button" className="btn sm" onClick={() => onSend(v)}>Send <kbd>{MAC ? "⌘" : "Ctrl"}↵</kbd></button>}
      </div>
    </div>
  );
}

/** A selection's words when all of it lies in the agent's messages inside `root`, with the words around it. */
function agentSelection(root: HTMLElement): { cite: Omit<Cite, "comment">; range: Range } | null {
  const sel = window.getSelection();
  if (!sel || sel.isCollapsed || !sel.rangeCount) return null;
  const text = sel.toString().replace(/\r/g, "").replace(/[ \t]+\n/g, "\n").replace(/\n{3,}/g, "\n\n").trim();
  if (!text) return null;
  const at = (n: Node | null) => {
    const el = n instanceof Element ? n : n?.parentElement;
    return el && root.contains(el) && !el.closest("textarea, input, button") ? el.closest(".msg-ai") : null;
  };
  const host = at(sel.anchorNode);
  if (!host || at(sel.focusNode) !== host) return null;
  const range = sel.getRangeAt(0);
  const flat = (s: string) => s.replace(/\s+/g, " ");
  const pre = document.createRange();
  pre.selectNodeContents(host);
  pre.setEnd(range.startContainer, range.startOffset);
  const post = document.createRange();
  post.selectNodeContents(host);
  post.setStart(range.endContainer, range.endOffset);
  return { cite: { text, before: flat(pre.toString()).slice(-60).trimStart(), after: flat(post.toString()).slice(0, 60).trimEnd() }, range };
}

const BTN_W = 84, BTN_H = 34, BOX_W = 360, BOX_H = 148, GAP = 8;

/** The Cite button over a selection in the agent's messages, and the comment box that opens in its place. */
export function CiteSelection({ root }: { root: RefObject<HTMLElement | null> }) {
  const [pick, setPick] = useState<{ cite: Omit<Cite, "comment">; left: number; top: number; below: boolean } | null>(null);
  const [commenting, setCommenting] = useState(false);
  const range = useRef<Range | null>(null);
  const mine = useRef<HTMLDivElement>(null); // this comment box (a chip's own comment box is another)
  const busy = useRef(false); // the comment box is open: the selection may go, the citation stays
  busy.current = commenting;

  useEffect(() => {
    const where = (r: Range) => {
      const el = root.current!;
      const box = r.getBoundingClientRect();
      const first = r.getClientRects()[0] || box;
      const view = el.getBoundingClientRect();
      if (box.bottom < view.top || box.top > view.bottom) return null; // scrolled out of sight
      const below = first.top - BTN_H - GAP < view.top;
      const left = Math.max(GAP, Math.min(box.left + box.width / 2 - BTN_W / 2, window.innerWidth - BTN_W - GAP));
      const top = below ? Math.min(box.bottom, view.bottom - BTN_H) + GAP : first.top - BTN_H - GAP;
      return { left, top, below };
    };
    const place = () => {
      const el = root.current;
      if (busy.current) {
        // the box follows the passage as the chat scrolls
        const at = range.current && el ? where(range.current) : null;
        if (at) setPick((p) => (p ? { ...p, ...at } : p));
        return;
      }
      const s = el && agentSelection(el);
      const at = s ? where(s.range) : null;
      if (!s || !at) { setPick(null); return; }
      range.current = s.range.cloneRange();
      setPick({ cite: s.cite, ...at });
    };
    const done = () => window.setTimeout(place, 0);
    const changed = () => { if (!busy.current && !window.getSelection()?.toString().trim()) setPick(null); };
    const keys = (e: KeyboardEvent) => { if (e.shiftKey || e.key === "Shift" || (e.key === "a" && (e.metaKey || e.ctrlKey))) done(); };
    const esc = (e: KeyboardEvent) => { if (e.key === "Escape" && !busy.current) setPick(null); };
    const scroller = root.current;
    document.addEventListener("mouseup", done);
    document.addEventListener("touchend", done);
    document.addEventListener("keyup", keys);
    document.addEventListener("keydown", esc);
    document.addEventListener("selectionchange", changed);
    scroller?.addEventListener("scroll", place, { passive: true });
    window.addEventListener("resize", place);
    return () => {
      document.removeEventListener("mouseup", done);
      document.removeEventListener("touchend", done);
      document.removeEventListener("keyup", keys);
      document.removeEventListener("keydown", esc);
      document.removeEventListener("selectionchange", changed);
      scroller?.removeEventListener("scroll", place);
      window.removeEventListener("resize", place);
    };
  }, [root]);

  // a click elsewhere closes the comment box (unless a comment is written in it); Escape anywhere closes it
  useEffect(() => {
    if (!commenting) return;
    const away = (e: MouseEvent) => {
      const box = mine.current;
      if (!box || box.contains(e.target as Node)) return;
      if (!box.querySelector("textarea")?.value.trim()) { setCommenting(false); setPick(null); range.current = null; }
    };
    const esc = (e: KeyboardEvent) => { if (e.key === "Escape") { setCommenting(false); setPick(null); range.current = null; } };
    document.addEventListener("mousedown", away);
    document.addEventListener("keydown", esc);
    return () => { document.removeEventListener("mousedown", away); document.removeEventListener("keydown", esc); };
  }, [commenting]);

  // the cited passage stays marked while you write the comment (the page's own selection moves to the box)
  useEffect(() => {
    const hl = typeof CSS !== "undefined" && "highlights" in CSS ? CSS.highlights : null;
    if (!commenting || !range.current || !hl || typeof Highlight === "undefined") return;
    hl.set("ot-cite", new Highlight(range.current));
    return () => { hl.delete("ot-cite"); };
  }, [commenting]);

  if (!pick) return null;
  const close = () => { setCommenting(false); setPick(null); range.current = null; };
  const finish = (comment: string, send: boolean) => {
    citeInComposer({ ...pick.cite, comment: comment.trim() }, send);
    window.getSelection()?.removeAllRanges();
    close();
  };
  if (commenting) {
    // where the button was: grown up from it when it sat above the passage, down from it when below
    const left = Math.max(GAP, Math.min(pick.left + BTN_W / 2 - BOX_W / 2, window.innerWidth - BOX_W - GAP));
    let top = pick.below ? pick.top : pick.top + BTN_H - BOX_H;
    top = Math.max(GAP, Math.min(top, window.innerHeight - BOX_H - GAP));
    return createPortal(
      <div ref={mine} className="cite-float" style={{ left, top, width: BOX_W }}>
        <CommentBox onCancel={close} onSave={(c) => finish(c, false)} onSend={(c) => finish(c, true)} />
      </div>,
      document.body,
    );
  }
  return createPortal(
    <button type="button" className="cite-pop" style={{ left: pick.left, top: pick.top }} title="Cite this in your message"
      onMouseDown={(e) => e.preventDefault()} // keep the selection while the button is pressed
      onClick={() => setCommenting(true)}>
      <CiteGlyph /> Cite
    </button>,
    document.body,
  );
}
