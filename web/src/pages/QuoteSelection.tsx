import { RefObject, useEffect, useState } from "react";
import { createPortal } from "react-dom";
import { quoteInComposer } from "./Composer";

// Select words the agent wrote and a Reply button appears over them: it quotes them in the box below, so your
// answer says exactly which part it is about.

/** The selection's words when all of it lies in the agent's messages inside `root`; otherwise null. */
function agentSelection(root: HTMLElement): { text: string; range: Range } | null {
  const sel = window.getSelection();
  if (!sel || sel.isCollapsed || !sel.rangeCount) return null;
  const text = sel.toString().trim();
  if (!text) return null;
  const inAgent = (n: Node | null) => {
    const el = n instanceof Element ? n : n?.parentElement;
    return !!el && root.contains(el) && !!el.closest(".msg-ai") && !el.closest("textarea, input, button");
  };
  if (!inAgent(sel.anchorNode) || !inAgent(sel.focusNode)) return null;
  return { text, range: sel.getRangeAt(0) };
}

const W = 92; // about the button's width, to keep it on screen

export function QuoteSelection({ root }: { root: RefObject<HTMLElement | null> }) {
  const [at, setAt] = useState<{ left: number; top: number; below: boolean; text: string } | null>(null);
  useEffect(() => {
    const place = () => {
      const el = root.current;
      const s = el && agentSelection(el);
      if (!el || !s) { setAt(null); return; }
      const box = s.range.getBoundingClientRect();
      const first = s.range.getClientRects()[0] || box;
      const view = el.getBoundingClientRect();
      // gone from sight once scrolled out of the conversation
      if (box.bottom < view.top || box.top > view.bottom) { setAt(null); return; }
      const below = first.top - 40 < Math.max(0, view.top);
      const mid = box.left + box.width / 2;
      setAt({
        left: Math.max(8, Math.min(mid - W / 2, window.innerWidth - W - 8)),
        top: below ? Math.min(box.bottom, view.bottom - 40) + 8 : first.top - 40,
        below, text: s.text,
      });
    };
    // shown once the selection is made (not while dragging), hidden as soon as it goes
    const done = () => window.setTimeout(place, 0);
    const changed = () => { if (!window.getSelection()?.toString().trim()) setAt(null); };
    const keys = (e: KeyboardEvent) => { if (e.shiftKey || e.key === "Shift" || (e.key === "a" && (e.metaKey || e.ctrlKey))) done(); };
    const esc = (e: KeyboardEvent) => { if (e.key === "Escape") setAt(null); };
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

  if (!at) return null;
  // on the page itself: fixed to the window wherever the chat sits
  return createPortal(
    <button type="button" className={`quote-pop${at.below ? " below" : ""}`} style={{ left: at.left, top: at.top }}
      title="Quote this in your reply"
      // keep the selection while the button is pressed
      onMouseDown={(e) => e.preventDefault()}
      onClick={() => {
        if (quoteInComposer(at.text)) window.getSelection()?.removeAllRanges();
        setAt(null);
      }}>
      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round"
        strokeLinejoin="round" aria-hidden="true"><path d="M9 14 4 9l5-5" /><path d="M4 9h10.5a5.5 5.5 0 0 1 0 11H11" /></svg>
      Reply
    </button>,
    document.body,
  );
}
