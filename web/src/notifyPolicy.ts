// When a chat sound may play. This is pure state: no audio, no browser, so the
// cases that must stay quiet (interrupt, error, a tool step, a reload) can be tested.

export type SoundMode = "off" | "background" | "all";

export type Cue = "reply-complete" | "needs-input";

export type HearCtx = {
  /** The chat open on screen. Null when none is open (home and other pages). */
  selectedId: string | null;
  /** document.hidden: the tab is in the background. */
  hidden: boolean;
  /** document.hasFocus(): this window is the active one. */
  focused: boolean;
  mode: SoundMode;
};

type FinishRec = { id: string; finish: string; error: boolean };

export type Watch = {
  /** Sessions whose turn we saw start on this connection. An idle we did not see begin is history or a reconnect. */
  armed: Set<string>;
  /** Latest assistant finish that is not a tool step. Cleared when the session goes idle. */
  finish: Map<string, FinishRec>;
  roles: Map<string, string>;
  playedComplete: Set<string>;
  playedAsk: Set<string>;
};

export function createWatch(): Watch {
  return {
    armed: new Set(), finish: new Map(), roles: new Map(),
    playedComplete: new Set(), playedAsk: new Set(),
  };
}

/** Drop in-flight turns after a disconnect. Already-played ids stay, so a repeat of the same event stays quiet. */
export function resetWatch(watch: Watch): void {
  watch.armed.clear();
  watch.finish.clear();
  watch.roles.clear();
}

/**
 * Background: the chat is not the one on screen, or the tab is hidden, or the window is not focused.
 * A page with no chat selected treats every chat as background.
 */
export function isBackground(sessionId: string, ctx: Pick<HearCtx, "selectedId" | "hidden" | "focused">): boolean {
  if (ctx.hidden || !ctx.focused) return true;
  return sessionId !== ctx.selectedId;
}

export function shouldPlay(sessionId: string, ctx: HearCtx): boolean {
  if (ctx.mode === "off") return false;
  if (ctx.mode === "all") return true;
  return isBackground(sessionId, ctx);
}

type Ev = { type: string; data?: Record<string, any> };

/**
 * One event in, at most one cue. A cue is recorded as played even when the mode
 * says to stay quiet, so a later rerender or a settings change does not play it late.
 * Completion waits for session idle after a successful assistant finish. Idle alone
 * is not enough: cancel and error also end idle.
 */
export function note(watch: Watch, event: Ev, ctx: HearCtx): Cue | null {
  const d = event.data || {};
  const sid = typeof d.session_id === "string" ? d.session_id : "";

  if (event.type === "message.created" && typeof d.id === "string" && typeof d.role === "string") {
    watch.roles.set(d.id, d.role);
    // A newer assistant step supersedes any earlier stop (for example a plan nudge).
    // If it never produces a successful finish, idle must not reuse that old stop.
    if (d.role === "assistant" && sid) watch.finish.delete(sid);
    return null;
  }

  if (event.type === "message.updated" && sid && typeof d.id === "string" && typeof d.finish === "string" && d.finish !== "tool_calls") {
    const role = typeof d.role === "string" ? d.role : watch.roles.get(d.id);
    // Only a finish we see after this connection watched the turn start. A finish that
    // arrived first is history (a reload, a reconnect) and must not chime on a later idle.
    if (role === "assistant" && watch.armed.has(sid)) {
      watch.finish.set(sid, {
        id: d.id,
        finish: d.finish,
        error: Boolean(d.error) || d.finish === "error" || d.finish === "interrupted",
      });
    }
    return null;
  }

  if (event.type !== "session.status" || !sid) return null;
  const status = d.status;

  if (status === "busy" || status === "retry" || status === "compacting") {
    if (!watch.armed.has(sid)) {
      watch.armed.add(sid);
      watch.finish.delete(sid); // a new turn: a finish from the previous one must not chime
    }
    return null;
  }

  if (status === "waiting") {
    watch.armed.add(sid);
    const ask = d.question_id || d.permission_id || d.proposal_id;
    if (typeof ask !== "string" || !ask || watch.playedAsk.has(ask)) return null;
    watch.playedAsk.add(ask);
    return shouldPlay(sid, ctx) ? "needs-input" : null;
  }

  if (status === "idle") {
    const was = watch.armed.has(sid);
    const fin = watch.finish.get(sid);
    watch.armed.delete(sid);
    watch.finish.delete(sid);
    if (!was || !fin || fin.error || fin.finish !== "stop") return null;
    if (watch.playedComplete.has(fin.id)) return null;
    watch.playedComplete.add(fin.id);
    return shouldPlay(sid, ctx) ? "reply-complete" : null;
  }

  return null;
}
