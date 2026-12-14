import { useCallback, useEffect, useRef, useState } from "react";
import { api, events, ServerEvent } from "./api";
import { onVisible, pageHidden, same } from "./ui";

// One way to load live data: fetch a server path, fetch it again when a matching server event arrives, when the
// event stream reconnects (to catch up on what was missed) and, if asked, every `poll` ms. A response is only
// ever shown for the path it was fetched for: moving to another path (another chat, another job) drops what is
// in flight, so one chat's data never lands in another and a late error for a page you left does nothing.
// A response equal to what is already shown keeps the old object, so nothing re-renders for a poll that found
// nothing new. Polls skip a hidden tab, which fetches once as soon as it is shown again.

export type ResourceOptions = {
  /** Refetch when one of these server events arrives. */
  events?: (e: ServerEvent) => boolean;
  /** Also refetch every this many ms while the tab is visible (off when 0, false or missing). */
  poll?: number | false | null;
};

export type Resource<T> = {
  /** The latest response for the current path; undefined until it has loaded. */
  data: T | undefined;
  /** The last error for the current path, cleared by the next good response. */
  error: Error | null;
  loading: boolean;
  reload: () => void;
  /** Change the loaded data in place (a live event patching it). Does nothing before it has loaded. */
  mutate: (fn: (cur: T) => T) => void;
};

type Slot<T> = { path: string | null; data?: T; error: Error | null };

/** `path` null loads nothing. */
export function useResource<T>(path: string | null, opts: ResourceOptions = {}): Resource<T> {
  const [slot, setSlot] = useState<Slot<T>>({ path: null, error: null });
  const filter = useRef(opts.events);
  useEffect(() => { filter.current = opts.events; }); // the latest filter, without resubscribing
  const fetchNow = useRef<() => void>(() => {});

  useEffect(() => {
    if (!path) return;
    let alive = true;
    let ctrl: AbortController | null = null;
    let again = false;
    const run = () => {
      // one request at a time; anything asked for meanwhile becomes one more fetch once it is back
      if (ctrl) { again = true; return; }
      const c = new AbortController();
      ctrl = c;
      api.get<T>(path, { signal: c.signal }).then(
        (data) => {
          if (alive) setSlot((s) => (s.path === path && !s.error && same(s.data, data) ? s : { path, data, error: null }));
        },
        (error: Error) => {
          if (alive && !c.signal.aborted) setSlot((s) => ({ path, data: s.path === path ? s.data : undefined, error }));
        },
      ).finally(() => {
        if (ctrl === c) ctrl = null;
        if (alive && again) { again = false; run(); }
      });
    };
    fetchNow.current = run;
    run();
    const offEvents = events.on((e) => { if (filter.current?.(e)) run(); });
    const offConn = events.onConnection((up) => { if (up) run(); });
    return () => {
      alive = false;
      ctrl?.abort();
      offEvents();
      offConn();
      fetchNow.current = () => {};
    };
  }, [path]);

  const poll = opts.poll || 0;
  useEffect(() => {
    if (!path || !poll) return;
    const t = setInterval(() => { if (!pageHidden()) fetchNow.current(); }, poll);
    const off = onVisible(() => fetchNow.current());
    return () => { clearInterval(t); off(); };
  }, [path, poll]);

  const reload = useCallback(() => fetchNow.current(), []);
  const mutate = useCallback((fn: (cur: T) => T) => {
    setSlot((s) => (s.path === path && s.data !== undefined ? { ...s, data: fn(s.data) } : s));
  }, [path]);

  const mine = path !== null && slot.path === path;
  return {
    data: mine ? slot.data : undefined,
    error: mine ? slot.error : null,
    loading: path !== null && !(mine && (slot.data !== undefined || slot.error)),
    reload,
    mutate,
  };
}

/** What the app says wherever it shows a sealed item's content. */
export const SEALED_NOTE = "Sealed: only you can see this. The agent and training never do.";

/** Whether this browser may open sealed items: signed in by the link `opentrain web` opens. */
export function usePerson(): boolean {
  return useResource<{ person: boolean }>("/api/sealed").data?.person === true;
}
