import { useCallback, useEffect, useMemo, useState } from "react";
import { api, events, type ServerEvent } from "./api";
import { type SideChat, type Seen } from "./chatStanding";
import { settle, usePlace } from "./place";
import { pageHidden, throttle, toastError } from "./ui";
import { useResource } from "./useResource";

// What the sidebar and the search show: every project with its newest chats, live. One answer from the server
// (`/api/projects`) covers the project this tab is on and the others alike, read again whenever something changes in
// any of them. Which chats you have seen and what you folded are remembered in this browser.

export type SideProject = {
  name: string; root: string; current: boolean; chats: number; hidden: boolean; recent: SideChat[];
  /** The folder it is in, when another project has the same name. */
  where?: string;
};

const KINDS = /^(session|question|permission|proposal|plan|job|artifact)\./;
const JOB_NOW = ["state", "kind", "title"];

/** What an event does to what the sidebar shows (`sidebar.py`'s `JOB_SHOWN`): a job that starts, ends or is renamed
 *  is shown at once, how far it is now and then, and all else a job writes as it prints (rows, series, warnings) not
 *  at all. Another project's event names only which of these changed. */
function change(e: ServerEvent): "now" | "later" | null {
  if (!KINDS.test(e.type)) return null;
  if (!e.type.startsWith("job.") || e.type === "job.created" || e.type === "job.deleted") return "now";
  if (e.type !== "job.updated") return null;  // only an update's fields are the job's own
  const changed = Object.keys(e.data ?? {});
  return changed.some((k) => JOB_NOW.includes(k)) ? "now" : changed.includes("progress") ? "later" : null;
}

function kept<T>(key: string, fallback: T): T {
  try { return JSON.parse(localStorage.getItem(key) || "null") ?? fallback; } catch { return fallback; }
}
function keep(key: string, v: unknown) {
  try { localStorage.setItem(key, JSON.stringify(v)); } catch { /* private mode */ }
}

/** State remembered in this browser, the same in every tab. */
function useKept<T>(key: string, fallback: T): [T, (fn: (cur: T) => T) => void] {
  const [value, setValue] = useState<T>(() => kept(key, fallback));
  useEffect(() => {
    const f = (e: StorageEvent) => { if (e.key === key) setValue(kept(key, value)); };
    window.addEventListener("storage", f);
    return () => window.removeEventListener("storage", f);
  }, [key, value]);
  const change = useCallback((fn: (cur: T) => T) => setValue((cur) => {
    const next = fn(kept(key, cur));
    if (next !== cur) keep(key, next);
    return next;
  }), [key]);
  return [value, change];
}

const SEEN_KEPT = 1000;
const LOADED = Date.now() / 1000;

export function useSidebar() {
  const { directory, route, visit } = usePlace();
  // asked again for each project the tab moves to; until that answer is in, the last one stays on screen
  const { data, reload, mutate } = useResource<{ projects: SideProject[]; folder: string }>(`/api/projects?visit=${visit}`, { poll: 20_000 });
  const [last, setLast] = useState({ data, visit });
  if (data && data !== last.data) setLast({ data, visit });
  const projects = (data ?? last.data)?.projects;

  useEffect(() => {
    const soon = throttle(reload, 600), later = throttle(reload, 10_000);
    return events.onAny((e) => {
      const c = change(e);
      if (c === "now") soon(); else if (c === "later") later();
    });
  }, [reload]);

  // the project this tab is on: by its folder, else the one the server says it opened (a worktree of it, or a tab
  // whose address names none). An answer from before the tab moved does not say: until the new one is in, a folder
  // not in the list is no project yet, and nothing is taken to be "here".
  const here = projects?.find((p) => p.root === directory) ?? (data ? projects?.find((p) => p.current) : undefined);
  // an address that names no folder names the one the server opened: a worktree is listed under its project's own
  // folder, and a tab that took that one would start its chats in the main checkout
  const opened = data?.folder;
  useEffect(() => { if (opened) settle(opened); }, [opened]);

  // the chat on screen is seen for as long as it is, whatever it says meanwhile
  const [seen, setSeen] = useKept<Seen>("ot.seen", { since: LOADED, chats: {} });
  const [shown, setShown] = useState(!pageHidden());
  useEffect(() => {
    const f = () => setShown(!pageHidden());
    document.addEventListener("visibilitychange", f);
    return () => document.removeEventListener("visibilitychange", f);
  }, []);
  useEffect(() => setSeen((s) => ({ ...s })), [setSeen]);  // the first visit is written down
  const open = route.page === "c" ? route.arg : undefined;
  const replied = open ? here?.recent.find((c) => c.id === open)?.replied ?? 0 : 0;
  useEffect(() => {
    if (!open || !shown) return;
    setSeen((s) => {
      const newest = Object.entries(s.chats).filter(([id]) => id !== open).sort((a, b) => b[1] - a[1]).slice(0, SEEN_KEPT);
      return { ...s, chats: { ...Object.fromEntries(newest), [open]: Math.max(replied || 0, Date.now() / 1000) } };
    });
  }, [open, shown, replied, setSeen]);

  const [folded, setFolded] = useKept<Record<string, boolean>>("ot.folded", {});
  const fold = useCallback((key: string) => setFolded((f) => ({ ...f, [key]: !f[key] })), [setFolded]);

  /** Save the order or what is hidden; shown at once, put back if the server refuses. */
  const arrange = useCallback((next: SideProject[], hidden?: Record<string, boolean>) => {
    mutate((cur) => ({ ...cur, projects: next }));
    api.post("/api/projects/arrange", hidden ? { hidden } : { order: next.map((p) => p.root) })
      .catch(toastError).finally(reload);
  }, [mutate, reload]);

  return useMemo(() => ({ projects, here, open, seen, folded, fold, arrange, reload }),
    [projects, here, open, seen, folded, fold, arrange, reload]);
}
export type SidebarData = ReturnType<typeof useSidebar>;
