import { displayTitle } from "./names";
import { useEffect, useMemo, useState } from "react";
import { api, ApiError, directory, type Session } from "../api";
import { go, useApp } from "../App";
import { ago, toastError } from "../ui";

const pages = [
  { page: "home", label: "Models", icon: "M9 2 17 6 9 10 1 6Z M1 10l8 4 8-4 M1 14l8 4 8-4" },
  { page: "traces", label: "Datasets", icon: "M3 5a6 2.5 0 1 0 12 0 6 2.5 0 1 0-12 0v9c0 3.4 12 3.4 12 0V5 M3 9.5c0 3.4 12 3.4 12 0" },
  { page: "experiments", label: "Experiments", icon: "M6 2h6 M7 2v5l-5 8q-.6 1.5 1 1.5h12q1.6 0 1-1.5l-5-8V2 M5 11h8" },
  { page: "tasks", label: "Tasks", icon: "M2 5l1.5 1.5L6 3 M9 5h7 M2 13l1.5 1.5L6 11 M9 13h7" },
  { page: "recipes", label: "Recipes", icon: "M4 2h10v14H4z M2 5h4 M2 9h4 M2 13h4 M9 6h2" },
];

// The sidebar: chats grouped by project (a repository, or any folder). The project this tab is on is open on
// top, with its chats live; every other project is folded under its name with a chat count and opens in place.
// A chat started in a worktree carries that worktree's name. Opening another project's chat, or starting a chat
// there, moves the tab to that project. "Add project" opens the system folder dialog (typing a path is the fallback).

type Recent = { id: string; title?: string; directory?: string; updated?: number };
type Project = { name: string; root: string; opened?: number | null; git: boolean; chats: number; recent: Recent[]; current: boolean };

const SHOW = 5;

/** The tab's URL for a project, at a route (``#/c/<id>``, or home). */
function projectHref(root: string, route = "#/"): string {
  return `/?directory=${encodeURIComponent(root)}${route}`;
}

function base(path?: string): string {
  return (path || "").replace(/[\\/]+$/, "").split(/[\\/]/).pop() || path || "";
}

/** The worktree a chat was started in, when that is not the project's main checkout. */
function startedIn(dir: string | undefined, root: string): string | null {
  return dir && root && dir.replace(/[\\/]+$/, "") !== root.replace(/[\\/]+$/, "") ? base(dir) : null;
}

function useProjects(reloadKey: unknown) {
  const [projects, setProjects] = useState<Project[] | null>(null);
  useEffect(() => {
    let live = true;
    api.get<{ projects: Project[] }>("/api/projects").then((r) => live && setProjects(r.projects)).catch(() => {});
    return () => { live = false; };
  }, [reloadKey]);
  return projects;
}

export default function Sidebar({ current, onPick }: { current: string; onPick?: () => void }) {
  const { sessions, busy, jobs, needsYou, reloadSessions } = useApp();
  const chats = sessions.filter((s) => !s.parent_id);
  const projects = useProjects(chats.length);
  const here = projects?.find((p) => p.current);
  const others = (projects || []).filter((p) => !p.current);
  const running = jobs.filter((j) => j.state === "running").length;
  const [adding, setAdding] = useState(false);
  const [pickNote, setPickNote] = useState<string | null>(null);

  // "Add project" opens the system's own folder dialog (Finder, Explorer). Where there is none (a remote or
  // headless server) it falls back to typing a path.
  const pick = async () => {
    try {
      const r = await api.post<{ path: string | null }>("/api/folders/pick", {});
      if (!r.path) return;  // cancelled
      await api.get(`/api/project?directory=${encodeURIComponent(r.path)}`);  // the server says whether it is a folder
      window.location.href = projectHref(r.path);
    } catch (e) {
      setPickNote(e instanceof ApiError ? e.message : "Could not open the folder dialog; type the path instead");
      setAdding(true);
    }
  };

  return (
    <aside className="side" aria-label="Chats">
      <a className="side-new" href="#/" onClick={() => { onPick?.(); setTimeout(() => document.getElementById("composer")?.focus(), 50); }}
        title={here ? `A new chat in ${here.name}` : "A new chat"}>
        <span aria-hidden="true">+</span> New chat
      </a>

      <nav className="side-nav" aria-label="Pages">
        {pages.map(({ page, label, icon }) => (
          <a key={page} aria-current={current === page ? "page" : undefined}
            href={page === "home" ? "#/" : "#/" + page} onClick={onPick}>
            <svg aria-hidden="true" viewBox="0 0 18 19" width="17" height="18" fill="none"
              stroke="currentColor" strokeWidth="1.45" strokeLinejoin="round" strokeLinecap="round">
              <path d={icon} />
            </svg>
            {label}
          </a>
        ))}
      </nav>

      <div className="side-k">Projects</div>
      <Group name={here?.name || base(directory || "") || "this project"} root={here?.root || directory || ""} git={here?.git}
        here open chats={chats} count={chats.length} current={current} onPick={onPick} busy={busy} needsYou={needsYou}
        reload={reloadSessions} />
      {others.map((p) => (
        <Group key={p.root} name={p.name} root={p.root} git={p.git} recent={p.recent} count={p.chats} current={current} />
      ))}

      {adding ? <AddFolder note={pickNote} onClose={() => { setAdding(false); setPickNote(null); }} /> : (
        <button className="side-add" onClick={() => void pick()}>+ Add project</button>
      )}

      <div className="side-foot">
        <a className={current === "jobs" ? "on" : ""} href="#/jobs" onClick={onPick}>
          Jobs{running > 0 && <span className="side-badge">{running} running</span>}
        </a>
        <a className={current === "a" ? "on" : ""} href="#/a" onClick={onPick}>All pages</a>
        <a className={current === "settings" ? "on" : ""} href="#/settings" onClick={onPick}>Settings</a>
      </div>
    </aside>
  );
}

function Group(props: {
  name: string; root: string; git?: boolean; here?: boolean; open?: boolean; count: number; current: string;
  chats?: Session[]; recent?: Recent[]; onPick?: () => void; busy?: Record<string, string>; needsYou?: Set<string>;
  reload?: () => void;
}) {
  const { name, root, git, here, count, current } = props;
  const [open, setOpen] = useState(!!props.open);
  const [all, setAll] = useState(false);
  const [confirm, setConfirm] = useState<string | null>(null);
  const rows: Recent[] = useMemo(() => here
    ? (props.chats || []).map((s) => ({ id: s.id, title: s.title, directory: s.directory, updated: s.time?.updated ?? s.time?.created }))
    : props.recent || [], [here, props.chats, props.recent]);
  const shown = all ? rows : rows.slice(0, SHOW);

  const remove = async (id: string) => {
    try {
      await api.del(`/api/session/${id}`);
      if (current === `c:${id}`) go("");
      props.reload?.();
    } catch (e) { toastError(e); }
    setConfirm(null);
  };

  return (
    <div className={`side-group ${here ? "here" : ""}`}>
      <div className="side-group-h">
        <button className="side-group-t" aria-expanded={open} onClick={() => setOpen(!open)} title={root} aria-label={name}>
          <svg className={`side-caret ${open ? "open" : ""}`} viewBox="0 0 10 10" aria-hidden="true"><path d="M3 1.5 6.5 5 3 8.5" fill="none" stroke="currentColor" strokeWidth="1.5" /></svg>
          <span className="side-group-n">{name}</span>
          {git === false && <span className="side-tag">not git</span>}
          {!open && count > 0 && <span className="side-count">{count}</span>}
        </button>
        <a className="side-group-new" href={here ? "#/" : projectHref(root)} title={`A new chat in ${name}`}
          aria-label={`A new chat in ${name}`} onClick={here ? props.onPick : undefined}>+</a>
      </div>
      {open && (
        <nav className="side-chats">
          {rows.length === 0 && <p className="side-empty">No chats here yet.</p>}
          {shown.map((s) => {
            const on = here && current === `c:${s.id}`;
            const st = props.busy?.[s.id];
            const wt = startedIn(s.directory, root);
            const href = here ? `#/c/${encodeURIComponent(s.id)}` : projectHref(root, `#/c/${encodeURIComponent(s.id)}`);
            return (
              <div key={s.id} className={`side-chat ${on ? "on" : ""}`}>
                <a href={href} aria-current={on ? "page" : undefined} onClick={here ? props.onPick : undefined} title={displayTitle(s.title, "New chat")}>
                  <span className="side-t">{displayTitle(s.title, "New chat")}</span>
                  {wt && <span className="side-tag" title={`started in ${s.directory}`}>{wt}</span>}
                  {st === "waiting" || props.needsYou?.has(s.id) ? <span className="side-state waiting">waiting on you</span>
                    : st && st !== "idle" ? <span className="side-state busy">working</span>
                    : <span className="side-when">{ago(s.updated, { short: true })}</span>}
                </a>
                {here && (confirm === s.id ? (
                  <span className="side-confirm">
                    <button className="btn sm danger" onClick={() => remove(s.id)}>Delete</button>
                    <button className="btn sm ghost" onClick={() => setConfirm(null)}>Keep</button>
                  </span>
                ) : (
                  <button className="side-x" title="Delete this chat" aria-label="Delete this chat" onClick={() => setConfirm(s.id)}>×</button>
                ))}
              </div>
            );
          })}
          {!all && count > shown.length && (here || rows.length > shown.length
            ? <button className="side-more" onClick={() => setAll(true)}>+ {count - shown.length} more</button>
            : <a className="side-more" href={projectHref(root)}>+ {count - shown.length} more in {name}</a>)}
        </nav>
      )}
    </div>
  );
}

/** A typed path as the server will read it: "~//x" (an absolute path typed after the "~/") is "/x". */
function clean(p: string): string {
  return p.trim().replace(/^~\/+(?=\/)/, "").replace(/^~\/{2,}/, "/");
}

function AddFolder({ onClose, note }: { onClose: () => void; note?: string | null }) {
  const [path, setPath] = useState("~/");
  const [hints, setHints] = useState<string[]>([]);
  const [err, setErr] = useState<string | null>(note || null);
  useEffect(() => {
    const t = setTimeout(() => {
      api.get<{ folders: string[] }>(`/api/folders?prefix=${encodeURIComponent(clean(path))}`).then((r) => setHints(r.folders)).catch(() => setHints([]));
    }, 120);
    return () => clearTimeout(t);
  }, [path]);
  // Tab, like a shell: asks for the matches now (not the debounced hints, which may be a keystroke behind);
  // one match completes to it and a "/", several complete as far as they agree, none leaves the text alone.
  const complete = async () => {
    const typed = clean(path);
    let found: string[];
    try {
      found = (await api.get<{ folders: string[] }>(`/api/folders?prefix=${encodeURIComponent(typed)}`)).folders;
    } catch { return; }
    setHints(found);
    if (found.length === 0) {
      setErr(/[\\/]$/.test(typed) ? `No folders inside ${typed}` : `No folder starts with ${typed}`);
      return;
    }
    if (found.length === 1) { setPath(found[0] + "/"); setErr(null); return; }
    let common = found[0];
    for (const f of found) while (!f.toLowerCase().startsWith(common.toLowerCase())) common = common.slice(0, -1);
    if (common.length > typed.length) setPath(common);
    setErr(null);
  };

  const open = async (typed: string) => {
    const p = clean(typed);
    if (!p) return;
    try {  // the server says whether it is a folder before the tab moves there
      await api.get(`/api/project?directory=${encodeURIComponent(p)}`);
      window.location.href = projectHref(p);
    } catch (e) {  // a 400 says why (the home folder is no project); anything else, it isn't there
      setErr(e instanceof ApiError && e.status === 400 ? e.message : `No folder at ${p}`);
    }
  };
  return (
    <form className="side-addf" onSubmit={(e) => { e.preventDefault(); void open(path); }}>
      <input autoFocus value={path} onChange={(e) => { setPath(e.target.value); setErr(null); }} list="side-folders" spellCheck={false}
        aria-label="A folder to open" placeholder="~/projects/my-repo"
        onKeyDown={(e) => {
          if (e.key === "Escape") onClose();
          if (e.key === "Tab" && !e.shiftKey) { e.preventDefault(); void complete(); }  // Shift+Tab still leaves
        }} />
      {err && <p className="side-err">{err}</p>}
      <datalist id="side-folders">{hints.map((h) => <option key={h} value={h} />)}</datalist>
      <div className="side-addf-row">
        <button className="btn sm" type="submit">Open</button>
        <button className="btn sm ghost" type="button" onClick={onClose}>Cancel</button>
        <span className="faint">Tab completes</span>
      </div>
    </form>
  );
}
