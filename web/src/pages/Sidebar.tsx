import { type DragEvent, type MouseEvent, useEffect, useRef, useState } from "react";
import { api, apiAt, ApiError } from "../api";
import { mostPressing, type SideChat, standing, STANDING_TEXT, standingWord } from "../chatStanding";
import { go, openProject, placeHref, type Route, stillHere } from "../place";
import type { SidebarData, SideProject } from "../sidebarData";
import { ago, toastError } from "../ui";
import { ProjectMark, StandingMark } from "./Mark";
import { displayTitle } from "./names";

// The sidebar: what you can start (a chat, a search), the project's pages, and every project with its chats and where
// each one stands. It stays exactly as it is wherever you go: opening a chat, in any project, moves only the
// highlight. The order is yours (drag a project, or its menu), and so is what is folded or hidden.

const PAGES = [
  { page: "", label: "Models", icon: "M9 2 17 6 9 10 1 6Z M1 10l8 4 8-4 M1 14l8 4 8-4" },
  { page: "traces", label: "Datasets", icon: "M3 5a6 2.5 0 1 0 12 0 6 2.5 0 1 0-12 0v9c0 3.4 12 3.4 12 0V5 M3 9.5c0 3.4 12 3.4 12 0" },
  { page: "experiments", label: "Experiments", icon: "M6 2h6 M7 2v5l-5 8q-.6 1.5 1 1.5h12q1.6 0 1-1.5l-5-8V2 M5 11h8" },
  { page: "tasks", label: "Tasks", icon: "M2 5l1.5 1.5L6 3 M9 5h7 M2 13l1.5 1.5L6 11 M9 13h7" },
  { page: "recipes", label: "Recipes", icon: "M4 2h10v14H4z M2 5h4 M2 9h4 M2 13h4 M9 6h2" },
  { page: "jobs", label: "Jobs", icon: "M1 10h3.5l2.5-7 4 13 2.5-6H17" },
  { page: "a", label: "Artifacts", icon: "M4 1.5h7l3.5 3.5v11.5H4z M11 1.5V5h3.5 M6.5 9h5 M6.5 12.5h5" },
];
export { PAGES };

const LIBRARY = "library";

export function PageIcon({ d }: { d: string }) {
  return (
    <svg className="side-icon" aria-hidden="true" viewBox="0 0 18 19" width="16" height="17" fill="none"
      stroke="currentColor" strokeWidth="1.4" strokeLinejoin="round" strokeLinecap="round"><path d={d} /></svg>
  );
}

const Caret = ({ open }: { open: boolean }) => (
  <svg className={`side-caret ${open ? "open" : ""}`} viewBox="0 0 10 10" aria-hidden="true">
    <path d="M3 1.5 6.5 5 3 8.5" fill="none" stroke="currentColor" strokeWidth="1.5" /></svg>
);

/** The page the sidebar marks as open: a model's own page is under Models, a chat is under its project. */
function pageOf(route: Route): string | null {
  if (route.page === "m" || !route.page) return "";
  return route.page === "c" ? null : route.page;
}

/** Put the cursor in the chat box as soon as the page has one. */
function focusComposer(tries = 20) {
  const box = document.getElementById("composer");
  if (box) box.focus();
  else if (tries > 0) setTimeout(() => focusComposer(tries - 1), 50);
}

/** A click that should stay in this tab: not one that asks the browser for a new tab or window. */
const plain = (e: MouseEvent) => !(e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0);

/** Open a page of a project: this tab's own by its link, another one's without loading the app again. */
export function visit(side: SidebarData, root: string, hash: string) {
  if (side.here?.root === root) window.location.hash = hash;
  else openProject(root, hash);
}

export default function Sidebar({ side, route, onPick, onSearch }: {
  side: SidebarData; route: Route; onPick: () => void; onSearch: () => void;
}) {
  const { projects = [], here, folded, fold } = side;
  const page = pageOf(route);
  const [adding, setAdding] = useState(false);
  const [pickNote, setPickNote] = useState<string | null>(null);
  const [showHidden, setShowHidden] = useState(false);
  const [drag, setDrag] = useState<{ root: string; order: string[] } | null>(null);  // the order while one is dragged
  const mac = /Mac|iP(hone|ad)/.test(navigator.platform || navigator.userAgent);

  // the project you are on is always listed; while one is dragged the others make room, so you see where it lands
  const ordered = drag ? [...projects].sort((a, b) => drag.order.indexOf(a.root) - drag.order.indexOf(b.root)) : projects;
  const listed = ordered.filter((p) => !p.hidden || p === here);
  const hidden = ordered.filter((p) => p.hidden && p !== here);

  const newChat = (root?: string) => {
    if (root) visit(side, root, "#/"); else go("");
    onPick();
    setTimeout(focusComposer, 0);
  };
  /** Put `root` where `target` is, the others keeping their order. */
  const place = (root: string, target: string) => {
    const moving = projects.find((p) => p.root === root);
    if (!moving || root === target) return;
    const down = projects.indexOf(moving) < projects.findIndex((p) => p.root === target);
    const rest = projects.filter((p) => p !== moving);
    rest.splice(rest.findIndex((p) => p.root === target) + (down ? 1 : 0), 0, moving);
    side.arrange(rest);
  };
  const hide = (root: string, on: boolean) =>
    side.arrange(projects.map((p) => (p.root === root ? { ...p, hidden: on } : p)), { [root]: on });

  // "Add project" opens the system's own folder dialog (Finder, Explorer). Where there is none (a remote or
  // headless server) it falls back to typing a path.
  const pick = async () => {
    try {
      const r = await api.post<{ path: string | null }>("/api/folders/pick", {});
      if (!r.path) return;  // cancelled
      await api.get(`/api/project?directory=${encodeURIComponent(r.path)}`);  // the server says whether it is a folder
      openProject(r.path);
      onPick();
    } catch (e) {
      setPickNote(e instanceof ApiError ? e.message : "Could not open the folder dialog; type the path instead");
      setAdding(true);
    }
  };

  const group = (p: SideProject, list: SideProject[]) => {
    const i = list.indexOf(p);
    return (
      <Group key={p.root} side={side} project={p} onPick={onPick} onNew={() => newChat(p.root)}
        moves={{ up: list[i - 1] && (() => place(p.root, list[i - 1].root)), down: list[i + 1] && (() => place(p.root, list[i + 1].root)) }}
        onHide={p === here && !p.hidden ? undefined : () => hide(p.root, !p.hidden)}
        dragging={drag?.root === p.root}
        onDrag={{
          start: (e) => { e.dataTransfer.effectAllowed = "move"; e.dataTransfer.setData("text/plain", p.name); setDrag({ root: p.root, order: projects.map((x) => x.root) }); },
          over: (e) => {
            if (!drag) return;
            e.preventDefault();
            const from = drag.order.indexOf(drag.root), to = drag.order.indexOf(p.root);
            const box = e.currentTarget.getBoundingClientRect(), past = e.clientY > box.top + box.height / 2;
            if (from === to || (from < to) !== past) return;  // it takes the other's place once it is past its middle
            const order = drag.order.filter((r) => r !== drag.root);
            order.splice(to, 0, drag.root);
            setDrag({ ...drag, order });
          },
          drop: (e) => { if (!drag) return; e.preventDefault(); side.arrange(ordered); setDrag(null); },
          end: () => setDrag(null),
        }} />
    );
  };

  const pages = folded[LIBRARY] ? PAGES.filter((p) => p.page === page) : PAGES;  // folded, it still says where you are
  return (
    <aside className="side" aria-label="Chats">
      <div className="side-top">
        <a className="side-row" href="#/" title={here ? `A new chat in ${here.name}` : "A new chat"}
          onClick={(e) => { if (plain(e)) { e.preventDefault(); newChat(); } }}>
          <PageIcon d="M8.5 3.5H4.5a1.5 1.5 0 0 0-1.5 1.5v9.5A1.5 1.5 0 0 0 4.5 16H14a1.5 1.5 0 0 0 1.5-1.5v-4 M13.5 2.5l2.5 2.5-6 6-3 .5.5-3Z" />New chat
          {here && <span className="side-in">{here.name}</span>}</a>
        <button className="side-row" onClick={onSearch}>
          <PageIcon d="M2.5 8a5.5 5.5 0 1 0 11 0a5.5 5.5 0 1 0-11 0 M12 12l4.5 4.5" />Search
          <kbd>{mac ? "⌘K" : "Ctrl K"}</kbd></button>
      </div>

      <nav aria-label="Library">
        <button className="side-k" aria-expanded={!folded[LIBRARY]} onClick={() => fold(LIBRARY)}>
          Library<Caret open={!folded[LIBRARY]} /></button>
        {pages.map(({ page: to, label, icon }) => (
          <a key={label} className="side-row" aria-current={page === to ? "page" : undefined} href={"#/" + to} onClick={onPick}>
            <PageIcon d={icon} />{label}
          </a>
        ))}
      </nav>

      <div className="side-k">Projects
        <button className="side-act" title="Add a project" aria-label="Add a project" onClick={() => void pick()}>+</button></div>
      {adding && <AddFolder note={pickNote} onClose={() => { setAdding(false); setPickNote(null); }} />}
      {listed.map((p) => group(p, listed))}
      {hidden.length > 0 && (
        <button className="side-more" aria-expanded={showHidden} onClick={() => setShowHidden(!showHidden)}>
          {showHidden ? "Hide these again" : `Show ${hidden.length} hidden project${hidden.length > 1 ? "s" : ""}`}</button>
      )}
      {showHidden && <div className="side-hidden">{hidden.map((p) => group(p, hidden))}</div>}

      <div className="side-foot">
        <a className="side-row" aria-current={page === "settings" ? "page" : undefined} href="#/settings" onClick={onPick}>
          <PageIcon d="M2 5h7 M13 5h3 M9 5a2 2 0 1 0 4 0a2 2 0 1 0-4 0 M2 13.5h3 M9 13.5h7 M5 13.5a2 2 0 1 0 4 0a2 2 0 1 0-4 0" />Settings</a>
      </div>
    </aside>
  );
}

type Drag = Record<"start" | "over" | "drop", (e: DragEvent) => void> & { end: () => void };

function Group({ side, project: p, moves, onHide, onNew, onPick, onDrag, dragging }: {
  side: SidebarData; project: SideProject; moves: { up?: () => void; down?: () => void }; onHide?: () => void;
  onNew: () => void; onPick: () => void; onDrag: Drag; dragging: boolean;
}) {
  const here = side.here === p, shut = !!side.folded[p.root];
  const [all, setAll] = useState<SideChat[] | null>(null);  // every chat, once asked for
  const [menu, setMenu] = useState(false);
  const title = useRef<HTMLButtonElement>(null);
  // the newest say where they stand now; the rest as they were when the list was asked for
  const newest = new Map(p.recent.map((c) => [c.id, c]));
  const rows = all ? [...p.recent, ...all.filter((c) => !newest.has(c.id))] : p.recent;
  const seen = side.open && here ? { ...side.seen, chats: { ...side.seen.chats, [side.open]: Infinity } } : side.seen;
  const pressing = mostPressing(p.recent.map((c) => standing(c, seen)));

  // the whole list is read again whenever the newest chats change, so it never shows what no longer holds
  const whole = all !== null;
  useEffect(() => {
    if (!whole) return;
    let on = true;
    apiAt(p.root).get<{ chats: SideChat[] }>(`/api/chats?root=${encodeURIComponent(p.root)}`)
      .then((r) => { if (on) setAll(r.chats); }).catch(toastError);
    return () => { on = false; };
  }, [whole, p.root, p.recent]);
  const remove = async (id: string) => {
    const still = stillHere(), hash = `#/c/${encodeURIComponent(id)}`;
    try {
      await apiAt(p.root).del(`/api/session/${id}`);
      if (here && still() && window.location.hash === hash) go("");
      setAll((cur) => cur && cur.filter((c) => c.id !== id));
      side.reload();
    } catch (e) { toastError(e); }
  };

  return (
    <div className={`side-group ${here ? "here" : ""} ${dragging ? "dragging" : ""}`} data-root={p.root}
      onDragOver={onDrag.over} onDrop={onDrag.drop}>
      <div className="side-group-h" draggable onDragStart={onDrag.start} onDragEnd={onDrag.end}
        onContextMenu={(e) => { e.preventDefault(); setMenu(true); }}>
        <button ref={title} className="side-group-t" aria-haspopup="menu" aria-expanded={!shut} onClick={() => side.fold(p.root)} title={p.root}
          aria-label={[p.where ? `${p.name} in ${p.where}` : p.name, shut && `${p.chats} chats`, shut && STANDING_TEXT[pressing]].filter(Boolean).join(", ")}>
          <ProjectMark root={p.root} />
          <span className="side-group-n">{p.name}</span>
          {p.where && <span className="side-where">{p.where}</span>}
          {shut && <span className="side-count">{pressing !== "idle" && <StandingMark standing={pressing} />}{p.chats || ""}</span>}
        </button>
        {menu && <Menu onClose={() => { setMenu(false); title.current?.focus(); }} items={[
          { label: `New chat in ${p.name}`, run: onNew },
          ...(moves.up ? [{ label: "Move up", run: moves.up }] : []),
          ...(moves.down ? [{ label: "Move down", run: moves.down }] : []),
          ...(onHide ? [{ label: p.hidden ? "Show in the list" : "Hide from the list", run: onHide }] : []),
        ]} />}
        <a className="side-act" href={here ? "#/" : placeHref(p.root)} title={`A new chat in ${p.name}`} aria-label={`A new chat in ${p.name}`}
          onClick={(e) => { if (plain(e)) { e.preventDefault(); onNew(); } }}>+</a>
      </div>
      {!shut && (
        <nav className="side-chats" aria-label={`Chats in ${p.name}`}>
          {rows.length === 0 && <p className="side-empty">No chats yet</p>}
          {rows.map((c) => <Chat key={c.id} side={side} chat={c} root={p.root} on={here && side.open === c.id}
            standing={standing(c, seen)} onPick={onPick} onRemove={() => remove(c.id)} />)}
          {all ? p.chats > p.recent.length && <button className="side-more" onClick={() => setAll(null)}>Show fewer</button>
            : p.chats > p.recent.length && <button className="side-more" onClick={() => setAll([])}>{p.chats - p.recent.length} more</button>}
        </nav>
      )}
    </div>
  );
}

/** The worktree a chat was started in, when that is not the project's main checkout. */
function startedIn(dir: string | undefined, root: string): string | null {
  const bare = (s: string) => s.replace(/[\\/]+$/, "");
  return dir && bare(dir) !== bare(root) ? bare(dir).split(/[\\/]/).pop() || null : null;
}

function Chat({ side, chat: c, root, on, standing: st, onPick, onRemove }: {
  side: SidebarData; chat: SideChat; root: string; on: boolean; standing: ReturnType<typeof standing>;
  onPick: () => void; onRemove: () => void;
}) {
  const [asking, setAsking] = useState(false);
  const title = displayTitle(c.title, "New chat");
  const tree = startedIn(c.directory, root);
  const word = standingWord(st, c.job);
  const hash = `#/c/${encodeURIComponent(c.id)}`;
  return (
    <div className={`side-chat ${on ? "on" : ""} ${st}`}>
      <a href={side.here?.root === root ? hash : placeHref(root, hash)} aria-current={on ? "page" : undefined}
        title={[title, tree && `started in ${c.directory}`, c.job && st === "job" && c.job.title].filter(Boolean).join("\n")}
        onClick={(e) => { if (plain(e)) { e.preventDefault(); visit(side, root, hash); onPick(); } }}>
        <StandingMark standing={st} progress={c.job?.progress} />
        <span className="side-t">{title}</span>
        {!asking && <span className={`side-when ${word ? st : ""}`}>{word || (st === "work" ? "" : ago(c.updated, { short: true }))}</span>}
      </a>
      {asking ? (
        <span className="side-confirm">
          <button className="btn sm danger" onClick={() => { setAsking(false); onRemove(); }}>Delete</button>
          <button className="btn sm ghost" onClick={() => setAsking(false)}>Keep</button>
        </span>
      ) : <button className="side-x" title="Delete this chat" aria-label={`Delete ${title}`} onClick={() => setAsking(true)}>×</button>}
    </div>
  );
}

/** A project's menu, opened by a right click (or the keyboard's menu key) on its name. */
function Menu({ items, onClose }: { items: { label: string; run: () => void }[]; onClose: () => void }) {
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    box.current?.querySelector<HTMLElement>("[role=menuitem]")?.focus();
    const away = (e: Event) => { if (!box.current?.contains(e.target as Node)) onClose(); };
    document.addEventListener("mousedown", away);
    return () => document.removeEventListener("mousedown", away);
  }, [onClose]);
  return (
    <div className="side-pop" role="menu" ref={box} onKeyDown={(e) => {
      const all = [...box.current!.querySelectorAll<HTMLElement>("[role=menuitem]")];
      const at = all.indexOf(document.activeElement as HTMLElement);
      if (e.key === "Escape") onClose();
      else if (e.key === "ArrowDown") all[(at + 1) % all.length].focus();
      else if (e.key === "ArrowUp") all[(at - 1 + all.length) % all.length].focus();
      else return;
      e.preventDefault();
    }}>
      {items.map((i) => <button key={i.label} role="menuitem" onClick={() => { onClose(); i.run(); }}>{i.label}</button>)}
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
      openProject(p);
      onClose();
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
