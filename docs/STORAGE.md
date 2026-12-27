# Where OpenTrain keeps its data

Data lives in one place per person, the OpenTrain home, and a project is a repository, not a folder.

```
~/.opentrain/                          OPENTRAIN_HOME moves it (tests, a second dev server)
  server.lock                          held by the one server that uses this home
  projects/
    opentrain-3fa91c2e/                one per repository: <folder name>-<8 hex of its key>
      project.json                     the repository's root, its name, the folders it was opened from
      opentrain.db                     chats, messages, jobs, plans: the event log
      tasks/ heldout/ attempts/ data/ traces/ artifacts/ jobs/ runs/ models/ ...
```

`~/.opentrain` is the same rule on every system: `/Users/you/.opentrain` on macOS,
`/home/you/.opentrain` on Linux, `C:\Users\you\.opentrain` on Windows. It is easy to find, which
matters more than following each system's application-data convention.

### A project is a repository

The key is the repository's main checkout. Every worktree of a repository opens the same project,
so every worktree sees the same chats. Inside a git repository the key is the parent of
`git rev-parse --git-common-dir`; elsewhere it is the folder itself. The server opens one project
per key, so two tabs on two worktrees of one repository share one store and one job runner, and
the project's folder is the main checkout. A worktree's own Trainfile is not read: the main
checkout's is.

### Config stays in the repository

The Trainfile and project config are meant to be committed, so they do not move:
`Trainfile`, `opentrain.json[c]`, and `.opentrain/agents`, `.opentrain/skills`,
`.opentrain/commands`, `.opentrain/opentrain.json[c]`. Only what OpenTrain records moves.

### One server per person

One server serves every project: each request names its folder and the server routes it to that
folder's project. A second server on the same data would pick up the same running jobs, so the server
takes an exclusive lock on `~/.opentrain/server.lock` when it starts (`flock` on macOS and Linux,
`msvcrt.locking` on Windows) and keeps it until it exits; the operating system lets go of it when the
process dies, so a crash never leaves it stuck. A second server refuses to start and says which one
has it. A development server beside the real one gets its own home:
`OPENTRAIN_HOME=/tmp/ot-dev opentrain serve`.

### Each chat knows where it started

A chat records the folder it was started in (`directory`), so chats from a worktree can be told
apart from the main checkout's in one project's list.

### Sealed tasks stay sealed

`heldout/` and the event log keep their walls at the new path: the file tools refuse paths under
the project's state (unchanged, they already used it), and the shell sandbox denies every known
project's `heldout/`, `evaluator/` and `opentrain.db` by exact path as well as by pattern.

## Moving existing data: `opentrain migrate`

```
opentrain migrate              this repository: its main checkout and every worktree
opentrain migrate PATH...      these folders (a checkout or its .opentrain/)
opentrain migrate --dry-run    say what would move, move nothing
```

For each old `.opentrain/` that holds data:

- **The database is merged, not replaced.** Objects (chats, messages, jobs, plans) are copied by id;
  one already there wins. Events are appended after the project's own, re-chained so `verify` still
  holds, behind a `store.merged` event that names the source and the last hash of its own chain,
  so the original history stays checkable. The old file is renamed `opentrain.db.migrated`.
- **Files are moved.** A file already in the project with the same bytes stays where it was; an
  index (`*.jsonl`) gains the lines it lacks; any other clash keeps both, the incoming one as
  `<name>.from-<folder>`. Nothing is deleted. `heldout/` keeps mode 0700.
- **Config stays.** `agents/`, `skills/`, `commands/`, `opentrain.json[c]` are left in the repository.
- **It leaves a note.** `.opentrain/MIGRATED` says where the data went and when; a folder with
  that note is skipped next time.

It refuses while an OpenTrain server is running (`opentrain stop` first), since that server may be
writing to the folders being moved. Nothing moves data but this command: a server never moves a
folder by itself, because an older server may still be writing to it.

## Switching projects in the app

The sidebar groups chats by project, every project open with its newest chats and where each stands. The
order is yours: opening a chat, in any project, never moves a project, and the tab goes there without loading
the app again. Drag a project, or use its ⋯ menu, to move or hide it. A folder in the system's temporary place
starts out hidden. The order and what is hidden are in `~/.opentrain/sidebar.json`; nothing in a project
changes. What you folded and which chats you have read are remembered by the browser.

A project's **+** starts a chat in it; **New chat** starts one in the project the tab is on. The **+** beside
Projects opens any folder, git or not, with the system's folder dialog, or a typed path where there is none
(Tab completes). The top bar shows the project's name, and the worktree when the tab came from one.

Two different folders with one name (a repository and a copy of it elsewhere) are two projects: the later one
says which folder it is in. Worktrees of one repository are one project.

A tab that names no folder opens the folder the server was started in, unless that is the home
folder or `/`: the background service starts in the home folder, and neither is a project, so such a
tab opens the project used last instead. The home folder itself cannot be added; any folder in it is fine.

The list is read from each project's event log read-only (`GET /api/projects`), so listing a project
never opens it or resumes its jobs. A folder only looked at, never chatted in, is not listed.
