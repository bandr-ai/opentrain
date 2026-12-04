# Where OpenTrain keeps its data

## The problem

Until now OpenTrain kept everything in `.opentrain/` inside the folder the server was started from.
Every folder had its own chats, jobs, sealed tasks and models. A git worktree is its own folder, so
each new worktree started empty, and one person's history ended up split across several checkouts.
Where you started OpenTrain decided what you could see.

## What changes

Data lives in one place per person, the OpenTrain home, and a project is a repository, not a folder.

```
~/.opentrain/                          OPENTRAIN_HOME moves it (tests, a second dev server)
  projects/
    opentrain-3fa91c2e/                one per repository: <folder name>-<8 hex of its key>
      project.json                     the repository's root, its name, the folders it was opened from
      owner.lock                       held by the one server that has this project open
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

### One server per project

Two servers on one project would both pick up the same running jobs. The server that opens a
project takes an exclusive lock on `owner.lock` (`flock` on macOS and Linux, `msvcrt.locking` on
Windows) and keeps it until it exits; the operating system lets go of it when the process dies, so
a crash never leaves it stuck. A second server asked for that project answers 409 with the pid and
address of the one that has it. To run a development server beside the real one, give it its own
home: `OPENTRAIN_HOME=/tmp/ot-dev opentrain serve`.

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
writing to the folders being moved.

The server also migrates a folder by itself the first time it opens a project whose checkout still
has an old `.opentrain/opentrain.db`, so most people never run the command.

## What this borrows

From T3 Code (pingdotgg/t3code): one home with an override (`T3CODE_HOME`), a single owner of the
home's database enforced by a lock rather than by convention, and a project identified by its
repository rather than by the path it was opened at.

## Next: switching projects in the app

The server already holds several projects and each browser tab names its own. What is missing is
a way to pick one: a project menu listing every project under `~/.opentrain/projects/` (name,
path, last opened, chats), and an "open folder" field that takes a typed path with completion,
since a web page cannot read a path from the system's folder dialog. That is the next PR.
