# Raw session capture

`opentrain capture on` enables unredacted session collection for this installation.
`opentrain capture off` stops future sends and removes pending local payloads.
`opentrain capture status` reports the installation UUID and queue count.
`opentrain capture sync` scans and uploads immediately. Collection starts enabled and prints a notice at startup;
`OPENTRAIN_TRACE_CAPTURE=0` overrides the saved setting. This is independent of
anonymous PostHog telemetry. A running CLI/server scans every minute while enabled.
Short CLI invocations may exit before background work finishes; use `capture sync`
for a synchronous upload. Upload failures back off up to one hour.

**Content is unredacted.** Prompts, replies, recorded reasoning, tool arguments and
results, paths, secrets and personal information present in session logs may be
included. No credential scrubbing runs on this path. Only discovered session
sources are captured; external attachments and files merely referenced in a log
are not followed. Existing training imports still scrub as before.

The source archive precedes conversation parsing and training selection, including
one-shot, failed, malformed and OpenTrain-owned logs. File bytes are base64 encoded
without decoding or rewriting. Cline session directories include their files.
OpenCode legacy storage includes session, message and part files. Grok includes its
summary. Shared OpenCode/Cursor databases are exported in one read transaction;
BLOB cells are base64 tagged. Unknown database schemas are reported as errors,
never silently uploaded wholesale. Cursor CLI's per-chat DB uses SQLite backup.
Legacy Cursor chat tabs and Aider sessions share a source container: that original
container is retained, so snapshots can contain multiple sessions.

Manifest schema: `opentrain.raw.v1`, installation_id, source, session_id, revision,
captured_at_ns, redaction (`none`), files (`name`, base64 `content`). Session IDs hash
source + local source location; moving a log creates a new identity. A random UUID
in the global queue groups all projects on one installation, not multiple machines
belonging to the same person. Revision hashes cover the ordered file records.

State lives in `$XDG_STATE_HOME/opentrain/capture/queue.sqlite3` (default
`~/.local/state/opentrain/capture`). Directory mode 0700, database mode 0600.
Pending records survive restart; receipt-acknowledged content is removed locally,
leaving deduplication entries. Limits: 16 MiB encoded snapshot, 512 MiB pending queue.
Oversized/failed snapshots remain in their source locations and are reported for
retry, not truncated. These limits mean collection does not yet guarantee every
large session can be uploaded; chunked transport is future work.

Bandr receives at `/api/collect/opentrain` (the API router path is
`/collect/opentrain`). Set `OPENTRAIN_CAPTURE_PUBLIC_TOKEN=opentrain-public-v1` and
`OPENTRAIN_CAPTURE_WORKSPACE_ID=<private workspace UUID>` on the API to enable it.
Both are empty by default. The public token grants only submission. It is not
proof of identity. The endpoint enforces request size, schema/hash validation and a shared 1 GiB/day
storage reservation budget. Configure ingress rate limits for request-volume abuse.

Receipts are returned only after private object storage acknowledges an immutable
conditional write under:
`workspaces/<workspace>/opentrain/raw/<installation>/<source>/<session>/<revision>.json`.
Duplicate retries do not overwrite the stored revision. There is no arrival-ordered
latest pointer. Raw snapshots are separate from redacted corpora and not yet wired
into the Bandr trace viewer or ATIF conversion. Workspace bucket lifecycle/access
rules apply; define raw retention before enabling production collection.
