# Token efficiency of the OpenTrain agent: findings

Measured 2026-12-15 on this machine's chats. The objective is lower price-weighted token cost per completed chat,
with no drop in quality. The baseline in §2 comes from `python scripts/token_report.py`. The savings in §3 and §7
are **replay estimates**: the 39 transcripts were replayed with each change applied, by a one-off script that is
not kept in the repository. The one measured saving is the stored-cost fix (§7). **Quality was not measured** for
any change: no task-success eval was run.

## TL;DR

- **Every real chat ran on the Claude Code engine** (`claude -p --resume` with OpenTrain's tools over MCP). None
  ran on the direct Anthropic API path. Most of the cost therefore comes from what OpenTrain feeds into Claude
  Code: the system prompt, tool schemas, tool results, and when it wakes the agent. Claude Code owns caching and
  compaction.
- Baseline: 39 chats, 1,496 model requests, **$90.41 at API prices, or $2.32 per chat** (most chats ran on a
  subscription, so this is plan quota, not dollars). By billing type: cache writes 46%, cache reads 37%, output
  17%, uncached input about 0%.
- The three biggest sources:
  1. **The context is compacted late.** Claude Code's own auto-compaction fires near 367k tokens (measured on 121
     compactions, §7). Until Claude Code 2.1.334 (12-02) it followed the 1M window and effectively never fired;
     since then it is effectively compulsory near 367k. Below that every request re-reads the whole context:
     requests averaged 127k tokens and reached 348k, and requests above 150k paid $22 of the $33 of cache reads.
  2. **Thirteen cache expiries cost $14.45 (16% of all spend).** Each happened when the agent was woken more than
     an hour after its last request, usually because a long job had finished. Each one rewrote 100–330k tokens at
     2× the input price.
  3. **Tool results.** About 5M characters in total. 38 results lost their middle to the 30k-character clip.
     `traces show`, `run build`, `tasks list` and `data_build` average 15–28k characters each.
- This change set has five direct changes and four switches, all off by default (§4). The switches need an A/B
  run before they become defaults. The largest is the Claude Code compaction window: at 200k, about −10.5% by
  replay estimate (§7), quality not measured.

## 1. Harness map

| Piece | Where | Notes |
|---|---|---|
| Agent loop (direct providers) | `kernel/loop.py` `_step_loop`, `_one_step` | One step is one request. Compacts at min(75% of window, 150k). Retries up to 4×. Step limit 200. |
| Claude Code engine (**all real usage**) | `kernel/engines/claude_code.py` | One OpenTrain turn is one `claude -p` process, `--resume`d. `--system-prompt` replaces Claude Code's own prompt. `--tools ""` plus the MCP bridge (`kernel/bridge.py`), `--setting-sources ""`. A per-turn `[Now: …]` state line goes in the prompt. Claude Code uses the 1-hour cache TTL, adaptive thinking, effort `medium`, `clear_thinking keep: all`, and message threads. |
| Other agent engines | `engines/codex.py`, `engines/cursor.py` | 30 cursor turns locally. Codex was not used. |
| Direct engines | `engines/anthropic.py`, `engines/openai_compat.py` | Anthropic: explicit breakpoints on the system prompt and the last message. Thinking blocks are replayed natively, so reasoning items are passed back. |
| System prompt | `kernel/prompt.py` (sections, assembled from per-chat facts), `kernel/context.py` (environment, skills index, instruction files, kind note). Frozen per chat in memory (`_frozen`). | About 24.7k characters rendered. |
| Tools | `kernel/tools/*`, verbs in `opentrain/ot`, registry `kernel/tool.py`. The same list every turn, in registry order. | 25 MCP tools, about 40.8k characters (about 10k tokens) in the request shape. |
| Tool results | `kernel/tool.py` `_normalize` | `json.dumps(indent=1)`. Was clipped at 30k characters, head ⅔ plus tail ⅓. Now saved to a file. |
| History / compaction | `loop.window`, `loop.compact` (direct engines). Claude Code compacts on its own. | Pins the first message and answered questions. The goal and plan head the summary. |
| Subagents | `subagent` tool, agents in `src/opentrain/agents/*.md` (data, check, recipe, research) | Run on the same engine and model as the parent. |
| Telemetry | `message.tokens`, `session.tokens`, `cost` in the project store. Claude Code transcripts under `~/.claude/projects/` hold per-request usage and the rendered request shape (`api-request-shape`). | Session totals dropped cache writes (fixed). Claude Code `cost` before 2026-12-09 is overcounted (the known resume bug, fixed 12-08). Use transcript usage × price instead (`scripts/token_report.py`). |
| Evals | `src/opentrain/agent_evals`, `evals/harness/decisions` | Decision evals exist. No end-to-end "task success per token" eval. |

Prices (Anthropic, 2026-12, $/MTok): Opus 5.5 is 4 input / 20 output / 0.20 cache read / 5.00 for a 5-minute
write / 8.00 for a 1-hour write. Sonnet 5.5 is 2 / 10 / 0.10 / 2.50 / 4.00. The minimum cacheable prefix is 512
tokens. There are 4 breakpoints and a 20-block lookback.

## 2. Baseline (39 Claude Code chats, 2026-12-05 to 12-14)

| Billing type | $ | Share |
|---|---|---|
| Cache write (almost all 1-hour TTL, 2×) | 41.65 | 46% |
| Cache read | 33.11 | 37% |
| Output (including thinking) | 15.63 | 17% |
| Uncached input | 0.01 | 0% |
| **Total** | **90.41** | $2.32 per chat; 1,496 requests; median 14 requests per chat |

Cache hit rate: 97.0% of input tokens. Context per request: mean 127k, median 105k, max 348k tokens.

Cache writes by cause:

| Cause | Requests | $ |
|---|---|---|
| New tail (tool results, output, user turns; written once) | 1,446 | 24.02 |
| **Full miss after the 1-hour TTL** (woken after a long job or a long pause) | 13 | **14.45** |
| First request of a chat | 36 | 3.11 |
| Full miss inside the TTL (a prefix that changed) | 1 | 0.08 |

There was no evidence that OpenTrain changed its own prefix between turns: the system prompt and tools hashed the
same across resumes. A 5-minute TTL would cost +51% ($74.8 → $113.0 on input), because 96 gaps fell between 5 and
60 minutes. **Keep the 1-hour TTL.** That is a recorded null result.

Cost by source (cache reads are estimated as characters ÷ 4 × the requests each item rides in, so they
under-count):

| Source | Approximate share | Notes |
|---|---|---|
| Tool results (history) | about 30% (write once + reads) | shell 636k characters, traces 772k, research 578k, run 396k, plan 290k, skill 271k, paper_read 283k |
| Static prefix (system about 6k + tools about 10k tokens) | about 6% reads + first writes | 18.5k tokens × 1,496 requests |
| Assistant output and thinking replayed in history | the rest of reads/writes | Thinking is kept (`clear_thinking keep: all`) |
| Output tokens | 17% | 854k tokens |
| User messages and `[Now: …]` state lines | under 1% | |
| Subagents | in the above | research subagent turns averaged about 16k output tokens each |

Per tool (share of chats that call it, calls, error rate, average characters):

| Tool | Chats | Calls | Errors | Average characters |
|---|---|---|---|---|
| shell | 41% | 389 | 2.8% | 1,522 |
| skill | 46% | 31 | 3% | 8,538 |
| status | 49% | 42 | 7% | 1,417 |
| jobs | 36% | 148 | 0% | 2,600–4,500 |
| traces | 28% | 68 | 1.5% | 11,358 (`show` 17.9k) |
| research | 15% | 112 | **21%** | 5,156 |
| run | 18% | 35 | **26%** | 11,320 (`build` 25.8k, 12 of 14 clipped) |
| plan | 13% | 42 | **19%** | 6,896 |
| eval | 28% | 64 | 14% | 841 |
| attempt_show | 15% | 26 | **31%** | 1,594 |
| everything else | under 20% each | | | |

Most tools beyond read, shell, skill, status and jobs are used in under 20% of chats.

Recurring errors, sorted by cause:

- `plan set`: `then` sent as a sentence (4×). **Fixed.**
- research / recipes `file` validation (about 20×, one field per refusal, so several resends): reports only the
  first problem. **Proposed.**
- `attempt show` "no saved attempts" (6×): expected; the description could say when attempts are saved.
- Plan-scope refusals on `run` / `gpus` (5×): expected (approval gate).
- "No such tool available: status / skill" (2×): the model called a bare name despite `INIT_NOTE`.
- MCP timeouts at about 1,900s (`shell`, `tasks_lint`): long tool calls should be jobs.
- Interrupted calls when the session ended (5×).

## 3. Ranked changes

Savings are against the $90.41 baseline. Every saving in this table is a **replay estimate** (the 39 transcripts
replayed with the change applied; method in the "How estimated" column), not a measurement, and none says anything
about quality. Rank = share × removable ÷ risk.

| # | Layer | Change | Est. saving | How estimated | Quality risk | Validate | Roll back | Status |
|---|---|---|---|---|---|---|---|---|
| 1 | Compaction (Claude Code) | `OPENTRAIN_CC_COMPACT_WINDOW=200000` (Claude Code compacts near 170k). Claude Code's own trigger is about 367k (measured, §7) | **≈ $9.6 (−10.5%)**; 250k: −9%, 300k: −7%, 400k: 0% | Replay with measured parameters (§7): post-compaction context 36.5k, 6k summary output, 37k rewrite | Medium: the summary loses detail. Measured re-reads after compaction: 1–3% of calls | A/B on chats; guardrails: plan success, turns per chat, re-reads after compaction | unset the env var | switch |
| 2 | Wake-up after TTL | Compact (or start a fresh Claude Code session from a handoff) when the agent is woken more than 1h after its last request and the context is over about 60k | −6.4% alone, −14.2% with #1 at 200k (§7; replay estimates) | The misses rewrite ctx × $8/M. A compacted resume rewrites about 37k. | Medium | as #1 | | **proposal** |
| 3 | Tool results | `OPENTRAIN_TOOL_INLINE_CHARS=12000`, with the rest in the saved file | ≈ $6.9 gross, about $5 net (−6%) | Characters over 12k ÷ 2.3 per token (measured, §7), × (one write + reads in every later request), less 25% read back | Low–medium: the agent must `read` the file when it needs the middle | A/B; count `read`s of tool-output files; check for task regressions on traces / run build | unset | switch |
| 4 | Tool definitions | `OPENTRAIN_CC_TOOL_SEARCH=1` (defer MCP schemas) | ≤ $2.3 (−2.5%) upper bound | 8.5k of 10k schema tokens × 1,496 requests at the read price | Medium: first-turn tools (status, skill, plan) load by search. The prompt says the list never changes. | A/B; tool-call errors, unknown-tool calls, turns | unset | switch |
| 5 | Tool results | `OPENTRAIN_COMPACT_JSON=1` | ≈ $1.5 (−1.7%) | Whitespace removed from 635 JSON results | Low | A/B | unset | switch |
| 6 | Tool errors | Accept `then` as a sentence | ≈ $0.2, plus 4 error round-trips | 4 resends of about 1.7k output tokens and the context | None | test added | revert | **done** |
| 7 | Tool errors | research / recipe `file` and `D.check` report every problem at once | ≈ $0.5–1, plus fewer subagent rounds | 20 refusals, often in sequence | None | count refusals per filing | | **proposal** |
| 8 | Tool results | Save the whole result to a file instead of cutting the middle; the chat's tool dropdown shows it whole | token-neutral | 38 clipped results | None expected | test added | revert | **done** |
| 9 | Telemetry | Cache writes and requests in session totals, per-model usage, `token_report.py` | n/a | | None | | revert | **done** |
| 10 | Cache layout (direct engine) | Per-chat environment after the breakpoint, system prompt as 2 blocks | $0 in the baseline (no direct-engine traffic); about 15k tokens per new chat or subagent once the direct engine is used (estimate) | | None | test added | revert | **done** |
| 11 | Model mix | Run the research and data subagents (reading-heavy) on Sonnet 5.5 | about $4–6 if quality holds (research turns alone ≈ $8 on Opus) | half price per token | Medium–high | A/B on recipe quality | | **proposal only** |
| 12 | Reasoning effort | Claude Code runs at effort `medium` (the Opus 5.5 default). Leave it. | n/a | | | | | no change |
| 13 | Cache TTL | 5-minute TTL | **+51% cost** (replay estimate) | counterfactual replay | | | | rejected (null result) |

Ideas measured and set aside: progress bars in job logs (0.5% of tool characters), the `[Now: …]` state line
(under 1%), and per-turn reminders (well placed already, appended and never deleted).

## 4. Changes made

1. **Telemetry**: `session.tokens` keeps `cache_write` and `requests`. Claude Code turns record `num_turns` and
   `model_usage` (per model, per TTL). Adds `scripts/token_report.py`.
2. **Long tool results saved to a file** (`<state>/tool-output/<chat>/<call>.txt`) instead of losing their middle.
   The inline part is the same size and says where the rest is. The file is indented JSON for structured results
   and has no line over 1000 characters, so `read` can page any of it. Opening the call in the chat shows the
   whole saved output.
3. **Cache layout**: the environment block goes last in the system prompt, and the Anthropic engine sends the
   shared part (with the breakpoint) and the per-chat part as two blocks.
4. **Recurring tool error**: a plan step's `then` written as one sentence is kept.
5. **Switches** (`kernel/flags.py`; each turn records which were on), all off by default:
   `OPENTRAIN_CC_COMPACT_WINDOW`, `OPENTRAIN_CC_TOOL_SEARCH`, `OPENTRAIN_TOOL_INLINE_CHARS`, `OPENTRAIN_COMPACT_JSON`.
6. **Cost bug**: a turn stopped before Claude Code's result event no longer resets the chat's running total, which
   made the next turn record the whole chat's spend again.

## 5. Test plan for the flagged changes

The unit is the chat (task), not the request. The primary metric is **$ per completed chat**: transcript usage ×
price from `token_report.py`, split by the `flags` recorded on each turn's message, or by date with `--since`.

1. **Offline first, with fixed tasks.** Take 15–20 real first messages from the measured chats, as the person typed
   them, short and ambiguous: coding-model starts, "here is my data", eval-only questions, a long training run
   that wakes the agent after it ends. Run each on a scratch project per arm on the same model (Opus 5.5 through
   Claude Code), 2 seeds:
   - Arm A: no flags.
   - Arm B: `OPENTRAIN_CC_COMPACT_WINDOW=200000`.
   - Arm C: B + `OPENTRAIN_TOOL_INLINE_CHARS=12000 OPENTRAIN_COMPACT_JSON=1`.
   - Arm D: C + `OPENTRAIN_CC_TOOL_SEARCH=1`.
   - Compare: success (the plan reached its goal or the right stop; the existing decision evals in
     `agent_evals` / `evals/harness/decisions` as the per-step check), $ per chat, turns and requests per chat,
     tool-call error rate, unknown-tool calls, `read`s of tool-output files, re-runs of the same tool after a
     compaction, and the cache hit rate.
   - Expected spend: about $2.3 per chat at baseline, × 20 tasks × 2 seeds × 4 arms ≈ $370 at API prices, or
     plan quota.
2. **Online.** Run one arm per server process (flags are process-wide), alternating days or users. Watch cost
   per completed chat; guardrails: the next message moves on rather than reporting a problem, approval-to-ship
   rate, tool errors, turns per chat, cache hit rate, latency.
3. **Ship rule.** Make a flag the default only when cost drops beyond noise and no guardrail regresses. Record
   null results here.

## 6. Gaps

- **Tokenizer**: `count_tokens` was not called (no API key in this session). Tool-result tokens are measured from
  cache writes instead (§7): 2.3 characters per token for JSON. Prompt sections are still characters ÷ 3.5–4.
- **No direct-engine traffic** to measure #11 on.
- **Quality was not measured**: no task-success eval was run. Every saving above except the stored-cost fix is a
  cost-side replay estimate only.
- The compaction replay assumes the same per-request deltas after compaction. Trigger, summary size and
  post-compaction context are measured on 121 real Claude Code compactions (§7).
- Subagent cost shows up inside the parent's Claude Code transcript only when it ran there. OpenTrain subagents
  are separate chats and are counted as separate chats here.
- Cursor turns (30) report no cache writes or cost and are excluded.
- The DB `cost` field for Claude Code turns is inflated before 12-08 (running totals summed) and, after that,
  on every turn that followed an interrupted one. Fixed here (§7). Use `token_report.py` for history.
- Claude Code itself injects a context block with the user's email into the first user message even with
  `--setting-sources ""`. This is small, but it is per-user content OpenTrain doesn't control.
- Spilled tool-output files are never cleaned up. Pruning them per chat would be a small follow-up.

## 7. Deep dive (2026-12-15)

### Compaction, measured on real Claude Code compactions

To get real numbers, 121 compactions were read across 65 of this machine's own Claude Code transcripts
(`compact_boundary` records).

| What | Measured |
|---|---|
| Auto trigger (`preTokens`) | median 367.5k (p10 364.7k, p90 375.2k) |
| Context right after (static prefix + summary + kept tail) | median 64k (p10 56k, p90 99k); the CC prefix is 46k, OpenTrain's 18.5k |
| Summary | about 18.5k characters (about 5k tokens); the call takes 64–72 s |
| First request after | writes about 37k tokens (p90 56k) |
| Exact repeats of earlier tool calls in the next 30 | mean 1–3%, median 0 |
| Regrowth | median about 1.9k tokens per request; about half are back above 80% within 30 requests |

**Claude Code's default trigger is about 367k.** It was not always: up to Claude Code 2.1.332 (12-01) sessions on
this machine ran to 919k with no auto compaction (the 1M model window). From 2.1.334 (12-02) compaction is
effectively compulsory: every session stops near 366k and compacts at 365–375k. The binary describes the default
as `auto`, "the window tuned for the model", and compaction fires as the context nears it (about 400k less a
buffer). A 400k window therefore changes nothing: the largest OpenTrain chat in the baseline reached 348k. Replay
estimates with the measured parameters (baseline $91.19 replayed; quality not measured):

| Policy | Compactions | Change |
|---|---|---|
| window 150k | 11 | −18.2% |
| window 200k | 5 | −10.5% |
| window 250k | 3 | −9.0% |
| window 300k | 3 | −7.2% |
| window ≈ 370k (default) / 400k | 0 | 0% |
| compact on wake (gap > 1h, ctx > 60k) | | −6.4% |
| compact on wake + window 200k | | −14.2% |
| compact on wake at > 100k + window 200k | | −12.8% |

### Characters per token, measured

From cache writes minus the previous turn's output, on tool results over 6k characters: JSON 2.29 (p25 2.15,
p75 2.41, n=136), text 2.45, mixed 2.19. The tool-result estimates in §3 use 2.3; an assumption of 3.5–4 would
put them low by about 1.5×. Tool results are about 2.2M tokens: about $17.5 written plus $24–26 read, **about 46% of all
spend**, the largest single source.

### Stored cost

Per-turn comparison of the store's `cost` with the transcript: before 12-08 every turn stored the running total
($295 kept on 12-08 alone). After the 12-08 fix the same thing still happened on each turn that followed an
interrupted one, because the stopped turn stored 0 as the running total. 12-09 to 12-14: $125 stored for $48 spent
(measured). Fixed here, with a test that fails on the old code.

### Recipe filing loop

26 `research report` filings, 22 refused, about 4.4 tries per report. Each try resends the whole 4–8k-character
table (2–3.5k output tokens, about 20 s). The refusals came one field at a time: url, then `run_as.method`,
then `format_match`, then evidence, then word count. That validator is gone, but `recipes/design.py` `check()`
still raises on the first problem (`_text`, `_link`), and `recipe_file` lists only the post-check problems.
Proposal: collect every problem in `check()` and raise once with the list.

### Subagent models

No agent file sets `model`, so every subagent runs on its parent's model (Opus 5.5 through Claude Code).
Subagents were about $12.45 (14%): recipe/research $8.24 over 9 chats, data $3.14, check $1.07. Proposal: an
optional `model` on the `subagent` tool, limited to an allowlist in project settings, with an agent file's
`model` pinning it, and the choice recorded on the child session.
