---
name: artifact/design
description: How to make an artifact page that someone can decide from in a minute. Read it before artifact_make, every time you make a new kind or a page with charts or custom HTML.
---

# artifact/design

An artifact is a page the person decides from. They open it, read the top, glance at the
evidence and click one option. Make every page for that minute.

For the user's sketch style, follow `excalidraw-diagram`. Use hand-drawn outlines for workflows and regular type for labels.
Use the same short `parallel_group` on adjacent flow steps only when independent work is
explicitly intended to run together. Use matching groups in plan_set. A flow is a snapshot.
Do not duplicate the executable plan or keep tool status in the overview. Live already renders
the current work and plan from actual events. Keep approval in `plan set`.

## Where a page goes

A chat is one run, and its panel has five tabs that are always there: Live, Plan, Data, Metrics and
Runs. Plan is the chat's plan itself (`plan set`): never make a page for it. Pages go in the other
four (`tab`), and each one stays current: making the same kind again in the same chat and tab updates
that page in place (the server reuses its id by chat, tab and kind), so a run has one data page that
keeps up, not a new page per step. A page that asks a decision is the exception: it is its own record.

- `live`: update the same page as the work changes. The app already sketches recent activity and
  shows live jobs. Use the page to explain the work behind those actions. Start with the question
  and the first useful evidence. Replace the main visual when the phase changes. For example,
  show a source-to-target example during preparation, then the data funnel, then a comparison
  against the baseline. Keep flow labels short, use only real steps and mark their actual states.
  Carry forward the key finding and next action. Keep older detail in Data, Metrics or Runs.
  Update at meaningful discoveries, blockers and completion, never for each log line.
  In a research chat (a question, a comparison of papers or recipes, a diagnosis) the page is the
  answer and its sources: no prices, no training route and no "a priced plan is coming" unless the
  person asked for a run. When the work is done, end on the answer, not on an idle "nothing running".
- `data`: the data recipe in pictures: where examples come from (a `funnel`), what was held back and
  why (`bars`), a few examples side by side (`samples`), how big they are.
- `metrics`: did it work: the scores against the base on the same sealed tasks (`chart` bar), where
  it got better and worse (`table`), how many tokens and seconds it takes.
- `runs`: the training recipe and its compute: method and settings (`stats`), the curves (`chart`
  line), cost against the estimate.

The tabs already show the live numbers (tasks, attempts, scores, jobs, costs, the paired
comparison). A page adds what they cannot: the reading of the numbers and the decision. Never
restate a number differently from the tab beside it. A page without a tab opens as a tab of its own;
that is for the rare page that fits none of the four.

## Pictures, not prose

The page explains with pictures; words mostly label them. A plan is a `flow` (one box per step, with
its cost and time). Counts that narrow (sessions, then requests, then tasks) are a `funnel`.
Comparisons are `bars` or a `chart`. Before writing a paragraph, ask whether a picture would say it
better, and draw that instead. Usually that means a summary of a sentence or two, one or two pictures
and a short line of text. It is your call: some pages need more words (a caveat that changes the
decision, a step that needs explaining), and then write them, plainly and short.

## Order of the page

1. **Title**: what it is, in their words. "Qwen3.5-0.8B on your 6 held-out tasks", not
   "Evaluation report".
2. **Summary** (one or two sentences): the answer to the question the page exists for.
3. **One callout** when something needs their attention before they decide: a risk, a cost, a
   reason the numbers are weak. Tone `warn` or `bad` for that, `good` when the news is the
   point. One per page; two at most. Never decorate with callouts.
4. **Stats**: three or four numbers that carry the decision, each with a short note saying what
   it is out of ("12 of 14", "median; 90% under 4,100").
5. **Evidence**: a chart, a table or a side-by-side, most important first (regressions before
   wins, failures before passes).
6. **How it was made**: one short `text` block at the end, only if it changes how the numbers
   should be read.

The decision goes in `decision`, not in the page: the app shows it as buttons under the page.

## Blocks

- `flow`: `steps: [{label, note?, cost?, time?, state?}]`, one box per step in order; `state` is
  `done`, `running`, `todo` or `skip`. Labels are a few words ("Score the base"), notes one short
  line, `cost` and `time` the step's own ("~$0.40", "15 min").
- `funnel`: `items: [{label, value, note?}]`, largest first, each a subset of the one above
  (sessions read → changed code → requests to learn from → tasks). A zero shows red.
- `text`: one or two short sentences, only what no picture can show. `**bold**`, `` `code` `` and
  `[links](https://...)` work.
- `stats`: `items: [{label, value, note?, tone?}]`. Labels are a few words. Values are the
  number itself ("31%", "$0.42", "1,206"), not a sentence.
- `bars`: `items: [{label, value, max?, note?, tone?}]` for a ranked count (repos, tool calls,
  reasons). Sort largest first. One scale per group: give the same `max` when it matters.
- `chart`: `kind: line | bar`, `series: [{name, points: [[x, y], ...]}]`, plus `title`, `unit`
  ("%", "s", "$"), `x_label`, `y_label`, `note`, `max`. Use `line` for anything over steps or
  time (loss, reward, cost so far), `bar` to compare a few named things (base vs trained, model
  vs model). Up to five series. The y axis starts at zero unless you pass `zero: false`, which
  you do only for loss-like curves where the shape is the point.
- `table`: `columns`, `rows`. Cells reading pass/fail, yes/no, fixed/regressed become coloured
  chips; numbers right-align by themselves. Keep cells short; put long text in `samples`.
- `samples`: side by side, `left_label/left` and `right_label/right`: a request and what the
  model did, base answer vs trained answer, before vs after.
- `list`: a few short items. If order matters, say so in the title.
- `callout`: `tone: good | warn | bad | info`, `title`, `text`.
- `html`: your own static HTML and CSS, when none of the above shows it well (a timeline, a
  diagram, an annotated diff). See below.

## Making it read well

- Real numbers from tools only. Never estimate a number that a tool can tell you, and never
  round in a way that changes the story (3 of 6 is 50%, not "about half").
- Say what each number is out of. "5 passed" means nothing; "5 of 6 held-out tasks" decides.
- Small samples: when fewer than about 10 tasks decide something, say that one task is a large
  share and a difference of one or two can be chance.
- Name things the way the person knows them: their repo names, their words for the work, the
  model they picked. Never internal ids unless they asked for them.
- Short labels, plain verbs, no hype. "Fails on CSS-only changes", not "Struggles with styling
  tasks".
- Write the page for both light and dark: let the page's own colours do it (below).

## Custom HTML

Use an `html` block only when the standard blocks cannot show the thing. It is drawn inside
the page, which has no scripts and loads nothing from outside: no `<script>`, no external images,
fonts or stylesheets, no forms, no iframes. Inline SVG and a `<style>` element are fine.

- Use the page's colour variables so it reads in light and dark: `var(--ink)` text,
  `var(--muted)` and `var(--faint)` secondary text, `var(--line)` hairlines, `var(--soft)` and
  `var(--raised)` surfaces, `var(--c1)` to `var(--c5)` for series, `var(--good)`, `var(--warn)`,
  `var(--bad)`, `var(--info)` for meaning. Never a fixed colour that only works on white.
- Fonts: `var(--display)` for headings, `var(--text)` for text, `var(--mono)` for code.
- Prefix your class names (`.tl-`, `.diff-`) so your CSS cannot restyle the rest of the page.
- Lay out with flex or grid and `gap`. It must fit a phone: nothing wider than the screen except
  a table or diagram inside a container with `overflow-x: auto`.
- In SVG, use a `viewBox`, leave room for the outermost labels, place every mark with one scale,
  and give every shape an explicit `fill`.
- Everything visible at rest: no animation needed to see the content.

## Never

- Held-out task content, or a model's answers to it, in any artifact.
- A credential, a token or an absolute path from the person's machine.
- Emoji as decoration, "01 / 02 / 03" numbering on things that are not a sequence, or a card
  around every block.
- A second question in chat about what the page asks: the page asks it.
