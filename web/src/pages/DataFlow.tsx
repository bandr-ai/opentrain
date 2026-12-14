import { Fragment } from "react";
import { Manifest, ManifestStep, plural, RowRef, RowView, stepTitle } from "../evidence";
import "./data.css";

// The Data tab's account of one built training set, read from its manifest: where the rows came from, what each
// recipe step did to them, what came out, what was held out, what was excluded and why, a row before and after
// a step rewrote it, and the first rows of the training file. Held-out rows are counts and ids only.

const NO_TEXT = new Set(["decontaminate", "sealed"]);
const num = (n: number | null | undefined) => (n == null ? "—" : Math.round(n).toLocaleString());
const short = (s: string | null | undefined, n = 12) => (s ? s.slice(0, n) : "—");

export function outputLabel(m: Manifest) {
  const o = m.output!;
  const n = o.count ?? 0;
  if (o.kind === "rl") return o.tasks != null ? `${plural(o.tasks, "RL environment")}` : `${num(o.count)} ${o.unit}`;
  if (o.kind === "dataset") return plural(n, "example");
  return o.unit === "requests" ? plural(n, "SFT example") + " (one per request)" : plural(n, "SFT example");
}

/** One sentence: what this chat learns from, how much survived, what is held out. */
export function dataAnswer(m: Manifest): string {
  const o = m.output!;
  const rowsIn = m.sources.reduce((a, s) => a + (s.count ?? 0), 0);
  const srcs = m.sources.length === 1 ? m.sources[0].kind : `${m.sources.length} sources`;
  const excluded = m.exclusions.reduce((a, e) => a + e.count, 0);
  const parts = [`${outputLabel(m)} built from ${rowsIn ? `${rowsIn.toLocaleString()} rows of ` : ""}${srcs}`];
  if (excluded) parts.push(`${excluded.toLocaleString()} excluded for ${plural(m.exclusions.length, "reason")}`);
  const h = m.split?.heldout;
  const tail = h ? ` ${plural(h, "held-out task")} stay${h === 1 ? "s" : ""} out of training for scoring.` : "";
  return `${parts.join("; ")}.${tail}${o.kind !== "rl" && (o.count ?? 0) > 0 && (o.count ?? 0) < 50 ? " A set this small can show whether training runs, not a reliable gain." : ""}`;
}

export function DataFlow({ m }: { m: Manifest }) {
  const steps = m.recipe?.steps || [];
  const rowsIn = m.sources.reduce((a, s) => a + (s.count ?? 0), 0) || steps[0]?.in || 0;
  const max = Math.max(1, rowsIn, ...steps.map((s) => s.out ?? 0), m.output?.count ?? 0);
  const w = (n: number | null | undefined) => `${Math.max(0.6, ((n ?? 0) / max) * 100)}%`;
  const split = m.split;
  const train = m.output?.kind === "rl" ? m.output.tasks : split?.train ?? m.output?.count ?? null;
  const held = split?.heldout ?? null;
  const oc = split?.overlap_check;
  return (
    <section className="df" aria-label="How the training data was built">
      <ol className="df-flow">
        {m.sources.map((s) => (
          <li key={s.name} className="df-row df-src">
            <div className="df-k"><span className="df-tag">Source</span><b>{s.kind}</b>{s.kind !== s.name && <span className="df-id mono">{s.name}</span>}</div>
            <div className="df-bar"><i style={{ width: w(s.count) }} /></div>
            <div className="df-n"><b>{num(s.count)}</b><span>rows in</span></div>
          </li>
        ))}
        {steps.map((s, i) => <StepRow key={`${s.step}-${i}`} s={s} width={w(s.out)} />)}
        {m.output && (
          <li className="df-row df-out">
            <div className="df-k"><span className="df-tag">Output</span><b>{outputLabel(m)}</b>{m.output.kind === "rl" && m.output.count != null && <span className="df-id">{num(m.output.count)} {m.output.unit}</span>}</div>
            <div className="df-bar"><i style={{ width: w(m.output.kind === "rl" ? m.output.tasks : m.output.count) }} /></div>
            <div className="df-n"><b>{num(m.output.kind === "rl" ? m.output.tasks : m.output.count)}</b><span>{m.output.kind === "rl" ? "environments" : "examples"}</span></div>
          </li>
        )}
      </ol>

      {split && (
        <div className="df-split" aria-label="Train and held-out separation">
          <div className="df-split-h"><span className="df-tag">Split</span>{split.split_id && <span className="df-id mono" title="Split id: the hash of the held-out task ids">split {short(split.split_id)}</span>}</div>
          <div className="df-split-grid">
            <div className="df-side">
              <b>{num(train)}</b><span>{m.output?.kind === "rl" ? "training environments" : "training examples"}</span>
            </div>
            <div className="df-wall" aria-hidden="true" />
            <div className="df-side held">
              <b>{num(held)}</b><span>held-out tasks · scoring only</span>
            </div>
          </div>
          <p className="df-check">
            {oc?.ran
              ? <><span className="df-ok" aria-hidden="true">✓</span> Overlap check ran: {oc.dropped ? `${plural(oc.dropped, "row")} removed (${oc.method || "matched a held-out task"})` : "no training row matched a held-out task"}.</>
              : <><span className="df-unk" aria-hidden="true">?</span> No overlap check recorded for this build: training rows were not compared against the held-out tasks.</>}
            {" "}Held-out text is never shown here.
          </p>
        </div>
      )}
    </section>
  );
}

function StepRow({ s, width }: { s: ManifestStep; width: string }) {
  return (
    <li className="df-row">
      <div className="df-k"><b>{stepTitle(s.step)}</b><span className="df-id mono">{s.step}</span></div>
      <div className="df-bar"><i style={{ width }} /></div>
      <div className="df-n">
        <b>{num(s.out)}</b>
        <span>
          {s.dropped ? <em className="df-drop">−{s.dropped.toLocaleString()}</em> : null}
          {s.added ? <em className="df-add">+{s.added.toLocaleString()}</em> : null}
          {!s.dropped && !s.added ? (s.changes.length ? "rewrote" : "no change") : null}
        </span>
      </div>
    </li>
  );
}

export function Exclusions({ m }: { m: Manifest }) {
  if (!m.exclusions.length) return null;
  const total = m.exclusions.reduce((a, e) => a + e.count, 0);
  const sorted = [...m.exclusions].sort((a, b) => b.count - a.count);
  return (
    <section className="df-sec">
      <h2>Excluded · {total.toLocaleString()}</h2>
      <p className="df-note">Each row is counted once, at the first step that removed it. Examples are the first rows each step removed, not a hand-picked set.</p>
      <ul className="df-excl">
        {sorted.map((e, i) => (
          <li key={i}>
            <details>
              <summary>
                <span className="df-excl-n">{e.count.toLocaleString()}</span>
                <span className="df-excl-r">{e.reason || "no reason recorded"}<small className="mono">{e.step === "build" ? "before the recipe" : e.step}</small></span>
                <span className="disclosure-caret" aria-hidden="true">▸</span>
              </summary>
              <div className="df-excl-ex">
                {e.examples.length === 0 && <p className="faint small">No example rows were kept for this reason.</p>}
                {e.examples.map((x, j) => <Ref key={j} r={x} hidden={NO_TEXT.has(e.step.split(":")[0])} />)}
                {e.count > e.examples.length && e.examples.length > 0 && <p className="faint small">{e.examples.length} of {e.count.toLocaleString()} shown.</p>}
              </div>
            </details>
          </li>
        ))}
      </ul>
    </section>
  );
}

function Ref({ r, hidden }: { r: RowRef; hidden: boolean }) {
  return (
    <div className="df-ref">
      <span className="mono">{r.id || "row"}</span>
      {hidden ? <span className="faint">Text hidden: this row matched a held-out task.</span> : r.ask ? <q>{r.ask}</q> : <span className="faint">No request text kept.</span>}
    </div>
  );
}

export function BeforeAfter({ m }: { m: Manifest }) {
  const changed = (m.recipe?.steps || []).filter((s) => s.changes.length);
  if (!changed.length) return null;
  return (
    <section className="df-sec">
      <h2>Before and after</h2>
      <p className="df-note">Rows a step kept but rewrote. Shown: the first {changed.some((s) => s.changes.length >= 3) ? "three" : "few"} rows each step changed.</p>
      {changed.map((s) => (
        <div key={s.step} className="df-ba-step">
          <h3>{stepTitle(s.step)}</h3>
          {s.changes.map((c, i) => (
            <div key={i} className="df-ba">
              <Card label="Before" v={c.before} other={c.after} id={c.id} />
              <span className="df-ba-arrow" aria-hidden="true">→</span>
              <Card label="After" v={c.after} other={c.before} id={null} />
            </div>
          ))}
        </div>
      ))}
    </section>
  );
}

function Card({ label, v, other, id }: { label: string; v: RowView; other: RowView; id: string | null }) {
  const diff = (k: keyof RowView) => (v[k] !== other[k] ? "df-diff" : "");
  return (
    <div className="df-card">
      <div className="df-card-h"><span className="df-tag">{label}</span>{id && <span className="mono">{id}</span>}</div>
      <p className={`df-ask ${diff("ask")}`}>{v.ask || <span className="faint">no request text</span>}</p>
      {v.answer && <p className={`df-ans ${diff("answer")}`}>{v.answer}</p>}
      <dl className="df-meta">
        <div className={diff("turns")}><dt>turns</dt><dd>{v.turns}</dd></div>
        <div className={diff("learned_replies")}><dt>replies learned</dt><dd>{v.learned_replies}</dd></div>
      </dl>
    </div>
  );
}

export function FinalExamples({ m, onOpen }: { m: Manifest; onOpen?: (i: number) => void }) {
  if (!m.final_examples.length) return null;
  return (
    <section className="df-sec">
      <h2>What the model trains on</h2>
      <p className="df-note">The first {plural(m.final_examples.length, "row")} of the training file, as written.</p>
      <ol className="df-final">
        {m.final_examples.map((x) => (
          <li key={x.index}>
            <button type="button" className="df-final-b" onClick={() => onOpen?.(x.index)} disabled={!onOpen}>
              <span className="df-final-i mono">#{x.index + 1}</span>
              <span className="df-final-t">
                <span className="df-ask">{x.ask || <span className="faint">no request text</span>}</span>
                {x.answer && <span className="df-ans">{x.answer}</span>}
              </span>
              <span className="df-final-m">{x.turns} turns{x.source ? ` · ${x.source}` : ""}</span>
            </button>
          </li>
        ))}
      </ol>
    </section>
  );
}

export function RecipeDetails({ m }: { m: Manifest }) {
  const r = m.recipe;
  return (
    <details className="df-sec df-details">
      <summary><h2>Recipe and reproducibility</h2><span className="disclosure-caret" aria-hidden="true">▸</span></summary>
      <dl className="df-kv">
        <dt>Recipe</dt><dd>{r?.name ? <b>{r.name}</b> : "custom"}{r?.hash && <span className="mono faint"> · {r.hash}</span>}</dd>
        {r && <><dt>Filters, in order</dt><dd className="mono">{r.filters.length ? r.filters.join(" → ") : "none"}</dd></>}
        {r?.mix && <><dt>Mix</dt><dd className="mono">{Object.entries(r.mix).map(([k, v]) => `${k} ${v}`).join(" · ")}</dd></>}
        {r && <><dt>Seed</dt><dd className="mono">{r.seed ?? "—"}</dd></>}
        {m.sources.map((s) => <Fragment key={s.name}><dt>Source · {s.name}</dt><dd className="mono">{s.snapshot_id ? `snapshot ${s.snapshot_id}` : "no snapshot id recorded"}</dd></Fragment>)}
        <dt>Manifest</dt><dd className="mono">{m.manifest_id || "—"}{m.format ? <span className="faint"> · {m.format}</span> : null}</dd>
        {m.output?.sha256 && <><dt>Training file</dt><dd className="mono">sha256 {m.output.sha256}{m.output.path ? <span className="faint df-path"> · {m.output.path}</span> : null}</dd></>}
        {m.split?.split_id && <><dt>Split</dt><dd className="mono">{m.split.split_id}</dd></>}
        <dt>Grader</dt><dd className="mono">{m.grader ? `${m.grader.type || "grader"}${m.grader.fingerprint ? ` · ${m.grader.fingerprint}` : ""}` : "none recorded"}</dd>
        {(m.split?.frozen || []).map((f) => <Fragment key={f.folder}><dt>Frozen for a run</dt><dd className="mono">{f.folder}{f.split_id ? ` · split ${f.split_id}` : ""}</dd></Fragment>)}
      </dl>
    </details>
  );
}
