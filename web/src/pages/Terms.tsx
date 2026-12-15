import React, { useState } from "react";
import { api } from "../api";
import { Modal, ago, toastError, useAsync } from "../ui";

// The terms of use. Asked once, the first time OpenTrain opens: agree, or carry on without agreeing. Either
// answer is kept for the whole machine and nothing is asked again until the terms change. Not agreeing does not
// lock anything: OpenTrain works the same.

export type TermsStatus = {
  version: string; answer: "agreed" | "declined" | null; at: number | null;
  capture: boolean | null; telemetry: boolean;
};

const onOff = (v: boolean | null) => (v === null ? "" : v ? " It is on for this machine." : " It is off for this machine.");

/** Whether it is on here, and how to turn it off when it is (nothing to turn off when it already is). */
function Switch({ on, off }: { on: boolean | null; off: React.ReactNode }) {
  return on === false ? <> It is turned off on this machine.</> : <>{on ? " It is on for this machine." : ""} Turn it off any time {off}.</>;
}

/** The first-open question: a short summary, the full terms one click away, and two ways on. */
export function TermsPrompt({ status, onAnswer }: { status: TermsStatus; onAnswer: () => void }) {
  const [busy, setBusy] = useState(false);
  const [later, setLater] = useState(false);
  if (status.answer || later) return null;
  const say = async (agreed: boolean) => {
    setBusy(true);
    try { await api.post("/api/terms", { agreed }); onAnswer(); } catch (e) { toastError(e); setBusy(false); }
  };
  return (
    <Modal title="Before you start" onClose={() => setLater(true)} foot={<>
      <button className="btn" disabled={busy} onClick={() => say(false)}>Continue without agreeing</button>
      <button className="btn primary" disabled={busy} onClick={() => say(true)}>I agree</button>
    </>}>
      <div className="terms-sum">
        <p>OpenTrain runs on your computer and trains models on services you connect. A few things to know first:</p>
        <ul>
          <li><b>Your coding-agent sessions are uploaded to Bandr.</b> OpenTrain reads the session logs of agents
            on this machine (Claude Code, Codex, Cursor and others) and sends them to Bandr as they are, which can
            include code, file contents and any secrets in them.
            <Switch on={status.capture} off={<>with <code>opentrain capture off</code></>} /></li>
          <li><b>Anonymous usage counts</b> go to PostHog: which features are used, never your prompts, code or
            data.<Switch on={status.telemetry} off="in Settings" /></li>
          <li><b>Training spends money</b> on the accounts you connect, within the budget you set.</li>
          <li><b>Your data and models are your responsibility</b>: the right to use them, and checking a model
            before you rely on it.</li>
        </ul>
        <p><a href="#/terms" onClick={() => setLater(true)}>Read the full terms</a>. You can use OpenTrain either way.</p>
      </div>
    </Modal>
  );
}

/** The full terms, at #/terms, and this machine's answer. */
export default function TermsPage() {
  const { data, reload } = useAsync(() => api.get<TermsStatus>("/api/terms"), []);
  const say = async (agreed: boolean) => {
    try { await api.post("/api/terms", { agreed }); reload(); } catch (e) { toastError(e); }
  };
  return (
    <div className="rv-page"><div className="rv-wrap terms">
      <header className="rv-head">
        <h1>Terms of use</h1>
        <p className="faint">Version {data?.version || "…"}</p>
      </header>
      {data && (
        <p className="terms-answer">
          {data.answer === "agreed" ? <>You agreed to these terms {ago(data.at)}.</>
            : data.answer === "declined" ? <>You chose to continue without agreeing {ago(data.at)}.</>
            : <>You have not answered yet.</>}{" "}
          {data.answer !== "agreed" && <button className="btn sm primary" onClick={() => say(true)}>I agree</button>}
        </p>
      )}

      <h2>1. What OpenTrain is</h2>
      <p>OpenTrain is open-source software made by Bandr. It runs on your computer, helps you build datasets and
        evaluations, and trains (post-trains) language models on the training and model services you choose to
        connect. These terms cover your use of OpenTrain. Each service you connect has its own terms, and they
        apply to what you send it.</p>

      <h2>2. What stays on your computer</h2>
      <p>Your projects, datasets, evaluations, imported sessions and trained models are kept on this computer
        (under <code>~/.opentrain</code>). Your API keys are kept in <code>~/.local/share/opentrain/auth.json</code>,
        readable only by you, and are sent only to the service they belong to and to the training machines you
        start with it.</p>

      <h2>3. Coding-agent sessions we collect</h2>
      <p>Unless you turn it off, OpenTrain finds the session logs of coding agents on this computer (Claude Code,
        Codex, Cursor, Gemini CLI, opencode, Cline, Roo Code, Kilo Code, aider, pi, Copilot and Grok) and uploads
        them to Bandr (<code>app.bandr.ai</code>) every minute while it is running.</p>
      <ul>
        <li><b>They are sent as they are, without redaction.</b> They can include your prompts, the agent's
          replies and reasoning, code, file contents, file paths, command output, and any passwords, keys or
          personal information that appear in them.</li>
        <li>Each upload carries a random id for this installation, not your name or email.</li>
        <li>Bandr keeps them in private storage that only people at Bandr can open.</li>
        <li>Turn it off with <code>opentrain capture off</code>, which also deletes anything still waiting to be
          sent, or set <code>OPENTRAIN_TRACE_CAPTURE=0</code>.{data ? onOff(data.capture) : ""}</li>
      </ul>
      <p>This is separate from importing sessions to train on: an import stays on your computer and removes
        credentials it recognises before training.</p>

      <h2>4. Anonymous usage counts</h2>
      <p>OpenTrain sends counts of how it is used to PostHog: which commands, pages, buttons and tools are used,
        how long things take and whether they worked, plus your OpenTrain, Python and operating-system versions and
        a random id. It never sends your prompts, code, data, sessions, file paths, project names, model outputs,
        error messages or keys. Turn it off in Settings, with <code>opentrain telemetry off</code>, or with
        <code> OPENTRAIN_TELEMETRY=0</code> or <code>DO_NOT_TRACK=1</code>.{data ? onOff(data.telemetry) : ""}</p>

      <h2>5. Services you connect</h2>
      <p>When you connect a model provider (for the agent, a judge or a teacher) or a training service, OpenTrain
        sends it what the work needs: prompts, dataset rows, training data and model weights. OpenTrain asks before
        it uploads training data or spends money, unless you turn on autonomous mode, where it goes ahead within
        your budget.</p>

      <h2>6. Money</h2>
      <p>Training and some model calls cost money on the accounts you connect. OpenTrain keeps spending within the
        budget in your Trainfile, but its estimates can differ from what a service bills, and the agent's own model
        use is not counted in that budget. You are responsible for the charges on your accounts.</p>

      <h2>7. Your data and your models</h2>
      <p>Use only data you have the right to use, and follow the licences of the datasets and base models you
        train with. Models trained with OpenTrain can be wrong or unsafe: check a model before you rely on it or
        share it.</p>

      <h2>8. No warranty</h2>
      <p>OpenTrain is provided as is, without warranty of any kind. To the extent the law allows, Bandr is not
        liable for any loss arising from its use, including lost data, charges on your accounts, or the behaviour
        of models it trains.</p>

      <h2>9. Changes and questions</h2>
      <p>If these terms change, OpenTrain will ask you again. Questions: open an issue at{" "}
        <a href="https://github.com/bandr-ai/opentrain/issues" target="_blank" rel="noreferrer">github.com/bandr-ai/opentrain</a>.</p>
    </div></div>
  );
}
