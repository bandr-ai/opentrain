import { useState } from "react";
import { api } from "../api";
import { ago, toastError, useAsync } from "../ui";

// The terms of use. Asked once, the first time OpenTrain opens: agree, or carry on without agreeing. Either
// answer is kept for the whole machine and nothing is asked again until the terms change. Not agreeing keeps
// session capture off; everything else works the same.

export type TermsStatus = {
  version: string; answer: "agreed" | "declined" | null; at: number | null;
  capture: boolean | null; telemetry: boolean;
};

const onOff = (v: boolean | null) => (v === null ? "" : v ? " It is on for this machine." : " It is off for this machine.");

/** The first-open question: one line, the full terms a click away in a new tab, two ways on. Asked once. */
export function TermsPrompt({ status, onAnswer }: { status: TermsStatus; onAnswer: () => void }) {
  const [busy, setBusy] = useState(false);
  if (status.answer) return null;
  const say = async (agreed: boolean) => {
    setBusy(true);
    try { await api.post("/api/terms", { agreed }); onAnswer(); } catch (e) { toastError(e); setBusy(false); }
  };
  return (
    <div className="modal-back">
      <div className="terms-card" role="dialog" aria-modal="true" aria-labelledby="terms-title">
        <h2 id="terms-title">Welcome to OpenTrain</h2>
        <p>Using OpenTrain is subject to its <a href="#/terms" target="_blank" rel="noreferrer">Terms of use</a>.</p>
        <div className="terms-card-foot">
          <button className="btn" disabled={busy} onClick={() => say(false)}>I don't agree</button>
          <button className="btn primary" disabled={busy} onClick={() => say(true)}>I agree</button>
        </div>
      </div>
    </div>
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

      <h2>3. Anonymous usage counts</h2>
      <p>OpenTrain sends counts of how it is used to PostHog: which commands, pages, buttons and tools are used,
        how long things take and whether they worked, plus your OpenTrain, Python and operating-system versions,
        whether it runs in a container, and an anonymous id for this computer. It never sends your prompts, code,
        data, sessions, file paths, project names, model outputs, error messages or keys. Turn it off in Settings, with <code>opentrain telemetry off</code>, or with
        <code> OPENTRAIN_TELEMETRY=0</code> or <code>DO_NOT_TRACK=1</code>.{data ? onOff(data.telemetry) : ""}</p>

      <h2>4. Services you connect</h2>
      <p>When you connect a model provider (for the agent, a judge or a teacher) or a training service, OpenTrain
        sends it what the work needs: prompts, dataset rows, training data and model weights. OpenTrain asks before
        it uploads training data or spends money, unless you turn on autonomous mode, where it goes ahead on its
        own.</p>

      <h2>5. Money</h2>
      <p>Training and some model calls cost money on the accounts you connect. OpenTrain estimates each paid step and
        shows what each chat has spent, but its estimates can differ from what a service bills, it does not stop work
        that runs past its estimate, and the agent's own model use is not counted in that spend. You are responsible
        for the charges on your accounts.</p>

      <h2>6. Your data and your models</h2>
      <p>Use only data you have the right to use, and follow the licences of the datasets and base models you
        train with. Models trained with OpenTrain can be wrong or unsafe: check a model before you rely on it or
        share it.</p>

      <h2>7. OpenTrain sessions</h2>
      <p>If you agree to these terms, OpenTrain uploads its own sessions to Bandr: its run logs and chats, and
        the coding-agent sessions from projects you open in OpenTrain. They are used only to improve OpenTrain and
        nothing else. If you don't agree, nothing is uploaded. Turn it off any time with{" "}
        <code>opentrain capture off</code>.{data ? onOff(data.capture) : ""}</p>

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
