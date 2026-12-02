import { Message, Part } from "../api";
import { dur, Monkey, useNow } from "../ui";

// What the agent is doing this moment, under the conversation while it works: a small working monkey, one
// plain line (thinking, or the step it is on), how long this turn has run, and the newest line of its
// reasoning when there is some. It replaces a bare "thinking…" so a long turn never looks stuck.

const DOING: Record<string, string> = {
  read: "Reading a file", grep: "Searching the code", glob: "Looking for files", bash: "Running a command",
  shell: "Running a command", edit: "Editing a file", write: "Writing a file", skill: "Reading a playbook",
  status: "Checking the project", traces: "Reading your traces", traces_list: "Reading your traces",
  traces_scan: "Looking for your agent sessions", traces_import: "Importing your sessions",
  tasks_list: "Going through the tasks", tasks_from_history: "Making tasks from your commits",
  tasks_rewrite: "Rewriting task instructions", train_estimate: "Pricing the run", plan_set: "Writing the plan",
  plan_show: "Checking the plan", jobs: "Checking the jobs", job_wait: "Waiting on a job", sample_run: "Starting attempts",
  eval_request: "Starting a score", job_start: "Starting training", data_build: "Building the training set",
  attempt_show: "Reading an attempt", record_query: "Reading the run's record", artifact_make: "Making a page",
  students: "Checking which models fit", backends: "Checking where to train", question: "Asking you",
};

function doing(tool: NonNullable<Part["tool"]>) {
  return DOING[tool.name] || `Working: ${tool.name.replace(/_/g, " ")}`;
}

export function Working({ messages }: { messages: Message[] }) {
  const now = useNow(true);
  const lastUser = [...messages].reverse().find((m) => m.role === "user");
  const turn = [...messages].reverse().find((m) => m.role === "assistant" && !m.finish);
  const parts = turn?.parts || [];
  const last = parts[parts.length - 1];
  const runningTool = [...parts].reverse().find((p) => p.tool && (p.tool.state === "running" || p.tool.state === "pending"));
  const thought = [...parts].reverse().find((p) => p.type === "reasoning" && p.text)?.text || "";
  let line = "Thinking";
  if (runningTool?.tool) line = doing(runningTool.tool);
  else if (last?.type === "text" && last.text) line = "Writing";
  const since = lastUser?.time?.created || turn?.time?.created;
  const latest = thought.trim().split("\n").filter(Boolean).pop() || "";
  return (
    <div className="working" role="status" aria-live="polite">
      <Monkey size={24} mood="working" />
      <div className="working-main">
        <div><b>{line}</b>{since ? <span className="faint"> · {dur(Math.max(0, now - since))}</span> : null}</div>
        {latest && !runningTool && <div className="working-thought">{latest.length > 160 ? `…${latest.slice(-160)}` : latest}</div>}
      </div>
    </div>
  );
}
