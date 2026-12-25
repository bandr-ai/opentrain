// What Live shows, checked at every step of a project from its records alone (no browser, no server).
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import ts from "typescript";

const src = readFileSync(new URL("../src/pages/liveOrder.ts", import.meta.url), "utf8");
const { outputText } = ts.transpileModule(src, { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 } });
const live = {};
new Function("require", "exports", outputText)(() => ({}), live);

const page = (tab, at, more) => ({ tab, created: new Date(at * 1000).toISOString(), ...more });
const job = (id, kind, state, start, end, step) => ({ id, kind, state, plan_step_id: step, time: { started: start, ended: end } });
const spot = (x) => live.spotOf({ planPending: false, decisions: [], jobs: [], data: [], scores: [], notes: null, recipe: null, ...x });

test("each moment of a project brings its own thing forward", () => {
  const data = [page("data", 1000)], recipe = page("live", 2000);
  assert.equal(spot({}), null);
  assert.equal(spot({ data }), "data");
  assert.equal(spot({ data, recipe }), "recipe");
  assert.equal(spot({ recipe, jobs: [job("q", "eval", "succeeded", 1500, 1700)] }), "recipe", "a new recipe shows even right after a score");
  assert.equal(spot({ data, recipe, planPending: true }), "plan");
  const plan = { steps: [{ id: "base", job_id: "b" }, { id: "train", job_id: "t" }, { id: "score", job_id: "s" }] };
  const jobs = [job("b", "eval", "running", 3000, null, "base")];
  assert.equal(spot({ data, recipe, plan, jobs }), "running");
  jobs[0] = job("b", "eval", "succeeded", 3000, 4000, "base");
  assert.equal(spot({ data, recipe, plan, jobs }), "scores");
  jobs.push(job("t", "train", "failed", 5000, 6000, "train"));
  assert.equal(spot({ data, recipe, plan, jobs }), "failed");
  jobs.push({ ...job("t2", "train", "running", 7000, null, "train") });
  plan.steps[1] = { id: "train", state: "running", job_id: "t2", all_runs: [{ job_id: "t" }, { job_id: "t2" }] };
  assert.equal(spot({ data, recipe, plan, jobs }), "running");
  assert.deepEqual(live.openFailures(jobs, plan), [], "a step running again is not shown as failed");
  jobs[2] = job("t2", "train", "cancelled", 7000, 7500, "train");
  plan.steps[1].state = "cancelled";
  assert.deepEqual(live.openFailures(jobs, plan).map((j) => j.id), ["t"], "a rerun that did not work has fixed nothing");
  jobs[2] = job("t2", "train", "succeeded", 7000, 8000, "train");
  plan.steps[1].state = "succeeded";
  assert.deepEqual(live.openFailures(jobs, plan), []);
  assert.equal(spot({ data, recipe, plan, jobs }), "result");
  jobs.push(job("s", "eval", "succeeded", 9000, 10000, "score"));
  assert.equal(spot({ data, recipe, plan, jobs, notes: page("live", 10060) }), "scores", "notes on a score do not replace it");
  assert.equal(spot({ data, recipe, plan, jobs, notes: page("live", 20000) }), "notes");
  assert.equal(spot({ data, recipe, plan, jobs, decisions: [page("metrics", 10100)] }), "scores");
});

test("a failure stays until its own step works, or the plan drops the step", () => {
  const plan = { steps: [{ id: "a", job_id: "x" }, { id: "b", job_id: "y" }] };
  const jobs = [job("x", "sample", "failed", 1, 2, "a"), job("y", "sample", "succeeded", 3, 4, "b")];
  assert.deepEqual(live.openFailures(jobs, plan).map((j) => j.id), ["x"], "another step working fixes nothing");
  assert.deepEqual(live.openFailures(jobs, { steps: [{ id: "b", job_id: "y" }] }), []);
  assert.deepEqual(live.openFailures(jobs, { steps: [{ id: "a", skipped: true }, { id: "b", job_id: "y" }] }), []);
  const rerun = { steps: [{ id: "a", state: "succeeded", job_id: "z", all_runs: [{ job_id: "x" }, { job_id: "z" }] }, plan.steps[1]] };
  assert.deepEqual(live.openFailures([...jobs, job("z", "sample", "succeeded", 5, 6, "a")], rerun), []);
});

test("a step that kept failing is one failure, its latest", () => {
  const jobs = [job("t1", "train", "failed", 1, 2, "t"), job("t2", "train", "failed", 3, 4, "t"), job("t3", "train", "failed", 5, 6, "t")];
  const plan = { steps: [{ id: "t", state: "failed", job_id: "t3", all_runs: jobs.map((j) => ({ job_id: j.id })) }] };
  assert.deepEqual(live.openFailures(jobs, plan).map((j) => j.id), ["t3"]);
});

test("subagents and stopped jobs never take the screen as failures", () => {
  const jobs = [job("r", "subagent", "failed", 1, 9), job("c", "sample", "cancelled", 1, 3)];
  assert.deepEqual(live.openFailures(jobs), []);
  assert.equal(spot({ jobs }), "result");
  assert.equal(spot({ jobs: [job("r", "subagent", "running", 1, null)], data: [page("data", 5)] }), "data");
});
