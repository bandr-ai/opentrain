// Browser tests for the web app against a real OpenTrain server (no model calls, nothing paid):
// reload keeps the chat, two tabs on two projects stay apart, a reconnect catches up, switching chats
// never shows the old chat. Run: OT_E2E_URL=http://127.0.0.1:7499 OT_E2E_A=/tmp/a OT_E2E_B=/tmp/b \
//   CHROME=/path/to/chrome node --test e2e/
import { test, before, after } from "node:test";
import assert from "node:assert/strict";
import { chromium } from "playwright-core";

const URL = process.env.OT_E2E_URL || "http://127.0.0.1:7499";
const A = process.env.OT_E2E_A, B = process.env.OT_E2E_B;
let browser, storageState;

async function api(dir, method, path, body) {
  const r = await client.fetch(URL + path, {
    method, headers: { "Content-Type": "application/json", "X-OpenTrain-Directory": encodeURIComponent(dir) },
    data: body,
  });
  assert.ok(r.ok(), `${method} ${path} returned ${r.status()}`);
  return r.json();
}
const page = (dir, hash = "#/") => `${URL}/?directory=${encodeURIComponent(dir)}${hash}`;
async function until(fn, ms = 10000) {
  const end = Date.now() + ms;
  for (;;) {
    try { if (await fn()) return; } catch { /* not yet */ }
    if (Date.now() > end) throw new Error("timed out waiting");
    await new Promise((r) => setTimeout(r, 200));
  }
}
const sidebarHas = (p, title) => p.locator(".side-chats").getByText(title, { exact: false }).count().then((n) => n > 0);

let client;
before(async () => {
  const { request } = await import("playwright-core");
  client = await request.newContext();
  assert.ok(process.env.OT_E2E_SIGNIN, "Set OT_E2E_SIGNIN to a fresh sign-in code for the test server");
  const signed = await client.get(URL + "/auth/connect/" + process.env.OT_E2E_SIGNIN + "?next=/api/health");
  assert.ok(signed.ok(), "Test server sign-in failed");
  storageState = await client.storageState();
  await api(A, "POST", "/api/terms", { agreed: true }); // answered once per machine, so the prompt stays out of the way
  browser = await chromium.launch({ executablePath: process.env.CHROME || undefined, channel: process.env.CHROME ? undefined : "chrome", headless: true });
});
after(async () => { await browser?.close(); await client?.dispose(); });

test("a reload keeps the open chat", async () => {
  const s = await api(A, "POST", "/api/session", { title: "reload check" });
  const p = await browser.newPage({ storageState });
  await p.goto(page(A, `#/c/${s.id}`));
  await until(async () => (await p.locator(".agent-title-t").textContent())?.includes("reload check"));
  await p.reload();
  await until(async () => (await p.locator(".agent-title-t").textContent())?.includes("reload check"));
  await p.close();
});

test("two tabs on two projects never mix their chats", async () => {
  await api(A, "POST", "/api/session", { title: "only in project A" });
  await api(B, "POST", "/api/session", { title: "only in project B" });
  const pa = await browser.newPage({ storageState }), pb = await browser.newPage({ storageState });
  await pa.goto(page(A)); await pb.goto(page(B));
  await until(() => sidebarHas(pa, "only in project A"));
  await until(() => sidebarHas(pb, "only in project B"));
  assert.equal(await sidebarHas(pa, "only in project B"), false);
  assert.equal(await sidebarHas(pb, "only in project A"), false);
  await pa.close(); await pb.close();
});

test("after a reconnect the app catches up on what it missed", async () => {
  const ctx = await browser.newContext({ storageState });
  const p = await ctx.newPage();
  await p.goto(page(A));
  await until(() => p.locator(".side-chats").isVisible());
  await ctx.setOffline(true);
  await api(A, "POST", "/api/session", { title: "made while offline" });
  await new Promise((r) => setTimeout(r, 1500));
  await ctx.setOffline(false);
  await until(() => sidebarHas(p, "made while offline"), 20000);
  await ctx.close();
});

test("switching chats quickly shows the chat you switched to", async () => {
  const one = await api(A, "POST", "/api/session", { title: "first chat" });
  const two = await api(A, "POST", "/api/session", { title: "second chat" });
  const p = await browser.newPage({ storageState });
  await p.goto(page(A, `#/c/${one.id}`));
  await p.evaluate((id) => { window.location.hash = `#/c/${id}`; }, two.id);
  await until(async () => (await p.locator(".agent-title-t").textContent())?.includes("second chat"));
  await new Promise((r) => setTimeout(r, 1000));
  assert.match((await p.locator(".agent-title-t").textContent()) || "", /second chat/);
  await p.close();
});

test("a chat's Data, Metrics and Runs tabs open, with no page errors", async () => {
  const s = await api(A, "POST", "/api/session", { title: "tabs check" });
  const p = await browser.newPage({ storageState });
  const errors = [];
  p.on("pageerror", (e) => errors.push(String(e)));
  await p.goto(page(A, `#/c/${s.id}`));
  for (const [tab, heading] of [["Data", "Data"], ["Metrics", "Metrics"], ["Runs", "Runs"]]) {
    await p.getByRole("tab", { name: new RegExp(tab) }).click();
    await until(async () => (await p.locator(".panel-body h1").first().textContent())?.includes(heading));
  }
  assert.equal(await p.getByText("What the agent did").count(), 0);
  assert.deepEqual(errors, []);
  await p.close();
});

test("Settings: the project's rules as a form (no model picker), saved to the Trainfile, connections by purpose", async () => {
  const p = await browser.newPage({ storageState });
  const errors = [];
  p.on("pageerror", (e) => errors.push(String(e)));
  await p.goto(page(A, "#/settings"));
  await until(async () => (await p.getByText("Scoring limit").count()) > 0);
  for (const rule of ["Spent", "Your data", "Sealed tasks"]) assert.ok((await p.getByText(rule, { exact: true }).count()) > 0, rule);
  assert.equal(await p.getByText("Base model", { exact: true }).count(), 0); // each chat picks its own model
  await p.getByLabel("Scores per chat").fill("5");
  await p.getByRole("button", { name: /^Save/ }).click();
  await until(async () => (await api(A, "GET", "/api/settings")).settings.some((s) => s.key === "eval cap" && s.value === "5"));
  await p.getByRole("button", { name: "Connections" }).click();
  await until(async () => (await p.getByRole("heading", { name: "Training", exact: true }).count()) > 0);
  assert.deepEqual(errors, []);
  await p.close();
});

test("the brand monkey keeps its own look (no container's styles leak onto it)", async () => {
  const p = await browser.newPage({ storageState });
  await p.goto(page(A, "#/"));
  await until(async () => (await p.locator(".brand svg").count()) > 0);
  const look = await p.evaluate(() => {
    const s = document.querySelector(".brand svg");
    const cs = getComputedStyle(s);
    return { classes: [...s.classList], border: cs.borderLeftWidth, padding: cs.paddingLeft, rects: s.querySelectorAll("rect").length };
  });
  assert.ok(!look.classes.some((c) => ["working", "idle", "sleeping"].includes(c)), `mood leaked as a bare class: ${look.classes}`);
  assert.equal(look.border, "0px");
  assert.equal(look.padding, "0px");
  assert.ok(look.rects > 100);
  await p.close();
});

test("the plan keeps success, constraints and editable assumptions readable", async () => {
  const s = await api(A, "POST", "/api/session", { title: "Plan review" });
  const p = await browser.newPage({ storageState, colorScheme: "dark" });
  const plan = {
    id: "example", session_id: s.id, approved: false, goal: "IT helpdesk reply model on Qwen3.5-9B. Write a support reply that beats both baselines on sealed tickets.",
    brief: { done: "Higher mean judge score than the base model and prompt version on 1,188 sealed tickets, outside noise.",
      for: "One support email in, one reply out.", data: "2,672 English IT tickets. Typical input length is 130 tokens.",
      limits: "LoRA on Modal, serving on one L40S." },
    assumes: ["English only. German tickets are also available.", "Use a teacher for better replies (about $12).",
      "Data is licensed for non-commercial use only.", "The 4B model costs about half as much and runs twice as fast."],
    recipe: "example-" + "long-id-".repeat(15),
    steps: [{ id: "s1", state: "planned", label: "Train and evaluate", kind: "train", estimate_usd: 31, minutes: 115 }],
  };
  await p.route("**/api/session/*/plan*", r => r.fulfill({ json: plan }));
  await p.goto(page(A, `#/c/${s.id}`));
  await p.getByRole("tab", { name: /^Plan/ }).click();
  const card = p.locator("header.plan-card").first();
  await card.getByText("Target", { exact: true }).waitFor({ timeout: 5000 });
  assert.equal(await card.locator(".plan-target dd").innerText(), plan.brief.done);
  assert.equal(await card.locator(".plan-nums b").first().innerText(), "$31.00");
  await card.getByText("Full brief").click();
  assert.ok(await card.locator(".plan-recipe").isVisible());
  await card.getByText("Full brief").click();
  for (const width of [1440, 390]) {
    await p.setViewportSize({ width, height: 950 });
    if (width === 390) await p.locator("#pane-panel").click();
    await card.waitFor({ state: "visible", timeout: 3000 });
    assert.ok(await card.evaluate(el => el.scrollWidth <= el.clientWidth + 1));
    if (process.env.OT_PLAN_PREVIEW) await card.screenshot({ path: process.env.OT_PLAN_PREVIEW + width + ".png" });
  }
  await p.setViewportSize({ width: 1440, height: 950 });
  await card.getByRole("button", { name: /German tickets/ }).click();
  await until(async () => (await p.locator("#composer").innerText()).includes("German tickets"));
  await p.close();
});

test("a running job shows the latest update and expandable log before its recipe", async () => {
  const s = await api(A, "POST", "/api/session", { title: "Running job" });
  const p = await browser.newPage({ storageState, colorScheme: "dark", viewport: { width: 1440, height: 950 } });
  const job = { id: "demo", session_id: s.id, title: "Evaluate Qwen3.5-9B on IT helpdesk tickets",
    kind: "eval", state: "running", time: { started: Date.now()/1000 - 110 }, progress: 0 };
  await p.route("**/api/job", r => r.fulfill({ json: [job] }));
  await p.route("**/api/job/demo/logs*", r => r.fulfill({ json: { lines: [
    "Answering 1,188 tickets in one batch on Modal.",
    "container up on NVIDIA L40S: {'vllm': '0.34.0'}; loading Qwen/Qwen3.5-9B"] } }));
  await p.route("**/api/artifacts", r => r.fulfill({ json: [{ id: "recipe", session_id: s.id, tab: "live",
    title: "An IT helpdesk model trained with LoRA on Qwen3.5-9B", version: 1, kind: "recipe_design" }] }));
  await p.goto(page(A, `#/c/${s.id}`));
  await p.getByRole("tab", { name: /^Live/ }).click();
  const panel = p.locator(".live-panel");
  await panel.getByText("Loading Qwen/Qwen3.5-9B on NVIDIA L40S").waitFor({ timeout: 5000 });
  assert.deepEqual(await panel.locator(".live-disclosure .live-caption").allTextContents(), ["Activity and logs", "Recipe in use"]);
  if (process.env.OT_PLAN_PREVIEW) await panel.screenshot({ path: process.env.OT_PLAN_PREVIEW + "live.png" });
  await panel.getByText("View logs").click();
  assert.ok(await panel.getByRole("log").isVisible());
  await panel.getByText("Hide logs").click();
  await panel.getByText("View recipe").click();
  assert.ok(await panel.getByText("Hide recipe").isVisible());
  await p.close();
});

test("Live is right at every step of a project whose agent never makes a page", async () => {
  const s = await api(A, "POST", "/api/session", { title: "Silent agent" });
  const p = await browser.newPage({ storageState, viewport: { width: 1440, height: 950 } });
  const now = () => Date.now() / 1000;
  const job = (id, title, kind, more) => ({ id, session_id: s.id, title, kind, state: "running", time: { started: now() - 60 }, active_at: now(), ...more });
  let jobs = [], down = false;
  await p.route("**/api/job", r => down ? r.abort() : r.fulfill({ json: jobs }));
  await p.route("**/api/job/*/logs*", r => r.fulfill({ json: { lines: [] } }));
  await p.route("**/api/artifacts", r => r.fulfill({ json: [] }));
  await p.goto(page(A, `#/c/${s.id}`));
  const live = p.locator(".live-panel"), work = live.getByRole("region", { name: "Current work" }), results = live.getByRole("region", { name: "Results" });
  // No event is ever sent for these changes: each step has to show up from the app's own look at the records.
  const shows = (loc) => loc.waitFor({ timeout: 25000 });

  jobs = [job("teach", "Teacher attempts", "teach")];
  await shows(work.getByText("Teacher attempts"));

  const failed = job("teach", "Teacher attempts", "teach", { state: "failed", error: "out of GPU memory", time: { started: now() - 60, ended: now() - 30 } });
  down = true; // the server cannot be read for a while: Live catches up by itself
  jobs = [failed, job("train", "Train the student", "train", { progress: 0.4, active_at: now() - 420 })];
  await p.waitForTimeout(11000);
  down = false;
  await shows(work.getByText("Train the student"));
  await shows(results.getByText("out of GPU memory"));
  await shows(work.getByText(/No new progress for 7m/));

  const trained = job("train", "Train the student", "train", { state: "succeeded", time: { started: now() - 60, ended: now() - 20 } });
  const score = { state: "failed", error: "the evaluator stopped", result: { passed: 3, tasks: 8, ungraded: 0 }, time: { started: now() - 15, ended: now() } };
  const reviews = [1, 2, 3].map((n) => job("review" + n, "Data review " + n, "subagent", { state: "succeeded", time: { started: now(), ended: now() + n } }));
  jobs = [failed, trained, job("score", "Score the student", "eval", score), ...reviews];
  await shows(results.getByText(/failed partway · 3 of 8 passed/));
  assert.equal(await work.count(), 0, "nothing runs any more");
  assert.deepEqual(await results.locator(":scope > .live-result b").allTextContents(), ["Score the student", "Train the student", "Teacher attempts"]);
  assert.match(await results.locator("summary").innerText(), /^3 earlier$/);

  await p.reload();
  await shows(results.getByText(/failed partway/));
  await p.close();
});

test("the agent's notes keep their place when the recipe is saved again, and say what they predate", async () => {
  const s = await api(A, "POST", "/api/session", { title: "Notes and recipe" });
  const p = await browser.newPage({ storageState, viewport: { width: 1440, height: 950 } });
  const ago = (sec) => new Date(Date.now() - sec * 1000).toISOString();
  await p.route("**/api/job", r => r.fulfill({ json: [{ id: "j", session_id: s.id, title: "Score base", kind: "eval", state: "succeeded",
    result: { passed: 5, tasks: 9, ungraded: 0 }, time: { started: Date.now() / 1000 - 600, ended: Date.now() / 1000 - 300 } }] }));
  await p.route("**/api/artifacts", r => r.fulfill({ json: [
    { id: "recipe", session_id: s.id, tab: "live", title: "The recipe", version: 6, kind: "recipe_design", created: ago(10) },
    { id: "notes", session_id: s.id, tab: "live", title: "Why this model", version: 1, kind: "run_overview", created: ago(900) }] }));
  await p.goto(page(A, `#/c/${s.id}`));
  const live = p.locator(".live-panel");
  const notes = live.getByRole("article", { name: "Why this model" });
  await notes.getByText("Written before the latest result above.").waitFor({ timeout: 8000 });
  assert.ok((await live.getByRole("region", { name: "Results" }).boundingBox()).y < (await notes.boundingBox()).y);
  assert.deepEqual(await live.locator(".live-disclosure .live-caption").allTextContents(), ["Activity and logs", "Recipe"]);
  await p.close();
});
