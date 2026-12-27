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
const sidebarHas = (p, title) => p.locator(".side-group.here .side-chats").getByText(title, { exact: false }).count().then((n) => n > 0);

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

test("a timed run can be stopped while it rests between two turns", async () => {
  const metadata = { autonomous: true, auto_minutes: 60, auto_until: Date.now() / 1000 + 3600 };
  const s = await api(A, "POST", "/api/session", { title: "resting run", metadata });
  const p = await browser.newPage({ storageState });
  await p.goto(page(A, `#/c/${s.id}`));
  const stop = p.getByRole("button", { name: "Stop", exact: true });
  await stop.waitFor(); // no turn runs
  await stop.click();
  await until(async () => (await api(A, "GET", `/api/session/${s.id}`)).metadata.auto_held);
  await stop.waitFor({ state: "detached" }); // held: nothing left to stop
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

/** Both test projects as the sidebar lists them (a temporary folder starts out hidden). */
async function bothListed() {
  const root = async (dir) => (await api(dir, "GET", "/api/projects")).projects.find((x) => x.current).root;
  const roots = { a: await root(A), b: await root(B) };
  await api(A, "POST", "/api/projects/arrange", { order: [roots.a, roots.b], hidden: { [roots.a]: false, [roots.b]: false } });
  return roots;
}
const groupOf = (p, root) => p.locator(`.side-group[data-root="${root}"]`);
const listedRoots = (p) => p.locator(".side-group").evaluateAll((all) => all.map((g) => g.dataset.root));

test("opening a chat of another project loads nothing again and moves nothing in the sidebar", async () => {
  const one = await api(A, "POST", "/api/session", { title: "stay in A" });
  await api(B, "POST", "/api/session", { title: "go to B" });
  const { a, b } = await bothListed();
  const p = await browser.newPage({ storageState });
  await p.goto(page(A, `#/c/${one.id}`));
  await groupOf(p, b).getByText("go to B").waitFor();
  await p.getByRole("button", { name: "Library" }).click();  // folded, and it stays folded
  const title = async (t) => (await p.locator(".agent-title-t").textContent())?.includes(t);
  await until(() => title("stay in A"));
  await p.evaluate(() => { window.sameLoad = true; });
  const before = await listedRoots(p);
  await groupOf(p, b).getByText("go to B").click();
  await until(() => title("go to B"));
  assert.equal(await p.evaluate(() => window.sameLoad), true, "the app was loaded again");
  await until(async () => (await p.locator(".side-group.here").getAttribute("data-root")) === b);
  assert.deepEqual(await listedRoots(p), before);
  assert.equal(await p.getByRole("button", { name: "Library" }).getAttribute("aria-expanded"), "false");
  await groupOf(p, a).getByText("stay in A").waitFor();  // the project you left is still open in the list
  await p.goBack();
  await until(() => title("stay in A"));
  assert.equal(await p.evaluate(() => window.sameLoad), true);
  await p.close();
});

test("what happens in another project shows without going there, and search finds its chats", async () => {
  const { b } = await bothListed();
  const p = await browser.newPage({ storageState });
  await p.goto(page(A));
  await groupOf(p, b).waitFor();
  await p.evaluate(() => { window.sameLoad = true; });
  await new Promise((r) => setTimeout(r, 1500));  // the first reads are over: what shows next came from an event
  await api(B, "POST", "/api/session", { title: "zebra stripes" });
  await groupOf(p, b).getByText("zebra stripes").waitFor({ timeout: 8000 });  // sooner than the 20 s it is read anyway
  await p.keyboard.press("ControlOrMeta+k");
  await p.keyboard.type("zebra");
  await p.locator(".search-row", { hasText: "zebra stripes" }).waitFor();
  await p.keyboard.press("Enter");
  await until(async () => (await p.locator(".agent-title-t").textContent())?.includes("zebra stripes"));
  assert.equal(await p.locator(".search").count(), 0);
  assert.equal(await p.evaluate(() => window.sameLoad), true);
  await p.close();
});

test("search never opens the last search's answer, and the whole list of a project stays true", async () => {
  const { a, b } = await bothListed();
  await api(B, "POST", "/api/session", { title: "walrus one" });
  await api(B, "POST", "/api/session", { title: "heron two" });
  for (let i = 0; i < 7; i++) await api(A, "POST", "/api/session", { title: `earlier ${i}` });
  const p = await browser.newPage({ storageState });
  await p.goto(page(A));
  await groupOf(p, b).waitFor();
  await p.keyboard.press("ControlOrMeta+k");
  await p.keyboard.type("walrus");
  await p.locator(".search-row", { hasText: "walrus one" }).waitFor();
  await p.route("**/api/chats?q=*", async (r) => { await new Promise((w) => setTimeout(w, 700)); await r.continue(); });
  for (let i = 0; i < 6; i++) await p.keyboard.press("Backspace");
  await p.keyboard.type("heron");
  await p.keyboard.press("Enter");  // before the answer for "heron" is in: nothing to open yet
  await new Promise((r) => setTimeout(r, 300));
  assert.equal(await p.locator(".search").count(), 1);
  await p.locator(".search-row", { hasText: "heron two" }).waitFor();
  await p.keyboard.press("Escape");
  await p.unroute("**/api/chats?q=*");

  const here = groupOf(p, a);
  const n = (await api(A, "GET", "/api/projects")).projects.find((x) => x.current).chats;
  await here.getByRole("button", { name: /\d+ more/ }).click();
  await until(async () => (await here.locator(".side-chat").count()) === n);
  for (let i = 0; i < 7; i++) await api(A, "POST", "/api/session", { title: `later ${i}` });
  await until(async () => (await here.locator(".side-chat").count()) === n + 7, 15000);
  await p.close();
});

test("each chat says where it stands, folded projects say the most pressing, and a hidden one steps aside", async () => {
  const { a, b } = await bothListed();
  const now = Date.now() / 1000;
  const chat = (id, more) => ({ id, title: id, updated: now, waiting: false, working: false, failed: false, replied: null, job: null, ...more });
  const seen = { since: now - 60, chats: { "read already": now } };
  const p = await browser.newPage({ storageState });
  await p.addInitScript((s) => { if (!localStorage.getItem("ot.seen")) localStorage.setItem("ot.seen", s); }, JSON.stringify(seen));
  await p.route(/\/api\/projects(\?|$)/, (r) => r.fulfill({ json: { projects: [
    { name: "a", root: a, current: true, chats: 5, hidden: false, recent: [
      chat("plan to approve", { waiting: true, job: { kind: "train", title: "t", progress: 0.4 } }),
      chat("on it", { working: true, failed: true, replied: now - 5 }),
      chat("broke", { failed: true, replied: now - 5 }),
      chat("on a GPU", { job: { kind: "train", title: "t", progress: 0.42 }, replied: now - 5 }),
      chat("new reply", { replied: now - 5 }),
      chat("read already", { replied: now - 5 }),
      chat("broke long ago", { failed: true, replied: now - 900 })] },
    { name: "a", root: b, where: "elsewhere", current: false, chats: 9, hidden: false, recent: [chat("x"), chat("y", { failed: true, replied: now - 5 })] }] } }));
  await p.goto(page(A));
  const row = (t) => groupOf(p, a).locator(".side-chat", { has: p.getByText(t, { exact: true }) });
  await row("on it").waitFor();
  const says = {};
  for (const t of ["plan to approve", "on it", "broke", "on a GPU", "new reply", "read already", "broke long ago"]) {
    says[t] = [(await row(t).locator(".stand").getAttribute("class")).replace("stand ", ""), await row(t).locator(".side-when").textContent()];
  }
  const time = says["new reply"][1];
  assert.deepEqual(says, { "plan to approve": ["need", "needs you"], "on it": ["work", ""], "broke": ["fail", "stopped"],
    "on a GPU": ["job", "training 42%"], "new reply": ["unread", time], "read already": ["idle", time], "broke long ago": ["idle", time] });
  const other = groupOf(p, b);
  assert.match(await other.locator(".side-group-t").innerText(), /elsewhere/);
  await other.locator(".side-group-t").click();
  await p.mouse.move(900, 500);  // under the pointer the count makes way for the +
  assert.equal(await other.locator(".side-count .stand.fail").count(), 1);
  assert.match(await other.locator(".side-count").innerText(), /9/);
  await p.unroute(/\/api\/projects(\?|$)/);
  await other.locator(".side-group-t").click({ button: "right" });
  await p.getByRole("menuitem", { name: "Hide from the list" }).click();
  await until(async () => (await groupOf(p, b).count()) === 0);
  await until(async () => (await api(A, "GET", "/api/projects")).projects.find((x) => x.root === b).hidden);
  await p.getByRole("button", { name: /Show \d+ hidden project/ }).click();
  await groupOf(p, b).waitFor();
  await p.close();
});

test("after a reconnect the app catches up on what it missed", async () => {
  const ctx = await browser.newContext({ storageState });
  const p = await ctx.newPage();
  await p.goto(page(A));
  await until(() => p.locator(".side-group.here .side-chats").isVisible());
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

test("Live stays away from a chat with nothing to show, and has no tabs once it does", async () => {
  const s = await api(A, "POST", "/api/session", { title: "empty then busy" });
  const p = await browser.newPage({ storageState, viewport: { width: 1440, height: 950 } });
  const errors = [];
  p.on("pageerror", (e) => errors.push(String(e)));
  let jobs = [];
  await p.route("**/api/job", r => r.fulfill({ json: jobs }));
  await p.goto(page(A, `#/c/${s.id}`));
  await p.locator("#composer").waitFor();
  assert.equal(await p.locator(".panel-col").isVisible(), false);
  assert.equal(await p.getByRole("button", { name: /Live/ }).count(), 0);
  jobs = [{ id: "j", session_id: s.id, title: "Score base", kind: "eval", state: "succeeded", cost_usd: 2,
    result: { passed: 5, tasks: 9, ungraded: 0 }, time: { started: Date.now() / 1000 - 60, ended: Date.now() / 1000 } }];
  const live = p.locator(".live-panel");
  await live.getByText("5 of 9 passed").first().waitFor({ timeout: 15000 });
  assert.equal(await p.locator(".panel-col").getByRole("tab").count(), 0);
  assert.equal(await live.locator("#live-scores").getAttribute("open"), "", "a new score opens by itself");
  await live.locator("#live-runs > summary").click(); // the rest opens in place
  await live.locator("#live-runs[open] .tabpage").waitFor();
  assert.match(await live.locator("#live-runs > summary").innerText(), /Runs/);
  await p.getByRole("button", { name: "Hide Live" }).click();
  assert.equal(await p.locator(".panel-col").isVisible(), false);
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

test("the brand mark keeps its own look (no container's styles leak onto it)", async () => {
  const p = await browser.newPage({ storageState });
  await p.goto(page(A, "#/"));
  await until(async () => (await p.locator(".brand svg").count()) > 0);
  const look = await p.evaluate(() => {
    const s = document.querySelector(".brand svg");
    const cs = getComputedStyle(s);
    return { classes: [...s.classList], border: cs.borderLeftWidth, padding: cs.paddingLeft, paths: s.querySelectorAll("path").length };
  });
  assert.ok(!look.classes.some((c) => ["working", "idle", "sleeping"].includes(c)), `mood leaked as a bare class: ${look.classes}`);
  assert.equal(look.border, "0px");
  assert.equal(look.padding, "0px");
  assert.equal(look.paths, 2);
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
  const panel = p.locator(".live-panel");
  await panel.getByText("Loading Qwen/Qwen3.5-9B on NVIDIA L40S").waitFor({ timeout: 5000 });
  assert.deepEqual(await panel.locator(".live-disclosure .live-caption").allTextContents(), ["Activity and logs", "Scores", "Recipe in use", "Runs"]);
  assert.equal(await panel.locator(".live-section[open]").count(), 0, "while a job runs, the job is the thing to look at");
  if (process.env.OT_PLAN_PREVIEW) await panel.screenshot({ path: process.env.OT_PLAN_PREVIEW + "live.png" });
  await panel.getByText("View logs").click();
  assert.ok(await panel.getByRole("log").isVisible());
  await panel.getByText("Hide logs").click();
  await panel.locator("#live-recipe > summary").click();
  await panel.getByRole("article", { name: /IT helpdesk/ }).waitFor();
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
  const live = p.locator(".live-panel"), work = live.getByRole("region", { name: "Current work" }), broken = live.getByRole("region", { name: "Not fixed yet" });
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
  await shows(broken.getByText("out of GPU memory"));
  await shows(work.getByText(/No new progress for 7m/));

  const trained = job("train", "Train the student", "train", { state: "succeeded", time: { started: now() - 60, ended: now() - 20 } });
  const score = { state: "failed", error: "the evaluator stopped", result: { passed: 3, tasks: 8, ungraded: 0 }, time: { started: now() - 15, ended: now() } };
  const reviews = [1, 2, 3].map((n) => job("review" + n, "Data review " + n, "subagent", { state: "succeeded", time: { started: now(), ended: now() + n } }));
  jobs = [failed, trained, job("score", "Score the student", "eval", score), ...reviews];
  await shows(broken.getByText(/failed partway · 3 of 8 passed/));
  assert.equal(await work.count(), 0, "nothing runs any more");
  // training worked after the teacher failed, so only the score is still broken; reviews are not results
  assert.deepEqual(await broken.locator(".live-result b").allTextContents(), ["Score the student"]);
  assert.match(await live.locator("#live-runs > summary").innerText(), /6 jobs · 2 failed/);

  await p.reload();
  await shows(broken.getByText(/failed partway/));

  jobs = [...jobs, job("score2", "Score the student again", "eval", { state: "succeeded", result: { passed: 6, tasks: 8, ungraded: 0 }, time: { started: now(), ended: now() + 5 } })];
  await shows(live.getByRole("region", { name: "Latest result" }).getByText("6 of 8 passed"));
  assert.equal(await broken.count(), 0, "a rerun that worked puts it right");
  assert.equal(await live.locator("#live-scores").getAttribute("open"), "");
  await p.close();
});

test("the plan is approved in Live, then stays drawn as a board that follows the work; reading further down is never interrupted", async () => {
  const s = await api(A, "POST", "/api/session", { title: "Plan to bar" });
  const p = await browser.newPage({ storageState, viewport: { width: 1440, height: 700 } });
  const now = () => Date.now() / 1000;
  const plan = { id: "p", session_id: s.id, approved: false, goal: "Better replies", steps: [
    { id: "s1", state: "planned", label: "Score the base", kind: "eval", estimate_usd: 1 },
    { id: "s2", state: "planned", label: "Train", kind: "train", estimate_usd: 3 }] };
  let jobs = [];
  await p.route("**/api/session/*/plan", r => r.fulfill({ json: plan }));
  await p.route("**/api/session/*/plan/approve", r => { plan.approved = true; return r.fulfill({ json: plan }); });
  await p.route("**/api/session/*/prompt", r => r.fulfill({ json: {} }));
  await p.route("**/api/job", r => r.fulfill({ json: jobs }));
  await p.route("**/api/artifacts", r => r.fulfill({ json: [{ id: "d", session_id: s.id, tab: "data", kind: "data_explained", title: "What your data is",
    version: 1, created: new Date(Date.now() - 60000).toISOString(), links: [], summary: "" }] }));
  await p.route("**/api/artifacts/d/html*", r => r.fulfill({ contentType: "text/html", body: "<body style='margin:0'><div style='height:2400px'>rows</div></body>" }));
  await p.goto(page(A, `#/c/${s.id}`));
  const live = p.locator(".live-panel"), board = live.getByRole("region", { name: "Plan progress" });
  const approve = live.getByRole("button", { name: /^Approve & run/ });
  await approve.waitFor({ timeout: 8000 });
  assert.equal(await live.locator("#live-data").getAttribute("open"), null, "the plan is the one thing to look at");
  assert.equal(await board.locator(".board-box").count(), 2, "the drawing is there before the approval");
  await approve.click();
  await board.getByText("0 of 2 done").waitFor();
  assert.equal(await approve.count(), 0);
  await live.locator("#live-data[open]").waitFor(); // nothing runs yet: back to the newest thing
  await live.frameLocator("iframe").getByText("rows").waitFor();
  await p.locator(".panel-body").evaluate((el) => { el.scrollTop = 900; });
  plan.steps[0] = { ...plan.steps[0], state: "succeeded", job_id: "e" };
  jobs = [{ id: "e", session_id: s.id, plan_step_id: "s1", title: "Score the base", kind: "eval", state: "succeeded",
    result: { passed: 2, tasks: 9, ungraded: 0 }, time: { started: now() - 5, ended: now() } }];
  const news = live.getByRole("button", { name: "Scores are in ↑" });
  await news.waitFor({ timeout: 15000 });
  assert.equal(await live.locator("#live-data").getAttribute("open"), "", "what is being read stays open");
  await news.click();
  await live.locator("#live-scores[open]").waitFor();
  assert.equal(await live.locator("#live-data").getAttribute("open"), null);
  await board.getByText("1 of 2 done").waitFor({ timeout: 20000 });
  await board.getByRole("button", { name: /Score the base/ }).click();
  await board.getByText("2 of 9 passed").waitFor();
  await p.setViewportSize({ width: 390, height: 844 });
  await p.getByRole("tab", { name: /^Live/ }).click();
  assert.ok(await p.locator(".panel-body").evaluate((el) => el.scrollWidth <= el.clientWidth));
  await p.close();
});

test("steps stopped and run again say running, then done, on the board and in the full plan", async () => {
  const s = await api(A, "POST", "/api/session", { title: "Run again" });
  const p = await browser.newPage({ storageState, viewport: { width: 1440, height: 700 } });
  const now = () => Date.now() / 1000;
  const step = (id, label, more) => ({ id, label, kind: "command", about: "base", estimate_usd: 5, minutes: 100, state: "cancelled",
    error: "cancelled by the agent (job_stop)", job_id: `j-${id}`, started: now() - 900, ended: now() - 400, ...more });
  const again = (s, id) => ({ ...s, state: "running", error: null, job_id: `j-${id}`, started: now() - 5, ended: null,
    all_runs: [{ job_id: s.job_id, state: "cancelled", title: s.label }, { job_id: `j-${id}`, state: "running", title: s.label }] });
  const plan = { id: "rerun", session_id: s.id, approved: true, estimate_usd: 10, spent_usd: 0.5, goal: "Screen", assumes: [],
    steps: [step("screen", "Screen the models"), step("rival", "Score the rival")] };
  await p.route("**/api/session/*/plan", r => r.fulfill({ json: plan }));
  await p.goto(page(A, `#/c/${s.id}`));
  const board = p.locator(".live-panel").getByRole("region", { name: "Plan progress" });
  await board.locator(".board-box.st-stopped").nth(1).waitFor({ timeout: 8000 });
  assert.equal(await board.locator(".st-failed").count(), 0, "a stopped job did not fail");
  plan.steps = [again(plan.steps[0], "a3"), again(plan.steps[1], "a4")];
  await board.locator(".board-box.st-running").nth(1).waitFor({ timeout: 20000 });
  await board.getByText("step 1 of 2").waitFor();
  await board.getByRole("button", { name: "Full plan" }).click();
  await board.locator(".pstep.st-running").nth(1).waitFor(); // the full plan loads when it is opened
  assert.equal(await board.getByText("cancelled by the agent").count(), 0);
  assert.equal(await board.getByRole("link", { name: "log ↗" }).first().getAttribute("href"), "#/jobs/j-a3");
  assert.equal(await board.getByLabel("1 more runs").count(), 2);
  plan.steps[0] = { ...plan.steps[0], state: "succeeded", ended: now() };
  plan.others = [{ job_id: "j-x", title: "A run nobody placed", started: now(), fits: [{ id: "screen", label: "Screen the models" }, { id: "rival", label: "Score the rival" }] },
    { job_id: "j-y", title: "Install the packages", started: now(), fits: [] }];
  await board.locator(".board-box.st-done").waitFor({ timeout: 20000 });
  const also = board.getByLabel("Also running");
  await also.getByText("A run nobody placed").waitFor();
  await also.getByText("not on a step yet").waitFor();
  await also.getByText("could be: Screen the models or Score the rival").waitFor();
  await also.getByText("Install the packages").waitFor();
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
  await live.locator("#live-scores").waitFor({ timeout: 8000 });
  assert.match(await live.locator("#live-notes > summary").innerText(), /Why this model/);
  await live.locator("#live-recipe[open]").getByRole("article", { name: "The recipe" }).waitFor();
  await live.locator("#live-notes > summary").click();
  await live.getByRole("article", { name: "Why this model" }).getByText("Written before the latest result.").waitFor();
  await p.close();
});

test("a runs page has its place in Live before any job ran, and a subagent's job shows in the chat that started it", async () => {
  const s = await api(A, "POST", "/api/session", { title: "Runs page" });
  const p = await browser.newPage({ storageState, viewport: { width: 1440, height: 950 } });
  let jobs = [];
  await p.route("**/api/job", r => r.fulfill({ json: jobs }));
  await p.route("**/api/artifacts", r => r.fulfill({ json: [{ id: "sweep", session_id: s.id, tab: "runs", title: "Sweep so far",
    version: 1, kind: "report", links: [], blocks: [], created: new Date().toISOString() }] }));
  await p.goto(page(A, `#/c/${s.id}`));
  const runs = p.locator("#live-runs");
  await runs.waitFor({ timeout: 5000 });
  assert.match(await runs.innerText(), /Sweep so far/);
  await p.evaluate(() => window.dispatchEvent(new CustomEvent("opentrain:open-live", { detail: "sweep" })));
  await until(async () => (await runs.getAttribute("open")) === "");
  jobs = [{ id: "sub", session_id: "ses_helper", chat_id: s.id, title: "Helper's run", kind: "command", state: "running",
    time: { started: Date.now() / 1000 } }];
  await p.getByRole("region", { name: "Current work" }).getByText("Helper's run").waitFor({ timeout: 25000 });
  await p.close();
});

test("the model picker shows what a model holds and sets how hard it thinks in the same popup", async () => {
  const row = (ref, name, more) => ({ ref, name, provider: ref.split("/")[0], provider_name: "Test", connected: true,
    input_price: 1, output_price: 1, efforts: [], effort_default: "", ...more });
  const models = { default: "anthropic/thinks", session: null, models: [
    row("anthropic/thinks", "Thinks", { context: 1_000_000, efforts: ["low", "medium", "high"] }),
    row("openrouter/plain", "Plain", { context: 272_000 })] };
  const p = await browser.newPage({ storageState });
  await p.route(/\/api\/model(\?|$)/, (r) => r.fulfill({ json: models }));
  await p.route("**/api/session/*/prompt", (r) => r.fulfill({ status: 202, json: {} })); // no model is called
  await p.goto(page(A));
  const trigger = p.locator(".send-actions .mp-trigger").first(), pop = p.locator(".mp-pop");
  await until(async () => (await trigger.innerText()).includes("Thinks"));
  await trigger.click();
  await p.getByPlaceholder("Search models").fill("in"); // one list of both, whatever tab the popup opened on
  assert.equal(await p.locator(".mp-opt", { hasText: "Thinks" }).locator(".mp-opt-ctx").innerText(), "1M");
  assert.equal(await p.locator(".mp-opt", { hasText: "Plain" }).locator(".mp-opt-ctx").innerText(), "272k");
  await p.getByPlaceholder("Search models").fill("thinks"); // by keyboard: Enter on the model, down to the level, Enter
  await p.keyboard.press("Enter");
  assert.equal(await pop.count(), 1, "a model with effort levels keeps the popup open for the level");
  for (const key of ["ArrowDown", "ArrowDown", "ArrowDown", "Enter"]) await p.keyboard.press(key);
  await until(async () => (await pop.count()) === 0);
  assert.match(await trigger.innerText(), /Thinks\s+High/);
  const made = p.waitForRequest((r) => r.method() === "POST" && r.url().split("?")[0].endsWith("/api/session"));
  await p.locator("#composer").fill("hello");
  await p.keyboard.press("Enter");
  assert.equal((await made).postDataJSON().effort, "high");
  await until(async () => (await p.locator(".send-actions .mp-trigger").first().innerText()).includes("High"));
  const changed = p.waitForRequest((r) => r.method() === "PATCH" && /\/api\/session\//.test(r.url()) && "effort" in (r.postDataJSON() || {}));
  await p.locator(".send-actions .mp-trigger").first().click();
  await p.getByPlaceholder("Search models").fill("thinks");
  await p.locator(".mp-opt", { hasText: "Thinks" }).first().click(); // by mouse: the model, then the level
  assert.equal(await pop.count(), 1);
  await p.getByRole("radio", { name: /^Default/ }).click();
  await p.locator("#composer").fill("again"); // a change is saved with the next message, like a change of model
  await p.keyboard.press("Enter");
  assert.equal((await changed).postDataJSON().effort, "");
  await p.locator(".send-actions .mp-trigger").first().click();
  await p.getByPlaceholder("Search models").fill("plain");
  await p.locator(".mp-opt", { hasText: "Plain" }).click();
  await until(async () => (await pop.count()) === 0); // nothing to pick for it: one click, as before
  await p.close();
});
