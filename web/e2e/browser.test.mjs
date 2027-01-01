// Browser tests for the web app against a real OpenTrain server (no model calls, nothing paid):
// reload keeps the chat, two tabs on two projects stay apart, a reconnect catches up, switching chats
// never shows the old chat. Start the server with OPENTRAIN_TELEMETRY=0, or each run counts as a new user.
// Run: OT_E2E_URL=http://127.0.0.1:7499 OT_E2E_A=/tmp/a OT_E2E_B=/tmp/b \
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
  assert.equal((await api(A, "GET", "/api/telemetry")).enabled, false, "Start the test server with OPENTRAIN_TELEMETRY=0");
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
  const title = async (t) => (await p.locator(".agent-title-t").textContent())?.includes(t);
  await until(() => title("stay in A"));
  await p.evaluate(() => { window.sameLoad = true; });
  const before = await listedRoots(p);
  await groupOf(p, b).getByText("go to B").click();
  await until(() => title("go to B"));
  assert.equal(await p.evaluate(() => window.sameLoad), true, "the app was loaded again");
  await until(async () => (await p.locator(".side-group.here").getAttribute("data-root")) === b);
  assert.deepEqual(await listedRoots(p), before);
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
  const menu = p.getByRole("navigation", { name: "This chat" });
  assert.match(await menu.innerText(), /Overview[\s\S]*Evaluations[\s\S]*Logs/);
  assert.equal(await menu.getByText("Training").count(), 0, "a page is on the menu once the chat has something for it");
  await menu.getByRole("link", { name: /Logs/ }).click();
  await live.getByRole("heading", { name: "Logs" }).waitFor();
  await live.getByRole("link", { name: /Score base/ }).waitFor();
  await p.getByRole("button", { name: "Hide Live" }).click();
  assert.equal(await p.locator(".panel-col").isVisible(), false);
  assert.deepEqual(errors, []);
  await p.close();
});

const RUN = { id: "run_1", chat: "", title: "Qwen on helpdesk", parent: null, state: "scored", method: "sft", base_model: "Qwen/Q", script: false,
  where: "modal", gpu: "A100", started: 1, ended: 3601, cost_usd: 3, cost_estimated: false, settings: { epochs: 2, learning_rate: 0.0001 }, steps: { done: 40, of: 40 },
  framework: { name: "TRL", version: "1.19.0", by: "opentrain", libs: { peft: "0.22.0" }, instead_of: { name: "Unsloth", why: "ValueError: no turn 2" } }, data: [{ name: "rows", kind: "dataset" }],
  models: [{ name: "v2", kind: "version", decision: "proposed" }], own_scores: [],
  score: { eval: "e1", model: "v2", test: "e1", on: "test", metric: "accuracy", value: 0.8, base: 0.5, final: true, at: 3600, graded: 100, higher_is_better: true, verdict: "better" },
  jobs: [{ id: "j1", title: "train it", kind: "train", state: "succeeded", trains: true, smoke: false, why: "started this run", cost_usd: 3, shared: false }] };

test("a chat's training runs open beside it, each with its own link, and nothing of another chat is there", async () => {
  const s = await api(A, "POST", "/api/session", { title: "A better helpdesk" });
  const better = { ...RUN, chat: s.id, scores: [RUN.score] };
  const own = { ...better, id: "run_2", title: "A script", score: null, scores: [], models: [], jobs: [],
    own_scores: [{ metric: "accuracy", value: 0.9, base: null, job: "j2" }] };
  const p = await browser.newPage({ storageState, viewport: { width: 1440, height: 950 } });
  const errors = [], asked = [];
  p.on("pageerror", (e) => errors.push(String(e)));
  await p.route("**/api/training*", (r) => { asked.push(r.request().url()); return r.fulfill({ json: { runs: [own, better], other: [], at: 0 } }); });
  await p.route("**/api/job", (r) => r.fulfill({ json: [{ id: "j1", session_id: s.id, title: "train it", kind: "train", state: "succeeded", cost_usd: 3, time: { started: 1, ended: 3601 } },
    { id: "jx", session_id: "ses_other", title: "another chat's work", kind: "train", state: "succeeded", time: { started: 1, ended: 2 } }] }));
  await p.route(/\/api\/job\/j1(\?|$)/, (r) => r.fulfill({ json: { id: "j1", session_id: s.id, title: "train it", kind: "train", state: "succeeded", cost_usd: 3, time: { started: 1, ended: 3601 } } }));
  await p.route("**/api/job/j1/logs*", (r) => r.fulfill({ json: { lines: ["step 1 loss 0.5", "step 2 loss 0.4", "0 errors", "ValueError: bad row"] } }));
  await p.goto(page(A, `#/c/${s.id}`));
  const live = p.locator(".live-panel"), menu = p.getByRole("navigation", { name: "This chat" });
  await live.getByRole("region", { name: "Best so far" }).getByText("Qwen on helpdesk").waitFor();
  await menu.getByRole("link", { name: /Training/ }).click();
  const rows = live.locator(".tr-list .tr-row");
  await rows.first().waitFor();
  assert.match(await rows.nth(0).innerText(), /by its own script[\s\S]*Not checked/);
  assert.match(await rows.nth(1).innerText(), /80\.0%[\s\S]*base 50\.0%[\s\S]*Better/);
  await rows.nth(1).click();
  await live.getByRole("heading", { name: "Qwen on helpdesk" }).waitFor();
  assert.match(await live.locator(".pf-head").innerText(), /Better than the base[\s\S]*Framework[\s\S]*TRL 1\.19\.0/);
  assert.match(await live.locator(".kt-stats").innerText(), /Cost[\s\S]*\$3\.00/);
  await live.getByText("Unsloth failed before the first step").waitFor(); // what trained it is not what was asked for: said
  assert.match(p.url(), new RegExp(`#/c/${s.id}/training/run_1$`));
  await p.reload();
  await live.getByRole("heading", { name: "Qwen on helpdesk" }).waitFor();
  const tabs = live.getByRole("navigation", { name: "This run" });
  await tabs.getByRole("link", { name: "Config" }).click(); // every tab has its own address
  await p.waitForURL(new RegExp(`#/c/${s.id}/training/run_1/config$`));
  await p.reload();
  assert.match(await live.getByRole("heading", { name: "Training", level: 2 }).locator("..").innerText(), /Learning rate\s+1e-4/);
  await tabs.getByRole("link", { name: /Logs/ }).click();
  await live.getByRole("searchbox", { name: "Search the log" }).fill("STEP 2");
  await until(async () => (await live.getByRole("log").innerText()).trim() === "step 2 loss 0.4");
  await live.getByRole("searchbox", { name: "Search the log" }).fill("");
  await live.getByRole("button", { name: "Errors 1" }).click(); // "0 errors" is not one
  await until(async () => (await live.getByRole("log").innerText()).trim() === "ValueError: bad row");
  await menu.getByRole("link", { name: /Logs/ }).click();
  await live.getByRole("link", { name: /train it/ }).click(); // a log opens here too: nobody leaves the chat
  await p.waitForURL(new RegExp(`#/c/${s.id}/logs/j1$`));
  assert.ok(await p.locator("#composer").isVisible());
  await live.getByRole("link", { name: "Qwen on helpdesk" }).waitFor(); // and says which run it was for
  await p.goBack();
  await live.getByRole("link", { name: /train it/ }).waitFor();
  assert.equal(await live.getByText("another chat's work").count(), 0);
  assert.ok(asked.length && asked.every((u) => u.includes(`session=${s.id}`)), "only this chat's runs are ever asked for");
  assert.deepEqual(errors, []);
  await p.close();
});

test("one training run opens at once; a second one makes it a list, and the first keeps its own link", async () => {
  const s = await api(A, "POST", "/api/session", { title: "Only one run" });
  const bare = { ...RUN, chat: s.id, state: "trained", score: null, scores: [], own_scores: [], models: [], jobs: [] };
  let runs = [bare];
  const p = await browser.newPage({ storageState, viewport: { width: 1440, height: 950 } });
  await p.route("**/api/training*", (r) => r.fulfill({ json: { runs, other: [], at: 0 } }));
  await p.route("**/api/job", (r) => r.fulfill({ json: [{ id: "j1", session_id: s.id, title: "train it", kind: "train", state: "succeeded", time: { started: 1, ended: 3601 } }] }));
  await p.goto(page(A, `#/c/${s.id}`));
  const live = p.locator(".live-panel");
  await p.getByRole("navigation", { name: "This chat" }).getByRole("link", { name: /Training/ }).click();
  await live.getByRole("heading", { name: "Qwen on helpdesk" }).waitFor();
  await live.getByRole("navigation", { name: "This run" }).waitFor();
  assert.match(p.url(), /\/training$/); // in place, so Back still leaves
  assert.equal(await live.locator(".pf-back").count(), 0, "there is no list to go back to");
  await live.getByRole("button", { name: "Ask the agent to record it" }).click();
  await until(async () => /"Qwen on helpdesk" \(run_1\)/.test(await p.locator("#composer").innerText()));
  await p.goBack();
  await p.waitForURL(new RegExp(`#/c/${s.id}$`));
  runs = [{ ...bare, id: "run_2", title: "A second try" }, bare];
  await p.goto(page(A, `#/c/${s.id}/training`));
  await p.reload();
  const rows = live.locator(".tr-list .tr-row");
  await rows.nth(1).waitFor();
  assert.equal(await live.locator(".tr-verdict").count(), 0, "no run has a verdict, so none leaves a gap");
  await rows.nth(1).click();
  await live.locator(".pf-back").waitFor();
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
    title: "An IT helpdesk model trained with LoRA on Qwen3.5-9B", version: 1, kind: "recipe_design", links: [], summary: "", created: new Date().toISOString() }] }));
  await p.goto(page(A, `#/c/${s.id}`));
  const panel = p.locator(".live-panel");
  await panel.getByRole("log").getByText(/loading Qwen\/Qwen3.5-9B/).waitFor({ timeout: 5000 }); // nothing is drawn: its log is open
  assert.deepEqual(await panel.locator(".live-disclosure .live-caption").allTextContents(), ["Activity and logs"]);
  assert.equal(await panel.getByRole("article").count(), 0, "while a job runs, the job is the thing to look at");
  if (process.env.OT_PLAN_PREVIEW) await panel.screenshot({ path: process.env.OT_PLAN_PREVIEW + "live.png" });
  await panel.getByText("Hide logs").click();
  await panel.getByText("Loading Qwen/Qwen3.5-9B on NVIDIA L40S").waitFor();
  await panel.getByText("View logs").click();
  assert.ok(await panel.getByRole("log").isVisible());
  await panel.getByText("Hide logs").click();
  await p.getByRole("navigation", { name: "This chat" }).getByRole("link", { name: "Recipe" }).click();
  await panel.locator(".doc-title").getByText(/IT helpdesk/).waitFor();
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
  const menu = p.getByRole("navigation", { name: "This chat" });
  assert.match(await menu.getByRole("link", { name: /Logs/ }).innerText(), /6/);
  await menu.getByRole("link", { name: /Logs/ }).click();
  await live.getByRole("button", { name: "Failed 2" }).waitFor();
  await menu.getByRole("link", { name: "Overview" }).click();

  await p.reload();
  await shows(broken.getByText(/failed partway/));

  jobs = [...jobs, job("score2", "Score the student again", "eval", { state: "succeeded", result: { passed: 6, tasks: 8, ungraded: 0 }, time: { started: now(), ended: now() + 5 } })];
  await shows(live.getByRole("region", { name: "Latest result" }).getByText("6 of 8 passed"));
  assert.equal(await broken.count(), 0, "a rerun that worked puts it right");
  await p.close();
});

test("the plan is approved in Live, then stays as a list that follows the work; reading further down is never interrupted", async () => {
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
  assert.equal(await live.getByRole("article").count(), 0, "the plan is the one thing to look at");
  await live.getByText("Waiting for your OK").waitFor();
  assert.equal(await board.count(), 0, "a plan is on the page once: until it is approved, as the thing to approve");
  await approve.click();
  await board.getByText("0 of 2 done").waitFor();
  assert.equal(await approve.count(), 0);
  const doc = live.getByRole("article", { name: "What your data is" });
  await doc.waitFor(); // nothing runs yet: back to the newest thing
  await live.frameLocator("iframe").getByText("rows").waitFor();
  let at = 0; // the page inside takes its height a moment after its words are there
  for (let i = 0; i < 50 && at < 400; i++) {
    at = await p.locator(".panel-body").evaluate((el) => { el.scrollTop = 900; return el.scrollTop; });
    if (at < 400) await p.waitForTimeout(100);
  }
  assert.ok(at >= 400, `the page never grew: scrolled to ${at}`);
  plan.steps[0] = { ...plan.steps[0], state: "succeeded", job_id: "e" };
  jobs = [{ id: "e", session_id: s.id, plan_step_id: "s1", title: "Score the base", kind: "eval", state: "succeeded",
    result: { passed: 2, tasks: 9, ungraded: 0 }, time: { started: now() - 5, ended: now() } }];
  const news = live.getByRole("button", { name: "Scores are in ↑" });
  await news.waitFor({ timeout: 15000 });
  assert.ok(await doc.isVisible(), "what is being read stays open");
  await news.click();
  await doc.getByText("Written before the latest result.").waitFor(); // still the newest page, and it says what it predates
  await board.getByText("1 of 2 done").waitFor({ timeout: 20000 });
  await board.getByRole("button", { name: /Score the base/ }).click();
  await board.getByText("2 of 9 passed").waitFor();
  await p.setViewportSize({ width: 390, height: 844 });
  await p.getByRole("tab", { name: /^Live/ }).click();
  assert.ok(await p.locator(".panel-body").evaluate((el) => el.scrollWidth <= el.clientWidth));
  await p.close();
});

test("steps stopped and run again say running, then done, in the list and in the full plan", async () => {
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
  await board.locator(".plan-row.st-stopped").nth(1).waitFor({ timeout: 8000 });
  assert.equal(await board.locator(".st-failed").count(), 0, "a stopped job did not fail");
  plan.steps = [again(plan.steps[0], "a3"), again(plan.steps[1], "a4")];
  await board.locator(".plan-row.st-running").nth(1).waitFor({ timeout: 20000 });
  await board.getByText("step 1 of 2").waitFor();
  await board.getByRole("button", { name: "Full plan" }).click();
  await board.locator(".pstep.st-running").nth(1).waitFor(); // the full plan loads when it is opened
  assert.equal(await board.getByText("cancelled by the agent").count(), 0);
  assert.equal(await board.getByRole("link", { name: "log ↗" }).first().getAttribute("href"), "#/jobs/j-a3");
  assert.equal(await board.getByLabel("1 more runs").count(), 2);
  plan.steps[0] = { ...plan.steps[0], state: "succeeded", ended: now() };
  plan.others = [{ job_id: "j-x", title: "A run nobody placed", started: now(), fits: [{ id: "screen", label: "Screen the models" }, { id: "rival", label: "Score the rival" }] },
    { job_id: "j-y", title: "Install the packages", started: now(), fits: [] }];
  await board.locator(".plan-row.st-done").waitFor({ timeout: 20000 });
  const also = board.getByLabel("Also running");
  await also.getByText("A run nobody placed").waitFor();
  await also.getByText("not on a step yet").waitFor();
  await also.getByText("could be: Screen the models or Score the rival").waitFor();
  await also.getByText("Install the packages").waitFor();
  // approved in the chat, not on the plan: its steps show the same, and nothing asks for an OK that was given
  plan.steps[1] = { ...plan.steps[1], label: "Score the rival again" };
  Object.assign(plan, { approved: false, waiting: false });
  await board.getByText("Score the rival again").first().waitFor({ timeout: 20000 });
  assert.equal(await p.getByRole("button", { name: /Approve/ }).count(), 0);
  await p.close();
});

test("the recipe page says what is trained now and how it got there, not the recipe first filed", async () => {
  const s = await api(A, "POST", "/api/session", { title: "Moved on" });
  const p = await browser.newPage({ storageState, viewport: { width: 1440, height: 900 } });
  const run = (id, base_model, method, started, more) => ({ id, chat: s.id, title: `Run ${id}`, parent: null, state: "trained", method, base_model, script: false, started, ended: started + 60,
    cost_usd: 1, cost_estimated: false, models: [], data: [], score: null, scores: [], own_scores: [], settings: { epochs: 3 }, jobs: [], ...more });
  await p.route("**/api/job", r => r.fulfill({ json: [{ id: "t", session_id: s.id, title: "Run c", kind: "train", state: "succeeded", time: { started: 3000, ended: 3060 } }] }));
  await p.route(/\/api\/training\?/, r => r.fulfill({ json: { at: 1, other: [], runs: [run("d", "x/Other", "sft", 4000, { state: "stopped" }), run("c", "g/Gemma-12B", "dpo", 3000), run("b", "g/Gemma-12B", "sft", 2000), run("a", "q/Qwen-4B", "sft", 1000)] } }));
  await p.route("**/api/session/*/recipes", r => r.fulfill({ json: { data: {}, history: [], training: { base_model: "q/Qwen-4B", method: "sft" } } }));
  await p.route("**/api/session/*/plan", r => r.fulfill({ json: { id: "m", session_id: s.id, approved: true, estimate_usd: 0, spent_usd: 0, steps: [],
    approvals: [{ revision: 1, at: 1900, goal: "", steps: [], differs: { items: [{ part: "base model", design: "q/Qwen-4B", plan: "g/Gemma-12B" }], why: "The person chose Gemma after Qwen moved little." } }] } }));
  await p.route("**/api/artifacts", r => r.fulfill({ json: [{ id: "recipe", session_id: s.id, tab: "live", title: "Train Qwen", version: 1, kind: "recipe_design", links: [], summary: "", created: new Date().toISOString() }] }));
  await p.goto(page(A, `#/c/${s.id}/recipe`));
  const live = p.locator(".live-panel");
  await live.locator(".kt-now").getByText("Gemma-12B").waitFor({ timeout: 8000 });
  assert.deepEqual(await live.locator(".kt-stages strong:visible").allInnerTexts(), ["Changed to DPO", "Changed to Gemma-12B", "Started with Qwen-4B, SFT"]);
  assert.equal(await live.getByText("You chose Gemma after Qwen moved little.").count(), 1);
  await live.getByText(/Tried since, with no model from it: Run d \(stopped\)/).waitFor();
  assert.equal(await live.locator(".doc-title").isVisible(), false, "the old recipe is folded");
  await live.getByText("The recipe this chat started from").click();
  await live.locator(".doc-title").getByText("Train Qwen").waitFor();
  await p.close();
});

test("another chat's log, score or page never opens in this chat, and says where it is", async () => {
  const [s, o] = [await api(A, "POST", "/api/session", { title: "Mine" }), await api(A, "POST", "/api/session", { title: "Theirs" })];
  const p = await browser.newPage({ storageState, viewport: { width: 1440, height: 900 } });
  await p.route("**/api/job", r => r.fulfill({ json: [{ id: "theirs", session_id: o.id, chat_id: o.id, title: "Secret work", kind: "command", state: "running", time: { started: 1 } }] }));
  await p.route("**/api/artifacts", r => r.fulfill({ json: [{ id: "pg", session_id: o.id, chat_id: o.id, tab: "notes", title: "Secret page", version: 1, kind: "note", links: [], summary: "", created: new Date().toISOString() }] }));
  // the server names the chat and sends nothing of the record (tests/test_chat_records.py), and only when it is told who asks
  for (const what of ["job/theirs", "eval/e1", "artifacts/pg", "artifacts/unlisted"]) await p.route(new RegExp(`/api/${what}`), r =>
    r.fulfill({ json: r.request().url().includes(`session=${s.id}`) ? { elsewhere: { chat: o.id, title: "Theirs" } } : { title: "Secret" } }));
  const live = p.locator(".live-panel");
  for (const [at, what] of [["logs/theirs", "work"], ["evaluations/e1", "score"], ["notes/pg", "page"], ["notes/unlisted", "page"]]) {
    await p.goto(page(A, `#/c/${s.id}/${at}`));
    await live.getByText(`This ${what} is another chat's`).waitFor({ timeout: 8000 });
    await live.getByText("It belongs to “Theirs”.").waitFor();
    assert.ok((await live.getByRole("link", { name: "Open it there" }).getAttribute("href")).startsWith(`#/c/${o.id}/`));
    assert.equal(await live.getByText(/Secret|do it/).count() + await live.getByRole("button", { name: "Cancel" }).count(), 0);
  }
  await p.close();
});

test("a step says what it waits for, why its last try failed in a sentence, and which runs the plan does not cover", async () => {
  const s = await api(A, "POST", "/api/session", { title: "Plain plan" });
  const p = await browser.newPage({ storageState, viewport: { width: 1440, height: 900 } });
  const now = Date.now() / 1000;
  const runs = [{ job_id: "a", state: "failed", title: "Train" }, { job_id: "b", state: "running", title: "Resume from step 106" }];
  const plan = { id: "w", session_id: s.id, approved: true, estimate_usd: 0, spent_usd: 0, goal: "Design", assumes: [], beyond: [{ job_id: "z", title: "Round 2" }], steps: [
    { id: "one", label: "Score, then train", kind: "command", state: "running", job_id: "b", all_runs: runs },
    { id: "two", label: "Final test", kind: "command", state: "ready", waits_for: "one", last_try: "failed", job_id: "c", all_runs: [{ job_id: "c", state: "failed", title: "Final test" }] }] };
  const job = (id, title, state, more) => ({ id, session_id: s.id, title, kind: "command", state, time: { started: now - 900, ...(state === "running" ? {} : { ended: now - 500 }) }, ...more });
  const log = "RuntimeError: exit code 1. Last log lines:\nv2s296 U1 raw wer 0.053\nImportError: Unsloth needs a newer transformers\nWrote (files created): 0 files under /tmp";
  let jobs = [job("a", "Train", "failed", { error: log, failure: { kind: "import", evidence: "ImportError: Unsloth needs a newer transformers" } }),
    job("b", "Resume from step 106", "running"), job("c", "Final test", "failed", { error: log })];
  await p.route("**/api/session/*/plan", r => r.fulfill({ json: plan }));
  await p.route("**/api/job", r => r.fulfill({ json: jobs }));
  await p.goto(page(A, `#/c/${s.id}`));
  const live = p.locator(".live-panel"), board = live.getByRole("region", { name: "Plan progress" });
  const two = board.getByRole("button", { name: /Final test/ });
  await two.getByText("waiting for step 1").waitFor({ timeout: 8000 });
  await two.getByText("last try failed").waitFor();
  assert.equal(await board.locator(".plan-row.st-failed").count(), 0);
  await board.getByText("now: Resume from step 106 · 2 runs, 1 failed").waitFor();
  await board.getByText(/1 training or scoring run since this plan is not on it/).waitFor();
  await board.getByRole("button", { name: /Score, then train/ }).click();
  await board.getByText("A package it needs is missing or the wrong version.").waitFor();
  await board.locator(".plan-in").getByText("ImportError: Unsloth needs a newer transformers").waitFor();
  await two.getByText("ImportError: Unsloth needs a newer transformers").waitFor(); // the last try's reason is on its row
  assert.equal(await live.getByText(/Last log lines|v2s296|Wrote \(/).count(), 0, "no raw log on the page");
  // it ends, and nothing is trying again: the failure stands on its own step, said once
  jobs = [jobs[0], job("b", "Resume from step 106", "failed", { error: "x", failure: { kind: "timeout", evidence: "" } }), jobs[2]];
  plan.steps[0] = { ...plan.steps[0], state: "failed", all_runs: [runs[0], { ...runs[1], state: "failed" }] };
  await board.locator(".plan-row.st-failed > button").getByText("It ran out of time.").waitFor({ timeout: 20000 });
  await board.getByText("Nothing has tried it again yet.").waitFor();
  assert.equal(await live.getByRole("region", { name: "Not fixed yet" }).count(), 0);
  await p.close();
});

test("the agent's notes keep their place when the recipe is saved again, and say what they predate", async () => {
  const s = await api(A, "POST", "/api/session", { title: "Notes and recipe" });
  const p = await browser.newPage({ storageState, viewport: { width: 1440, height: 950 } });
  const ago = (sec) => new Date(Date.now() - sec * 1000).toISOString();
  await p.route("**/api/job", r => r.fulfill({ json: [{ id: "j", session_id: s.id, title: "Score base", kind: "eval", state: "succeeded",
    result: { passed: 5, tasks: 9, ungraded: 0 }, time: { started: Date.now() / 1000 - 600, ended: Date.now() / 1000 - 300 } }] }));
  await p.route("**/api/artifacts", r => r.fulfill({ json: [
    { id: "recipe", session_id: s.id, tab: "live", title: "The recipe", version: 6, kind: "recipe_design", links: [], summary: "", created: ago(10) },
    { id: "notes", session_id: s.id, tab: "live", title: "Why this model", version: 1, kind: "run_overview", links: [], summary: "", created: ago(900) }] }));
  await p.goto(page(A, `#/c/${s.id}`));
  const live = p.locator(".live-panel");
  // the recipe is newer, but it is one line that leads to its page; the notes keep theirs
  await live.getByRole("region", { name: "Recipe" }).getByRole("link", { name: /The recipe/ }).waitFor({ timeout: 8000 });
  await live.getByRole("article", { name: "Why this model" }).getByText("Written before the latest result.").waitFor();
  const menu = p.getByRole("navigation", { name: "This chat" });
  await menu.getByRole("link", { name: /Notes/ }).click();
  await live.locator(".tr-list").getByRole("link", { name: /Why this model/ }).click();
  await live.locator(".doc-title").getByText("Why this model").waitFor();
  assert.match(await menu.locator("[aria-current]").innerText(), /Notes/);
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
  const menu = p.getByRole("navigation", { name: "This chat" });
  await menu.getByRole("link", { name: /Notes/ }).waitFor({ timeout: 5000 });
  await p.evaluate(() => window.dispatchEvent(new CustomEvent("opentrain:open-live", { detail: "sweep" })));
  await p.locator(".live-panel .doc-title").getByText("Sweep so far").waitFor();
  jobs = [{ id: "sub", session_id: "ses_helper", chat_id: s.id, title: "Helper's run", kind: "command", state: "running",
    time: { started: Date.now() / 1000 } }];
  await menu.getByRole("link", { name: /Overview/ }).click();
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

test("in a chat the sidebar has its menu, with every chat still listed under it, one click away", async () => {
  const s = await api(A, "POST", "/api/session", { title: "Has a page" });
  const empty = await api(A, "POST", "/api/session", { title: "Nothing yet" });
  const p = await browser.newPage({ storageState });
  await p.route("**/api/artifacts", (r) => r.fulfill({ json: [{ id: "known", session_id: s.id, title: "What we know", version: 1, kind: "report", links: [], summary: "",
    created: new Date().toISOString() }] }));
  await p.goto(page(A, `#/c/${s.id}`));
  const menu = p.getByRole("navigation", { name: "This chat" }), side = p.getByRole("complementary", { name: "Chats" });
  await side.getByRole("navigation", { name: "This chat" }).getByRole("link", { name: /Notes/ }).waitFor();
  const x = async (l) => (await p.locator(l).boundingBox()).x;
  assert.ok((await x(".panel-col")) < (await x(".chat-col")), "Live is beside its menu");
  await side.locator(".side-group").first().waitFor();
  await p.getByRole("button", { name: "Hide Live" }).click();
  await menu.getByRole("link", { name: /Overview/ }).click(); // the menu brings Live back
  await p.locator(".panel-col").waitFor();
  await p.keyboard.press("ControlOrMeta+b"); // no sidebar: the menu is on top of Live
  await p.locator(".panel-col").getByRole("navigation", { name: "This chat" }).waitFor();
  await p.keyboard.press("ControlOrMeta+b");
  await side.getByRole("link", { name: /Nothing yet/ }).click();
  await until(() => p.url().endsWith(empty.id));
  await side.locator(".side-group").first().waitFor(); 
  await until(async () => (await menu.count()) === 0 || !(await menu.isVisible()));
  await p.close();
});

test("Live: a link brings it back however often it is clicked, a dataset opens in the chat, a page that did not load says so, and a decision is never missed", async () => {
  const s = await api(A, "POST", "/api/session", { title: "Has scores" }), other = await api(A, "POST", "/api/session", { title: "Has the work" });
  const p = await browser.newPage({ storageState }), now = Date.now() / 1000;
  const art = (id, more) => ({ id, session_id: s.id, title: id, version: 1, kind: "report", links: [], summary: "", created: new Date().toISOString(), ...more });
  let pages = [art("Run report", { tab: "runs" })];
  await p.route("**/api/artifacts", (r) => r.fulfill({ json: pages }));
  await p.route(/\/api\/job(\?|$)/, (r) => r.fulfill({ json: [{ id: "job_x", session_id: other.id, kind: "command", title: "Its work", state: "running", progress: null, time: { created: now, started: now } }] }));
  await p.route(/\/api\/(evaluations|training)\?/, (r) => r.fulfill({ status: 500, json: { error: "the disk is full" } }));
  await p.goto(page(A, `#/c/${s.id}`));
  const live = p.locator(".panel-col");
  await live.getByText("Run report").first().waitFor(); // its only page is one about a run
  assert.ok((await p.locator(".busy-t").getAttribute("href")).endsWith(other.id), "to the chat the work is in");
  await p.evaluate(() => { const a = document.createElement("a"); a.href = "#/data/rows"; a.textContent = "the rows"; a.id = "to-rows"; document.querySelector(".chat-col").append(a); });
  for (let i = 0; i < 2; i++) {
    await p.locator("#to-rows").click();
    await until(() => p.url().endsWith(`/c/${s.id}/data/rows`));
    await live.waitFor();
    await p.getByRole("button", { name: "Hide Live" }).click();
    await until(async () => !(await live.isVisible()));
  }
  pages = [art("Scores", { tab: "metrics", decision: { question: "Ship it?", options: ["Yes", "No"] }, status: "open", open: true })];
  await p.goto(page(A, `#/c/${s.id}/training`));
  await p.reload();
  await live.waitFor();
  await live.getByRole("alert").getByText(/the disk is full/).waitFor();
  await p.goto(page(A, `#/c/${s.id}`));
  await live.getByRole("button", { name: /Ship it\?/ }).waitFor();
  await p.close();
});

test("Live: a graph with no values yet is not drawn: the script's own bar and its log are there instead, until it has some", async () => {
  const s = await api(A, "POST", "/api/session", { title: "A script" });
  const p = await browser.newPage({ storageState, viewport: { width: 1440, height: 950 } }), now = Date.now() / 1000;
  const bar = (n) => `Processed prompts:  ${n / 5}%|███▏  | ${n}/500 [11:37<04:32,  1.98s/it, est. speed input: 341.20 toks/s]`;
  const job = { id: "job_s", session_id: s.id, title: "Score both", kind: "command", state: "running", progress: null, detail: "", active_at: now,
    time: { created: now - 60, started: now - 60 }, views: [{ kind: "line", title: "How many projects have been tested?", x: "t", y: "step" }] };
  const axis = { label: "t", range: null, log: false }, graph = { kind: "graph", title: "How many projects have been tested?", panels: [], facts: [], x: { ...axis, cats: null }, y: axis, y2: null, marks: [], rows: [] };
  let graphs = [graph];
  await p.route("**/api/job", (r) => r.fulfill({ json: [job] }));
  await p.route("**/api/job/job_s/graphs*", (r) => r.fulfill({ json: { rows: 0, start: 0, graphs } }));
  await p.route("**/api/job/job_s/logs*", (r) => r.fulfill({ json: { lines: ["loading the model", bar(350), bar(355), bar(360)] } }));
  await p.goto(page(A, `#/c/${s.id}`));
  const live = p.locator(".live-panel"), work = live.getByRole("region", { name: "Current work" });
  await work.getByText("Processed prompts: 360 of 500").waitFor();
  assert.equal(await work.getByRole("progressbar").getAttribute("aria-valuenow"), "72");
  await live.getByRole("log").getByText("loading the model").waitFor();
  assert.equal(await live.locator(".ll-row").count(), 2, "one bar, at its latest");
  assert.equal(await live.getByText("How many projects have been tested?").count(), 0);
  graphs = [{ ...graph, x: { ...axis, range: [0, 60], cats: null }, y: { ...axis, label: "done", range: [0, 5] },
    panels: [{ title: "", series: [{ name: "done", kind: "line", axis: "left", color: 0, n: 2, segs: [[[0, 1], [60, 5]]] }] }] }];
  await work.getByText("How many projects have been tested?").waitFor({ timeout: 8000 });
  await until(async () => !(await live.getByRole("log").isVisible()));
  await p.close();
});

test("the chat's spend pill does not count the unspent part of a running job", async () => {
  const s = await api(A, "POST", "/api/session", { title: "Part-way through training" });
  const p = await browser.newPage({ storageState });
  try {
    await p.route("**/api/job", r => r.fulfill({ json: [
      { id: "training", session_id: s.id, kind: "train", title: "Training", state: "running", cost_usd: 2.73 },
    ] }));
    await p.route("**/api/board?*", async route => {
      const response = await route.fetch(), board = await response.json();
      await route.fulfill({ json: { ...board, spend: { ...board.spend, total_usd: 4.65, running_usd: 4.47,
        spent_usd: 2.91, spent_gpu_usd: 2.73, spent_api_usd: 0.18, remaining_usd: 1.74, unmetered_usd: 0 } } });
    });
    await p.goto(page(A, `#/c/${s.id}`));
    const pill = p.getByRole("button", { name: /\$2\.91 spent.*about \$1\.74 more to finish/ });
    await pill.click();
    const details = await p.getByRole("group", { name: "Context and spend" }).innerText();
    assert.match(details, /\$2\.73 GPU · \$0\.18 model APIs/);
    assert.doesNotMatch(details, /\$4\.65/);
  } finally { await p.close(); }
});
