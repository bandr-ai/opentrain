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
