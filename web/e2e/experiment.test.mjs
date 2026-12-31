// Opt-in real-browser test, driven by tests/test_experiment_browser.py with isolated fixtures: approving the plan
// in Live turns into a live experiment card, and its outcome reads the same in Live, Runs, after a reload and on
// the job's own page.
import { test } from "node:test";
import assert from "node:assert/strict";
import { writeFile } from "node:fs/promises";
import { chromium } from "playwright-core";
const url = process.env.OT_EXPERIMENT_URL;
// "0/2 graded attempts passed" today; matched loosely so a clearer unit word does not break the evidence check
async function waitText(loc, re, ms = 10000) {
  const end = Date.now() + ms;
  while (!re.test(await loc.innerText())) {
    if (Date.now() > end) throw new Error(`timed out waiting for ${re}`);
    await new Promise((r) => setTimeout(r, 100));
  }
}
// the app shows nothing until the browser is signed in
async function signIn(page, code) {
  const base = new URL("/", url).href;
  await page.goto(`${base}auth/connect/${code}?next=/api/health`);
}
const outcome = (passed, graded) => new RegExp(`^${passed}/${graded} graded \\w+ passed$`);
test("approval becomes live evidence and outcomes agree across artifacts and reload", { skip: !url }, async () => {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  const page = await browser.newPage({ viewport: { width: 1500, height: 1050 } });
  page.setDefaultTimeout(10000);
  const errors = [];
  page.on("pageerror", (error) => errors.push(String(error)));
  await signIn(page, process.env.OT_E2E_SIGNIN);
  const panel = page.locator(".panel-body");
  const openPart = (name) => page.getByRole("navigation", { name: "This chat" }).getByRole("link", { name: new RegExp(`^${name}`) }).click();
  try {
    const board = page.waitForRequest((r) => new URL(r.url()).searchParams.get("session_id") === url.split("/").at(-1) && r.url().includes("/api/board?"));
    await page.goto(url);
    await board;
    const usage = page.locator(".usage-pill");
    await usage.waitFor();
    await waitText(usage, /spent/);
    // the pending plan is the Live tab's decision; its go-ahead says what it costs
    const go = panel.getByRole("button", { name: /^Approve & run · est\./ });
    await go.click();
    // Live now follows the running job: its title and attempts finished so far (1 of 2: one is held open)
    await panel.getByText("Two-task experiment").first().waitFor({ timeout: 15000 });
    await waitText(panel, /\b1\/2\b/);
    assert.equal(await panel.getByRole("button", { name: /^Approve & run · est\./ }).count(), 0, "the approved plan still asks");
    const doc = panel.getByRole("article", { name: "Testing import fixes" });
    const current = panel.getByRole("region", { name: "Current work" });
    const planMap = panel.getByRole("region", { name: "Plan progress" });
    await planMap.getByText("Try two tasks").waitFor();
    // while it runs, the agent's page is one line; it opens beside the chat
    await panel.getByRole("link", { name: /Testing import fixes/ }).click();
    await panel.frameLocator("iframe").getByText("Check imports").waitFor();
    await openPart("Overview");
    for (const width of [1440, 390]) {
      await page.setViewportSize({ width, height: 844 });
      if (width === 390) await page.getByRole("tab", { name: /^Live/ }).click();
      await current.waitFor();
      // let fonts load and the resized pane lay out before measuring it
      await panel.evaluate(async el => {
        await el.ownerDocument.fonts.ready;
        await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
      });
      const [content, viewport] = await panel.evaluate(el => [el.scrollWidth, el.clientWidth]);
      assert.ok(content <= viewport, `Live at ${width}px: ${content}px content overflows ${viewport}px panel`);
      const top = (await usage.boundingBox()).y;
      await panel.evaluate(el => { el.scrollTop = el.scrollHeight; });
      assert.equal((await usage.boundingBox()).y, top);
      await panel.evaluate(el => { el.scrollTop = 0; });
    }
    await page.setViewportSize({ width: 1440, height: 844 });
    await planMap.getByRole("button", { name: "Full plan" }).click();
    await panel.getByText(/Approval history · revision 1/).waitFor();
    await planMap.getByRole("button", { name: "Hide details" }).click();
    await panel.getByText("Two-task experiment").first().waitFor();
    await writeFile(process.env.OT_EXPERIMENT_RELEASE, "finish");
    await current.waitFor({ state: "detached" });
    await doc.waitFor();
    await panel.getByRole("region", { name: "Latest result" }).waitFor();
    // the app's own result leads; the agent's page, written before it, says it is older
    assert.ok((await panel.locator(".live-results").boundingBox()).y < (await doc.boundingBox()).y);
    await doc.getByText("Written before the latest result.").waitFor();
    await openPart("Evaluations");
    await panel.getByText(outcome(0, 2)).first().waitFor({ timeout: 10000 });
    await page.reload();
    // the page is in the address, so a reload comes back to it
    await panel.getByText(outcome(0, 2)).first().waitFor();
    await panel.locator('a[href^="#/jobs/"]').first().click();
    await page.waitForURL(/#\/c\/[^/]+\/logs\//); // its log opens beside the chat
    // the job's own page: the same outcome, as the experiment's "graded passed" figure
    await page.getByRole("group", { name: outcome(0, 2) }).or(page.getByText(outcome(0, 2))).first().waitFor();
    await page.goto(process.env.OT_HISTORY_URL);
    await page.locator(".msg-avatar .ot-mark").first().waitFor();
    await planMap.getByRole("button", { name: /Train candidate/ }).waitFor();
    await planMap.getByText(/side by side with step/).first().waitFor();
    await planMap.getByRole("button", { name: "Full plan" }).click();
    await panel.getByText("Planned in parallel · compare").first().waitFor();
    // The project's traces are on a page of their own; a chat's Data shows only that chat's.
    await page.route("**/api/traces/examples", route => route.fulfill({ json: {
      total:2, kept:1, min_score:0.5, rows:[
        {key:"held", score:0.95, in:false, sealed:true, reasons:[], ask:"Hidden request"},
        {key:"train", score:0.85, in:true, sealed:false, reasons:[], ask:"Fix pagination"},
      ],
    }}));
    await page.goto(new URL("#/traces/sessions", page.url()).href);
    const traces = page.locator(".main");
    await traces.getByText("Fix pagination").waitFor();
    await traces.getByRole("button", { name: "in 1", exact: true }).click();
    assert.equal(await traces.locator(".tx-row").count(), 1);
    await traces.getByRole("button", { name: "sealed 1", exact: true }).click();
    await traces.getByText("Sealed for evaluation").waitFor();
    assert.equal(await traces.locator(".tx-pick").count(), 0);
    assert.doesNotMatch(await traces.innerText(), /Hidden request|No training set yet/);
    assert.deepEqual(errors, []);
  } catch (e) {
    // what the page showed when it failed, for the pytest output
    throw new Error(`${e.message}\n--- page ---\n${(await page.locator(".main").innerText().catch(() => "")).slice(0, 1500)}`);
  } finally { await browser.close(); }
});

test("home leads to the decision, and the chat asks before it sends the version on screen", { skip: !url }, async () => {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  try {
    const page = await browser.newPage();
    page.setDefaultTimeout(5000);
    await signIn(page, process.env.OT_E2E_SIGNIN_2);
    const sid = url.split("/").at(-1);
    const decision = { question: "Ship v1?", options: ["Ship it", "Not yet"], approves: { needs: ["promote"], cost_usd: 0 } };
    const artifact = { id: "demo-choice", session_id: sid, kind: "eval_comparison", title: "Compare v1", version: 2,
      tab: "metrics", links: [], summary: "Base and v1 both passed 7/8.", decision };
    const requests = [];
    await page.route("**/api/artifacts", r => r.fulfill({ json: [artifact] }));
    await page.route("**/api/artifacts/*/decide", r => {
      const body = r.request().postDataJSON();
      requests.push(body);
      decision.chosen = body.option;
      return r.fulfill({ json: artifact });
    });
    await page.route("**/api/session/*/prompt", r => {
      requests.push(new URL(r.request().url()).pathname);
      return r.fulfill({ json: {} });
    });
    await page.goto(new URL("/", url).href);
    const pin = page.locator(".decision-pin");
    await page.locator(".attention-row").filter({ hasText: "Ship v1?" }).click(); // home leads to the chat that asks
    await page.locator(".agent-foot .decision-pin").waitFor();
    await pin.getByText("Ship it", { exact: true }).click();
    await pin.getByText("Cancel").click();
    assert.equal(requests.length, 0);
    await page.setViewportSize({ width: 390, height: 844 });
    await pin.getByText("Ship it", { exact: true }).click();
    assert.equal(requests.length, 0);
    await pin.getByText("Confirm Ship it").click();
    await pin.waitFor({ state: "detached" });
    assert.deepEqual(requests, [{option:"Ship it", note:"", version:2}, "/api/session/" + sid + "/prompt"]);
  } finally { await browser.close(); }
});
