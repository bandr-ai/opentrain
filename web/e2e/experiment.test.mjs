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
// the app shows nothing until the browser is signed in and the terms are answered
async function signIn(page, code) {
  const base = new URL("/", url).href;
  await page.goto(`${base}auth/connect/${code}?next=/api/health`);
  await page.request.post(base + "api/terms", { data: { agreed: true } });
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
  const tab = (name) => page.getByRole("tab", { name, exact: true });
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
    await doc.frameLocator("iframe").getByText("Check imports").waitFor();
    for (const width of [1440, 390]) {
      await page.setViewportSize({ width, height: 844 });
      if (width === 390) await page.getByRole("tab", { name: /Live & details/ }).click();
      await current.waitFor();
      // let fonts load and the resized pane lay out before measuring it
      await panel.evaluate(async el => {
        await el.ownerDocument.fonts.ready;
        await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
      });
      assert.ok((await current.boundingBox()).y < (await doc.boundingBox()).y);
      const [content, viewport] = await panel.evaluate(el => [el.scrollWidth, el.clientWidth]);
      assert.ok(content <= viewport, `Live at ${width}px: ${content}px content overflows ${viewport}px panel`);
      const top = (await usage.boundingBox()).y;
      await panel.evaluate(el => { el.scrollTop = el.scrollHeight; });
      assert.equal((await usage.boundingBox()).y, top);
      await panel.evaluate(el => { el.scrollTop = 0; });
    }
    await page.setViewportSize({ width: 1440, height: 844 });
    await tab("Plan").click();
    await panel.getByText(/Approval history · revision 1/).waitFor();
    await tab("Live").click();
    await panel.getByText("Two-task experiment").first().waitFor();
    await writeFile(process.env.OT_EXPERIMENT_RELEASE, "finish");
    await current.waitFor({ state: "detached" });
    await doc.waitFor();
    await panel.locator(".live-results").waitFor();
    // the app's own result leads; the agent's page, written before it, says it is older
    assert.ok((await panel.locator(".live-results").boundingBox()).y < (await doc.boundingBox()).y);
    await doc.getByText("Written before the latest result above.").waitFor();
    await tab("Runs").click();
    await panel.getByText(outcome(0, 2)).first().waitFor({ timeout: 10000 });
    await page.reload();
    // An experiment already has a result in Runs. One tab per job crowds out the main navigation.
    await tab("Live").waitFor();
    assert.equal(await tab("Two-task experiment").count(), 0);
    await tab("Runs").click();
    await panel.getByText(outcome(0, 2)).first().waitFor();
    await panel.locator('a[href^="#/jobs/"]').first().click();
    await page.waitForURL(/#\/jobs\//);
    // the job's own page: the same outcome, as the experiment's "graded passed" figure
    await page.getByRole("group", { name: outcome(0, 2) }).or(page.getByText(outcome(0, 2))).first().waitFor();
    await page.goto(process.env.OT_HISTORY_URL);
    const history = panel.getByRole("region", { name: "Agent activity" });
    await history.getByText("Review sessions").waitFor();
    await page.reload();
    await history.getByText("Record query").waitFor();
    const avatar = page.locator(".msg-avatar .monkey").first();
    await avatar.waitFor();
    const theme = await page.addStyleTag({ content: "svg rect { fill: currentColor !important }" });
    const colors = await avatar.locator("rect").evaluateAll(rs => new Set(rs.map(r => getComputedStyle(r).fill)).size);
    assert.equal(colors, 4, "avatar keeps distinct fur, face, eyes and highlights");
    await theme.evaluate(el => el.remove());
    assert.equal(await history.locator("details").count(), 2);
    await history.getByText("Review sessions").click();
    await history.locator("pre").first().waitFor();
    await planMap.getByText("Planned in parallel").waitFor();
    const first = await planMap.getByText("Train candidate").boundingBox();
    const base = await planMap.getByText("Evaluate base").boundingBox();
    const candidate = await planMap.getByText("Evaluate candidate").boundingBox();
    assert.ok(first.y < base.y && base.x < candidate.x && Math.abs(base.y - candidate.y) < 2);
    await tab("Plan").click();
    await panel.getByText("Planned in parallel · compare").first().waitFor();
    // A project trace can be eligible without belonging to a built training set.
    await page.route("**/api/session/*/data", route => route.fulfill({ json: {
      chat: {started:true}, tasks:{training:0, sealed:0, items:[], repos:[]},
      datasets:[], training_set:null, traces:{imported:2},
    }}));
    await page.route("**/api/traces/examples", route => route.fulfill({ json: {
      total:2, kept:1, min_score:0.5, rows:[
        {key:"held", score:0.95, in:false, sealed:true, reasons:[], ask:"Hidden request"},
        {key:"train", score:0.85, in:true, sealed:false, reasons:[], ask:"Fix pagination"},
      ],
    }}));
    await tab("Data").click();
    await panel.getByText("Fix pagination").waitFor();
    assert.equal(await panel.locator(".tx-row").count(), 1);
    assert.equal(await panel.locator(".tx-strip").isVisible(), false);
    await panel.getByLabel("Filter traces").selectOption("sealed");
    await panel.getByText("Sealed for evaluation").waitFor();
    assert.equal(await panel.locator(".tx-pick").count(), 0);
    assert.doesNotMatch(await panel.innerText(), /Hidden request|No training set yet/);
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
