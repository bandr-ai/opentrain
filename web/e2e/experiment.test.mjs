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
const outcome = (passed, graded) => new RegExp(`^${passed}/${graded} graded \\w+ passed$`);
test("approval becomes live evidence and outcomes agree across artifacts and reload", { skip: !url }, async () => {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  const page = await browser.newPage({ viewport: { width: 1500, height: 1050 } });
  page.setDefaultTimeout(10000);
  const errors = [];
  page.on("pageerror", (error) => errors.push(String(error)));
  const panel = page.locator(".panel-body");
  const tab = (name) => page.getByRole("tab", { name, exact: true });
  try {
    await page.goto(url);
    // the pending plan is the Live tab's decision; its go-ahead says what it costs
    const go = panel.getByRole("button", { name: /^Run it/ });
    await go.click();
    // Live now follows the running job: its title and attempts finished so far (1 of 2: one is held open)
    await panel.getByText("Two-task experiment").first().waitFor({ timeout: 15000 });
    await waitText(panel, /\b1\/2\b/);
    assert.equal(await panel.getByRole("button", { name: /^Run it/ }).count(), 0, "the approved plan still asks");
    await tab("Plan").click();
    await panel.getByText(/Approval history · revision 1/).waitFor();
    await tab("Live").click();
    await panel.getByText("Two-task experiment").first().waitFor();
    await writeFile(process.env.OT_EXPERIMENT_RELEASE, "finish");
    await tab("Runs").click();
    await panel.getByText(outcome(0, 2)).first().waitFor({ timeout: 10000 });
    await page.reload();
    await tab("Runs").click();
    await panel.getByText(outcome(0, 2)).first().waitFor();
    await panel.locator('a[href^="#/jobs/"]').first().click();
    await page.waitForURL(/#\/jobs\//);
    // the job's own page: the same outcome, as the experiment's "graded passed" figure
    await page.getByRole("group", { name: outcome(0, 2) }).or(page.getByText(outcome(0, 2))).first().waitFor();
    assert.deepEqual(errors, []);
  } catch (e) {
    // what the page showed when it failed, for the pytest output
    throw new Error(`${e.message}\n--- page ---\n${(await page.locator(".main").innerText().catch(() => "")).slice(0, 1500)}`);
  } finally { await browser.close(); }
});
