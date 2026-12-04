// Opt-in real-browser test, driven by tests/test_experiment_browser.py with isolated fixtures.
import { test } from "node:test";
import assert from "node:assert/strict";
import { writeFile } from "node:fs/promises";
import { chromium } from "playwright-core";
const url = process.env.OT_EXPERIMENT_URL;
test("approval becomes live evidence and outcomes agree across artifacts and reload", { skip: !url }, async () => {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  const page = await browser.newPage({ viewport: { width: 1500, height: 1050 } });
  const errors = [];
  page.on("pageerror", (error) => errors.push(String(error)));
  try {
    await page.goto(url);
    await page.getByRole("button", { name: /Run the plan/ }).click();
    await page.locator(".panel-body .experiment").waitFor();
    assert.equal(await page.locator(".panel-body .plan-pending").count(), 0);
    await page.getByRole("tab", { name: "Plan", exact: true }).waitFor({ timeout: 15000 });
    await page.getByRole("tab", { name: "Plan", exact: true }).click();
    await page.getByText("Revision 1 · approved", { exact: true }).waitFor();
    await page.getByRole("tab", { name: "Live", exact: true }).click();
    const experiment = page.locator(".panel-body .experiment").first();
    await experiment.getByText("0/1 graded attempts passed", { exact: true }).waitFor();
    assert.match(await experiment.innerText(), /1\/2.*finished/s);
    await writeFile(process.env.OT_EXPERIMENT_RELEASE, "finish");
    await experiment.getByText("0/2 graded attempts passed", { exact: true }).waitFor({ timeout: 10000 });
    await page.getByRole("tab", { name: "Runs", exact: true }).click();
    await page.locator(".panel-body").getByText("0/2 graded attempts passed", { exact: true }).waitFor();
    await page.reload();
    await page.locator(".panel-body").getByText("0/2 graded attempts passed", { exact: true }).waitFor();
    await page.locator(".panel-body").getByRole("link", { name: "View experiment", exact: true }).first().click();
    await page.getByText("0/2 graded attempts passed", { exact: true }).first().waitFor();
    assert.deepEqual(errors, []);
  } finally { await browser.close(); }
});
