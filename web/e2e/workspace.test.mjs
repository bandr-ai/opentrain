// Render the workspace without a browser or a running training service.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import ts from "typescript";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";

const require = createRequire(import.meta.url);
function workspace(fixtures = {}, ids = []) {
  const src = readFileSync(new URL("../src/pages/Workspace.tsx", import.meta.url), "utf8");
  const { outputText } = ts.transpileModule(src, {compilerOptions: {
    module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX, target: ts.ScriptTarget.ES2022,
  }});
  const mocks = {
    "./names": {sourceName: (project,id)=>id, displayTitle: (title,id)=>title || id}, "./Data": {}, "../api": {}, "../ui": {money: n=>"$"+n, pct: n=>n*100+"%"},
    "../useResource": {useResource: url=>({data:fixtures[url]})},
    react: {...React, useState: v=>[Array.isArray(v) ? ids : v, ()=>{}]},
  };
  const exports = {};
  new Function("require", "exports", outputText)(name=>mocks[name] ?? require(name), exports);
  return exports;
}
const render = (component, props) => renderToStaticMarkup(React.createElement(component, props));

test("only shared tasks count toward before and after", () => {
  const props = {base:{name:"base",tasks:20}, attempt:{name:"v2",tasks:15,
    baseline_comparison:{tasks:10,before:4,after:6,fixed:3,regressed:1}}};
  const html = render(workspace().BeforeAfter, props);
  assert.match(html, /\+20 pp/);
  assert.match(html, /3 fixed · 1 regressed · 3 still failing/);
  assert.match(html, /10 tasks graded/);
});
test("a pair of jobs shows comparable fields and flags different data", () => {
  const jobs = ["a","b"].map((id,i)=>({id,kind:"train",settings:{epochs:i+1},metrics:{},dataset:id}));
  const page = workspace({"/api/experiments":jobs,"/api/versions":{versions:[]}}, ["a","b"]);
  const html = render(page.Experiments);
  assert.match(html,/Run comparison/);
  assert.match(html,/Compare results with care/);
  assert.match(html,/epochs<\/th><td>1<\/td><td>2/);
});
test("split summary includes training and sealed counts only", () => {
  const page = workspace({"/api/data":{built:{training:9,heldout:3}},"/api/dataset":[{name:"docs",counts:{train:22,heldout:8}}]});
  const html = render(page.Splits);
  assert.match(html,/9 training/);
  assert.match(html,/8 sealed/);
});

test("the explorer offers imports even when no datasets exist", () => {
  const page = workspace({"/api/dataset":[]});
  const html = render(page.Splits);
  assert.match(html, /Import dataset/);
  assert.match(html, /No imported datasets yet/);
  assert.doesNotMatch(html, /Delete training row/);
});

test("project labels and dataset suffixes preserve source identity", () => {
  const src = readFileSync(new URL("../src/pages/names.ts", import.meta.url), "utf8");
  const exports = {};
  new Function("exports", ts.transpileModule(src, {compilerOptions: {
    module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022,
  }}).outputText)(exports);
  const {sourceName, availableName, displayTitle} = exports;
  assert.equal(displayTitle("Hack Hour RL ×2", "run"), "RL ×2");
  assert.equal(displayTitle("Hack Hour: Review changes", "chat"), "Review changes");
  assert.equal(displayTitle("Review Hack Hour", "chat"), "Review Hack Hour");
  assert.equal(sourceName("checkout","coding"), "checkout / coding");
  assert.notEqual(sourceName("orders","coding"), sourceName("checkout","coding"));
  const taken = new Set(["coding", "orders", "orders-2"]);
  assert.equal(availableName("coding", taken), "coding-2");
  assert.equal(availableName("orders", taken), "orders-3");
  assert.equal(availableName("orders.test", taken), "orders.test");
  const long = "x".repeat(64);
  assert.equal(availableName(long, new Set([long])).length, 64);
});
