// Regression: the UI defaults to the project-local dedicated output folder
// returned by /api/fs (not the legacy sibling ...\airmesh\output), saves that
// choice, and migrates a saved legacy default once.
import { chromium } from "playwright-core";

const BASE = process.env.AIRMESH_BASE || "http://127.0.0.9:8090/";
const CHROME = process.env.AIRMESH_CHROME || undefined;
const API = BASE.replace(/\/$/, "") + "/";
const failures = [];
let checks = 0;
const check = (name, cond, detail = "") => {
  checks++;
  console.log(`${cond ? "PASS" : "FAIL"}  ${name}${detail ? "  — " + detail : ""}`);
  if (!cond) failures.push(name);
};

const fsInfo = await (await fetch(`${API}api/fs`)).json();
const expected = fsInfo.default_output;
const legacy = `${fsInfo.path}\\airmesh\\output`;
check("api/fs returns project-local default_output", typeof expected === "string" &&
  expected.endsWith("\\output") && !expected.toLowerCase().startsWith(legacy.toLowerCase()) &&
  fsInfo.default_output_available === true && fsInfo.default_output_error === null,
  JSON.stringify({ expected, legacy, available: fsInfo.default_output_available }));

const browser = await chromium.launch(CHROME ? { executablePath: CHROME, headless: true } : { headless: true });
const context = await browser.newContext({ viewport: { width: 1600, height: 1000 } });
const page = await context.newPage();
await page.goto(BASE, { waitUntil: "networkidle" });
await page.waitForFunction(() => document.getElementById("outDir").value.length > 0);
const fresh = await page.evaluate(() => ({
  outDir: document.getElementById("outDir").value,
  saved: JSON.parse(localStorage.getItem("airmesh.settings.v6") || "null")?.outDir,
}));
check("fresh UI defaults to the dedicated project output folder",
  fresh.outDir === expected && fresh.saved === expected, JSON.stringify(fresh));

const page2 = await context.newPage();
await page2.addInitScript((value) => {
  localStorage.setItem("airmesh.settings.v6", JSON.stringify({
    outDir: value, wake: "off", topology: "quadrilateral",
  }));
}, legacy);
await page2.goto(BASE, { waitUntil: "networkidle" });
await page2.waitForFunction(() => document.getElementById("outDir").value.length > 0);
const migrated = await page2.evaluate(() => ({
  outDir: document.getElementById("outDir").value,
  saved: JSON.parse(localStorage.getItem("airmesh.settings.v6") || "null")?.outDir,
}));
check("saved legacy sibling default migrates to project output",
  migrated.outDir === expected && migrated.saved === expected,
  JSON.stringify(migrated));

const custom = "C:\\tmp\\custom-output-keep";
const page3 = await context.newPage();
await page3.addInitScript((value) => {
  localStorage.setItem("airmesh.settings.v6", JSON.stringify({ outDir: value, wake: "off" }));
}, custom);
await page3.goto(BASE, { waitUntil: "networkidle" });
await page3.waitForTimeout(300);
const kept = await page3.evaluate(() => document.getElementById("outDir").value);
check("a user-chosen output folder is not overwritten", kept === custom, kept);

// Default unavailable: browsing still works, saved settings stay intact, and
// the UI surfaces the server's explicit error instead of persisting a bad path.
const context2 = await browser.newContext({ viewport: { width: 1600, height: 1000 } });
const page4 = await context2.newPage();
await page4.route("**/api/fs", (route) => route.fulfill({
  status: 200, contentType: "application/json",
  body: JSON.stringify({
    ...fsInfo, default_output_available: false,
    default_output_error: "default output folder unavailable: C:\\x\\output: blocked",
  }),
}));
await page4.addInitScript((value) => {
  localStorage.setItem("airmesh.settings.v6", JSON.stringify({ outDir: value, wake: "off" }));
}, custom);
await page4.goto(BASE, { waitUntil: "networkidle" });
await page4.waitForTimeout(400);
const unavailable = await page4.evaluate(() => ({
  outDir: document.getElementById("outDir").value,
  saved: JSON.parse(localStorage.getItem("airmesh.settings.v6") || "null")?.outDir,
  status: document.getElementById("statusMsg").textContent,
}));
check("default failure keeps existing folder and shows an error",
  unavailable.outDir === custom && unavailable.saved === custom &&
  unavailable.status.includes("default output folder unavailable"),
  JSON.stringify(unavailable));
await context2.close();

// Incomplete response (missing availability fields) must not persist a fallback.
const context3 = await browser.newContext({ viewport: { width: 1600, height: 1000 } });
const page5 = await context3.newPage();
await page5.route("**/api/fs", (route) => route.fulfill({
  status: 200, contentType: "application/json",
  body: JSON.stringify({ path: fsInfo.path, parent: fsInfo.parent, dirs: [], writable: true, sep: fsInfo.sep }),
}));
await page5.addInitScript((value) => {
  localStorage.setItem("airmesh.settings.v6", JSON.stringify({ outDir: value, wake: "off" }));
}, custom);
await page5.goto(BASE, { waitUntil: "networkidle" });
await page5.waitForTimeout(400);
const incomplete = await page5.evaluate(() => ({
  outDir: document.getElementById("outDir").value,
  saved: JSON.parse(localStorage.getItem("airmesh.settings.v6") || "null")?.outDir,
  status: document.getElementById("statusMsg").textContent,
}));
check("incomplete availability response keeps settings and warns",
  incomplete.outDir === custom && incomplete.saved === custom &&
  incomplete.status.includes("Default output folder unavailable"),
  JSON.stringify(incomplete));

// A failed request is not treated as success and never overwrites settings.
const page6 = await context3.newPage();
await page6.route("**/api/fs", (route) => route.fulfill({ status: 500, body: "server error" }));
await page6.addInitScript((value) => {
  localStorage.setItem("airmesh.settings.v6", JSON.stringify({ outDir: value, wake: "off" }));
}, custom);
await page6.goto(BASE, { waitUntil: "networkidle" });
await page6.waitForTimeout(400);
const failed = await page6.evaluate(() => ({
  outDir: document.getElementById("outDir").value,
  saved: JSON.parse(localStorage.getItem("airmesh.settings.v6") || "null")?.outDir,
  status: document.getElementById("statusMsg").textContent,
}));
check("fs request failure keeps settings and reports the check failure",
  failed.outDir === custom && failed.saved === custom &&
  failed.status.includes("Could not check default output folder"),
  JSON.stringify(failed));

// Exact legacy default match only: a case-distinct string is not rewritten.
const legacyCase = legacy.toUpperCase();
const page7 = await context3.newPage();
await page7.addInitScript((value) => {
  localStorage.setItem("airmesh.settings.v6", JSON.stringify({ outDir: value, wake: "off" }));
}, legacyCase);
await page7.goto(BASE, { waitUntil: "networkidle" });
await page7.waitForTimeout(400);
const caseKept = await page7.evaluate(() => ({
  outDir: document.getElementById("outDir").value,
  saved: JSON.parse(localStorage.getItem("airmesh.settings.v6") || "null")?.outDir,
}));
check("case-distinct path is preserved (exact legacy match only)",
  caseKept.outDir === legacyCase && caseKept.saved === legacyCase,
  JSON.stringify(caseKept));
await context3.close();

// Failure paths must preserve BOTH an empty field and an exact saved legacy
// default, and must reject availability=true with a missing/blank path.
async function fsCase(name, { seed, route, wantError }) {
  const ctx = await browser.newContext({ viewport: { width: 1600, height: 1000 } });
  const p = await ctx.newPage();
  if (route) await p.route("**/api/fs", route);
  await p.addInitScript((value) => {
    if (value === null) localStorage.removeItem("airmesh.settings.v6");
    else localStorage.setItem("airmesh.settings.v6", JSON.stringify({ outDir: value, wake: "off" }));
  }, seed);
  await p.goto(BASE, { waitUntil: "networkidle" });
  await p.waitForTimeout(400);
  const got = await p.evaluate(() => ({
    outDir: document.getElementById("outDir").value,
    savedOut: JSON.parse(localStorage.getItem("airmesh.settings.v6") || "null")?.outDir,
    status: document.getElementById("statusMsg").textContent,
  }));
  await ctx.close();
  const fieldOk = got.outDir === (seed === null ? "" : seed);
  const savedOk = seed === null ? (got.savedOut === undefined || got.savedOut === null)
                                : got.savedOut === seed;
  check(name, fieldOk && savedOk && got.status.includes(wantError), JSON.stringify(got));
}

const unavailableRoute = (route) => route.fulfill({
  status: 200, contentType: "application/json",
  body: JSON.stringify({ ...fsInfo, default_output_available: false,
    default_output_error: "default output folder unavailable: blocked" }),
});
await fsCase("unavailable default leaves an empty field untouched", {
  seed: null, route: unavailableRoute, wantError: "default output folder unavailable" });
await fsCase("unavailable default preserves exact saved legacy default", {
  seed: legacy, route: unavailableRoute, wantError: "default output folder unavailable" });
await fsCase("HTTP 500 preserves exact saved legacy default", {
  seed: legacy, route: (r) => r.fulfill({ status: 500, body: "server error" }),
  wantError: "Could not check default output folder" });
await fsCase("available=true with missing default path preserves legacy default", {
  seed: legacy,
  route: (r) => r.fulfill({ status: 200, contentType: "application/json",
    body: JSON.stringify({ ...fsInfo, default_output_available: true, default_output: undefined }) }),
  wantError: "Default output folder unavailable" });
await fsCase("available=true with blank default path preserves legacy default", {
  seed: legacy,
  route: (r) => r.fulfill({ status: 200, contentType: "application/json",
    body: JSON.stringify({ ...fsInfo, default_output_available: true, default_output: "   " }) }),
  wantError: "Default output folder unavailable" });

// Incomplete /api/fs with missing or blank base path must not build a legacy
// comparison string or rewrite settings, even when default fields look valid.
for (const [label, pathValue] of [["missing", undefined], ["blank", "   "]]) {
  for (const [seedLabel, seed] of [["empty", null], ["saved legacy", legacy]]) {
    const body = { ...fsInfo, default_output_available: true, default_output: expected };
    if (pathValue === undefined) delete body.path; else body.path = pathValue;
    await fsCase(`${label} d.path with valid default leaves ${seedLabel} field untouched`, {
      seed,
      route: (r) => r.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(body) }),
      wantError: "Default output folder unavailable",
    });
  }
}

// Trailing-separator variant is not the exact legacy string and must not migrate.
const trailing = legacy + "\\";
const context4 = await browser.newContext({ viewport: { width: 1600, height: 1000 } });
const page8 = await context4.newPage();
await page8.addInitScript((value) => {
  localStorage.setItem("airmesh.settings.v6", JSON.stringify({ outDir: value, wake: "off" }));
}, trailing);
await page8.goto(BASE, { waitUntil: "networkidle" });
await page8.waitForTimeout(400);
const trailingGot = await page8.evaluate(() => ({
  outDir: document.getElementById("outDir").value,
  saved: JSON.parse(localStorage.getItem("airmesh.settings.v6") || "null")?.outDir,
}));
check("trailing-separator variant is preserved (exact legacy match only)",
  trailingGot.outDir === trailing && trailingGot.saved === trailing,
  JSON.stringify(trailingGot));
await context4.close();

await page.route("**/api/fs?path=**", (route) => {
  const requested = new URL(route.request().url()).searchParams.get("path");
  const initial = requested === expected;
  return route.fulfill({ json: { path: initial ? "/out/" : requested,
    parent: "/", dirs: initial ? ["case"] : [], writable: true, sep: "/" } });
});
await page.click("#browse");
await page.locator("#fsList button").waitFor();
await page.locator("#fsClose").focus();
await page.keyboard.press("Shift+Tab");
check("backward Tab stays in the folder picker", await page.locator("#fsPick").evaluate(el => el === document.activeElement));
await page.keyboard.press("Tab");
check("forward Tab wraps to Close", await page.locator("#fsClose").evaluate(el => el === document.activeElement));
await page.locator("#fsList button").click();
await page.waitForFunction(() => document.querySelector("#fsPath").textContent.includes("case"));
check("folder picker uses the server's path separator", (await page.locator("#fsPath").textContent()) === "/out/case");
await page.keyboard.press("Escape");
check("Escape restores focus to Browse", await page.locator("#browse").evaluate(el => el === document.activeElement));

await browser.close();
console.log(`\n${failures.length ? "FAIL" : "PASS"}: ${checks - failures.length}/${checks} checks`);
process.exit(failures.length ? 1 : 0);
