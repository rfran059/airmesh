// Regression: Smooth outline is a boolean toggle, not a numeric density knob.
// Surface pts remains the only wall-resolution control; old v6 numeric
// splineDensity settings migrate to the checkbox.
import { chromium } from "playwright-core";

const BASE = process.env.AIRMESH_BASE || "http://127.0.0.9:8090/";
const CHROME = process.env.AIRMESH_CHROME || undefined;
const failures = [];
let checks = 0;
const check = (name, cond, detail = "") => {
  checks++;
  console.log(`${cond ? "PASS" : "FAIL"}  ${name}${detail ? "  — " + detail : ""}`);
  if (!cond) failures.push(name);
};

const browser = await chromium.launch(CHROME ? { executablePath: CHROME, headless: true } : { headless: true });
const context = await browser.newContext({ viewport: { width: 1600, height: 1000 } });
const page = await context.newPage();
await page.goto(BASE, { waitUntil: "networkidle" });

const setFakeElement = (p, n) => p.evaluate((nPerSurface) => {
  state.elements = [{
    name: "Be_183-056", path: "C:/tmp/Be_183-056.txt",
    chord_mm: 100, aoa_deg: 0, dx_c: 0, dy_c: 0,
    mode: "absolute", anchor: "front", n_per_surface: nPerSurface,
    te_gap_c: 0, mirror: "auto", stack_aoa: 0,
  }];
}, n);

const initial = await page.evaluate(() => ({
  hasCheckbox: !!document.querySelector("#splineOutline"),
  checked: document.querySelector("#splineOutline")?.checked,
  hasNumeric: !!document.querySelector("#splineDensity"),
  help: document.querySelector("#splineHelp")?.textContent || "",
  section: document.querySelector("#splineOutline")?.closest("section")?.querySelector("h2")?.textContent || "",
  topoSection: document.querySelector("#topology")?.closest("section")?.querySelector("h2")?.textContent || "",
}));
check("Smooth outline lives in section 2 (Elements), beside orientation",
  /2 · Elements/.test(initial.section) && /4 · Mesh/.test(initial.topoSection),
  JSON.stringify({ section: initial.section.trim(), topo: initial.topoSection.trim() }));
check("Smooth outline is a checkbox, not a numeric density field",
  initial.hasCheckbox && initial.hasNumeric === false,
  JSON.stringify({ hasCheckbox: initial.hasCheckbox, hasNumeric: initial.hasNumeric }));
check("Smooth outline defaults on",
  initial.checked === true, String(initial.checked));
check("help names Surface pts as the only wall-resolution control in 5.0",
  initial.help.includes("Surface pts") && initial.help.includes("capped at 4× Surface pts") &&
  initial.help.includes("C-grid geometry layers") &&
  !initial.help.includes("Geometry layers") && !initial.help.includes("Wall cells") &&
  !initial.help.includes("adds up to") && !initial.help.includes("positive settings are equivalent"),
  initial.help);

await setFakeElement(page, 18);
const onPayload = await page.evaluate(() => payload().elements[0]);
check("toggle on sends spline true and density 1",
  onPayload.spline === true && onPayload.spline_density === 1 &&
  onPayload.n_per_surface === 18,
  JSON.stringify({ spline: onPayload.spline, density: onPayload.spline_density, n: onPayload.n_per_surface }));

await page.uncheck("#splineOutline");
await page.waitForTimeout(120);
const off = await page.evaluate(() => ({
  checked: document.querySelector("#splineOutline").checked,
  saved: JSON.parse(localStorage.getItem("airmesh.settings.v6") || "null"),
  el: payload().elements[0],
}));
check("toggle off sends spline false and density 0",
  off.checked === false && off.el.spline === false && off.el.spline_density === 0 &&
  off.el.n_per_surface === 18,
  JSON.stringify({ checked: off.checked, spline: off.el.spline, density: off.el.spline_density, n: off.el.n_per_surface }));
check("toggle off is persisted as a boolean",
  off.saved?.splineOutline === false && !("splineDensity" in (off.saved || {})),
  JSON.stringify(off.saved));

await page.reload({ waitUntil: "networkidle" });
check("saved toggle off survives reload",
  (await page.evaluate(() => document.querySelector("#splineOutline").checked)) === false);

await page.check("#splineOutline");
await page.waitForTimeout(80);
await setFakeElement(page, 60);
const moreStations = await page.evaluate(() => payload().elements[0]);
check("Surface pts changes wall stations independently of the toggle",
  moreStations.n_per_surface === 60 && moreStations.spline === true &&
  moreStations.spline_density === 1,
  JSON.stringify({ n: moreStations.n_per_surface, spline: moreStations.spline, density: moreStations.spline_density }));

for (const [legacyValue, want] of [["0", false], ["6", true]]) {
  const ctx = await browser.newContext({ viewport: { width: 1600, height: 1000 } });
  const p = await ctx.newPage();
  await p.addInitScript((density) => {
    localStorage.setItem("airmesh.settings.v6", JSON.stringify({
      splineDensity: density, wake: "off", topology: "quadrilateral",
    }));
  }, legacyValue);
  await p.goto(BASE, { waitUntil: "networkidle" });
  const got = await p.evaluate(() => ({
    checked: document.querySelector("#splineOutline").checked,
    hasNumeric: !!document.querySelector("#splineDensity"),
  }));
  check(`legacy numeric splineDensity=${legacyValue} migrates to ${want}`,
    got.checked === want && got.hasNumeric === false, JSON.stringify(got));
  await ctx.close();
}

await browser.close();
console.log(`\n${failures.length ? "FAIL" : "PASS"}: ${checks - failures.length}/${checks} checks`);
process.exit(failures.length ? 1 : 0);
