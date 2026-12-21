// Regression: wake shape controls are visible/disabled correctly, saved v6
// wakeWidth settings migrate to the start/end half-width pair that matches
// the legacy flare (0.10 chord per chord downstream) while still submitting
// the legacy single-width payload until a shape control is edited, and the
// real Generate button submits an untouched v6 length of 25 without native
// validity rejecting it. The seeded settings are written only once so a
// reload proves saved-state persistence, not a fresh migration.
import { chromium } from "playwright-core";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const BASE = process.env.AIRMESH_BASE || "http://127.0.0.9:8090/";
const API = BASE.replace(/\/$/, "") + "/";
const CHROME = process.env.AIRMESH_CHROME || undefined;
const foilDir = fs.mkdtempSync(path.join(os.tmpdir(), "airmesh-wake-"));
const foil = path.join(foilDir, "wake_foil.dat");
{
  const lines = [];
  const n = 120;
  for (let i = 0; i <= n; i++) {
    const x = i / n;
    const yt = 0.12 * 5 * (0.2969 * Math.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2
      + 0.2843 * x ** 3 - 0.1015 * x ** 4);
    lines.push(`${(x * 100).toFixed(4)} ${(yt * 100).toFixed(4)}`);
  }
  for (let i = n - 1; i >= 1; i--) {
    const x = i / n;
    const yt = 0.12 * 5 * (0.2969 * Math.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2
      + 0.2843 * x ** 3 - 0.1015 * x ** 4);
    lines.push(`${(x * 100).toFixed(4)} ${(-yt * 100).toFixed(4)}`);
  }
  fs.writeFileSync(foil, lines.join("\n") + "\n", "utf8");
}
const browser = await chromium.launch(CHROME ? { executablePath: CHROME, headless: true } : { headless: true });
let page = await browser.newPage({ viewport: { width: 1600, height: 1000 } });
let meshPayload = null;
function track(p) {
  p.on("request", (req) => {
    if (req.url().endsWith("/api/mesh") && req.method() === "POST") {
      try { meshPayload = req.postDataJSON(); } catch { meshPayload = null; }
    }
  });
}
track(page);
function legacyExpr(lengthMm) {
  const l = Number(lengthMm).toFixed(6);
  return "((abs(-(x-(100.000000))*(0.000000000)+(y-(0.000000))*(1.000000000))" +
    "-(40.000000)-(0.100000)*max((x-(100.000000))*(1.000000000)+(y-(0.000000))*(0.000000000),0))" +
    "+10*max(-((x-(100.000000))*(1.000000000)+(y-(0.000000))*(0.000000000)),0)" +
    "+10*max(((x-(100.000000))*(1.000000000)+(y-(0.000000))*(0.000000000))-(" + l + "),0))" +
    "/100.000000";
}
const failures = [];
let checks = 0;
const check = (name, cond, detail = "") => {
  checks++;
  console.log(`${cond ? "PASS" : "FAIL"}  ${name}${detail ? "  — " + detail : ""}`);
  if (!cond) failures.push(name);
};
async function waitJob(jobId, timeoutMs = 180000) {
  const deadline = Date.now() + timeoutMs;
  let job = null;
  while (Date.now() < deadline) {
    job = await (await fetch(`${API}api/jobs/${encodeURIComponent(jobId)}`)).json();
    if (job.status === "done" || job.status === "error") return job;
    await new Promise((r) => setTimeout(r, 500));
  }
  return job;
}
async function submitAndWait(label) {
  const loaded = await page.evaluate(() => state.elements.length);
  if (loaded === 0) {
    await page.setInputFiles("#fileInput", foil);
    await page.waitForFunction(() => state.elements.length === 1, null, { timeout: 15000 });
  }
  const responsePromise = page.waitForResponse(
    (r) => r.url().endsWith("/api/mesh") && r.request().method() === "POST",
    { timeout: 30000 });
  await page.click("#run");
  const resp = await responsePromise;
  const body = await resp.json().catch(() => ({}));
  check(`${label}: Generate accepted`, resp.status() === 200 && typeof body.job === "string",
    `HTTP ${resp.status()} job=${body.job}`);
  const job = typeof body.job === "string" ? await waitJob(body.job) : null;
  check(`${label}: job finished done with passed true`,
    !!job && job.status === "done" && job.result?.passed === true,
    JSON.stringify({ status: job?.status, passed: job?.result?.passed, error: job?.error }));
  return { job, posted: meshPayload?.mesh || {} };
}

await page.addInitScript(() => {
  // Seed the v6 fixture only on a fresh localStorage; a reload must keep the
  // settings the app itself saved (including wakeLegacy).
  if (!localStorage.getItem("airmesh.settings.v6")) {
    localStorage.setItem("airmesh.settings.v6", JSON.stringify({
      wake: "on", topology: "quadrilateral", splineOutline: false,
      layers: "8", wakeLen: "25", wakeWidth: "0.4", wakeRatio: "99",
    }));
  }
});
await page.goto(BASE, { waitUntil: "networkidle" });
const readMigrated = () => page.evaluate(() => {
  const val = (id) => document.getElementById(id).value;
  const len = document.getElementById("wakeLen");
  const mesh = payload().mesh;
  return {
    legacy: val("wakeLegacy"),
    rowsHidden: document.getElementById("wakeRows").classList.contains("hidden"),
    start: val("wakeStart"),
    startWidth: val("wakeWidthStart"),
    endWidth: val("wakeWidthEnd"),
    lenMin: len.getAttribute("min"),
    lenMax: len.getAttribute("max"),
    lenValid: len.checkValidity(),
    enabled: ["wakeLen", "wakeStart", "wakeWidthStart", "wakeWidthEnd"]
      .every((id) => !document.getElementById(id).disabled),
    mesh: {
      wake: mesh.wake,
      wake_start_c: mesh.wake_start_c,
      wake_length_c: mesh.wake_length_c,
      wake_width_c: mesh.wake_width_c,
      wake_width_start_c: mesh.wake_width_start_c,
      wake_width_end_c: mesh.wake_width_end_c,
      has_start_width: "wake_width_start_c" in mesh,
      has_end_width: "wake_width_end_c" in mesh,
    },
    saved: JSON.parse(localStorage.getItem("airmesh.settings.v6") || "null"),
  };
});
const migrated = await readMigrated();
check("wake rows visible and enabled", !migrated.rowsHidden && migrated.enabled, JSON.stringify(migrated));
check("v6 wakeWidth 0.4 / len 25 migrates to displayed start 0.4 and end 2.9",
  Math.abs(Number(migrated.startWidth) - 0.4) < 1e-9 &&
  Math.abs(Number(migrated.endWidth) - 2.9) < 1e-9 &&
  migrated.lenValid === true && migrated.lenMin === "0" && migrated.lenMax === null,
  JSON.stringify({ startWidth: migrated.startWidth, endWidth: migrated.endWidth,
    lenMin: migrated.lenMin, lenMax: migrated.lenMax, lenValid: migrated.lenValid }));
check("migrated v6 settings keep submitting the legacy single-width payload",
  migrated.legacy === "1" &&
  migrated.mesh.wake === true &&
  migrated.mesh.wake_length_c === 25 &&
  migrated.mesh.wake_start_c === 0 &&
  Math.abs(migrated.mesh.wake_width_c - 0.4) < 1e-9 &&
  !migrated.mesh.has_start_width && !migrated.mesh.has_end_width,
  JSON.stringify(migrated.mesh));
check("migration persisted wakeLegacy and migrated widths to localStorage",
  migrated.saved?.wakeLegacy === "1" && migrated.saved?.wakeLen === "25" &&
  Math.abs(Number(migrated.saved?.wakeWidthStart) - 0.4) < 1e-9 &&
  Math.abs(Number(migrated.saved?.wakeWidthEnd) - 2.9) < 1e-9,
  JSON.stringify(migrated.saved));

// Reload without reseeding: the saved marker and legacy payload must persist.
await page.reload({ waitUntil: "networkidle" });
const reloaded = await readMigrated();
check("legacy wake distinction persists across reload",
  reloaded.legacy === "1" && reloaded.mesh.wake_length_c === 25 &&
  Math.abs(reloaded.mesh.wake_width_c - 0.4) < 1e-9 &&
  !reloaded.mesh.has_start_width && !reloaded.mesh.has_end_width &&
  reloaded.lenValid === true && reloaded.lenMax === null &&
  reloaded.saved?.wakeLegacy === "1",
  JSON.stringify({ legacy: reloaded.legacy, mesh: reloaded.mesh,
    lenMax: reloaded.lenMax, savedLegacy: reloaded.saved?.wakeLegacy }));

// Untouched v6 with length 25 submitted through the real Generate button must
// pass native validity and build the C-grid structured wake fan (5.0 removed
// the historical gmsh MathEval wake size field).
const v6 = await submitAndWait("untouched v6 length 25");
check("untouched v6 submission sends legacy wake fields",
  v6.posted.wake === true && v6.posted.wake_length_c === 25 &&
  v6.posted.wake_start_c === 0 && Math.abs(v6.posted.wake_width_c - 0.4) < 1e-9 &&
  !("wake_width_start_c" in v6.posted) && !("wake_width_end_c" in v6.posted),
  JSON.stringify(v6.posted));
check("untouched v6 length 25 job passes without a legacy MathEval wake field",
  v6.job?.status === "done" && v6.job?.result?.passed === true &&
  v6.job?.result?.wake_field_expr == null,
  JSON.stringify({ status: v6.job?.status, passed: v6.job?.result?.passed,
    expr: v6.job?.result?.wake_field_expr }));

// Legacy length change: displayed end follows start + 0.10*length, persists
// across reload, and is carried into explicit mode when only start offset is
// edited afterwards.
await page.fill("#wakeLen", "10");
await page.waitForTimeout(100);
const lenEdited = await page.evaluate(() => ({
  legacy: document.getElementById("wakeLegacy").value,
  endWidth: document.getElementById("wakeWidthEnd").value,
  saved: JSON.parse(localStorage.getItem("airmesh.settings.v6") || "null"),
  mesh: payload().mesh,
}));
check("legacy length change updates displayed end width and keeps legacy payload",
  lenEdited.legacy === "1" && Math.abs(Number(lenEdited.endWidth) - 1.4) < 1e-9 &&
  lenEdited.saved?.wakeLegacy === "1" && lenEdited.saved?.wakeLen === "10" &&
  Math.abs(Number(lenEdited.saved?.wakeWidthEnd) - 1.4) < 1e-9 &&
  lenEdited.mesh.wake_length_c === 10 && Math.abs(lenEdited.mesh.wake_width_c - 0.4) < 1e-9 &&
  !("wake_width_start_c" in lenEdited.mesh) && !("wake_width_end_c" in lenEdited.mesh),
  JSON.stringify({ legacy: lenEdited.legacy, endWidth: lenEdited.endWidth, mesh: lenEdited.mesh }));
await page.reload({ waitUntil: "networkidle" });
const lenReload = await readMigrated();
check("legacy length change and derived end width persist across reload",
  lenReload.legacy === "1" && lenReload.mesh.wake_length_c === 10 &&
  Math.abs(Number(lenReload.startWidth) - 0.4) < 1e-9 &&
  Math.abs(Number(lenReload.endWidth) - 1.4) < 1e-9 &&
  lenReload.mesh.wake_start_c === 0 &&
  !lenReload.mesh.has_start_width && !lenReload.mesh.has_end_width,
  JSON.stringify({ legacy: lenReload.legacy, startWidth: lenReload.startWidth,
    endWidth: lenReload.endWidth, mesh: lenReload.mesh }));
await page.fill("#wakeStart", "-0.25");
await page.waitForTimeout(100);
const offsetEdited = await page.evaluate(() => ({
  legacy: document.getElementById("wakeLegacy").value,
  startWidth: document.getElementById("wakeWidthStart").value,
  endWidth: document.getElementById("wakeWidthEnd").value,
  mesh: payload().mesh,
}));
check("editing only start offset carries current derived widths into explicit mode",
  offsetEdited.legacy === "" && Math.abs(Number(offsetEdited.startWidth) - 0.4) < 1e-9 &&
  Math.abs(Number(offsetEdited.endWidth) - 1.4) < 1e-9 &&
  offsetEdited.mesh.wake_length_c === 10 && offsetEdited.mesh.wake_start_c === -0.25 &&
  Math.abs(offsetEdited.mesh.wake_width_start_c - 0.4) < 1e-9 &&
  Math.abs(offsetEdited.mesh.wake_width_end_c - 1.4) < 1e-9,
  JSON.stringify({ legacy: offsetEdited.legacy, startWidth: offsetEdited.startWidth,
    endWidth: offsetEdited.endWidth, mesh: offsetEdited.mesh }));

// Editing a shape control opts into the explicit start/end pair, which is
// sent exactly and accepted by native HTML validity; switching mode persists.
await page.fill("#wakeLen", "2");
await page.selectOption("#wake", "on");
await page.fill("#wakeStart", "-0.25");
await page.fill("#wakeWidthStart", "0");
await page.fill("#wakeWidthEnd", "0.22");
await page.fill("#wakeShift", "0");
await page.fill("#wakeRatio", "20");
const validity = await page.evaluate(() => Object.fromEntries(
  ["wakeLen", "wakeStart", "wakeWidthStart", "wakeWidthEnd", "wakeShift"].map(
    (id) => [id, document.getElementById(id).checkValidity()])));
check("native validity accepts default length 2 and fractional triangle width",
  Object.values(validity).every(Boolean), JSON.stringify(validity));
const edited = await page.evaluate(() => ({
  legacy: document.getElementById("wakeLegacy").value,
  lenMin: document.getElementById("wakeLen").getAttribute("min"),
  lenMax: document.getElementById("wakeLen").getAttribute("max"),
  savedLegacy: JSON.parse(localStorage.getItem("airmesh.settings.v6") || "null")?.wakeLegacy,
  mesh: payload().mesh,
}));
check("editing shape controls opts into explicit triangle payload and bounds",
  edited.legacy === "" && edited.lenMin === "0.001" && edited.lenMax === "20" &&
  edited.savedLegacy === "" && edited.mesh.wake_length_c === 2 &&
  edited.mesh.wake_start_c === -0.25 &&
  edited.mesh.wake_width_start_c === 0 && edited.mesh.wake_width_end_c === 0.22,
  JSON.stringify({ legacy: edited.legacy, lenMin: edited.lenMin, lenMax: edited.lenMax,
    savedLegacy: edited.savedLegacy, mesh: edited.mesh }));

await page.reload({ waitUntil: "networkidle" });
const explicitReload = await readMigrated();
check("explicit mode also persists across reload",
  explicitReload.legacy === "" && explicitReload.mesh.wake_length_c === 2 &&
  explicitReload.mesh.wake_start_c === -0.25 &&
  explicitReload.mesh.wake_width_start_c === 0 &&
  explicitReload.mesh.wake_width_end_c === 0.22 &&
  explicitReload.lenMax === "20",
  JSON.stringify({ legacy: explicitReload.legacy, mesh: explicitReload.mesh,
    lenMax: explicitReload.lenMax }));

const tri = await submitAndWait("triangle");
check("submitted browser payload carries default length 2 and widths 0/0.22",
  tri.posted.wake === true && tri.posted.wake_length_c === 2 &&
  tri.posted.wake_start_c === -0.25 && tri.posted.wake_width_start_c === 0 &&
  tri.posted.wake_width_end_c === 0.22,
  JSON.stringify({ wake: tri.posted.wake, length: tri.posted.wake_length_c,
    start: tri.posted.wake_start_c, ws: tri.posted.wake_width_start_c, we: tri.posted.wake_width_end_c }));

// Untouched v6 zero-length legacy setting must still pass native validity,
// Generate, and build the C-grid structured wake fan with length 0.
const ctxZero = await browser.newContext({ viewport: { width: 1600, height: 1000 } });
const pageZero = await ctxZero.newPage();
track(pageZero);
await pageZero.addInitScript(() => {
  if (!localStorage.getItem("airmesh.settings.v6")) {
    localStorage.setItem("airmesh.settings.v6", JSON.stringify({
      wake: "on", topology: "quadrilateral", splineOutline: false,
      layers: "8", wakeLen: "0", wakeWidth: "0.4", wakeRatio: "99",
    }));
  }
});
await pageZero.goto(BASE, { waitUntil: "networkidle" });
const zeroState = await pageZero.evaluate(() => ({
  legacy: document.getElementById("wakeLegacy").value,
  lenValid: document.getElementById("wakeLen").checkValidity(),
  lenMin: document.getElementById("wakeLen").getAttribute("min"),
  lenMax: document.getElementById("wakeLen").getAttribute("max"),
  mesh: payload().mesh,
}));
check("untouched v6 zero length is valid and submits legacy wake fields",
  zeroState.legacy === "1" && zeroState.lenValid === true &&
  zeroState.lenMin === "0" && zeroState.lenMax === null &&
  zeroState.mesh.wake_length_c === 0 && zeroState.mesh.wake_start_c === 0 &&
  Math.abs(zeroState.mesh.wake_width_c - 0.4) < 1e-9 &&
  !("wake_width_start_c" in zeroState.mesh) && !("wake_width_end_c" in zeroState.mesh),
  JSON.stringify(zeroState));
page = pageZero;
const zeroJob = await submitAndWait("untouched v6 zero length");
check("zero-length v6 submission uses legacy length 0 and builds C-grid wake fan",
  zeroJob.posted.wake === true && zeroJob.posted.wake_length_c === 0 &&
  zeroJob.posted.wake_start_c === 0 && Math.abs(zeroJob.posted.wake_width_c - 0.4) < 1e-9 &&
  !("wake_width_start_c" in zeroJob.posted) && !("wake_width_end_c" in zeroJob.posted) &&
  zeroJob.job?.status === "done" && zeroJob.job?.result?.passed === true &&
  zeroJob.job?.result?.wake_field_expr == null,
  JSON.stringify({ posted: zeroJob.posted, status: zeroJob.job?.status,
    passed: zeroJob.job?.result?.passed }));
await ctxZero.close();

await browser.close();
try { fs.rmSync(foilDir, { recursive: true, force: true }); } catch { /* ignore */ }
console.log(`\n${failures.length ? "FAIL" : "PASS"}: ${checks - failures.length}/${checks} checks`);
process.exit(failures.length ? 1 : 0);
