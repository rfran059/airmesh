// Browser check for the seven-element cap on a running airmesh server.
//
// Run: node tests/e2e_seven_elements.mjs
//   env: AIRMESH_BASE (default http://127.0.0.9:8090/), AIRMESH_CHROME optional,
//        AIRMESH_FOILS_DIR optional parent directory for the run's fixture dir.
// Requires playwright-core + its Chromium (same as ui_regression.mjs) and a
// server with real Gmsh (the submitted job really meshes). One job ~20-60 s.
//
// Fixtures go into a fresh mkdtemp subdirectory (AIRMESH_FOILS_DIR is only its
// parent) and only that subdirectory is removed, including on setup failure.
//
// Asserts:
//  - three uploads in successive batches retain 7 elements (3 + 4 in the UI)
//  - an eighth upload is refused client-side with the seven-element message
//  - every topology is a C-grid build (5.0 removed Geometry layers and cgrid_blocks)
//  - the default Generate posts the quadrilateral C-grid topology and the
//    completed job carries positive cgrid_core_quads plus cgrid fan metrics;
//    exported-MSH artifact readback (non-empty airfoil_N_wall boundaries) is
//    verified by the 7-element E2E script.
import { chromium } from "playwright-core";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const BASE = process.env.AIRMESH_BASE || "http://127.0.0.9:8090/";
const CHROME = process.env.AIRMESH_CHROME || undefined;
const API = BASE.replace(/\/$/, "") + "/";
const FOIL_PARENT = process.env.AIRMESH_FOILS_DIR || null;

function makeFoil(file, thickness) {
  const lines = [];
  const n = 120;
  for (let i = 0; i <= n; i++) {
    const x = i / n;
    const yt = 5 * thickness * (0.2969 * Math.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2
      + 0.2843 * x ** 3 - 0.1015 * x ** 4);
    lines.push(`${(x * 100).toFixed(4)} ${(yt * 100).toFixed(4)}`);
  }
  for (let i = n - 1; i >= 1; i--) {
    const x = i / n;
    const yt = 5 * thickness * (0.2969 * Math.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2
      + 0.2843 * x ** 3 - 0.1015 * x ** 4);
    lines.push(`${(x * 100).toFixed(4)} ${(-yt * 100).toFixed(4)}`);
  }
  fs.writeFileSync(file, lines.join("\n") + "\n", "utf8");
}

const failures = [];
const check = (name, cond, detail = "") => {
  console.log(`${cond ? "PASS" : "FAIL"}  ${name}${detail ? "  — " + detail : ""}`);
  if (!cond) failures.push(name);
};

let foilDir = null;
let browser = null;
try {
  if (FOIL_PARENT) fs.mkdirSync(FOIL_PARENT, { recursive: true });
  foilDir = fs.mkdtempSync(path.join(FOIL_PARENT ? path.resolve(FOIL_PARENT) : os.tmpdir(), "airmesh-7-"));
  const thicknesses = [0.12, 0.10, 0.14, 0.08, 0.16, 0.09, 0.11, 0.13];
  const foils = thicknesses.map((t, i) => {
    const f = path.join(foilDir, `seven_e${i + 1}.dat`);
    makeFoil(f, t);
    return f;
  });

  browser = await chromium.launch(CHROME ? { executablePath: CHROME, headless: true } : { headless: true });
  let meshPayload = null;
  let meshStatus = null;
  const page = await browser.newPage();
  const pageErrors = [];
  page.on("pageerror", (e) => pageErrors.push(String(e)));
  page.on("request", (req) => {
    if (req.url().endsWith("/api/mesh") && req.method() === "POST") {
      try { meshPayload = req.postDataJSON(); } catch { meshPayload = null; }
    }
  });
  page.on("response", async (res) => {
    if (res.url().endsWith("/api/mesh") && res.request().method() === "POST") {
      meshStatus = res.status();
    }
  });
  await page.goto(BASE + "?e2e=seven", { waitUntil: "networkidle" });

  // 1) successive uploads: 3 then 4 -> seven retained
  await page.setInputFiles("#fileInput", foils.slice(0, 3));
  await page.waitForFunction(() => state.elements.length === 3, null, { timeout: 15000 });
  await page.setInputFiles("#fileInput", foils.slice(3, 7));
  await page.waitForFunction(() => state.elements.length === 7, null, { timeout: 15000 });
  const afterSeven = await page.evaluate(() => ({
    n: state.elements.length,
    names: state.elements.map((e) => e.name),
    filesShown: document.querySelectorAll("#files .file").length,
    elCards: document.querySelectorAll("#elements .el").length,
  }));
  check("successive uploads retain seven elements",
    afterSeven.n === 7 && afterSeven.filesShown === 7 && afterSeven.elCards === 7,
    JSON.stringify({ n: afterSeven.n, filesShown: afterSeven.filesShown, elCards: afterSeven.elCards }));

  // 2) eighth upload blocked client-side, message logged, state unchanged
  await page.setInputFiles("#fileInput", foils[7]);
  await page.waitForFunction(
    () => document.querySelector("#log").textContent.includes("At most 7 airfoil elements can be loaded at once."),
    null, { timeout: 5000 }).catch(() => {});
  const afterEight = await page.evaluate(() => ({
    n: state.elements.length,
    log: document.querySelector("#log").textContent,
  }));
  check("eighth upload blocked with seven-element message",
    afterEight.n === 7 && afterEight.log.includes("At most 7 airfoil elements can be loaded at once."),
    JSON.stringify({ n: afterEight.n, log: afterEight.log.slice(0, 160) }));

  // 3) the five C-grid topologies exist in order; the removed controls are gone
  const topoOptions = await page.evaluate(() => ({
    values: [...document.querySelectorAll("#topology option")].map((o) => o.value),
    legacy: ["layeredCore", "cgridBlockRows", "coreFirstRow", "aspectCap",
             "wallCells", "curvature", "teTrim", "sizeMap"]
      .filter((id) => document.getElementById(id)),
  }));
  check("topology select exposes five C-grid topologies, Hex–Penta last",
    JSON.stringify(topoOptions.values) === JSON.stringify(["triangular", "quadrilateral", "hexagonal", "polyhedral", "hex_penta"])
      && topoOptions.legacy.length === 0,
    JSON.stringify(topoOptions));

  // Separate the seven sections (offsets in main chords).
  await page.uncheck("#splineOutline");
  for (let i = 1; i < 7; i++) {
    await page.fill(`.el[data-i="${i}"] input[data-k="dy"]`, String(2.2 * i));
  }
  const uiState = await page.evaluate(() => ({
    topology: document.querySelector("#topology").value,
    dys: state.elements.map((e) => e.dy_c),
    orientation: document.querySelector("#orientation").value,
  }));
  check("UI default is the quadrilateral C-grid topology",
    uiState.topology === "quadrilateral", JSON.stringify(uiState));

  // 4) submit the job through the real Generate button and watch it complete
  const responsePromise = page.waitForResponse(
    (r) => r.url().endsWith("/api/mesh") && r.request().method() === "POST",
    { timeout: 30000 });
  await page.click("#run");
  const meshResp = await responsePromise;
  const meshBody = await meshResp.json();
  const jid = meshBody.job;
  check("Generate accepted with a job id", meshResp.status() === 200 && typeof jid === "string",
    `HTTP ${meshResp.status()} job=${jid}`);

  let job = null;
  const deadline = Date.now() + 240000;
  while (Date.now() < deadline) {
    job = await (await fetch(`${API}api/jobs/${jid}`)).json();
    if (job.status === "done" || job.status === "error") break;
    await new Promise((r) => setTimeout(r, 600));
  }
  const reqOk = !!meshPayload && meshPayload.mesh?.topology === "quadrilateral"
    && !("layered_core" in (meshPayload.mesh || {})) && (meshPayload.elements || []).length === 7;
  check("posted payload: 7 elements, topology quadrilateral, no retired layered_core", reqOk,
    meshPayload ? JSON.stringify({ n: meshPayload.elements?.length, topology: meshPayload.mesh?.topology }) : "no payload captured");

  const res = job?.result || {};
  const walls = Array.from({ length: 7 }, (_, i) => `airfoil_${i + 1}_wall`);
  const zones = res.zones || [];
  check("job metadata: status done, passed true, cells > 0",
    job?.status === "done" && res.passed === true && (res.cells || 0) > 0,
    `status=${job?.status} passed=${res.passed} cells=${res.cells} http=${meshStatus}`);
  check("job metadata lists seven airfoil wall zones + fluid (artifact boundary readback is covered by the 7-element E2E script)",
    walls.every((w) => zones.includes(w)) && zones.includes("fluid"),
    JSON.stringify(zones));
  const effectiveCgrid = (res.cgrid_core_quads || 0) > 0 && (res.cgrid_wake_rows || 0) > 0
    && (res.cgrid_wake_columns || 0) > 0;
  check("C-grid build: positive cgrid_core_quads + fan metrics",
    effectiveCgrid, JSON.stringify({ cgrid_core_quads: res.cgrid_core_quads, cgrid_wake_rows: res.cgrid_wake_rows, cgrid_wake_columns: res.cgrid_wake_columns }));
  check("no browser page errors", pageErrors.length === 0, pageErrors.slice(0, 2).join(" | "));
  if (process.env.AIRMESH_SCREENSHOT) {
    await page.screenshot({ path: process.env.AIRMESH_SCREENSHOT, fullPage: true });
  }
  console.log("JOB", jid, "elements", afterSeven.n, "dys", JSON.stringify(uiState.dys));
} catch (err) {
  console.error("HARNESS ERROR:", err && err.stack ? err.stack : String(err));
  failures.push("harness error");
} finally {
  if (browser) { try { await browser.close(); } catch { /* ignore */ } }
  if (foilDir) { try { fs.rmSync(foilDir, { recursive: true, force: true }); } catch { /* ignore */ } }
}
if (failures.length) {
  console.log(`RESULT FAIL: ${failures.length} check(s): ${failures.join("; ")}`);
  process.exit(1);
}
console.log("RESULT PASS: seven-element browser upload cap + default C-grid topology verified");
