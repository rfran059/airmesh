// Boundary behavior presets: the section-5 selector is saved, sent in the mesh
// payload, recorded on the job, and applied by the automatic Fluent bundle.
import { chromium } from "playwright-core";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const BASE = process.env.AIRMESH_BASE || "http://127.0.0.9:8090/";
console.log(`BASE ${BASE}`);
const CHROME = process.env.AIRMESH_CHROME || undefined;
const API = BASE.replace(/\/$/, "") + "/";
const failures = [];
let checks = 0;
const check = (name, cond, detail = "") => {
  checks++;
  console.log(`${cond ? "PASS" : "FAIL"}  ${name}${detail ? "  — " + detail : ""}`);
  if (!cond) failures.push(name);
};

function makeFoil(file) {
  const lines = [];
  const n = 100;
  for (let i = 0; i <= n; i++) {
    const x = i / n;
    const yt = 5 * 0.12 * (0.2969 * Math.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2
      + 0.2843 * x ** 3 - 0.1015 * x ** 4);
    lines.push(`${(x * 100).toFixed(4)} ${(yt * 100).toFixed(4)}`);
  }
  for (let i = n - 1; i >= 1; i--) {
    const x = i / n;
    const yt = 5 * 0.12 * (0.2969 * Math.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2
      + 0.2843 * x ** 3 - 0.1015 * x ** 4);
    lines.push(`${(x * 100).toFixed(4)} ${(-yt * 100).toFixed(4)}`);
  }
  fs.writeFileSync(file, lines.join("\n") + "\n", "utf8");
}

function zoneKind(text, name) {
  const escaped = name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const m = new RegExp(`\\(45 \\(\\d+ ([^ ]+) ${escaped}\\)`).exec(text);
  return m ? m[1] : null;
}

let foilDir = null;
let browser = null;
try {
  foilDir = fs.mkdtempSync(path.join(os.tmpdir(), "airmesh-boundary-"));
  const foil = path.join(foilDir, "boundary_foil.dat");
  makeFoil(foil);

  browser = await chromium.launch(CHROME ? { executablePath: CHROME, headless: true } : { headless: true });
  const page = await browser.newPage();
  const pageErrors = [];
  page.on("pageerror", (e) => pageErrors.push(String(e)));
  let exportPosts = 0;
  page.on("request", (req) => {
    if (req.method() === "POST" && req.url().includes("/api/export-fluent/")) exportPosts++;
  });

  await page.goto(BASE + "?e2e=boundary", { waitUntil: "networkidle" });
  check("browser origin is the configured AIRMESH_BASE server",
    new URL(page.url()).origin === new URL(BASE).origin,
    `${new URL(page.url()).origin} vs ${new URL(BASE).origin}`);
  const options = await page.$$eval("#boundaryMode option", (els) => els.map((e) => e.value));
  check("boundary selector offers the three presets", JSON.stringify(options) ===
    JSON.stringify(["free_air", "ground_effect", "wind_tunnel"]), JSON.stringify(options));
  check("boundary selector defaults to free air", await page.inputValue("#boundaryMode") === "free_air");
  const help = await page.textContent("#boundaryHelp");
  check("help explains the presets and wall inflation layers",
    /Gmsh wall inflation layers/.test(help) && /moving bottom wall only/.test(help)
      && /both the top and bottom walls/.test(help), help?.slice(0, 110));

  // Settings persistence across reload.
  await page.selectOption("#boundaryMode", "ground_effect");
  await page.waitForFunction(() =>
    JSON.parse(localStorage.getItem("airmesh.settings.v6") || "{}").boundaryMode === "ground_effect");
  await page.reload({ waitUntil: "networkidle" });
  check("ground effect survives a page reload", await page.inputValue("#boundaryMode") === "ground_effect");

  // Invalid preset rejected at the API boundary before any geometry work.
  const bad = await fetch(`${API}api/mesh`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ elements: [], mesh: { boundary_mode: "slip_ceiling" } }),
  });
  const badText = await bad.text();
  check("unknown boundary mode is a 400", bad.status === 400 && /mesh.boundary_mode/.test(badText),
    `HTTP ${bad.status} ${badText.slice(0, 120)}`);

  await page.setInputFiles("#fileInput", foil);
  await page.waitForFunction(() => state.elements.length === 1, null, { timeout: 15000 });
  await page.fill('.el[data-i="0"] input[data-k="n_per_surface"]', "40");
  await page.waitForTimeout(300);

  const reqP = page.waitForRequest((req) => req.url().endsWith("/api/mesh") && req.method() === "POST");
  const resP = page.waitForResponse((res) => res.url().endsWith("/api/mesh") && res.request().method() === "POST");
  await page.click("#run");
  const req = await reqP;
  const res = await resP;
  const posted = req.postDataJSON();
  const body = await res.json();
  check("Generate accepts the job with mesh.boundary_mode ground_effect",
    res.status() === 200 && posted.mesh?.boundary_mode === "ground_effect",
    `HTTP ${res.status()} mode=${posted.mesh?.boundary_mode}`);
  check("job id returned", typeof body.job === "string" && body.job.length > 0, String(body.job));

  // The same otherwise-valid sweep payload with an unsupported preset must be
  // rejected at /api/batch, without returning a job handle.
  const badBatchBody = JSON.parse(JSON.stringify(posted));
  badBatchBody.batch = { knob: "stack_aoa", start: 0, stop: 0, step: 1, fluent: true };
  badBatchBody.mesh = { ...(badBatchBody.mesh || {}), boundary_mode: "slip_ceiling" };
  const badBatchRes = await fetch(`${API}api/batch`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(badBatchBody),
  });
  const badBatchText = await badBatchRes.text();
  let badBatchJson = {};
  try { badBatchJson = JSON.parse(badBatchText); } catch {}
  check("invalid boundary mode on /api/batch is a 400 with no job handle",
    badBatchRes.status === 400 && /mesh\.boundary_mode/.test(badBatchText)
      && !Object.prototype.hasOwnProperty.call(badBatchJson, "job"),
    `HTTP ${badBatchRes.status} ${badBatchText.slice(0, 120)}`);

  let job = null;
  const deadline = Date.now() + 240000;
  while (Date.now() < deadline) {
    job = await (await fetch(`${API}api/jobs/${body.job}`)).json();
    if (job.status === "done" || job.status === "error") break;
    await new Promise((r) => setTimeout(r, 600));
  }
  check("mesh job passed with the recorded boundary mode",
    job?.status === "done" && job.result?.passed === true
      && job.result?._meta?.boundary_mode === "ground_effect",
    JSON.stringify({ status: job?.status, passed: job.result?.passed,
      mode: job.result?._meta?.boundary_mode, error: job?.error }));
  check("Gmsh MSH written", typeof job?.result?.msh === "string" && fs.existsSync(job.result.msh));

  const journal = job?.result?.fluent_journal;
  const bundle = path.join(posted.output.dir, posted.output.base_name);
  check("mesh, Fluent mesh, journal and settings list are in the named stack folder", posted.output.layout === "stack" &&
    [job?.result?.msh, job?.result?.fluent_msh, journal, job?.result?.settings_md,
     path.join(bundle, `${posted.output.base_name}_settings.md`)]
      .every((p) => p && fs.existsSync(path.join(bundle, path.basename(p)))), bundle);
  const journalLink = page.locator('#artifacts a[href$=".jou"]');
  await journalLink.waitFor({ timeout: 15000 });
  const journalResponse = await page.request.get(new URL(await journalLink.getAttribute("href"), BASE).href);
  check("journal link returns the job's moving-road journal", journalResponse.ok() &&
    (await journalResponse.text()) === fs.readFileSync(journal, "utf8") &&
    fs.readFileSync(journal, "utf8").includes("motion-bc-moving"));
  const fluentPath = job?.result?.fluent_msh;
  check("Fluent artifact registered on the job", typeof fluentPath === "string" && fs.existsSync(fluentPath),
    String(fluentPath));
  if (typeof fluentPath === "string" && fs.existsSync(fluentPath)) {
    const text = fs.readFileSync(fluentPath, "utf8");
    check("ground effect: top is symmetry",
      zoneKind(text, "top") === "symmetry", String(zoneKind(text, "top")));
    check("ground effect: bottom is wall",
      zoneKind(text, "bottom") === "wall", String(zoneKind(text, "bottom")));
    check("inlet/outlet stay velocity-inlet / pressure-outlet",
      zoneKind(text, "inlet") === "velocity-inlet"
        && zoneKind(text, "outlet") === "pressure-outlet",
      `${zoneKind(text, "inlet")} / ${zoneKind(text, "outlet")}`);
    check("airfoil_1_wall stays a wall", zoneKind(text, "airfoil_1_wall") === "wall",
      String(zoneKind(text, "airfoil_1_wall")));
  }

  // Automatic sweep export: a one-case sweep with wind_tunnel must write its
  // Fluent file without any /api/export-fluent request, with both lateral walls.
  const exportsBeforeSweep = exportPosts;
  await page.selectOption("#boundaryMode", "wind_tunnel");
  await page.fill("#start", "0");
  await page.fill("#stop", "0");
  await page.fill("#step", "1");
  await page.waitForTimeout(300);
  const batchReqP = page.waitForRequest((req) => req.url().endsWith("/api/batch") && req.method() === "POST");
  const batchResP = page.waitForResponse((res) => res.url().endsWith("/api/batch") && res.request().method() === "POST");
  await page.click("#sweep");
  const batchReq = await batchReqP;
  const batchRes = await batchResP;
  const batchPosted = batchReq.postDataJSON();
  const batchBody = await batchRes.json();
  check("Run sweep sends a stack bundle with mesh.boundary_mode wind_tunnel",
    batchRes.status() === 200 && batchPosted.mesh?.boundary_mode === "wind_tunnel"
      && batchPosted.output?.layout === "stack",
    JSON.stringify({ status: batchRes.status(), mode: batchPosted.mesh?.boundary_mode,
      layout: batchPosted.output?.layout }));
  check("sweep job id returned", typeof batchBody.job === "string" && batchBody.job.length > 0,
    String(batchBody.job));
  let sweepJob = null;
  const sweepDeadline = Date.now() + 240000;
  while (Date.now() < sweepDeadline) {
    sweepJob = await (await fetch(`${API}api/jobs/${batchBody.job}`)).json();
    if (sweepJob.status === "done" || sweepJob.status === "error") break;
    await new Promise((r) => setTimeout(r, 600));
  }
  const sweepCases = sweepJob?.result?.cases || [];
  check("sweep finished with one case recording wind_tunnel",
    sweepJob?.status === "done" && sweepCases.length === 1
      && sweepCases[0].boundary_mode === "wind_tunnel",
    JSON.stringify({ status: sweepJob?.status, n: sweepCases.length,
      mode: sweepCases[0]?.boundary_mode, error: sweepJob?.error }));
  const sweepFluent = sweepCases[0]?.fluent_msh;
  check("sweep wrote its Fluent file without calling /api/export-fluent",
    typeof sweepFluent === "string" && fs.existsSync(sweepFluent) && exportPosts === exportsBeforeSweep,
    JSON.stringify({ file: sweepFluent, exportPosts, before: exportsBeforeSweep }));
  if (typeof sweepFluent === "string" && fs.existsSync(sweepFluent)) {
    const text = fs.readFileSync(sweepFluent, "utf8");
    check("wind tunnel: top is wall", zoneKind(text, "top") === "wall",
      String(zoneKind(text, "top")));
    check("wind tunnel: bottom is wall", zoneKind(text, "bottom") === "wall",
      String(zoneKind(text, "bottom")));
  }
  const sweepManifest = sweepJob?.result?.manifest;
  const sweepFolder = path.join(bundle, "sweeps", "sweep_stack_aoa_0_to_0_step1");
  check("sweep publishes its case bundle and manifest under the same stack", exportPosts === 0 &&
    [sweepCases[0]?.msh, sweepFluent, sweepCases[0]?.fluent_journal, sweepManifest]
      .every((p) => p && fs.existsSync(path.join(sweepFolder, path.basename(p)))), sweepFolder);
  let manifestMode = null;
  let manifestSettings = null;
  if (typeof sweepManifest === "string" && fs.existsSync(sweepManifest)) {
    const lines = fs.readFileSync(sweepManifest, "utf8").split(/\r?\n/).filter(Boolean);
    const head = lines[0].split(",");
    if (lines[1]) {
      const cols = lines[1].split(",");
      const idx = head.indexOf("boundary_mode");
      if (idx >= 0) manifestMode = cols[idx];
      const sidx = head.indexOf("settings");
      if (sidx >= 0) manifestSettings = cols[sidx];
    }
  }
  check("sweep manifest CSV records boundary_mode wind_tunnel", manifestMode === "wind_tunnel",
    JSON.stringify({ manifest: sweepManifest, mode: manifestMode }));
  check("sweep folder holds a case settings list named in the manifest",
    manifestSettings && manifestSettings.endsWith("_settings.md")
      && fs.existsSync(path.join(sweepFolder, manifestSettings))
      && fs.readFileSync(path.join(sweepFolder, manifestSettings), "utf8")
        .includes("## Sweep"),
    String(manifestSettings));

  check("no page errors", pageErrors.length === 0, pageErrors.join(" | ").slice(0, 200));
} finally {
  if (browser) await browser.close();
  if (foilDir) fs.rmSync(foilDir, { recursive: true, force: true });
}

console.log(`RESULT ${failures.length ? "FAIL" : "PASS"} (${checks - failures.length}/${checks} checks)`);
process.exit(failures.length ? 1 : 0);
