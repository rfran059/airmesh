// Regression: multi-element Smooth outline ON is the path that used to send the
// numeric density default (4). Prove the toggle and Surface pts through the real
// UI, placement-preview requests, two successful meshes, and wall-station counts
// read back from the exported Gmsh files. Also prove a direct API request with a
// nonbinary legacy spline_density is still accepted.
import { chromium } from "playwright-core";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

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

function wallStations(mshPath) {
  const lines = fs.readFileSync(mshPath, "utf8").split(/\r?\n/);
  const pIdx = lines.indexOf("$PhysicalNames");
  const nNames = Number(lines[pIdx + 1] ?? 0);
  let tagByName = {};
  for (let i = pIdx + 2; i < lines.length && Object.keys(tagByName).length < nNames; i++) {
    const m = /^1\s+(\d+)\s+"([^"]+)"\s*$/.exec(lines[i].trim());
    if (m) tagByName[m[2]] = Number(m[1]);
  }
  const eIdx = lines.indexOf("$Elements");
  const nElems = Number(lines[eIdx + 1] ?? 0);
  const wanted = Object.fromEntries(
    ["airfoil_1_wall", "airfoil_2_wall"].map((name) => [tagByName[name], name]));
  const counts = { airfoil_1_wall: 0, airfoil_2_wall: 0 };
  for (let i = 0; i < nElems; i++) {
    const cols = lines[eIdx + 2 + i].trim().split(/\s+/);
    if (cols.length < 4) continue;
    const type = Number(cols[1]);
    const ntags = Number(cols[2]);
    const phys = ntags > 0 ? Number(cols[3]) : 0;
    if (type === 1 && phys in wanted) counts[wanted[phys]]++;
  }
  return counts;
}

let foilDir = null;
let browser = null;
try {
  foilDir = fs.mkdtempSync(path.join(os.tmpdir(), "airmesh-spline-multi-"));
  const foils = [
    path.join(foilDir, "multi_e1.dat"),
    path.join(foilDir, "multi_e2.dat"),
  ];
  makeFoil(foils[0], 0.12);
  makeFoil(foils[1], 0.10);

  browser = await chromium.launch(CHROME ? { executablePath: CHROME, headless: true } : { headless: true });
  const page = await browser.newPage();
  const pageErrors = [];
  page.on("pageerror", (e) => pageErrors.push(String(e)));
  let previewPayloads = [];
  page.on("request", (req) => {
    if (req.url().endsWith("/api/placement-preview") && req.method() === "POST") {
      try { previewPayloads.push(req.postDataJSON()); } catch { /* ignore */ }
    }
  });
  page.on("response", async (res) => {
    if (res.url().endsWith("/api/placement-preview") && res.request().method() === "POST") {
      try { previewPayloads.push(res.request().postDataJSON()); } catch { /* ignore */ }
    }
  });

  await page.goto(BASE + "?e2e=spline-multi", { waitUntil: "networkidle" });
  await page.setInputFiles("#fileInput", foils);
  await page.waitForFunction(() => state.elements.length === 2, null, { timeout: 15000 });
  // Separate the stack like the seven-element test does.
  await page.fill('.el[data-i="1"] input[data-k="dy"]', "2.2");
  await page.fill('.el[data-i="0"] input[data-k="n_per_surface"]', "30");
  const [surfaceResp] = await Promise.all([
    page.waitForResponse((res) => {
      if (!res.url().endsWith("/api/placement-preview") || res.status() !== 200) return false;
      try {
        const body = res.request().postDataJSON();
        return body.elements?.length === 2 && body.elements.every((e) => e.n_per_surface === 30);
      } catch { return false; }
    }),
    page.fill('.el[data-i="1"] input[data-k="n_per_surface"]', "30"),
  ]);
  const surfacePayload = surfaceResp.request().postDataJSON();
  const surfaceJson = await surfaceResp.json();
  check("Surface pts edit sends a real two-element preview with Surface pts 30",
    surfacePayload.elements?.length === 2
      && surfacePayload.elements.every((e) => e.n_per_surface === 30)
      && surfaceJson.elements === 2,
    JSON.stringify({ status: surfaceResp.status(), n: surfacePayload.elements?.map((e) => e.n_per_surface) }));

  async function meshJob(label) {
    const reqP = page.waitForRequest((req) => req.url().endsWith("/api/mesh") && req.method() === "POST");
    const resP = page.waitForResponse((res) => res.url().endsWith("/api/mesh") && res.request().method() === "POST");
    await page.click("#run");
    const req = await reqP;
    const res = await resP;
    const posted = req.postDataJSON();
    const body = await res.json();
    check(`${label}: Generate accepted`, res.status() === 200 && typeof body.job === "string",
      `HTTP ${res.status()} job=${body.job}`);
    check(`${label}: posted payload is two elements with Surface pts 30`,
      posted.elements?.length === 2 && posted.elements.every((e) => e.n_per_surface === 30),
      JSON.stringify(posted.elements?.map((e) => ({ n: e.n_per_surface, spline: e.spline, density: e.spline_density }))));
    let job = null;
    const deadline = Date.now() + 240000;
    while (Date.now() < deadline) {
      job = await (await fetch(`${API}api/jobs/${body.job}`)).json();
      if (job.status === "done" || job.status === "error") break;
      await new Promise((r) => setTimeout(r, 600));
    }
    const resData = job?.result || {};
    const msh = resData.msh;
    check(`${label}: mesh job finished passed`,
      job?.status === "done" && resData.passed === true && typeof msh === "string" && fs.existsSync(msh),
      JSON.stringify({ status: job?.status, passed: resData.passed, error: job?.error }));
    return { job, posted, msh, counts: msh && fs.existsSync(msh) ? wallStations(msh) : null };
  }

  // Smooth outline OFF first: real preview request, then a real mesh.
  await page.waitForTimeout(300);
  const [offResp] = await Promise.all([
    page.waitForResponse((res) => res.url().endsWith("/api/placement-preview")
      && res.request().method() === "POST"),
    page.uncheck("#splineOutline"),
  ]);
  const offPreview = offResp.request().postDataJSON();
  const offPreviewJson = await offResp.json();
  check("toggle OFF preview is accepted with spline false / density 0 for both elements",
    offResp.status() === 200 && offPreviewJson.elements === 2
      && offPreview.elements.every((e) => e.spline === false && e.spline_density === 0),
    JSON.stringify({ status: offResp.status(), values: offPreview.elements?.map((e) => [e.spline, e.spline_density]) }));
  const offMesh = await meshJob("multi OFF");

  // Smooth outline ON: the changed multi-element path, real preview then mesh.
  await page.waitForTimeout(300);
  const [onResp] = await Promise.all([
    page.waitForResponse((res) => res.url().endsWith("/api/placement-preview")
      && res.request().method() === "POST"),
    page.check("#splineOutline"),
  ]);
  const onPreview = onResp.request().postDataJSON();
  const onPreviewJson = await onResp.json();
  check("toggle ON preview is accepted with spline true / density 1 for both elements",
    onResp.status() === 200 && onPreviewJson.elements === 2
      && onPreview.elements.every((e) => e.spline === true && e.spline_density === 1),
    JSON.stringify({ status: onResp.status(), values: onPreview.elements?.map((e) => [e.spline, e.spline_density]) }));
  const onMesh = await meshJob("multi ON");

  const expectedOff = 2 * 30 - 2;             // closed wall loop: Surface pts 30, spline off
  const expectedOn = 2 * 4 * 30 - 2;          // capped at 4x Surface pts per side, spline on
  check("OFF mesh wall stations are 2x Surface pts - 2 per element",
    offMesh.counts?.airfoil_1_wall === expectedOff && offMesh.counts?.airfoil_2_wall === expectedOff,
    JSON.stringify({ expected: expectedOff, counts: offMesh.counts }));
  check("ON mesh wall stations are capped at 4x Surface pts per side per element",
    onMesh.counts?.airfoil_1_wall === expectedOn && onMesh.counts?.airfoil_2_wall === expectedOn,
    JSON.stringify({ expected: expectedOn, counts: onMesh.counts }));
  check("Smooth outline ON increases real wall stations on both elements",
    onMesh.counts && offMesh.counts
      && onMesh.counts.airfoil_1_wall > offMesh.counts.airfoil_1_wall
      && onMesh.counts.airfoil_2_wall > offMesh.counts.airfoil_2_wall
      && onMesh.posted.elements.every((e) => e.spline === true && e.spline_density === 1),
    JSON.stringify({ off: offMesh.counts, on: onMesh.counts }));

  // Direct API still accepts a nonbinary legacy spline_density value.
  const legacyPayload = JSON.parse(JSON.stringify(onPreview));
  legacyPayload.outline = null;
  legacyPayload.elements.forEach((e) => { e.spline = true; e.spline_density = 6; });
  const legacyResp = await fetch(`${API}api/placement-preview`, {
    method: "POST", headers: { "content-type": "application/json" },
    body: JSON.stringify(legacyPayload),
  });
  const legacyJson = await legacyResp.json();
  check("direct API accepts legacy nonbinary spline_density=6",
    legacyResp.status === 200 && legacyJson.elements === 2,
    JSON.stringify({ status: legacyResp.status, elements: legacyJson.elements, detail: legacyJson.detail }));

  check("no browser page errors", pageErrors.length === 0, pageErrors.slice(0, 2).join(" | "));
  console.log("JOBS", offMesh.job?.id, onMesh.job?.id);
} catch (err) {
  console.error("HARNESS ERROR:", err && err.stack ? err.stack : String(err));
  failures.push("harness error");
} finally {
  if (browser) { try { await browser.close(); } catch { /* ignore */ } }
  if (foilDir) { try { fs.rmSync(foilDir, { recursive: true, force: true }); } catch { /* ignore */ } }
}
if (failures.length) {
  console.log(`RESULT FAIL (${checks - failures.length}/${checks} checks): ${failures.join("; ")}`);
  process.exit(1);
}
console.log(`RESULT PASS (${checks}/${checks} checks): multi-element Smooth outline toggle, previews, meshes and wall-station counts verified`);
process.exit(0);
