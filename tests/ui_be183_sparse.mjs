// Regression for the operator's sparse open-TE Be 183-055 file: with Smooth
// outline ON, raising Surface pts from 18 to 30 must refine both the preview
// outline polyline and the real structured wall mesh (it used to plateau at
// the file's 33 spline knots).
import { chromium } from "playwright-core";
import fs from "node:fs";

const BASE = process.env.AIRMESH_BASE || "http://127.0.0.9:8090/";
console.log(`BASE ${BASE}`);
const CHROME = process.env.AIRMESH_CHROME || undefined;
const API = BASE.replace(/\/$/, "") + "/";
const BE183 = process.env.AIRMESH_BE183_055
  || "C:/Users/rbf70/hermes workspace/Benzing_Airfoils/txt/Be_183-055.txt";
if (!fs.existsSync(BE183)) {
  console.log(`SKIP: Be 183-055 fixture not found at ${BE183}`);
  process.exit(0);
}
const failures = [];
let checks = 0;
const check = (name, cond, detail = "") => {
  checks++;
  console.log(`${cond ? "PASS" : "FAIL"}  ${name}${detail ? "  — " + detail : ""}`);
  if (!cond) failures.push(name);
};

function wallStations(mshPath) {
  const lines = fs.readFileSync(mshPath, "utf8").split(/\r?\n/);
  const pIdx = lines.indexOf("$PhysicalNames");
  const nNames = Number(lines[pIdx + 1] ?? 0);
  let tag = null;
  for (let i = pIdx + 2; i < lines.length && tag === null; i++) {
    const m = /^1\s+(\d+)\s+"airfoil_1_wall"\s*$/.exec(lines[i].trim());
    if (m) tag = Number(m[1]);
  }
  const eIdx = lines.indexOf("$Elements");
  const nElems = Number(lines[eIdx + 1] ?? 0);
  let count = 0;
  for (let i = 0; i < nElems; i++) {
    const cols = lines[eIdx + 2 + i].trim().split(/\s+/);
    if (cols.length < 4) continue;
    const type = Number(cols[1]);
    const ntags = Number(cols[2]);
    const phys = ntags > 0 ? Number(cols[3]) : 0;
    if (type === 1 && phys === tag) count++;
  }
  return count;
}

const previewPointCount = async (page) =>
  page.$eval('#svgPlace g.mesh-el[data-el="0"] polyline',
    (el) => el.getAttribute("points").trim().split(/\s+/).length);

let browser = null;
try {
  browser = await chromium.launch(CHROME ? { executablePath: CHROME, headless: true } : { headless: true });
  const context = await browser.newContext({ viewport: { width: 1600, height: 1000 } });
  const page = await context.newPage();
  const pageErrors = [];
  page.on("pageerror", (e) => pageErrors.push(String(e)));
  await page.goto(BASE + "?e2e=be183-sparse", { waitUntil: "networkidle" });
  check("browser origin is the configured AIRMESH_BASE server",
    new URL(page.url()).origin === new URL(BASE).origin,
    `${new URL(page.url()).origin} vs ${new URL(BASE).origin}`);
  await page.setInputFiles("#fileInput", BE183);
  await page.waitForFunction(() => state.elements.length === 1, null, { timeout: 15000 });
  const initial = await page.evaluate(() => ({
    n: state.elements[0].n_per_surface,
    smooth: document.querySelector("#splineOutline").checked,
  }));
  check("Be 183-055 opens at its 18 Surface pts with Smooth outline on",
    initial.n === 18 && initial.smooth === true, JSON.stringify(initial));

  // Let the upload-triggered preview settle, then read its 18-point outline.
  await page.waitForTimeout(900);
  const points18 = await previewPointCount(page);

  const p30 = page.waitForResponse((res) => {
    if (!res.url().endsWith("/api/placement-preview") || res.status() !== 200) return false;
    try { return res.request().postDataJSON().elements?.[0]?.n_per_surface === 30; } catch { return false; }
  });
  await page.fill('.el[data-i="0"] input[data-k="n_per_surface"]', "30");
  await p30;
  await page.waitForTimeout(200);
  const points30 = await previewPointCount(page);
  check("raising Surface pts 18 -> 30 refines the preview outline polyline",
    points30 > points18 * 1.5, JSON.stringify({ points18, points30 }));

  // Real meshes. First the operator's stock UI default: quad BL + quad core
  // with Geometry layers checked, which promotes to cgrid_quad and used to
  // fail the sharp-TE check on this open-TE file at 18 Surface pts.
  const defaults = await page.evaluate(() => ({
    topo: document.querySelector("#topology").value,
    layered: document.querySelector("#layeredCore").checked,
  }));
  check("stock defaults are quad + Geometry layers (reported failure path)",
    defaults.topo === "quad" && defaults.layered === true, JSON.stringify(defaults));

  async function meshWall(n, expectedTopology) {
    if (n !== null) {
      await page.fill('.el[data-i="0"] input[data-k="n_per_surface"]', String(n));
      await page.waitForTimeout(300);
    }
    const reqP = page.waitForRequest((req) => req.url().endsWith("/api/mesh") && req.method() === "POST");
    const resP = page.waitForResponse((res) => res.url().endsWith("/api/mesh") && res.request().method() === "POST");
    await page.click("#run");
    const req = await reqP;
    const res = await resP;
    const posted = req.postDataJSON();
    const body = await res.json();
    check(`Generate n=${n ?? 30}: accepted with smooth outline on`,
      res.status() === 200 && typeof body.job === "string"
        && posted.elements?.[0]?.spline === true && posted.elements[0].spline_density === 1,
      `HTTP ${res.status()} job=${body.job}`);
    if (expectedTopology) {
      check(`n=${n ?? 30} posts topology ${expectedTopology}`,
        posted.mesh?.topology === expectedTopology,
        JSON.stringify({ topology: posted.mesh?.topology, layered: posted.mesh?.layered_core }));
    }
    let job = null;
    const deadline = Date.now() + 240000;
    while (Date.now() < deadline) {
      job = await (await fetch(`${API}api/jobs/${body.job}`)).json();
      if (job.status === "done" || job.status === "error") break;
      await new Promise((r) => setTimeout(r, 500));
    }
    const msh = job?.result?.msh;
    check(`n=${n ?? 30}: mesh job finished passed`,
      job?.status === "done" && job?.result?.passed === true && typeof msh === "string"
        && fs.existsSync(msh), JSON.stringify({ status: job?.status, error: job?.error }));
    return msh ? wallStations(msh) : 0;
  }

  const wall30Default = await meshWall(30, "quad");
  const wall18Default = await meshWall(18, "quad");
  check("default quad+layers builds at stock 18 and refines at 30",
    wall18Default === 8 * 18 - 2 && wall30Default === 8 * 30 - 2,
    JSON.stringify({ wall18Default, wall30Default }));

  await page.selectOption("#topology", "cgrid_blocks");
  await page.waitForTimeout(300);
  const wall18Blocks = await meshWall(18, "cgrid_blocks");
  check("cgrid_blocks also builds stock 18 with the same wall stations",
    wall18Blocks === wall18Default, JSON.stringify({ wall18Blocks, wall18Default }));
  check("no page errors", pageErrors.length === 0, pageErrors.slice(0, 2).join(" | "));
} catch (err) {
  console.error("HARNESS ERROR:", err && err.stack ? err.stack : String(err));
  failures.push("harness error");
} finally {
  if (browser) { try { await browser.close(); } catch { /* ignore */ } }
}
if (failures.length) {
  console.log(`RESULT FAIL (${checks - failures.length}/${checks} checks): ${failures.join("; ")}`);
  process.exit(1);
}
console.log(`RESULT PASS (${checks}/${checks} checks): Be 183-055 Surface pts refinement verified`);
process.exit(0);
