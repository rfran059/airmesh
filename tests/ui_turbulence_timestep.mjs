// Inlet turbulence presets (front/rear wing), time-step reference readout and
// the journal values they produce.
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

let foilDir = null;
let browser = null;
try {
  foilDir = fs.mkdtempSync(path.join(os.tmpdir(), "airmesh-turb-"));
  const foil = path.join(foilDir, "turb_foil.dat");
  makeFoil(foil);

  browser = await chromium.launch(CHROME ? { executablePath: CHROME, headless: true } : { headless: true });
  const page = await browser.newPage();
  const pageErrors = [];
  page.on("pageerror", (e) => pageErrors.push(String(e)));

  await page.goto(BASE + "?e2e=turbulence", { waitUntil: "networkidle" });
  await page.evaluate(() => localStorage.removeItem("airmesh.settings.v6"));
  await page.reload({ waitUntil: "networkidle" });

  const wingOptions = await page.$$eval("#wingPos option", (els) => els.map((e) => e.value));
  check("wing position offers front / rear / custom",
    JSON.stringify(wingOptions) === JSON.stringify(["front", "rear", "custom"]),
    JSON.stringify(wingOptions));
  check("turbulence defaults to front wing 1 % / 10",
    await page.inputValue("#wingPos") === "front"
      && await page.inputValue("#turbInt") === "1"
      && await page.inputValue("#turbRatio") === "10");
  let help = await page.textContent("#turbHelp");
  check("help explains clean vs wake and the boundary preset independence",
    /Front wing = clean air/.test(help) && /3–5 % \/ 10–20/.test(help)
      && /does not change inlet turbulence/.test(help), help?.slice(0, 120));
  check("default 2-chord inlet triggers the 0.5 % / 5 front-wing hint",
    /2\.0 chords upstream \(< 5\)/.test(help) && /0\.5 % \/ 5/.test(help));

  // Inlet distance drives the hint.
  await page.fill("#inlet", "10");
  await page.dispatchEvent("#inlet", "change");
  help = await page.textContent("#turbHelp");
  check("10-chord inlet drops the < 5 chord hint",
    /does not change inlet turbulence/.test(help) && !/chords upstream/.test(help), help?.slice(0, 120));
  await page.fill("#inlet", "2");
  await page.dispatchEvent("#inlet", "change");
  help = await page.textContent("#turbHelp");
  check("back to 2 chords restores the hint", /2\.0 chords upstream/.test(help));

  // Rear-wing preset fills the pair; editing makes it Custom; matching restores the preset.
  await page.selectOption("#wingPos", "rear");
  check("rear wing preset fills 4 % / 15",
    await page.inputValue("#turbInt") === "4" && await page.inputValue("#turbRatio") === "15");
  await page.fill("#turbInt", "3");
  check("editing the intensity switches the selector to custom",
    await page.inputValue("#wingPos") === "custom");
  await page.fill("#turbInt", "4");
  check("typing the preset pair back selects rear wing",
    await page.inputValue("#wingPos") === "rear");

  // Persistence across reload.
  await page.selectOption("#wingPos", "rear");
  await page.waitForFunction(() =>
    JSON.parse(localStorage.getItem("airmesh.settings.v6") || "{}").wingPos === "rear");
  await page.reload({ waitUntil: "networkidle" });
  check("rear wing 4 / 15 survives reload",
    await page.inputValue("#wingPos") === "rear"
      && await page.inputValue("#turbInt") === "4"
      && await page.inputValue("#turbRatio") === "15");

  // Time-step reference: placed stack length and U drive the readout.
  await page.setInputFiles("#fileInput", foil);
  await page.waitForFunction(() => state.elements.length === 1, null, { timeout: 15000 });
  await page.waitForFunction(() => {
    const el = document.querySelector("#timestepOut");
    return el && el.textContent.includes("suggested");
  }, null, { timeout: 15000 });
  let tsText = await page.textContent("#timestepOut");
  check("time-step reference shows stack length, L/U, suggested dt and flush",
    /stack length L/.test(tsText) && /100\.00 mm/.test(tsText)
      && /convective time L\/U/.test(tsText) && /suggested Δt \(100 steps\/pass\)/.test(tsText)
      && /flush \(10 passes\)/.test(tsText), tsText);
  check("100 mm stack at 30 m/s gives 3.33 ms / 33.3 µs / 33.33 ms",
    /3\.33 ms/.test(tsText) && /33\.3 µs/.test(tsText) && /33\.33 ms/.test(tsText), tsText);

  const sizingP = page.waitForResponse((res) =>
    res.url().includes("/api/sizing") && res.url().includes("stack_length_mm"));
  await page.fill("#U", "45");
  const sizingRes = await sizingP;
  const sizingJson = await sizingRes.json();
  const ts = sizingJson.time_step || {};
  check("sizing request carries the placed stack length",
    Math.abs(ts.length_mm - 100) < 0.05 && ts.U === 45,
    JSON.stringify(ts));
  check("time_step follows L / (U * 100)",
    Math.abs(ts.convective_time_s - 0.1 / 45) < 1e-9
      && Math.abs(ts.suggested_dt_s - 0.1 / 45 / 100) < 1e-10
      && Math.abs(ts.flush_time_s - 1.0 / 45) < 1e-9,
    JSON.stringify(ts));
  await page.waitForFunction(() =>
    document.querySelector("#timestepOut").textContent.includes("22.2 µs"), null, { timeout: 8000 });
  await page.fill("#U", "30");
  await page.waitForFunction(() =>
    document.querySelector("#timestepOut").textContent.includes("33.3 µs"), null, { timeout: 8000 });

  // API validation: bad turbulence is a named 400 with no job handle.
  const bad = await fetch(`${API}api/mesh`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ elements: [], flow: { turbulence_intensity_pct: 0 } }),
  });
  const badText = await bad.text();
  check("turbulence 0 is rejected with a named 400",
    bad.status === 400 && /flow\.turbulence_intensity_pct/.test(badText)
      && !/\"job\"/.test(badText), `HTTP ${bad.status} ${badText.slice(0, 120)}`);

  // Generate a mesh with the rear-wing values: the journal must carry 4 / 15.
  await page.selectOption("#topology", "cgrid_blocks");
  await page.fill('.el[data-i="0"] input[data-k="n_per_surface"]', "40");
  await page.fill("#layers", "4");
  await page.waitForTimeout(400);
  const reqP = page.waitForRequest((req) => req.url().endsWith("/api/mesh") && req.method() === "POST");
  const resP = page.waitForResponse((res) => res.url().endsWith("/api/mesh") && res.request().method() === "POST");
  await page.click("#run");
  const req = await reqP;
  const res = await resP;
  const posted = req.postDataJSON();
  const body = await res.json();
  check("payload carries turbulence_intensity_pct 4 and turbulent_viscosity_ratio 15",
    res.status() === 200 && posted.flow?.turbulence_intensity_pct === 4
      && posted.flow?.turbulent_viscosity_ratio === 15,
    JSON.stringify(posted.flow));
  check("mesh job id returned", typeof body.job === "string" && body.job.length > 0, String(body.job));

  let job = null;
  const deadline = Date.now() + 240000;
  while (Date.now() < deadline) {
    job = await (await fetch(`${API}api/jobs/${body.job}`)).json();
    if (job.status === "done" || job.status === "error") break;
    await new Promise((r) => setTimeout(r, 600));
  }
  check("mesh job passed", job?.status === "done" && job.result?.passed === true,
    JSON.stringify({ status: job?.status, error: job?.error }));
  const journalPath = job?.result?.fluent_journal;
  let journal = "";
  if (typeof journalPath === "string" && fs.existsSync(journalPath)) {
    journal = fs.readFileSync(journalPath, "utf8");
  }
  check("journal carries the rear-wing turbulence on inlet and outlet",
    journal.includes("turb-intensity 4 turb-viscosity-ratio 15")
      && (journal.match(/turb-intensity 4 turb-viscosity-ratio 15/g) || []).length === 2
      && journal.includes("4% turbulence/15 viscosity ratio"),
    journal.split(/\r?\n/).find((line) => line.includes("turb-intensity")) || journal.slice(0, 80));
  check("journal does not contain time-step commands",
    !/time-step|dt/i.test(journal.split(/\r?\n/).filter((line) => line.startsWith("/")).join("\n")));

  // The folder documents itself: settings list published, linked in the UI.
  const settingsPath = job?.result?.settings_md;
  const bundleDir = path.join(posted.output.dir, posted.output.base_name);
  check("settings list is in the bundle folder beside the journal",
    typeof settingsPath === "string" && fs.existsSync(settingsPath)
      && fs.existsSync(path.join(bundleDir, path.basename(settingsPath))),
    String(settingsPath));
  const settingsText = typeof settingsPath === "string" && fs.existsSync(settingsPath)
    ? fs.readFileSync(settingsPath, "utf8") : "";
  check("settings list records the rear-wing turbulence and the mesh settings",
    settingsText.includes("# Airmesh settings — ") &&
    settingsText.includes("| Wing position preset | Rear wing — wake air — 4 % / 15 |") &&
    settingsText.includes("| Inlet/outlet turbulence intensity | 4 % |") &&
    settingsText.includes("| Topology | structured quads (single airfoil) (`cgrid_blocks`) |") &&
    settingsText.includes("- Smooth outline: on") &&
    settingsText.includes("## Fluent journal") &&
    settingsText.includes("## Time-step reference") &&
    settingsText.includes("## Mesh result"),
    settingsText.slice(0, 160));
  const settingsLink = page.locator('#artifacts a[href$="_settings.md"]');
  await settingsLink.waitFor({ timeout: 15000 });
  const settingsResponse = await page.request.get(new URL(await settingsLink.getAttribute("href"), BASE).href);
  check("settings link downloads the job's settings list",
    settingsResponse.ok() && (await settingsResponse.text()) === settingsText);

  check("no page errors", pageErrors.length === 0, pageErrors.join(" | ").slice(0, 200));
} finally {
  if (browser) await browser.close();
  if (foilDir) fs.rmSync(foilDir, { recursive: true, force: true });
}

console.log(`RESULT ${failures.length ? "FAIL" : "PASS"} (${checks - failures.length}/${checks} checks)`);
process.exit(failures.length ? 1 : 0);
