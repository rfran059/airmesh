// End-to-end registry check (no route interception): drive the real app
// against a completed job and assert its registered overview is served by
// /api/file/{jobId}/{basename}, decodes in the browser, and gets revealed.
import { chromium } from "playwright-core";

const BASE = process.env.AIRMESH_BASE || "http://127.0.0.9:8090/";
const JOB = process.env.AIRMESH_SMOKE_JOB;
if (!JOB) {
  console.error("usage: AIRMESH_SMOKE_JOB=<completed-job-id> node e2e_overview.mjs");
  console.error("  optional: AIRMESH_BASE=<url>  AIRMESH_CHROME=<chrome executable>");
  process.exit(2);
}
const CHROME = process.env.AIRMESH_CHROME || undefined;

const job = await (await fetch(`${BASE}api/jobs/${JOB}`)).json();
const overviewPath = job?.result?.overview;
if (!overviewPath) { console.log("FAIL  no overview on job", JOB); process.exit(1); }
const basename = overviewPath.split(/[\\/]/).pop();
console.log(`job ${JOB} overview basename: ${basename}`);

const direct = await fetch(`${BASE}api/file/${JOB}/${basename}`);
const bytes = Buffer.from(await direct.arrayBuffer());
console.log(`registry fetch: HTTP ${direct.status}, ${bytes.length} bytes, ` +
  `content-type ${direct.headers.get("content-type")}, png=${bytes.subarray(0, 8).equals(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]))}`);
if (direct.status !== 200 || bytes.length === 0) process.exit(1);

const browser = await chromium.launch(CHROME ? { executablePath: CHROME, headless: true } : { headless: true });
const page = await browser.newPage();
await page.goto(BASE + "?e2e=1", { waitUntil: "networkidle" });
const revealed = await page.evaluate(async ({ jid, ov }) => {
  const base = { msh: "smoke3.msh", passed: true, quads: 16003, triangles: 0, min_sj: 0.36,
    zones: ["fluid"], gates: [], element_chord: [100], sj_hist: [0, 0, 0, 0, 10], worst_cell: null };
  showResult(jid, { ...base, overview: ov });
  const img = document.querySelector("#imgOver");
  await new Promise((r) => setTimeout(r, 2500));
  return {
    src: img.getAttribute("src"),
    revealed: !img.classList.contains("ph"),
    naturalW: img.naturalWidth, naturalH: img.naturalHeight,
    phShown: document.querySelector("#phOver").style.display !== "none",
  };
}, { jid: JOB, ov: overviewPath });
await browser.close();
console.log("browser:", JSON.stringify(revealed));
const ok = revealed.revealed && revealed.naturalW > 0 && !revealed.phShown &&
  (revealed.src || "").includes(`/api/file/${JOB}/${basename}`);
console.log(ok ? "PASS  real registry overview served, decoded and revealed" : "FAIL  e2e overview reveal");
process.exit(ok ? 0 : 1);
