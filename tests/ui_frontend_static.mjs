// Static frontend regression checks for the app.js / theme.js / open-gmsh.js
// fixes. No browser or live server needed:
//   node tests/ui_frontend_static.mjs
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "static");
const read = (name) => fs.readFileSync(path.join(ROOT, name), "utf8");
const app = read("app.js");
const html = read("index.html");
const theme = read("theme.js");
const gmsh = read("open-gmsh.js");
const css = read("styles.css");

const failures = [];
let checks = 0;
function check(name, cond, detail = "") {
  checks++;
  console.log(`${cond ? "PASS" : "FAIL"}  ${name}${cond || !detail ? "" : "  — " + detail}`);
  if (!cond) failures.push(name);
}
const has = (src, needle) => src.includes(needle);
const match = (src, re) => re.test(src);

// 1. pollJob: consecutive failures, stop on 404/410 or non-transient error.
check("pollJob counts failures and stops on 404/410/non-transient",
  has(app, "let failures = 0") && has(app, "failures += 1") &&
  has(app, "status === 404 || status === 410") &&
  has(app, "failures >= MAX_POLL_FAILURES") &&
  has(app, "const transient = !status || status >= 500") &&
  has(app, "stopPoll();\n        setRunning(false);"));
check("pollJob stops polling on final done/error via shared stopPoll",
  has(app, "if (j.status === \"done\" || j.status === \"error\") {\n      stopPoll();"));
check("api errors carry HTTP status for pollJob classification", has(app, "err.status = r.status"));

// 2. Restart wait gates on boot id only.
check("restart wait gates on boot-id change only",
  has(app, "if (h && h.boot && h.boot !== state.serverBoot)") &&
  !has(app, "h.ok !== false && h.boot"));

// 3/4. Shared DOM reset for invalidateResult and showSweep.
check("invalidateResult clears previews/metrics/hist/artifacts/captions via resetResultDom",
  has(app, "function resetResultDom()") &&
  has(app, "resetPreviewImage(\"#imgCrop\", \"#phCrop\")") &&
  has(app, "resetPreviewImage(\"#imgOver\", \"#phOver\")") &&
  has(app, "$(\"#hist\").replaceChildren()") &&
  has(app, "$(\"#histLegend\").replaceChildren()") &&
  has(app, "$(\"#metrics\").replaceChildren()") &&
  has(app, "$(\"#artifacts\").replaceChildren()") &&
  has(app, "$(\"#cropCap\").textContent = \"no mesh yet\"") &&
  match(app, /function invalidateResult\(\) \{[^}]*resetResultDom\(\);/s));
check("showSweep uses the shared reset helper (clears hist/legend too)",
  match(app, /function showSweep\(r\) \{.*?resetResultDom\(\);/s));

// 5. Delegated debounced settings persistence on the left rail.
check("settings rail has delegated debounced input/change persistence",
  has(app, "function saveSettingsDebounced()") &&
  has(app, "saveTimer = setTimeout(saveSettings, 180)") &&
  has(app, "const settingsRail = $(\".col.left\")") &&
  has(app, "settingsRail.addEventListener(\"input\", saveSettingsDebounced)") &&
  has(app, "settingsRail.addEventListener(\"change\", saveSettingsDebounced)"));

// 6. Empty/invalid element numbers ignored; mainChord guarded with posNum.
check("empty/invalid element numeric fields are ignored",
  has(app, "if (!inp.value.trim()) return;") &&
  has(app, "const v = inp.valueAsNumber;") &&
  has(app, "if (!Number.isFinite(v)) return;"));
check("renderElements guards mainChord with posNum",
  has(app, "const mainChord = posNum(state.elements[0]?.chord_mm, 240.5);"));

// 7. doSizing sequence + AbortController + stale readouts.
check("doSizing uses sequence token, AbortController and marks readouts stale on error",
  has(app, "const seq = ++state.sizingSeq;") &&
  has(app, "state.sizingRequest?.abort();") &&
  has(app, "const request = state.sizingRequest = new AbortController();") &&
  has(app, "const s = await api(`/api/sizing?${p}`, { signal: request.signal });") &&
  has(app, "if (request.signal.aborted || seq !== state.sizingSeq) return;") &&
  has(app, "setStale(true);") &&
  has(css, ".readout.stale{"));

// 8. Focus restored after renderElements re-render.
check("renderElements restores focus for mode/anchor/move/delete",
  has(app, "function renderElements(focus = null)") &&
  has(app, "focusNext = { index:") &&
  has(app, "if (target) target.focus();") &&
  has(app, "else if (focus && !state.elements.length)"));

// 9. Theme toggle label describes action + state in paint().
check("theme paint sets descriptive action+state aria-label",
  match(theme, /btn\.setAttribute\("aria-label", light[\s\S]*?Switch to dark theme[\s\S]*?Switch to light theme/));

// 10. Log is not an aria-live polite full-rewrite.
check("log is role=log aria-live=off and updates append only new lines",
  has(html, '<pre id="log" class="log" role="log" aria-live="off">') &&
  !has(html, '<pre id="log" class="log" aria-live="polite">') &&
  !has(app, "$(\"#log\").textContent = (j.log || [])") &&
  has(app, "for (let i = state.logCount; i < lines.length; i++) appendLogText(lines[i]);") &&
  has(app, "state.logCount = lines.length;"));

// 11. One DOMAIN_DEFAULTS definition shared by payload/normalize/labels.
check("single DOMAIN_DEFAULTS (2,4,2,2) shared by payload/normalize/labels",
  has(app, "const DOMAIN_DEFAULTS = { inlet: 2, outlet: 4, topc: 2, bottomc: 2 };") &&
  has(app, "const domainC = (id, key) =>") &&
  has(app, "for (const [id, fallback] of Object.entries(DOMAIN_DEFAULTS))") &&
  has(app, "domainFallback(DOMAIN_DEFAULTS.inlet)") &&
  !match(app, /\[\"#inlet\", 2\], \[\"#outlet\", 4\]/) &&
  !has(app, "posNum($(\"#inlet\").value, 6)"));

// 12. Wake shape pair validated in meshInputsValid.
check("meshInputsValid rejects both-zero and <1e-4 wake half-widths",
  has(app, "const WAKE_MIN_WIDTH_C = 1e-4;") &&
  has(app, "function wakeShapeError()") &&
  has(app, "Wake start and end half-widths cannot both be zero") &&
  has(app, "Non-zero wake half-widths must be at least") &&
  has(app, "const wakeErr = wakeShapeError();") &&
  has(app, "ws.setCustomValidity(wakeErr);"));

// 13. One layers limit everywhere + meshInputsValid check.
check("layers limit is one shared 1..80 contract including HTML and meshInputsValid",
  has(app, "const LAYERS_MIN = 1, LAYERS_MAX = 80;") &&
  has(app, "const clampLayers =") &&
  has(app, "[\"#maxSize\", \"#channelSize\", \"#wakeRatio\", \"#cgridColumns\", \"#layers\"]") &&
  has(html, 'id="layers" type="number" value="16" min="1" max="80"') &&
  !has(html, 'max="60"'));

// 14. Dead artifact keys and redundant hidden removals ordinance.
check("dead params_json/script artifact keys and redundant hidden removals are gone",
  !has(app, "r.params_json") && !has(app, "r.script") &&
  !has(app, "$(\"#meshSec\").classList.remove(\"hidden\")") &&
  !has(app, "$(\"#overSec\").classList.remove(\"hidden\")"));

// 15. Dead batch controls, perElementLayers and dataset.lock removed.
check("dead batchOn/batchFields/perElementLayers/dataset.lock removed",
  !has(app, "batchOn") && !has(app, "batchFields") &&
  !has(app, "perElementLayers") && !has(app, "dataset.lock"));

// 16. Open in Gmsh: timeout, finally busy reset, announcement.
check("open-gmsh has AbortController timeout, finally busy reset and announces result",
  has(gmsh, "const OPEN_TIMEOUT_MS = 15000;") &&
  has(gmsh, "const controller = new AbortController();") &&
  has(gmsh, "signal: controller.signal,") &&
  has(gmsh, "clearTimeout(timer);") &&
  match(gmsh, /finally \{\s*clearTimeout\(timer\);\s*busy = false;/) &&
  has(gmsh, "if (shared.announce) shared.announce(msg);") &&
  has(app, "announce,") &&
  has(html, 'id="srStatus"'));

// 17. Health retry with backoff; healthChecked only on success.
check("checkHealth retries with exponential backoff and sets healthChecked only after success",
  has(app, "const HEALTH_RETRIES = 4;") &&
  has(app, "async function checkHealth(attempt = 0)") &&
  has(app, "HEALTH_BACKOFF_MS * 2 ** attempt") &&
  has(app, "setTimeout(() => checkHealth(attempt + 1), delay);") &&
  match(app, /\} catch \{\s*state\.healthChecking = false;[\s\S]*?\n  \}\n  state\.healthChecked = true;/));

// 18. FastAPI 422 detail arrays normalized to readable messages.
check("api normalizes FastAPI validation detail arrays",
  has(app, "function detailText(detail, fallback)") &&
  has(app, "Array.isArray(detail)") &&
  has(app, "detailText(body.detail, detail)") &&
  has(app, "err.detail = detail;"));

// 19. Initial zoom label matches windowC() at value 500 / default chord 240.5.
const w = 0.0005 * Math.pow(1000, 500 / 1000);
const expectedZoom = `${(w * 100).toFixed(2)} %c · ${(w * 240.5).toFixed(2)} mm`;
check("initial #windowOut label matches windowC() computation",
  has(html, `id="windowOut">${expectedZoom}<`), expectedZoom);

console.log(`\n${checks - failures.length}/${checks} checks passed` +
  (failures.length ? ` — ${failures.length} FAILURE(S): ${failures.join("; ")}` : " — ALL PASS"));
process.exit(failures.length ? 1 : 0);
