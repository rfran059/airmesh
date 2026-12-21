/* airmesh UI — plain ES2020, no build step */
const $ = (s) => document.querySelector(s);
const num = (v, d = 0) => (v === "" || v === null || v === undefined ? d : Number(v));
const fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v) ? "—" : Number(v).toFixed(d));
const fmtTime = (s) => (!Number.isFinite(s) ? "—"
  : s >= 1 ? `${fmt(s, 2)} s` : s >= 1e-3 ? `${fmt(s * 1e3, 2)} ms` : `${fmt(s * 1e6, 1)} µs`);
/* names/paths come from the user's own disk; escape before any innerHTML use */
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const seg = (p) => String(p).split("/").map(encodeURIComponent).join("/");
const basename = (p) => String(p).split(/[\\/]/).pop();

const TOPOLOGY_HELP = {
  quad: "All-quad mesh: boundary layers are recombined quads and the core is recombined front-Delaunay. Best for Fluent, 2–5 % of cells near a sharp trailing edge may come out as triangles.",
  tri: "Triangular core with quad boundary layers. More forgiving of awkward geometry, but Fluent resolves triangles more diffusely — use when quad meshing fails.",
  cgrid: "Each sharp-trailed element gets structured wall layers and a quad tail fan. The core is triangular. Fewer fan sectors give wider tip cells; more sectors resolve the wake angle more finely.",
  cgrid_quad: "Structured wall layers and quad tail fans with a recombined, quad-dominant core. Some core triangles can remain.",
  cgrid_blocks: "Mapped all-quad blocks with full inflation for one airfoil. Surface points and core rows set density.",
};
const isCgridMode = (mode) => ["cgrid", "cgrid_quad", "cgrid_blocks"].includes(mode);
const SPLINE_HELP = "On fits a smooth curve through every file point and keeps the trailing-edge cusp; it samples that curve at 4× Surface pts per side (the wall-station count is capped at 4× Surface pts per side), so raising Surface pts refines both the outline and the wall stations. Off uses the straight segments between the file points. In the geometry-layer modes (C-grid, or Geometry layers checked), Surface pts sets wall stations; when Geometry layers is unchecked in the unstructured mode, Wall cells per surface still applies.";

/* Maximum number of airfoil elements accepted by the backend (/api/upload). */
const MAX_ELEMENTS = 7;
const state = { elements: [], job: null, poll: null, fsPath: null, lastRun: null,
  resultJobId: null, jobKind: null, running: false,
  baseDirty: false, selElement: 0, outline: null, previewSeq: 0, previewTimer: null,
  mapUrl: null, fsReturn: null, healthChecked: false, stackLength: 0 };
/* car wings want downforce: flip sections that were drawn as lifting wings */
const ORIENT = { auto: "auto", asdrawn: null, invert: true };

/* Inlet/outlet turbulence presets: clean front-wing air vs wake-exposed rear wing. */
const TURB_PRESETS = { front: { intensity: 1, ratio: 10 }, rear: { intensity: 4, ratio: 15 } };

function inletChords() {
  const main = num(state.elements[0]?.chord_mm, 240.5) || 240.5;
  const v = num($("#inlet").value, 2);
  return $("#domainUnit").value === "mm" ? v / main : v;
}

function matchingTurbPreset(intensity, ratio) {
  return Object.keys(TURB_PRESETS).find((key) => {
    const p = TURB_PRESETS[key];
    return Math.abs(p.intensity - intensity) < 1e-9 && Math.abs(p.ratio - ratio) < 1e-9;
  }) || "custom";
}

function syncTurbPreset() {
  const intensity = num($("#turbInt").value, NaN);
  const ratio = num($("#turbRatio").value, NaN);
  $("#wingPos").value = Number.isFinite(intensity) && Number.isFinite(ratio)
    ? matchingTurbPreset(intensity, ratio) : "custom";
}

function updateTurbHelp() {
  const pos = $("#wingPos").value;
  let text = "Inlet and outlet turbulence. Front wing = clean air (1 % / 10). Rear wing = wake-exposed "
    + "(4 % / 15; the 3–5 % / 10–20 band is the secondary check from the front wing, halo and helmet). "
    + "Picking a position fills the two boxes; edit them for tunnel-specific values (Custom). "
    + "The top/bottom boundary preset does not change inlet turbulence.";
  const chords = inletChords();
  if (pos === "front" && Number.isFinite(chords) && chords > 0 && chords < 5) {
    text += ` Inlet is ${chords.toFixed(1)} chords upstream (< 5): 0.5 % / 5 is the cleaner front-wing recommendation at this distance.`;
  }
  $("#turbHelp").textContent = text;
}

const ICON = {
  up: '<svg class="i" viewBox="0 0 24 24" aria-hidden="true" focusable="false"><path d="M12 19V5M6 11l6-6 6 6"/></svg>',
  down: '<svg class="i" viewBox="0 0 24 24" aria-hidden="true" focusable="false"><path d="M12 5v14M6 13l6 6 6-6"/></svg>',
  remove: '<svg class="i" viewBox="0 0 24 24" aria-hidden="true" focusable="false"><path d="M6 6l12 12M18 6 6 18"/></svg>',
  folder: '<svg class="i" viewBox="0 0 24 24" aria-hidden="true" focusable="false"><path d="M3 7.5A1.5 1.5 0 0 1 4.5 6h4l2 2.5h7A1.5 1.5 0 0 1 19 10v7a1.5 1.5 0 0 1-1.5 1.5h-13A1.5 1.5 0 0 1 3 17V7.5Z"/></svg>',
};

/* ---------------------------------------------------------------- helpers */
async function api(path, opts = {}) {
  const r = await fetch(path, opts);
  if (!r.ok) {
    let detail = r.statusText;
    try { detail = (await r.json()).detail || detail; } catch {}
    throw new Error(detail);
  }
  return r.headers.get("content-type")?.includes("json") ? r.json() : r;
}

/* ---------------------------------------------------------------- health */
/* One probe for the whole page: boot calls this once and the chip reports both
   a missing Gmsh and the installed version. */
async function checkHealth() {
  const chip = $("#health");
  if (state.healthChecked) return;
  state.healthChecked = true;
  try {
    const h = await api("/api/health");
    if (h && h.ok === false) {
      chip.textContent = "Gmsh not installed";
      chip.classList.remove("ok");
      chip.classList.add("bad");
      log("Gmsh not installed: mesh runs will fail until it is on the Python path");
      return;
    }
    chip.textContent = `gmsh ${h.gmsh}`;
    chip.classList.remove("bad");
    chip.classList.add("ok");
    if (h.stale && h.stale.length) {
      log(`warning: this server started before ${h.stale.join(", ")} changed — restart it, ` +
          `otherwise you can hit "unexpected keyword argument" errors`);
    }
  } catch {
    chip.textContent = "server unreachable";
    chip.classList.remove("ok");
    chip.classList.add("bad");
  }
}

/* ---------------------------------------------------------------- uploads */
$("#pickFiles").onclick = () => $("#fileInput").click();
$("#fileInput").onchange = (e) => {
  const files = [...e.target.files];
  e.target.value = "";
  upload(files);
};
const drop = $("#drop");
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => upload(e.dataTransfer.files));

async function upload(fileList) {
  const files = [...fileList];
  if (!files.length || state.uploading) return;
  if (files.length + state.elements.length > MAX_ELEMENTS) {
    log(`At most ${MAX_ELEMENTS} airfoil elements can be loaded at once.`);
    return;
  }
  state.uploading = true;
  const fd = new FormData();
  files.forEach((f) => fd.append("files", f));
  try {
    const out = await api("/api/upload", { method: "POST", body: fd });
    out.files.forEach((f) => {
      const n = state.elements.length;
      state.elements.push({
        name: f.name, path: f.path, chord_mm: n === 0 ? 100 : Math.max(40, 100 - 15 * n),
        aoa_deg: 0, dx_c: 0, dy_c: 0, mode: "absolute", anchor: "front",
        // the file's own density: one wall station per imported point on the denser
        // surface, so a 33-point section opens at 17 per surface, not an invented 90
        pivot_frac: 0, n_per_surface: f.n_per_surface || Math.max(8, Math.round(((f.points_in || f.points) + 1) / 2)),
        dy1_mm: null, te_gap_c: 0, meta: f,
      });
    });
    renderFiles(); renderElements(); refreshSizing(); autoName(); updateTurbHelp();
    schedulePreview();
  } catch (e) { log(`upload failed: ${e.message}`); }
  finally { state.uploading = false; }
}

/* ---------------------------------------------------- placement preview */
/* Coordinate-only and debounced: renders through the same placement/domain code
   as the mesher, but never builds a mesh. Superseded requests are discarded so a
   slow earlier edit can never paint over a newer one. */
function schedulePreview(delay = 45) {
  clearTimeout(state.previewTimer);
  state.previewRequest?.abort();
  const seq = ++state.previewSeq;
  state.previewTimer = setTimeout(() => drawPlacement(seq), delay);
}

function outlinePayload() {
  const o = state.outline;
  if (!o || !o.show) return null;
  return {
    path: o.path,
    chord_mm: num($("#outlineChord").value, o.chord),
    dx_mm: num($("#outlineDx").value, 0),
    dy_mm: num($("#outlineDy").value, 0),
    aoa_deg: num($("#outlineAoa").value, 0),
    camber: $("#outlineCamber").checked,
    /* the reference section flips the same way the meshed elements do */
    mirror: ORIENT[$("#orientation").value],
  };
}

function showOutlineLift(result) {
  const readout = $("#outlineLift");
  readout.classList.toggle("hidden", !result);
  // The placement input rotates the LE-to-TE chord, opposite to aerodynamic α.
  const neutralAoA = result ? Number((-result.zero_lift_alpha_deg).toFixed(2)) : 0;
  const outside = result && !result.within_linear_range;
  readout.textContent = result
    ? `downforce ${fmt(result.downforce_coefficient, 2)} · zero ${fmt(neutralAoA, 2)}° · ${fmt(result.camber_pct, 1)}% camber`
      + (outside ? " · beyond linear range" : "")
    : "";
  readout.classList.toggle("warn", Boolean(outside));
  readout.title = result
    ? `Thin-airfoil (linear) estimate for this isolated section at the Outline AoA. `
      + `Δc_l = 2π per radian; the zero point is where the camber's lift cancels the incidence. `
      + `It cannot predict separation or peak downforce; past about 15° it is only a trend.`
    : "";
}

function showPlacementPlaceholder(text) {
  showOutlineLift(null);
  const svg = $("#svgPlace");
  svg.classList.add("hidden");
  svg.replaceChildren();
  $("#phPlace").style.display = "";
  // the dashed box says what the panel is; the caption carries the instruction or
  // the error, so the same sentence never appears twice
  $("#phPlace").innerHTML = "Placement<br><span>coordinates only · no mesh</span>";
  $("#placeCap").textContent = text;
}

/* Placement layout mode by RENDERED TEXT SIZE, not raw width: side-by-side
   ticks are 8 units in a 1120-unit viewBox, so at host width W they render
   at 8*W/1120 px. Require ≥9px: stacked (760-unit, 11-unit ticks ->
   11*W/760 px) whenever W < 1260. At 1920 (host ~1352) side-by-side ticks
   render ~9.7px; at a 1050 viewport (host ~1018) stacked ticks render
   ~14.7px. Single definition for the render path and the resize observer. */
const PLACEMENT_STACK_MAX_HOST_PX = 1260;
function placementStackedFor(hostW) { return hostW < PLACEMENT_STACK_MAX_HOST_PX; }

/* Keep --status-h (used for the placement card's sticky offset in the
   stacked shell) equal to the measured status-card height, so the two
   pinned cards abut exactly instead of overlapping or gapping when the
   card's content changes height. */
function syncStatusHeightVar() {
  const card = $(".statuscard");
  if (!card) return;
  document.documentElement.style.setProperty("--status-h", `${card.offsetHeight}px`);
}
if ("ResizeObserver" in window) {
  new ResizeObserver(syncStatusHeightVar).observe($(".statuscard"));
}

async function drawPlacement(seq) {
  const reference = outlinePayload();
  if (!state.elements.length && !reference) {
    showPlacementPlaceholder("upload coordinates or an outline to begin");
    return;
  }
  let body;
  try { body = payload(); } catch { return; }
  body.outline = reference;
  const hostW = $("#svgPlace").parentElement?.clientWidth || window.innerWidth;
  body.stacked = placementStackedFor(hostW);
  $("#placeCap").textContent = "rendering placement…";
  const request = state.previewRequest = new AbortController();
  try {
    const res = await fetch("/api/placement-preview", {
      signal: request.signal, method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify(body),
    });
    if (seq !== state.previewSeq) return;        // a newer edit won the race
    if (!res.ok) {
      let d = res.statusText;
      try { d = (await res.json()).detail || d; } catch {}
      throw new Error(d);
    }
    const data = await res.json();
    if (seq !== state.previewSeq) return;
    // The placed stack's chordwise length drives the time-step reference readout.
    const em = data.elements_meta || [];
    const length = em.length
      ? Math.max(...em.map((m) => m.x_mm[1])) - Math.min(...em.map((m) => m.x_mm[0]))
      : 0;
    if (Math.abs(length - (state.stackLength || 0)) > 1e-6) {
      state.stackLength = length;
      refreshSizing();
    }
    // SVG is generated server-side from numeric coordinates and fixed labels only
    // (no file names or other user text), so it is inert markup.
    $("#svgPlace").innerHTML = data.svg;
    $("#svgPlace").classList.remove("hidden");
    $("#phPlace").style.display = "none";
    showOutlineLift(data.thin_airfoil);
    const d = data.domain_mm || [];
    const count = data.elements
      ? `${data.elements} element${data.elements === 1 ? "" : "s"}`
      : "outline only";
    $("#placeCap").textContent =
      `${count} · `
      + `domain ${fmt(d[0], 0)}…${fmt(d[2], 0)} × ${fmt(d[1], 0)}…${fmt(d[3], 0)} mm · `
      + `${$("#topology").value}`
      + (data.outline
        ? ` · ${data.camber ? "camber line" : "outline"} overlaid (visual only, not meshed; orientation ${
            $("#orientation").value === "asdrawn" ? "as drawn" : "follows the elements"})`
        : "");
  } catch (e) {
    if (seq === state.previewSeq) {
      showPlacementPlaceholder(`placement preview failed: ${e.message}`);
      log(`placement preview: ${e.message}`);
    }
  }
}

/* ---- optional outline: independently placed, visual only ---- */
function setOutlineControls() {
  const on = Boolean(state.outline);
  $("#outlineCtl").classList.toggle("hidden", !on);
  $("#outlineClear").classList.toggle("hidden", !on);
  $("#outlineShow").disabled = !on;
  $("#outlineCamber").disabled = !on;
  $("#outlineName").textContent = on ? state.outline.name : "no outline";
  $("#outlineName").title = on ? "visual only · not meshed" : "";
}

$("#pickOutline").onclick = () => $("#outlineFile").click();
$("#outlineFile").onchange = async (e) => {
  const file = e.target.files && e.target.files[0];
  e.target.value = "";
  if (!file) return;
  const fd = new FormData();
  fd.append("file", file);
  try {
    const f = await api("/api/upload-outline", { method: "POST", body: fd });
    state.outline = { ...f, show: true };
    $("#outlineShow").checked = true;
    // default placement is the origin: zero offsets, zero AoA. Scale defaults to
    // the main chord so the overlay is legible against the stack.
    // With a stack the overlay is legible at the main chord; alone, use 100 mm rather
    // than the file's own unit chord so the preview has a sensible scale.
    $("#outlineChord").value = Math.round(num(state.elements[0]?.chord_mm, 100) || 100);
    $("#outlineDx").value = 0;
    $("#outlineDy").value = 0;
    $("#outlineAoa").value = 0;
    setOutlineControls();
    schedulePreview(0);
  } catch (err) { log(`outline upload failed: ${err.message}`); }
};
$("#outlineClear").onclick = () => {
  state.outline = null;
  setOutlineControls();
  schedulePreview(0);
};
$("#outlineShow").onchange = () => {
  if (state.outline) state.outline.show = $("#outlineShow").checked;
  schedulePreview(0);
};
$("#outlineCamber").onchange = () => schedulePreview(0);
["outlineChord", "outlineDx", "outlineDy", "outlineAoa"].forEach((id) => {
  $(`#${id}`).oninput = () => schedulePreview();
});

/* Re-render the placement SVG when the preview column crosses the stacked
   threshold (window resize / shell reflow). Guarded by the last rendered
   layout so a resize storm cannot loop: schedulePreview re-renders with the
   newly measured width, and only an actual crossing triggers a new one. */
if ("ResizeObserver" in window) {
  let lastStacked = null;
  new ResizeObserver(() => {
    const hostW = $("#svgPlace").parentElement?.clientWidth || window.innerWidth;
    const stacked = placementStackedFor(hostW);
    if (lastStacked === null) { lastStacked = stacked; return; }
    if (stacked !== lastStacked) {
      lastStacked = stacked;
      if (state.elements.length || state.outline) schedulePreview(0);
    }
  }).observe($("#svgPlace").parentElement);
}

function renderFiles() {
  $("#files").innerHTML = state.elements.map((el, i) => {
    const m = el.meta;
    return `<div class="file"><span>${i + 1}. ${esc(el.name)}</span>
      <span class="meta">${m.points} pts · ${el.n_per_surface}/surface · chord ${fmt(m.chord, 2)} · t/c ${fmt(m.thickness_pct, 1)}% · ${m.closed_te ? "closed TE" : "open TE"}</span></div>`;
  }).join("");
}

function renderElements() {
  const host = $("#elements");
  refreshHelps();
  renderFirstLayerFields();
  if (!state.elements.length) { host.innerHTML = '<p class="empty">Upload coordinates to add elements.</p>'; return; }
  const inMM = $("#offsetUnit").value === "mm";
  const mainChord = num(state.elements[0]?.chord_mm, 240.5);
  host.innerHTML = state.elements.map((el, i) => {
    const dx = inMM ? (el.dx_c * mainChord) : el.dx_c;
    const dy = inMM ? (el.dy_c * mainChord) : el.dy_c;
    const relative = i > 0 && el.mode === "relative";
    const unit = inMM ? "mm" : "\u00d7 main chord";
    const gapX = relative ? (el.anchor === "tail" ? "Gap from previous TE" : "Gap from previous LE") : "Offset x";
    const gapY = relative ? "Gap normal to previous" : "Offset y";
    return `
    <div class="el" data-i="${i}">
      <h3><span>${i === 0 ? "main element" : `element ${i + 1}`}</span><em>${esc(el.name)}</em>
        <span class="elctl">
          <button class="tiny" data-act="up" type="button" title="Move element up" aria-label="Move element ${i + 1} up" ${i === 0 ? "disabled" : ""}>${ICON.up}</button>
          <button class="tiny" data-act="down" type="button" title="Move element down" aria-label="Move element ${i + 1} down" ${i === state.elements.length - 1 ? "disabled" : ""}>${ICON.down}</button>
          <button class="tiny danger" data-act="del" type="button" title="Remove element" aria-label="Remove element ${i + 1}">${ICON.remove}</button>
        </span></h3>
      <div class="grid2">
        <label>Chord (mm)<input data-k="chord_mm" type="number" step="1" value="${el.chord_mm}"></label>
        <label>${relative ? "AoA added to previous (deg)" : "Angle of attack (deg)"}<input data-k="aoa_deg" type="number" step="0.5" value="${el.aoa_deg}"></label>
        <label>${gapX} (${unit})<input data-k="dx" type="number" step="0.01" value="${fmt(dx, 2)}"></label>
        <label>${gapY} (${unit})<input data-k="dy" type="number" step="0.01" value="${fmt(dy, 2)}"></label>
        <label>Rotation centre (× own chord)<input data-k="pivot_frac" type="number" step="0.05" value="${el.pivot_frac}"></label>
        <label title="Wall stations on each surface: the imported count, editable. This is the resolution control for one airfoil.">Surface pts (per surface)<input data-k="n_per_surface" type="number" step="10" value="${el.n_per_surface}"></label>
        ${i === 0 ? "" : `
        <label>Positioning<select data-k="mode">
          <option value="absolute"${el.mode === "absolute" ? " selected" : ""}>absolute (from main pivot)</option>
          <option value="relative"${el.mode === "relative" ? " selected" : ""}>relative (to previous element)</option>
        </select></label>
        <label${relative ? "" : " class=\"locked\""}>Relative anchor<select data-k="anchor"${relative ? "" : " disabled"}>
          <option value="front"${el.anchor === "front" ? " selected" : ""}>front to front (LE \u2192 LE)</option>
          <option value="tail"${el.anchor === "tail" ? " selected" : ""}>tail to front (TE \u2192 LE)</option>
        </select></label>`}
      </div>
    </div>`;
  }).join("");
  host.querySelectorAll("button[data-act]").forEach((btn) => {
    btn.onclick = () => {
      const i = Number(btn.closest(".el").dataset.i);
      const act = btn.dataset.act;
      if (act === "del") state.elements.splice(i, 1);
      else if (act === "up" && i > 0) [state.elements[i - 1], state.elements[i]] = [state.elements[i], state.elements[i - 1]];
      else if (act === "down" && i < state.elements.length - 1)
        [state.elements[i + 1], state.elements[i]] = [state.elements[i], state.elements[i + 1]];
      renderFiles(); renderElements(); autoName(); refreshSizing(); schedulePreview(); updateTurbHelp();
    };
  });
  host.querySelectorAll("input, select").forEach((inp) => {
    inp.oninput = () => {
      const i = Number(inp.closest(".el").dataset.i);
      const k = inp.dataset.k, v = Number(inp.value);
      if (k === "mode" || k === "anchor") {
        state.elements[i][k] = inp.value;
        renderElements();          // the anchor control and labels follow the mode
        schedulePreview();
        return;
      }
      if (k === "dx" || k === "dy") {
        state.elements[i][k + "_c"] = inMM ? v / mainChord : v;
      } else state.elements[i][k] = v;
      refreshSizing();
      schedulePreview();
      updateTurbHelp();
    };
  });
}

/* ---------------------------------------------------------------- sizing */
const perElementLayers = () => isCgridMode($("#topology").value) || $("#layeredCore").checked;
const defaultFirstLayer = () => state.elements[0]?.dy1_mm ?? 0.0105;

function renderFirstLayerFields() {
  const host = $("#firstLayerFields");
  const active = $("#mode").value === "height" && state.elements.length > 0;
  host.classList.toggle("hidden", !active);
  if (!active) { host.replaceChildren(); return; }
  const separate = perElementLayers();
  const elements = separate ? state.elements : state.elements.slice(0, 1);
  host.innerHTML = elements.map((e, i) => {
    const label = !separate && state.elements.length > 1 ? "Shared first layer (mm)"
      : elements.length === 1 ? "First layer (mm)" : `Element ${i + 1} first layer (mm)`;
    return `<label>${label}<input data-i="${i}" type="number" min="0.000001" step="any"
      value="${e.dy1_mm ?? ""}" placeholder="${defaultFirstLayer()}"></label>`;
  }).join("");
  host.oninput = ({target}) => {
    if (!target.matches("input[data-i]") || !target.validity.valid) return;
    state.elements[Number(target.dataset.i)].dy1_mm = target.value === "" ? null : target.valueAsNumber;
    for (const input of host.querySelectorAll("input")) input.placeholder = defaultFirstLayer();
    refreshSizing();
  };
}

let sizingTimer = null;
const refreshSizing = () => { clearTimeout(sizingTimer); sizingTimer = setTimeout(doSizing, 180); };

async function doSizing() {
  if (!state.elements.length) {
    // removing the last element must not leave the old numbers on screen
    $("#sizingOut").replaceChildren();
    $("#timestepOut").replaceChildren();
    state.lastDy1 = null;
    return;
  }
  const chords = state.elements.map((e) => num(e.chord_mm, 240.5));
  const heights = state.elements.map((e) => e.dy1_mm);
  const p = new URLSearchParams({
    U: num($("#U").value, 30), rho: num($("#rho").value, 1.225), T_c: num($("#Tc").value, 15),
    chord_mm: chords[0], mode: $("#mode").value,
    y_plus: num($("#yplus").value, 1), layers: num($("#layers").value, 16), growth: num($("#growth").value, 1.2),
  });
  if (chords.length > 1) p.set("chords", chords.join(","));
  if (state.stackLength > 0) p.set("stack_length_mm", state.stackLength);
  if ($("#mode").value === "height") {
    const base = defaultFirstLayer();
    p.set("dy1_mm", base);
    if (perElementLayers()) p.set("dy1s", heights.map((h) => h ?? base).join(","));
  }
  try {
    const s = await api(`/api/sizing?${p}`);
    const per = s.elements?.length ? s.elements : [s];
    const many = per.length > 1;
    const list = (f) => (many ? per.map(f).join(" / ") : f(per[0]));
    $(`#sizingOut`).innerHTML = `
      <div><span>Re (per element)</span><b>${list((e) => Math.round(e.re_chord).toLocaleString())}</b></div>
      ${p.get("mode") === "yplus" ? `<div><span>first layer (mm)</span><b>${list((e) => fmt(e.dy1_mm, 5))}</b></div>` : ""}
      <div><span>y⁺</span><b>${list((e) => fmt(e.y_plus, 2))}</b></div>
      <div><span>stack total (mm)</span><b>${list((e) => fmt(e.total_mm, 3))}</b></div>`;
    const ts = s.time_step;
    if (ts) {
      $("#timestepOut").innerHTML = `
        <div><span>stack length L</span><b>${fmt(ts.length_mm, 2)} mm</b></div>
        <div><span>convective time L/U</span><b>${fmtTime(ts.convective_time_s)}</b></div>
        <div><span>suggested Δt (100 steps/pass)</span><b>${fmtTime(ts.suggested_dt_s)}</b></div>
        <div><span>flush (10 passes)</span><b>${fmtTime(ts.flush_time_s)}</b></div>`;
    } else $("#timestepOut").replaceChildren();
    state.lastDy1 = s.dy1_mm;
    drawBL(s.dy1_mm, num($("#growth").value, 1.2), num($("#layers").value, 16));
  } catch (e) { log(`sizing: ${e.message}`); }
}

function drawBL(dy1, growth, layers) {
  const c = $("#blCanvas"), dpr = window.devicePixelRatio || 1;
  // full column width, half the original height: less vertical space, same scale across
  const cssW = c.clientWidth || 880, cssH = 105;
  if (c.width !== Math.round(cssW * dpr) || c.height !== Math.round(cssH * dpr)) {
    c.width = Math.round(cssW * dpr); c.height = Math.round(cssH * dpr);
  }
  c.style.height = `${cssH}px`;
  const g = c.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  const W = cssW, H = cssH;
  g.clearRect(0, 0, W, H);

  // Rotated: the wall is a vertical line on the left and the stack grows to the
  // right, so 16 layers get the full width instead of five narrow columns.
  const padL = 6, padR = 10, padT = 6, padB = 6;
  const total = dy1 * (Math.pow(growth, layers) - 1) / (growth - 1);
  const scale = (W - padL - padR) / Math.max(total, 1e-9);
  let x = padL;
  for (let i = 0; i < layers; i++) {
    const w = dy1 * Math.pow(growth, i) * scale;
    g.fillStyle = i % 2 ? "rgba(63,185,80,0.18)" : "rgba(63,185,80,0.30)";
    g.fillRect(x, padT, Math.max(w, 0.6), H - padT - padB);
    g.strokeStyle = "rgba(63,185,80,0.45)"; g.lineWidth = 1;
    g.strokeRect(x, padT, Math.max(w, 0.6), H - padT - padB);
    x += w;
  }
  g.strokeStyle = "#ff7b72"; g.lineWidth = 3;
  g.beginPath(); g.moveTo(padL, padT); g.lineTo(padL, H - padB); g.stroke();
}

/* ---------------------------------------------------------------- payload */
const maxCellSize = () => num($("#maxSize").value, 30);
function sizeInMm(input, unit, fallback) {
  const value = num($(input).value, fallback);
  return $(unit).value === "pct" ? value * maxCellSize() / 100 : value;
}

for (const [inputId, unitId] of [["#channelSize", "#channelSizeUnit"], ["#wakeRatio", "#wakeSizeUnit"]]) {
  $(unitId).onchange = () => {
    const input = $(inputId);
    const value = input.valueAsNumber;
    const max = maxCellSize();
    if (Number.isFinite(value) && max > 0) {
      const converted = $(unitId).value === "mm" ? value * max / 100 : value / max * 100;
      input.value = String(Number(converted.toPrecision(10)));
    }
    saveSettings();
  };
}

function payload() {
  const inMMDomain = $("#domainUnit").value === "mm";
  const mainChord = num(state.elements[0]?.chord_mm, 240.5);
  const cellsRaw = $("#wallCells").value.trim();
  const isCgrid = isCgridMode($("#topology").value);
  const smoothOutline = $("#splineOutline").checked;
  const wakeLegacy = $("#wakeLegacy").value === "1";
  const mesh = {
    topology: $("#topology").value,
    // gmsh's own per-surface spline curve is retired: the outline is smoothed in the
    // geometry itself (see the density), so the wall is always built from points.
    curve_mode: "points",
    max_size_mm: num($("#maxSize").value, 30),
    min_size_mm: num($("#minSize").value, 0) || 0.5 * (state.lastDy1 || 0.0105),
    curvature_points: num($("#curvature").value, 24),
    wake: $("#wake").value === "on",
    wake_length_c: num($("#wakeLen").value, 2),
    wake_start_c: wakeLegacy ? 0 : num($("#wakeStart").value, 0),
    wake_width_c: num($("#wakeWidthStart").value, 0.25),
    wake_ratio: sizeInMm("#wakeRatio", "#wakeSizeUnit", 20) / maxCellSize(),
    wake_shift_deg: num($("#wakeShift").value, 0),
    bl_te_trim_c: num($("#teTrim").value, 0) / 100,
    domain: "rect",
    channel_size_mm: state.elements.length > 1 ? sizeInMm("#channelSize", "#channelSizeUnit", 0) : 0,
    channel_length_c: num($("#channelReach").value, 1),
    inlet_c: inMMDomain ? num($("#inlet").value, 6) / mainChord : num($("#inlet").value, 6),
    outlet_c: inMMDomain ? num($("#outlet").value, 10) / mainChord : num($("#outlet").value, 10),
    top_c: inMMDomain ? num($("#topc").value, 6) / mainChord : num($("#topc").value, 6),
    bottom_c: inMMDomain ? num($("#bottomc").value, 6) / mainChord : num($("#bottomc").value, 6),
    boundary_mode: $("#boundaryMode").value,
  };
  if (!wakeLegacy) {
    mesh.wake_width_start_c = num($("#wakeWidthStart").value, 0.25);
    mesh.wake_width_end_c = num($("#wakeWidthEnd").value, 0.3);
  }
  if (cellsRaw) mesh.wall_cells = [Math.max(8, parseInt(cellsRaw, 10) || 8)];
  if (isCgrid) {
    mesh.cgrid_wake_columns = num($("#cgridColumns").value, 10);
  }
  if (mesh.topology === "quad" || mesh.topology === "tri") {
    // Layers as geometry: the core start and the inter-element grading only work then.
    mesh.layered_core = $("#layeredCore").checked;
  }
  if (mesh.topology === "cgrid_blocks") {
    mesh.cgrid_block_rows = num($("#cgridBlockRows").value, 56);
    // The first core row is the ramp off the inflation stack: 1.5 x the last layer.
    mesh.cgrid_core_first_mult = num($("#coreFirstRow").value, 1.5);
    mesh.wake = false;
    mesh.aspect_cap = num($("#aspectCap").value, 8);
  }

  const sizing = { mode: $("#mode").value, y_plus: num($("#yplus").value, 1),
    layers: num($("#layers").value, 16), growth: num($("#growth").value, 1.2) };
  // The first layer is a per-element number (elements[].dy1_mm). The shared field is
  // the main element's, which is what the gmsh boundary-layer field uses and what the
  // stack drawing and the previews are drawn from.
  if ($("#mode").value === "height") {
    sizing.dy1_mm = defaultFirstLayer();
  }

  return {
    elements: state.elements.map((e, i) => ({
      path: e.path, name: e.name, chord_mm: e.chord_mm, aoa_deg: e.aoa_deg,
      dx_c: e.dx_c, dy_c: e.dy_c,
      pivot_frac: e.pivot_frac, mode: e.mode || "absolute", anchor: e.anchor || "front",
      n_per_surface: e.n_per_surface, te_gap_c: 0,
      mirror: ORIENT[$("#orientation").value], stack_aoa: 0,
      // Smooth outline is on/off; Surface pts is the only wall-resolution knob.
      spline: smoothOutline,
      spline_density: smoothOutline ? 1 : 0,
      dy1_mm: sizing.mode === "height" && perElementLayers() ? (e.dy1_mm ?? null) : null,
    })),
    flow: { U: num($("#U").value, 30), rho: num($("#rho").value, 1.225), T_c: num($("#Tc").value, 15),
            turbulence_intensity_pct: num($("#turbInt").value, 1),
            turbulent_viscosity_ratio: num($("#turbRatio").value, 10) },
    sizing, mesh,
    output: { dir: $("#outDir").value, base_name: $("#baseName").value || autoNameStr(),
              layout: "stack" },
    station: 1.0,            // always the trailing edge of the selected element
  };
}

/* Name the case from every element and its chord, e.g. BE122_125mm_E174_80mm. */
function autoNameStr() {
  const parts = state.elements.map((e) => {
    const stem = String(e.name).replace(/\.[^.]+$/, "").replace(/[^A-Za-z0-9._-]+/g, "_");
    const chord = Math.round(num(e.chord_mm, 0));
    return `${stem}_${chord}mm`;
  });
  return (parts.join("_") || "case").slice(0, 120);
}
function autoName() {
  if (state.baseDirty) return;
  $("#baseName").value = autoNameStr();
}
$("#baseName").addEventListener("input", () => { state.baseDirty = true; });


function lockField(selector, reason) {
  const input = $(selector);
  if (!input) return;
  const label = input.closest("label");
  input.disabled = Boolean(reason);
  if (label) {
    label.classList.toggle("locked", Boolean(reason));
    if (reason) label.title = reason; else label.removeAttribute("title");
  }
}

/* ---------------------------------------------------------------- run */
/* One job at a time. Generate locks the moment it is pressed, and every poll is
   tagged with the job id it belongs to, so a late reply from an old run can never
   repaint the card for a newer one. */
const RUN_IDS = ["#run", "#sweep"];

function setRunning(on) {
  state.running = on;
  for (const id of RUN_IDS) {
    const b = $(id);
    if (b) b.disabled = on || b.dataset.lock === "1";
  }
  const run = $("#run");
  if (run) run.setAttribute("aria-busy", on ? "true" : "false");
}

/* a new run retires the previous job's preview and its Open/Export bindings */
function invalidateResult() {
  state.lastRun = null;
  state.resultJobId = null;
  state.paintedJob = null;
}

function setProgress(pct) {
  const p = Math.max(0, Math.min(100, Math.round(pct)));
  const bar = $("#progress");
  bar.style.width = `${p}%`;
  bar.setAttribute("aria-valuenow", String(p));
}

function meshInputsValid() {
  const mode = $("#topology").value;
  if (mode === "cgrid_blocks" && state.elements.length !== 1) return false;
  for (const field of ["#maxSize", "#channelSize", "#wakeRatio"]) {
    if (!$(field).reportValidity()) return false;
  }
  if (!isCgridMode(mode)) return true;
  return $("#cgridColumns").reportValidity();
}

$("#run").onclick = async () => {
  if (state.running) return;
  if (!state.elements.length) return log("upload at least one coordinate file first");
  if (!meshInputsValid()) return;
  saveSettings();
  const body = payload();
  setRunning(true);
  invalidateResult();
  setProgress(2);
  setStatus("running", "starting gmsh…");
  try {
    const { job } = await api("/api/mesh", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
    pollJob(job, "mesh");
  } catch (e) {
    setRunning(false);
    setProgress(0);
    setStatus("error", e.message);
    log(`run failed: ${e.message}`);
  }
};

$("#sweep").onclick = async () => {
  if (state.running) return;
  if (!state.elements.length) return log("upload coordinates first");
  if (!meshInputsValid()) return;
  saveSettings();
  const body = payload();
  body.batch = { knob: $("#knob").value, start: num($("#start").value, 0), stop: num($("#stop").value, 10), step: num($("#step").value, 2.5) };
  setRunning(true);
  invalidateResult();
  setProgress(0);
  setStatus("running", "sweeping…");
  try {
    const { job } = await api("/api/batch", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
    pollJob(job, "sweep");
  } catch (e) {
    setRunning(false);
    setStatus("error", e.message);
  }
};

function pollJob(jobId, kind) {
  clearInterval(state.poll);
  state.job = jobId;
  state.jobKind = kind;
  const tick = async () => {
    if (state.job !== jobId) return;
    let j;
    try { j = await api(`/api/jobs/${encodeURIComponent(jobId)}`); }
    catch { return; }                          // transient error: keep polling
    if (state.job !== jobId) return;           // stale reply, a newer job owns the card
    setProgress((j.progress || 0) * 100);
    setStatus(j.status, j.message || "");
    $("#log").textContent = (j.log || []).join("\n");
    $("#log").scrollTop = $("#log").scrollHeight;
    if (kind === "mesh" && j.result?.msh && state.paintedJob !== jobId) showResult(jobId, j.result);
    if (kind === "sweep" && j.result?.cases && state.paintedJob !== jobId) showSweep(j.result);
    if (j.status === "done" || j.status === "error") {
      clearInterval(state.poll);
      state.poll = null;
      setRunning(false);
      if (j.status === "error") setStatus("error", j.error || (kind === "mesh" ? "mesh failed" : "sweep failed"));
      else setStatus("done", kind === "mesh" ? "mesh complete" : "sweep complete");
    }
  };
  state.poll = setInterval(tick, 700);
  tick();
}

const HIST_LABELS = ["<0.1", "0.1-0.3", "0.3-0.6", "0.6-0.85", ">0.85"];
const HIST_COLORS = ["#f85149", "#f0883e", "#e3b341", "#7ee787", "#2ea043"];

function renderHistogram(r) {
  const host = $("#hist");
  if (!host) return;
  const counts = r.sj_hist || [];
  const total = counts.reduce((a, b) => a + b, 0) || 1;
  const worst = r.worst_cell;
  // Empty categories are dropped, not drawn as a 2px sliver: a mesh with no cell below
  // 0.1 must not show a red segment, and the same holds for every other bucket.
  const bands = counts.map((count, i) => ({ count, i })).filter((b) => b.count > 0);
  host.innerHTML = bands.map(({ count, i }) =>
    `<span class="hbar" style="--w:${100 * count / total}%;--c:${HIST_COLORS[i]}" title="${HIST_LABELS[i]}: ${count} cells"></span>`
  ).join("") + `<button class="tiny locator" id="locateWorst" ${worst ? "" : "disabled"}>worst sj ${worst ? worst.sj.toFixed(3) : "n/a"}${worst && worst.station != null ? ` @ ${(worst.station * 100).toFixed(0)} %c` : ""}</button>`;
  const leg = $("#histLegend");
  if (leg) {
    leg.innerHTML = bands.map(({ count, i }) =>
      `<span><i style="background:${HIST_COLORS[i]}"></i>${HIST_LABELS[i]} <em>${(100 * count / total).toFixed(1)}%</em></span>`).join("")
      + `<em>scaled Jacobian ${total.toLocaleString()} quads</em>`;
  }
  const btn = $("#locateWorst");
  if (btn) btn.onclick = () => {
    if (!worst) return;
    // jump to the element whose chord contains the worst cell
    const les = r.element_le_x || [];
    const chs = r.element_chord || [];
    let pick = 0;
    for (let i = 0; i < les.length; i++) {
      if (worst.x >= les[i] && worst.x <= les[i] + (chs[i] || 0)) { pick = i; break; }
    }
    state.selElement = pick;
    if (state.lastRun) showResult(state.lastRun.jobId, state.lastRun.r);
  };
}

/* Shared preview-image lifecycle: EVERY result/sweep transition resets both
   preview images through here — handlers cleared, src removed, placeholder
   restored — BEFORE any new load starts, so a pending or previous job's
   image can never be revealed by a stale callback, and a failed load falls
   back to the placeholder instead of a broken icon. Reveal happens only in
   the onload installed by loadPreviewImage for the CURRENT transition. */
function resetPreviewImage(imgSel, phSel) {
  const img = $(imgSel);
  img.onload = null;
  img.onerror = null;
  img.classList.add("ph");
  img.removeAttribute("src");
  const ph = $(phSel); if (ph) ph.style.display = "";
}
function loadPreviewImage(imgSel, phSel, url) {
  // Reset first, unconditionally: the previous image is hidden and the
  // placeholder restored BEFORE the replacement request starts, so a stale
  // reveal is structurally impossible on any transition path.
  resetPreviewImage(imgSel, phSel);
  const img = $(imgSel);
  img.onload = () => {
    img.classList.remove("ph");
    const ph = $(phSel); if (ph) ph.style.display = "none";
  };
  img.onerror = () => resetPreviewImage(imgSel, phSel);
  img.src = url;
}

function showResult(jobId, r) {
  const ok = r.passed !== false;
  renderHistogram(r);
  $("#metrics").innerHTML = `
    <div><b>${(r.quads + (r.triangles || 0)).toLocaleString()}</b><span>cells</span></div>
    <div><b>${fmt(r.min_sj, 3)}</b><span>Minimum scaled Jacobian</span></div>
    <div><b>${r.zones.length}</b><span>zones</span></div>
    <div><b style="color:${ok ? "var(--good)" : "var(--warn)"}">${ok ? "pass" : "check"}</b><span>gates</span></div>`;
  const failed = (r.gates || []).filter((g) => g.ok === false);
  // one element at a time, always its trailing edge
  const nEl = (r.element_chord || []).length || 1;
  state.selElement = Math.min(state.selElement, nEl - 1);
  renderElementButtons(r);
  const win = windowC();
  const bust = Date.now();
  const cropUrl = `/api/preview/${jobId}?station=1&element=${state.selElement}`
    + `&window=${win}&t=${bust}`;
  loadPreviewImage("#imgCrop", "#phCrop", cropUrl);
  $("#cropCap").textContent =
    `element ${state.selElement + 1} trailing edge · window ${(win * 100).toFixed(2)} %c `
    + `(${(win * num((r.element_chord || [])[state.selElement] || 100, 100)).toFixed(2)} mm) · `
    + `${r.quads} quads` + (r.triangles ? ` + ${r.triangles} tri` : "")
    + (r.cgrid_wake_columns ? ` · TE fan: ${r.cgrid_wake_rows} radial rows, ${r.cgrid_wake_columns} sectors` : "")
    + (r.cgrid_blocks ? ` · ${r.cgrid_blocks} structured core blocks, ${r.cgrid_block_rows} far-field rows` : "")
    + (r.cgrid_slot_rows ? ` · ${r.cgrid_slot_rows} slot rows` : "")
    + (r.cgrid_far_ratio > 1 ? ` · far-field width step ${r.cgrid_far_ratio.toFixed(2)}x` : "")
    + (failed.length ? ` · ${failed.length} gate(s) failed: ${failed.map((g) => g.name).join(", ")}` : " · gates pass");
  // Overview lifecycle reset on EVERY result transition (shared routine):
  // a previous job's overview can never remain displayed for a new mesh (or
  // linger after a result that has none). Registry authorizes the owned
  // basename (or the "overview" key) — NOT the previews/<name> disk path,
  // which 404s — so request the basename and reveal only on load.
  resetPreviewImage("#imgOver", "#phOver");
  if (r.overview) {
    loadPreviewImage("#imgOver", "#phOver",
      `/api/file/${jobId}/${seg(basename(r.overview))}?t=${bust}`);
  }
  const names = [r.settings_md, r.fluent_journal, r.fluent_msh, r.msh, r.params_json, r.script].filter(Boolean).map(basename);
  names.push(...[r.crop, r.overview].filter(Boolean).map(basename));
  $("#artifacts").replaceChildren(...names.map((name) => artifactLink(jobId, name)));
  $("#meshSec").classList.remove("hidden");
  if (r.overview) $("#overSec").classList.remove("hidden");
  state.resultJobId = jobId;
  state.paintedJob = jobId;
  state.lastRun = { jobId, r };
}

function artifactLink(jobId, name) {
  const link = document.createElement("a");
  link.href = `/api/file/${encodeURIComponent(jobId)}/${seg(name)}`;
  link.target = "_blank";
  link.rel = "noopener";
  link.textContent = basename(name);
  return link;
}

function showSweep(r) {
  /* A sweep has no single mesh to crop: retire the previous mesh result so
     zoom, refresh and Open in Gmsh cannot fall back to an older job. The
     preview sections stay VISIBLE with their placeholders (the same empty
     state as before the first mesh) instead of vanishing from the layout. */
  state.lastRun = null;
  state.resultJobId = null;
  // Same shared reset as showResult: handlers cleared too, so a load still
  // in flight from the previous mesh cannot reveal its image after the sweep.
  resetPreviewImage("#imgCrop", "#phCrop");
  resetPreviewImage("#imgOver", "#phOver");
  $("#cropCap").textContent = "sweep run — generate a single mesh to preview";
  $("#elButtons").innerHTML = '<span class="empty">mesh first</span>';
  state.paintedJob = state.job;
  $("#metrics").innerHTML = `
    <div><b>${r.cases.length}</b><span>cases</span></div>
    <div><b>${fmt(Math.min(...r.cases.map((c) => c.min_sj ?? 1)), 3)}</b><span>worst scaled J</span></div>
    <div><b>${r.cases.reduce((a, c) => a + c.quads + (c.triangles || 0), 0).toLocaleString()}</b><span>cells total</span></div>
    <div><b>Sweep</b><span>done</span></div>`;
  $("#artifacts").innerHTML = `<a href="/api/file/${encodeURIComponent(state.job)}/${seg(basename(r.manifest))}" target="_blank" rel="noopener">manifest.csv</a>`;
  $("#log").textContent += "\n" + r.cases.map((c) =>
    `${c.case}  ${c.quads} quads  sj ${fmt(c.min_sj, 3)}`).join("\n");
}

/* ---------------------------------------------------------------- crop zoom (log scale) */
function windowC() {
  const t = num($("#window").value, 500) / 1000;      // 0..1
  return 0.0005 * Math.pow(1000, t);                   // 0.05 %c .. 50 %c, log steps
}
function updateZoomLabel() {
  const w = windowC();
  const mm = w * num(state.elements[0]?.chord_mm, 240.5);
  $("#windowOut").textContent = `${(w * 100).toFixed(2)} %c · ${mm.toFixed(2)} mm`;
}
$("#window").oninput = () => { updateZoomLabel(); if (state.lastRun) showResult(state.lastRun.jobId, state.lastRun.r); };
/* element buttons replace the station slider: the crop is always at the TE */
function renderElementButtons(r) {
  const host = $("#elButtons");
  const chords = r.element_chord || [];
  if (!chords.length) { host.innerHTML = '<span class="empty">no elements</span>'; return; }
  host.innerHTML = chords.map((c, i) =>
    `<button class="tiny elbtn${i === state.selElement ? " on" : ""}" type="button" data-el="${i}" aria-pressed="${i === state.selElement}" aria-label="Element ${i + 1}, trailing edge, ${Math.round(c)} millimetres">`
    + `E${i + 1}<em>${Math.round(c)} mm</em></button>`).join("");
  host.querySelectorAll("button[data-el]").forEach((b) => {
    b.onclick = () => {
      state.selElement = Number(b.dataset.el);
      if (state.lastRun) showResult(state.lastRun.jobId, state.lastRun.r);
    };
  });
}
$("#refreshCrop").onclick = () => { if (state.lastRun) showResult(state.lastRun.jobId, state.lastRun.r); };

/* Size map: rendered server-side from the same payload, before any meshing runs.
   It toggles, so the button always names the state it will produce. */
$("#sizeMap").onclick = async () => {
  const fig = $("#mapFig");
  const btn = $("#sizeMap");
  if (!fig.classList.contains("hidden")) {
    fig.classList.add("hidden");
    btn.textContent = "Show size map";
    return;
  }
  if (!state.elements.length) return log("upload coordinates first");
  btn.disabled = true;
  try {
    const res = await api("/api/sizemap", {
      method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify(payload()),
    });
    const blob = await res.blob();
    if (state.mapUrl) URL.revokeObjectURL(state.mapUrl);   // old object URL, once
    state.mapUrl = URL.createObjectURL(blob);
    const img = $("#imgMap");
    img.onload = () => {
      img.classList.remove("ph");                          // reveal the image, not just the figure
      fig.classList.remove("hidden");
      btn.textContent = "Hide size map";
    };
    img.src = state.mapUrl;
  } catch (e) { log(`size map: ${e.message}`); }
  finally { btn.disabled = false; }
};

/* ---------------------------------------------------------------- chrome */
$("#mode").onchange = () => {
  renderElements();
  refreshSizing();
};
$("#offsetUnit").onchange = () => { renderElements(); schedulePreview(); };
$("#domainUnit").onchange = () => { renderDomainUnits(); schedulePreview(); updateTurbHelp(); };
["inlet", "outlet", "topc", "bottomc", "orientation"].forEach((id) => {
  const el = $(`#${id}`);
  if (el) el.onchange = () => { schedulePreview(); updateTurbHelp(); };
});
if ($("#batchOn")) $("#batchOn").onchange = () => $("#batchFields").classList.toggle("hidden", !$("#batchOn").checked);
["U", "rho", "Tc", "layers", "growth", "yplus"].forEach((id) => ($(`#${id}`).oninput = refreshSizing));
$("#topology").onchange = () => { renderElements(); refreshSizing(); schedulePreview(); };
// The switch changes which controls apply, so the locks have to follow it.
$("#layeredCore").onchange = () => { renderElements(); refreshSizing(); schedulePreview(); };
$("#splineOutline").onchange = () => { saveSettings(); schedulePreview(); };
$("#boundaryMode").onchange = () => { saveSettings(); };
$("#wingPos").onchange = () => {
  const preset = TURB_PRESETS[$("#wingPos").value];
  if (preset) {
    $("#turbInt").value = String(preset.intensity);
    $("#turbRatio").value = String(preset.ratio);
  }
  updateTurbHelp();
  saveSettings();
};
for (const id of ["#turbInt", "#turbRatio"]) {
  $(id).addEventListener("input", () => { syncTurbPreset(); updateTurbHelp(); saveSettings(); });
  $(id).addEventListener("change", () => { syncTurbPreset(); updateTurbHelp(); saveSettings(); });
}
$("#wake").onchange = syncWakeRows;
// Editing any shape control opts into the explicit start/end pair; untouched
// migrated v6 settings stay on the legacy single-width payload.
for (const id of ["#wakeStart", "#wakeWidthStart", "#wakeWidthEnd"]) {
  $(id).addEventListener("input", () => {
    if ($("#wakeLegacy").value === "1") {
      if (id === "#wakeWidthStart") {
        const w0 = num($("#wakeWidthStart").value, 0.25);
        const len = num($("#wakeLen").value, 2);
        $("#wakeWidthEnd").value = String(Number((w0 + 0.10 * len).toPrecision(10)));
      }
      $("#wakeLegacy").value = "";
      applyWakeModeBounds();
    }
    saveSettings();
  });
}
// While legacy mode is active the displayed end width is derived from the
// current length (the legacy flare); it is carried as-is into explicit mode
// if the user then edits another control.
$("#wakeLen").addEventListener("input", () => {
  if ($("#wakeLegacy").value === "1") {
    const w0 = num($("#wakeWidthStart").value, 0.25);
    const len = num($("#wakeLen").value, 2);
    $("#wakeWidthEnd").value = String(Number((w0 + 0.10 * len).toPrecision(10)));
  }
  saveSettings();
});

// The new explicit-shape bounds only apply in explicit mode; migrated v6
// settings keep the old length range the backend still accepts in legacy mode.
function applyWakeModeBounds() {
  const len = $("#wakeLen");
  if (!$("#wakeLegacy") || $("#wakeLegacy").value === "1") {
    len.min = "0";
    len.removeAttribute("max");
  } else {
    len.min = "0.001";
    len.max = "20";
  }
}

/* the wake-shape numbers only mean anything while refinement is on */
function syncWakeRows() {
  const off = $("#wake").value !== "on" || $("#topology").value === "cgrid_blocks";
  $("#wakeRows").classList.toggle("hidden", off);
  for (const id of ["#wakeLen", "#wakeStart", "#wakeWidthStart", "#wakeWidthEnd",
                    "#wakeRatio", "#wakeSizeUnit", "#wakeShift"]) {
    const el = $(id);
    el.disabled = off;
  }
}

function refreshHelps() {
  const topology = $("#topology").value;
  const cgrid = isCgridMode(topology);
  const blocked = topology === "cgrid_blocks";
  const multi = state.elements.length > 1;
  const incompatible = blocked && multi;
  $('#topology option[value="cgrid_blocks"]').disabled = multi;
  $("#topologyHelp").textContent = incompatible
    ? "Structured quad blocks require one airfoil. Choose another topology or remove the extra elements."
    : TOPOLOGY_HELP[topology] || "";
  $("#topologyHelp").classList.toggle("invalid", incompatible);
  for (const id of RUN_IDS) {
    const b = $(id);
    b.dataset.lock = incompatible ? "1" : "";
    b.disabled = incompatible || state.running;
  }
  $("#cgridColumnsRow").classList.toggle("hidden", !cgrid);
  $("#cgridBlockRowsRow").classList.toggle("hidden", !blocked);
  $("#coreFirstRowRow").classList.toggle("hidden", !blocked);
  const layered = (topology === "quad" || topology === "tri") && $("#layeredCore").checked;
  $("#layeredCoreRow").classList.toggle("hidden", !(topology === "quad" || topology === "tri"));

  $("#cgridBlockRows").disabled = !blocked;
  $("#coreFirstRow").disabled = !blocked;
  for (const id of ["#channelSizeRow", "#channelReachRow"]) {
    $(id).classList.toggle("hidden", !multi || blocked);
    $(id).querySelectorAll("input, select").forEach(el => { el.disabled = !multi || blocked; });
  }
  $("#aspectCapRow").classList.toggle("hidden", !blocked);
  $("#aspectCap").disabled = !blocked;
  for (const field of ["#maxSize", "#minSize", "#wake"]) {
    const el = $(field);
    el.disabled = blocked;
    el.closest("label").classList.toggle("hidden", blocked);
  }
  $("#splineHelp").textContent = SPLINE_HELP;
  lockField("#yplus", $("#mode").value !== "yplus" && "Fixed-height mode calculates y⁺ from the first-layer height.");
  lockField("#wallCells", (cgrid || layered) && "Geometry layers take wall density from each element’s Surface pts.");
  lockField("#curvature", (cgrid || layered) && "C-grid sizes come from the layer stack, the fan and max/min size; gmsh curvature sizing is not used.");
  lockField("#teTrim", (cgrid || layered) && "The tail fan terminates the layers at the tip, so a layer cutoff is not needed.");

  syncWakeRows();
  $("#sizeMap").classList.toggle("hidden", cgrid);
  $("#sizeMap").parentElement.classList.toggle("hidden", cgrid);
  if (cgrid) $("#mapFig").classList.add("hidden");
}
/* The select converts the four domain numbers and renames their unit tag, so a
   value typed in mm is never read as a chord multiple afterwards. */
function renderDomainUnits() {
  const mm = $("#domainUnit").value === "mm";
  const c = num(state.elements[0]?.chord_mm, 240.5) || 240.5;
  for (const [id, fallback] of [["#inlet", 2], ["#outlet", 4], ["#topc", 2], ["#bottomc", 2]]) {
    const el = $(id);
    const cur = num(el.value, fallback);
    el.value = mm ? (cur * c).toFixed(0) : (cur / c).toFixed(2);
    el.step = mm ? "1" : "0.5";
  }
  for (const tag of document.querySelectorAll("[data-domain-unit]")) {
    tag.textContent = mm ? "mm" : "× chord";
  }
}

function setStatus(kind, msg) {
  const b = $("#statusBadge");
  b.textContent = kind; b.className = `badge ${kind}`;
  $("#statusMsg").textContent = msg || "";
}
function log(line) {
  const el = $("#log");
  el.textContent += (el.textContent ? "\n" : "") + line;
  el.scrollTop = el.scrollHeight;
}

/* ---------------------------------------------------------------- settings persistence */
const SKEY = "airmesh.settings.v6";   // v6: the spline outline is an on/off switch
const FIELD_IDS = ["U", "rho", "Tc", "layers", "growth", "mode", "yplus", "wallCells",
  "topology", "splineOutline", "maxSize", "minSize", "curvature", "wake", "wakeLen",
  "wakeStart", "wakeWidthStart", "wakeWidthEnd", "wakeLegacy",
  "inlet", "outlet", "topc", "bottomc", "boundaryMode", "outDir", "window", "teTrim",
  "wingPos", "turbInt", "turbRatio",
  "wakeRatio", "wakeShift", "cgridColumns", "cgridBlockRows", "coreFirstRow", "layeredCore", "aspectCap", "wakeSizeUnit",
  "channelSize", "channelSizeUnit", "channelReach",
  "offsetUnit", "domainUnit", "orientation", "knob", "start", "stop", "step"];

function saveSettings() {
  const s = {};
  FIELD_IDS.forEach((id) => { const el = $(`#${id}`); if (el) s[id] = el.type === "checkbox" ? el.checked : el.value; });
  try { localStorage.setItem(SKEY, JSON.stringify(s)); } catch {}
}
function loadSettings() {
  let s = null;
  try { s = JSON.parse(localStorage.getItem(SKEY) || "null"); } catch {}
  if (!s) return;
  // Older v6 settings stored a numeric Spline density (0 = off, positive = on).
  // Migrate that into the boolean Smooth outline switch.
  if (!("splineOutline" in s) && "splineDensity" in s) {
    s.splineOutline = Number(s.splineDensity) > 0;
  }
  FIELD_IDS.forEach((id) => {
    const el = $(`#${id}`);
    if (el && id in s) { if (el.type === "checkbox") el.checked = !!s[id]; else el.value = s[id]; }
  });
  // v6 saved a single wakeWidth (half-width at the TE) and implicitly flared it
  // by 0.10 chord per chord downstream. Restore that as the equivalent
  // start/end half-width pair, matching the legacy Gmsh field.
  if ("wakeWidth" in s && !("wakeWidthStart" in s) && !("wakeWidthEnd" in s)) {
    const oldW = num(s.wakeWidth, 0.25);
    const len = num($("#wakeLen").value, 2);
    $("#wakeWidthStart").value = String(oldW);
    $("#wakeWidthEnd").value = String(Number((oldW + 0.10 * len).toPrecision(10)));
    // Keep submitting the legacy single width (and omitting the new explicit
    // pair) until the user edits a shape control, so the exact historical
    // MathEval expression is preserved for migrated v6 settings.
    $("#wakeLegacy").value = "1";
    saveSettings();
  }
  if ($("#wakeLegacy").value === "1") {
    const w0 = num($("#wakeWidthStart").value, 0.25);
    const len = num($("#wakeLen").value, 2);
    $("#wakeWidthEnd").value = String(Number((w0 + 0.10 * len).toPrecision(10)));
  }
  if (!$("#topology").value) $("#topology").value = "quad";
  if (!$("#wingPos").value) $("#wingPos").value = "front";
  const sectors = $("#cgridColumns");
  if (!sectors.checkValidity()) sectors.value = "10";
  // the case name is derived from the loaded files, never restored from storage
  $("#baseName").value = "";
  state.baseDirty = false;
  // older settings point at ...\airmesh\outputs; the folder is now "output"
  if (/\\outputs$/i.test($("#outDir").value)) {
    $("#outDir").value = $("#outDir").value.replace(/\\outputs$/i, "\\output");
  }
  if ($("#batchOn")) $("#batchFields")?.classList.toggle("hidden", !$("#batchOn").checked);
  $("#outChip").textContent = $("#outDir").value || "no output folder";
}

/* ---------------------------------------------------------------- folder picker */
/* Keyboard-operable: every folder is a button, Escape closes, focus starts in the
   list and returns to the Browse button, and Use-folder is disabled on a
   read-only directory. */
$("#browse").onclick = async () => { await openFs($("#outDir").value || null); };
$("#fsClose").onclick = () => closeFs();

function closeFs() {
  $("#fsModal").classList.add("hidden");
  const back = state.fsReturn;
  state.fsReturn = null;
  if (back && document.contains(back)) back.focus();
}

$("#fsModal").addEventListener("click", (e) => {
  if (e.target === $("#fsModal")) closeFs();
});
document.addEventListener("keydown", (e) => {
  const modal = $("#fsModal");
  if (modal.classList.contains("hidden")) return;
  if (e.key === "Escape") {
    e.preventDefault();
    closeFs();
  } else if (e.key === "Tab") {
    const buttons = [...modal.querySelectorAll("button:not(:disabled)")];
    const edge = e.shiftKey ? buttons.at(0) : buttons.at(-1);
    if (document.activeElement === edge || !modal.contains(document.activeElement)) {
      e.preventDefault();
      (e.shiftKey ? buttons.at(-1) : buttons.at(0)).focus();
    }
  }
});

async function openFs(path) {
  const modal = $("#fsModal");
  try {
    const d = await api(`/api/fs${path ? `?path=${encodeURIComponent(path)}` : ""}`);
    if (modal.classList.contains("hidden")) {
      state.fsReturn = document.activeElement;
      modal.classList.remove("hidden");
    }
    state.fsPath = d.path;
    $("#fsPath").textContent = d.path + (d.writable ? "" : "  (read-only)");
    $("#fsPick").disabled = !d.writable;
    $("#fsPick").title = d.writable ? "" : "This folder is not writable";
    const list = $("#fsList");
    list.replaceChildren();
    if (!d.dirs.length) {
      const li = document.createElement("li");
      li.className = "empty";
      li.textContent = "No subfolders";
      list.append(li);
    }
    for (const name of d.dirs) {
      const li = document.createElement("li");
      const b = document.createElement("button");
      b.type = "button";
      b.innerHTML = ICON.folder;          // constant markup, the name goes in as text
      const label = document.createElement("span");
      label.textContent = name;
      b.append(label);
      const sep = d.sep || "\\";
      b.onclick = () => openFs(`${d.path}${d.path.endsWith(sep) ? "" : sep}${name}`);
      li.append(b);
      list.append(li);
    }
    (list.querySelector("button") || $("#fsPick:not(:disabled)") || $("#fsClose")).focus();
  } catch (e) { log(`browse: ${e.message}`); }
}
$("#fsUp").onclick = async () => {
  try {
    const d = await api(`/api/fs?path=${encodeURIComponent(state.fsPath)}`);
    openFs(d.parent);
  } catch (e) { log(`browse: ${e.message}`); }
};
$("#fsPick").onclick = () => {
  if ($("#fsPick").disabled || !state.fsPath) return;
  $("#outDir").value = state.fsPath;
  $("#outChip").textContent = state.fsPath;
  closeFs();
  saveSettings();
};

/* ---------------------------------------------------------------- shared surface */
/* open-gmsh.js uses the current result and the shared API client. */
window.airmesh = {
  api,
  log,
  currentJob: () => state.resultJobId,
};

/* ---------------------------------------------------------------- boot */
(async () => {
  loadSettings();
  applyWakeModeBounds();
  let fsError = null;
  try {
    const d = await api("/api/fs");
    if (d.default_output_available === true &&
        typeof d.default_output === "string" && d.default_output.trim() &&
        typeof d.path === "string" && d.path.trim()) {
      const fallback = `${d.path}\\airmesh\\output`;  // exact legacy client string
      const current = $("#outDir").value || "";
      if (!current || current === fallback) {
        $("#outDir").value = d.default_output;
        saveSettings();
      }
    } else {
      fsError = d.default_output_error || "Default output folder unavailable — pick another folder";
    }
  } catch (e) {
    fsError = `Could not check default output folder: ${e.message || e} — pick another folder`;
  }
  $("#outChip").textContent = $("#outDir").value || "pick an output folder (default unavailable)";
  if (fsError) setStatus("error", fsError);
  refreshHelps(); updateZoomLabel(); state.lastDy1 = 0.0105; drawBL(0.0105, 1.2, 16);
  updateTurbHelp();
  setOutlineControls();
  setRunning(false);
  setProgress(0);
  schedulePreview(0);
  autoName();              // blank when nothing is loaded
  checkHealth();           // the only health probe; the chip reports its result
  syncStatusHeightVar();   // initial --status-h before first sticky placement
  window.addEventListener("resize", () => {
    // always redraw: zeroing the backing store without redrawing leaves a blank canvas
    drawBL(state.lastDy1 || 0.0105, num($("#growth").value, 1.2), num($("#layers").value, 16));
  });
})();