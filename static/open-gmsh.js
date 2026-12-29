/* "Open in Gmsh" — standalone wiring so app.js keeps only run/poll logic.
 *
 * The button follows app.js's current mesh job (window.airmesh.currentJob), so it
 * can only ever open the job whose preview is on screen. The server re-checks the
 * job status, the origin/host and the artifact's containment before launching.
 */
(() => {
  "use strict";

  const btn = document.getElementById("openGmsh");
  if (!btn) return;
  const badge = document.getElementById("statusBadge");
  const artifacts = document.getElementById("artifacts");
  const shared = window.airmesh;
  const RESTING = "Open in Gmsh";
  const OPEN_TIMEOUT_MS = 15000;
  let busy = false;

  function currentJob() {
    return shared && typeof shared.currentJob === "function" ? shared.currentJob() : null;
  }

  function refresh() {
    if (busy) return;
    const jobId = currentJob();
    btn.dataset.job = jobId || "";
    btn.disabled = !jobId;
    btn.title = jobId
      ? "Open this job's mesh in Gmsh"
      : "Generate a successful mesh first";
  }

  btn.addEventListener("click", async () => {
    const target = btn.dataset.job;
    if (busy || !target) return;
    busy = true;
    btn.disabled = true;
    btn.textContent = "opening…";
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), OPEN_TIMEOUT_MS);
    let ok = false;
    try {
      const body = await shared.api(`/api/open-gmsh/${encodeURIComponent(target)}`, {
        method: "POST",
        headers: { accept: "application/json" },
        signal: controller.signal,
      });
      ok = true;
      btn.textContent = "opened";
      const msg = `opened ${body.artifact || "mesh"} in Gmsh (${body.launcher || "gui"})`;
      shared.log(msg);
      if (shared.announce) shared.announce(msg);
    } catch (e) {
      const aborted = e && e.name === "AbortError";
      const msg = aborted
        ? `open in Gmsh timed out after ${Math.round(OPEN_TIMEOUT_MS / 1000)} s`
        : `open in Gmsh failed: ${e && e.message ? e.message : e}`;
      btn.textContent = "failed";
      shared.log(msg);
      if (shared.announce) shared.announce(msg);
    } finally {
      clearTimeout(timer);
      busy = false;
      setTimeout(() => { btn.textContent = RESTING; refresh(); }, ok ? 1400 : 1800);
    }
  });

  // app.js repaints #statusBadge and #artifacts; mirror its state.
  const obs = new MutationObserver(refresh);
  if (badge) obs.observe(badge, { childList: true, characterData: true, subtree: true });
  if (artifacts) obs.observe(artifacts, { childList: true, subtree: true });
  refresh();
})();
