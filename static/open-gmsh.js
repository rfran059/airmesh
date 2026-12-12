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
    try {
      const body = await shared.api(`/api/open-gmsh/${encodeURIComponent(target)}`, {
        method: "POST",
        headers: { accept: "application/json" },
      });
      btn.textContent = "opened";
      shared.log(`opened ${body.artifact || "mesh"} in Gmsh (${body.launcher || "gui"})`);
      setTimeout(() => { btn.textContent = RESTING; busy = false; refresh(); }, 1400);
    } catch (e) {
      btn.textContent = "failed";
      shared.log(`open in Gmsh failed: ${e.message}`);
      setTimeout(() => { btn.textContent = RESTING; busy = false; refresh(); }, 1800);
    }
  });

  // app.js repaints #statusBadge and #artifacts; mirror its state.
  const obs = new MutationObserver(refresh);
  if (badge) obs.observe(badge, { childList: true, characterData: true, subtree: true });
  if (artifacts) obs.observe(artifacts, { childList: true, subtree: true });
  refresh();
})();
