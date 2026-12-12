/* "Export .msh" — write the Fluent export for the finished mesh, on demand.
 *
 * The run itself no longer writes a Fluent copy; this asks the server to convert
 * the job's own .msh. Kept standalone so app.js stays limited to run/poll logic.
 * The job id comes from app.js (window.airmesh.currentJob), never from the DOM.
 */
(() => {
  "use strict";

  const btn = document.getElementById("exportFluent");
  if (!btn) return;
  const badge = document.getElementById("statusBadge");
  const artifacts = document.getElementById("artifacts");
  const shared = window.airmesh;
  const RESTING = "Export .msh";
  let busy = false;

  function currentJob() {
    return shared && typeof shared.currentJob === "function" ? shared.currentJob() : null;
  }

  function refresh() {
    if (busy) return;
    const jobId = currentJob();
    btn.dataset.job = jobId || "";
    btn.disabled = !jobId;
    btn.title = jobId ? "Write the Fluent 2D export for this mesh"
                      : "Generate a successful mesh first";
  }

  btn.addEventListener("click", async () => {
    const target = btn.dataset.job;
    if (busy || !target) return;
    busy = true;
    btn.disabled = true;
    btn.textContent = "writing…";
    try {
      const body = await shared.api(`/api/export-fluent/${encodeURIComponent(target)}`, {
        method: "POST",
        headers: { accept: "application/json" },
      });
      btn.textContent = "written";
      shared.log(`fluent export: ${body.artifact}${body.cached ? " (already current)" : ""}`);
      // the new file belongs in the artifact row straight away
      if (shared.addArtifact) shared.addArtifact(target, body.artifact);
      setTimeout(() => { btn.textContent = RESTING; busy = false; refresh(); }, 1400);
    } catch (e) {
      btn.textContent = "failed";
      shared.log(`fluent export failed: ${e.message}`);
      setTimeout(() => { btn.textContent = RESTING; busy = false; refresh(); }, 1800);
    }
  });

  const obs = new MutationObserver(refresh);
  if (badge) obs.observe(badge, { childList: true, characterData: true, subtree: true });
  if (artifacts) obs.observe(artifacts, { childList: true, subtree: true });
  refresh();
})();
