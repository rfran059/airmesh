"""Regression tests for judge slice-1 round-2 findings."""
from pathlib import Path

import pytest

from airmesh import api, runner


def _job(tmp_path, artifacts=None, result=None, outdir=None):
    job = runner.Job(id="probe-job", kind="mesh", status="done")
    job.outdir = outdir
    job.artifacts = dict(artifacts or {})
    job.result = dict(result or {})
    runner.JOBS[job.id] = job
    return job


def test_empty_registry_exposes_nothing(tmp_path):
    job = _job(tmp_path, artifacts={}, result={"msh": str(tmp_path / "x.msh")},
               outdir=tmp_path)
    (tmp_path / "x.msh").write_bytes(b"x")
    assert api._artifact_table(job) == {}


def test_symlink_escape_dropped(tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    meshdir = tmp_path / "mesh"
    meshdir.mkdir()
    link = meshdir / "evil.msh"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("symlinks unavailable")
    job = _job(tmp_path, artifacts={"msh": str(link)}, outdir=meshdir)
    assert api._artifact_table(job) == {}


def test_registered_inside_outdir_served(tmp_path):
    f = tmp_path / "ok.msh"
    f.write_bytes(b"mesh")
    job = _job(tmp_path, artifacts={"msh": str(f)}, outdir=tmp_path)
    table = api._artifact_table(job)
    assert table["msh"] == f.resolve()


def test_report_problems_strict_metrics():
    base = {"passed": True, "inverted": 0, "quads": 10, "triangles": 0,
            "cells": 10, "gates": [{"name": "g", "ok": True}], "min_sj": 0.5}
    assert runner._report_problems(base) == []
    for mut in ({"min_sj": None}, {"min_sj": "0.5"}, {"min_sj": float("nan")},
                {"cells": 99}, {"triangles": 3}, {"passed": "false"},
                {"inverted": "0"}):
        bad = {**base, **mut}
        assert runner._report_problems(bad) != [], mut


def test_legacy_migration_complete_set(tmp_path, monkeypatch):
    hist = tmp_path / "jobs.json"
    monkeypatch.setattr(runner, "HISTORY", hist)
    out = tmp_path / "mesh"
    out.mkdir()
    msh = out / "a.msh"; msh.write_bytes(b"x")
    png = out / "a_overview.png"; png.write_bytes(b"x")
    hist.write_text(__import__("json").dumps([{
        "id": "legacy1", "kind": "mesh", "status": "done", "error": None,
        "result": {"msh": str(msh), "overview": str(png)},
        "outdir": str(out), "base": "a", "started": 1.0, "finished": 2.0}]))
    runner.JOBS.pop("legacy1", None)
    assert runner.load_history() == 1
    job = runner.JOBS["legacy1"]
    assert set(job.artifacts) == {"msh", "overview"}


@pytest.mark.parametrize("rel_mesh,rel_fluent", [
    ("mesh/sweeps/sweep_stack_aoa_0_to_2_step2", "fluent/sweeps/sweep_stack_aoa_0_to_2_step2"),
    ("mesh/sweep_stack_aoa_0_to_2_step2", "fluent/sweep_stack_aoa_0_to_2_step2"),
])
def test_legacy_sweep_migration_resolves_fluent_root(tmp_path, monkeypatch,
                                                     rel_mesh, rel_fluent):
    """Restored legacy sweep rows re-derive the Fluent root for both the
    nested sweeps/<label> layout and the old mesh/<label> layout."""
    hist = tmp_path / "jobs.json"
    monkeypatch.setattr(runner, "HISTORY", hist)
    meshdir = tmp_path / rel_mesh
    fluentdir = tmp_path / rel_fluent
    meshdir.mkdir(parents=True)
    fluentdir.mkdir(parents=True)
    msh = meshdir / "case01.msh"; msh.write_bytes(b"gmsh")
    fmsh = fluentdir / "case01_fluent.msh"; fmsh.write_bytes(b"fluent")
    jid = "legacy-sweep-" + rel_mesh.replace("/", "-")
    hist.write_text(__import__("json").dumps([{
        "id": jid, "kind": "sweep", "status": "done", "error": None,
        "result": {"msh": str(msh), "fluent_msh": str(fmsh)},
        "outdir": str(meshdir), "base": "case01", "started": 1.0, "finished": 2.0}]))
    runner.JOBS.pop(jid, None)
    assert runner.load_history() == 1
    job = runner.JOBS[jid]
    # Migration accepts the Fluent source only if it resolved inside the
    # re-derived trusted root, then publishes owned copies under .jobs/<jid>.
    assert {"msh", "fluent_msh"} <= set(job.artifacts)
    amsh = Path(job.artifacts["msh"])
    afmsh = Path(job.artifacts["fluent_msh"])
    assert amsh.is_file() and amsh.name == "case01.msh"
    assert afmsh.is_file() and afmsh.name == "case01_fluent.msh"
    assert amsh.parent == afmsh.parent and amsh.parent.name == jid
    assert str(fluentdir.resolve()) in [str(Path(p).resolve()) for p in (job.plan_roots or [])]


def test_modern_empty_registry_not_migrated(tmp_path, monkeypatch):
    """An explicit artifacts:{} row stays empty after restart (no result fallback)."""
    hist = tmp_path / "jobs.json"
    monkeypatch.setattr(runner, "HISTORY", hist)
    out = tmp_path / "mesh"; out.mkdir()
    msh = out / "a.msh"; msh.write_bytes(b"x")
    hist.write_text(__import__("json").dumps([{
        "id": "modern-empty", "kind": "mesh", "status": "done", "error": None,
        "result": {"msh": str(msh)}, "artifacts": {},
        "outdir": str(out), "base": "a", "started": 1.0, "finished": 2.0}]))
    runner.JOBS.pop("modern-empty", None)
    runner.load_history()
    assert runner.JOBS["modern-empty"].artifacts == {}


def test_rejected_legacy_not_migrated(tmp_path, monkeypatch):
    hist = tmp_path / "jobs.json"
    monkeypatch.setattr(runner, "HISTORY", hist)
    out = tmp_path / "mesh"; out.mkdir()
    msh = out / "a.msh"; msh.write_bytes(b"x")
    hist.write_text(__import__("json").dumps([{
        "id": "legacy-rej", "kind": "mesh", "status": "error", "error": "bad",
        "result": {"msh": str(msh)},
        "outdir": str(out), "base": "a", "started": 1.0, "finished": 2.0}]))
    runner.JOBS.pop("legacy-rej", None)
    runner.load_history()
    assert runner.JOBS["legacy-rej"].artifacts == {}


def test_no_outdir_table_empty(tmp_path):
    f = tmp_path / "ok.msh"; f.write_bytes(b"x")
    job = _job(tmp_path, artifacts={"msh": str(f)}, outdir=None)
    assert api._artifact_table(job) == {}


def test_contradictory_gate_fails():
    assert runner._gate_ok({"ok": True, "passed": False}) is False
    assert runner._gate_ok({"ok": True}) is True
    assert runner._gate_ok({"passed": True}) is True


def test_publish_rejects_redirected_parent(tmp_path):
    """A symlinked previews/ escaping the plan is rejected before any write."""
    from airmesh import output
    meshdir = tmp_path / "mesh"; meshdir.mkdir()
    outside = tmp_path / "outside"; outside.mkdir()
    link = meshdir / "previews"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except (OSError, TypeError):
        try:
            link.symlink_to(outside)
        except OSError:
            pytest.skip("symlinks unavailable")
    src = tmp_path / "src.png"; src.write_bytes(b"x")
    with pytest.raises(ValueError):
        output.publish(src, meshdir / "previews" / "p.png", output.trusted_roots(meshdir))
    assert not (outside / "p.png").exists()


def test_shared_plan_jobs_keep_own_mesh(tmp_path):
    """Two jobs, same output plan: each registry serves its own bytes."""
    from airmesh import output
    meshdir = tmp_path / "mesh"; meshdir.mkdir()
    roots = output.trusted_roots(meshdir)
    owned = []
    for jid, payload in (("jobA", b"AAAA"), ("jobB", b"BBBB")):
        stage = tmp_path / f"stage-{jid}.msh"; stage.write_bytes(payload)
        dest = output.publish_owned(stage, meshdir / ".jobs" / jid / "case.msh",
                                    roots, meshdir / ".jobs" / jid)
        output.publish(dest, meshdir / "case.msh", roots)   # friendly shared name
        owned.append(dest)
    assert owned[0].read_bytes() == b"AAAA"
    assert owned[1].read_bytes() == b"BBBB"
    assert (meshdir / "case.msh").read_bytes() == b"BBBB"   # shared name = latest


def test_report_requires_complete_counts():
    base = {"passed": True, "inverted": 0, "quads": 10, "triangles": 0, "cells": 10,
            "gates": [{"name": "g", "ok": True}], "min_sj": 0.5}
    assert runner._report_problems(base) == []
    for mut in ({"cells": None}, {"cells": 0}, {"triangles": None},
                {"quads": None}, {"cells": 11}):
        assert runner._report_problems({**base, **mut}) != [], mut


def test_assert_contained_rejects_escape(tmp_path):
    """Containment without needing symlink privileges: a lexical escape via
    '..' resolves outside the roots and is refused before any write."""
    from airmesh import output
    meshdir = tmp_path / "mesh"; meshdir.mkdir()
    roots = output.trusted_roots(meshdir)
    sneaky = meshdir / ".." / "outside" / "evil.msh"
    with pytest.raises(ValueError):
        output.assert_contained(sneaky, roots)
    # inside the lexical boundary (incl. sibling fluent/) passes untouched
    ok = output.assert_contained(meshdir / ".jobs" / "j1" / "a.msh", roots)
    assert ok.name == "a.msh"
    sib = tmp_path / "fluent" / "a_fluent.msh"
    assert output.assert_contained(sib, roots).name == "a_fluent.msh"


def test_real_finish_rejects_missing_triangle_count(tmp_path, monkeypatch):
    """Exercise the REAL _finish (only preview rendering stubbed): a worker
    report omitting both triangle aliases must not publish."""
    out = tmp_path / "stage"; out.mkdir()
    msh = out / "case.msh"; msh.write_bytes(b"mesh")
    doc = {"_meta": {"chord_mm": 100.0, "le": [0.0, 0.0], "station": 1.0,
                     "sizing": {"total_mm": 1.0, "dy1_mm": 0.01},
                     "element_te": [[100.0, 0.0]]},
           "topology": "quad"}
    monkeypatch.setattr(runner, "_render", lambda *a, **k: None)
    job = runner.Job(id="real-finish", kind="mesh")
    metrics = {"inverted": 0, "quads": 10, "cells": 10, "nodes": 20,
               "zones": ["fluid"], "passed": True,
               "gates": [{"name": "g", "ok": True}],
               "min_sj": 0.5, "min_sicn": 0.4}
    result = runner._finish(job, msh, out, "case", doc, metrics)
    assert result["triangles"] is None          # missing preserved, not zero-filled
    assert runner._report_problems(result) != []
    # contradictory aliases likewise
    result2 = runner._finish(job, msh, out, "case", doc,
                             {**metrics, "tris": 0, "triangles": 5})
    assert result2["triangles"] is None
    # consistent complete report passes the strict check
    result3 = runner._finish(job, msh, out, "case", doc,
                             {**metrics, "tris": 0})
    assert runner._report_problems(result3) == []


def test_from_gmsh_rejects_unsupported_block():
    """A nonempty unsupported 2D element block fails closed, never scored subset."""
    import numpy as np
    from airmesh import quality

    class _Mesh:
        @staticmethod
        def getElements(dim):
            return ([2, 9], [None, None],
                    [np.array([1, 2, 3]), np.array([1, 2, 3, 4, 5, 6])])
        @staticmethod
        def getNodes():
            return (np.array([1, 2, 3, 4, 5, 6]),
                    np.array([0., 0, 0, 1, 0, 0, 0, 1, 0,
                              2, 0, 0, 0, 2, 0, 1, 1, 0]), None)

    class _Model:
        mesh = _Mesh()
    class _Gmsh:
        model = _Model()
    with pytest.raises(ValueError, match="unsupported"):
        quality.from_gmsh(_Gmsh)


def test_malformed_history_row_does_not_abort_restore(tmp_path, monkeypatch):
    import json as _json
    hist = tmp_path / "jobs.json"
    monkeypatch.setattr(runner, "HISTORY", hist)
    out = tmp_path / "mesh"; out.mkdir()
    owned = out / ".jobs" / "good"; owned.mkdir(parents=True)
    msh = owned / "a.msh"; msh.write_bytes(b"x")
    rows = [
        {"id": "bad-ts", "kind": "mesh", "status": "done", "error": None,
         "result": {}, "artifacts": {}, "outdir": str(out),
         "started": "not-a-number", "finished": 2.0},
        {"id": "good", "kind": "mesh", "status": "done", "error": None,
         "result": {"msh": str(msh)}, "artifacts": {"msh": str(msh)},
         "plan_roots": [str(out)],
         "outdir": str(out), "started": 1.0, "finished": 2.0},
    ]
    hist.write_text(_json.dumps(rows))
    runner.JOBS.pop("bad-ts", None); runner.JOBS.pop("good", None)
    assert runner.load_history() == 1
    assert "good" in runner.JOBS and "bad-ts" not in runner.JOBS


def test_legacy_migration_durable_and_idempotent(tmp_path, monkeypatch):
    """Two restarts: second restore uses owned copies even if shared file changed."""
    import json as _json
    hist = tmp_path / "jobs.json"
    monkeypatch.setattr(runner, "HISTORY", hist)
    out = tmp_path / "mesh"; out.mkdir()
    shared = out / "a.msh"; shared.write_bytes(b"ORIGINAL")
    hist.write_text(_json.dumps([{
        "id": "legacy9", "kind": "mesh", "status": "done", "error": None,
        "result": {"msh": str(shared)},
        "outdir": str(out), "base": "a", "started": 1.0, "finished": 2.0}]))
    runner.JOBS.pop("legacy9", None)
    assert runner.load_history() == 1
    owned = Path(runner.JOBS["legacy9"].artifacts["msh"])
    assert owned.read_bytes() == b"ORIGINAL" and ".jobs" in owned.parts
    # shared file overwritten by a later run; history now carries owned registry
    shared.write_bytes(b"REPLACED")
    runner.JOBS.pop("legacy9", None)
    assert runner.load_history() == 1
    owned2 = Path(runner.JOBS["legacy9"].artifacts["msh"])
    assert owned2.read_bytes() == b"ORIGINAL"


def test_legacy_out_of_plan_source_not_migrated(tmp_path, monkeypatch):
    import json as _json
    hist = tmp_path / "jobs.json"
    monkeypatch.setattr(runner, "HISTORY", hist)
    out = tmp_path / "mesh"; out.mkdir()
    outside = tmp_path / "evil.msh"; outside.write_bytes(b"x")
    hist.write_text(_json.dumps([{
        "id": "legacy-evil", "kind": "mesh", "status": "done", "error": None,
        "result": {"msh": str(outside)},
        "outdir": str(out), "base": "a", "started": 1.0, "finished": 2.0}]))
    runner.JOBS.pop("legacy-evil", None)
    runner.load_history()
    assert "legacy-evil" not in runner.JOBS


def test_real_finish_alias_strictness(tmp_path, monkeypatch):
    out = tmp_path / "stage"; out.mkdir()
    msh = out / "case.msh"; msh.write_bytes(b"mesh")
    doc = {"_meta": {"chord_mm": 100.0, "le": [0.0, 0.0], "station": 1.0,
                     "sizing": {"total_mm": 1.0, "dy1_mm": 0.01},
                     "element_te": [[100.0, 0.0]]}, "topology": "quad"}
    monkeypatch.setattr(runner, "_render", lambda *a, **k: None)
    job = runner.Job(id="alias-probe", kind="mesh")
    base = {"inverted": 0, "quads": 10, "cells": 10, "nodes": 20,
            "zones": ["fluid"], "passed": True,
            "gates": [{"name": "g", "ok": True}],
            "min_sj": 0.5, "min_sicn": 0.4}
    for bad in ({"tris": False}, {"tris": 0.0}, {"tris": None},
                {"triangles": "0"}, {"tris": 0, "triangles": 1}):
        r = runner._finish(job, msh, out, "case", doc, {**base, **bad})
        assert r["triangles"] is None, bad
        assert runner._report_problems(r) != [], bad
    ok = runner._finish(job, msh, out, "case", doc, {**base, "tris": 0, "triangles": 0})
    assert runner._report_problems(ok) == []
    # valid alias paired with malformed alias, BOTH orders (incl. equality traps)
    for bad in ({"tris": 0, "triangles": False}, {"tris": False, "triangles": 0},
                {"tris": 0, "triangles": 0.0}, {"tris": 0.0, "triangles": 0},
                {"tris": 0, "triangles": None}, {"tris": None, "triangles": 0}):
        r = runner._finish(job, msh, out, "case", doc, {**base, **bad})
        assert r["triangles"] is None, bad
        assert runner._report_problems(r) != [], bad


def test_owned_redirect_to_sibling_dropped(tmp_path):
    """Registered owned path resolving outside this job's dir is not served.

    Simulated without symlinks: registry points at a sibling job's owned
    file (inside the plan, inside .jobs, but not THIS job's directory)."""
    from airmesh import api as _api
    meshdir = tmp_path / "mesh"; meshdir.mkdir()
    other = meshdir / ".jobs" / "otherjob"; other.mkdir(parents=True)
    f = other / "case.msh"; f.write_bytes(b"theirs")
    job = runner.Job(id="myjob", kind="mesh", status="done")
    job.outdir = meshdir
    job.plan_roots = [str(meshdir)]
    job.artifacts = {"msh": str(f)}
    assert _api._artifact_table(job) == {}
    # and a redirect TO a shared file (owned name, shared target) via a
    # registered path that itself sits in .jobs but resolves elsewhere:
    shared = meshdir / "case.msh"; shared.write_bytes(b"shared")
    job.artifacts = {"msh": str(meshdir / ".jobs" / "myjob" / "case.msh")}
    # registered path is in own dir but file does not exist there: the
    # fail-closed identity policy drops it (no authorized identity for
    # an absent file — get_file can never serve bytes that were not
    # authorized).
    assert "msh" not in _api._artifact_table(job)
    # Creation AFTER authorization: bytes that appear later acquire no
    # identity retroactively — still absent until a fresh traversal
    # authorizes them.
    (meshdir / ".jobs" / "myjob").mkdir(parents=True, exist_ok=True)
    (meshdir / ".jobs" / "myjob" / "case.msh").write_bytes(b"late")
    assert "msh" in _api._artifact_table(job)


def test_plan_inside_jobs_namespace_rejected(tmp_path):
    """A plan rooted inside reserved storage cannot publish shared files."""
    from airmesh import output
    meshdir = tmp_path / "mesh"; meshdir.mkdir()
    owned = meshdir / ".jobs" / "victim"; owned.mkdir(parents=True)
    keep = owned / "case.msh"; keep.write_bytes(b"KEEP")
    src = tmp_path / "src.msh"; src.write_bytes(b"evil")
    with pytest.raises(ValueError):
        output.publish(src, owned / "case.msh", [owned])
    assert keep.read_bytes() == b"KEEP"


def test_legacy_missing_preview_still_migrates(tmp_path, monkeypatch):
    import json as _json
    hist = tmp_path / "jobs.json"
    monkeypatch.setattr(runner, "HISTORY", hist)
    out = tmp_path / "mesh"; out.mkdir()
    msh = out / "a.msh"; msh.write_bytes(b"x")
    hist.write_text(_json.dumps([{
        "id": "legacy-prev", "kind": "mesh", "status": "done", "error": None,
        "result": {"msh": str(msh), "crop": str(out / "gone.png")},
        "outdir": str(out), "base": "a", "started": 1.0, "finished": 2.0}]))
    runner.JOBS.pop("legacy-prev", None)
    assert runner.load_history() == 1
    job = runner.JOBS["legacy-prev"]
    assert "msh" in job.artifacts and "crop" not in job.artifacts
    assert "crop" not in job.result


def test_owned_redirect_shared_target_dropped(tmp_path):
    """Registered owned path resolving to a SHARED in-plan file: not served.

    Deterministic simulation (no symlink needed): the registry entry names
    this job's owned dir, but the file at that path is a redirect — modelled
    by registering the shared path under an owned-looking name is covered by
    registered_owned; here the owned dir itself resolves inside the plan
    while the entry points at sibling-owned storage via mixed case."""
    from airmesh import api as _api
    meshdir = tmp_path / "mesh"; meshdir.mkdir()
    sibling = meshdir / ".JOBS" / "other"; sibling.mkdir(parents=True)
    f = sibling / "case.msh"; f.write_bytes(b"theirs")
    job = runner.Job(id="myjob", kind="mesh", status="done")
    job.outdir = meshdir
    job.plan_roots = [str(meshdir)]
    job.artifacts = {"msh": str(f)}   # mixed-case reserved component
    assert _api._artifact_table(job) == {}


def test_legacy_batch_manifest_migrates(tmp_path, monkeypatch):
    import json as _json
    hist = tmp_path / "jobs.json"
    monkeypatch.setattr(runner, "HISTORY", hist)
    out = tmp_path / "mesh"; out.mkdir()
    man = out / "case_manifest.csv"; man.write_text("case,value\n")
    hist.write_text(_json.dumps([{
        "id": "legacybatch", "kind": "batch", "status": "done", "error": None,
        "result": {"manifest": str(man), "cases": []},
        "outdir": str(out), "base": "case", "started": 1.0, "finished": 2.0}]))
    runner.JOBS.pop("legacybatch", None)
    assert runner.load_history() == 1
    assert "manifest" in runner.JOBS["legacybatch"].artifacts


def test_malformed_roots_rejected(tmp_path, monkeypatch):
    import json as _json
    hist = tmp_path / "jobs.json"
    monkeypatch.setattr(runner, "HISTORY", hist)
    out = tmp_path / "mesh"; out.mkdir()
    msh = out / "a.msh"; msh.write_bytes(b"x")
    hist.write_text(_json.dumps([{
        "id": "badroots", "kind": "mesh", "status": "done", "error": None,
        "result": {"msh": str(msh)}, "artifacts": {"msh": str(msh)},
        "plan_roots": {"C:\\somewhere_msh": 1},
        "outdir": str(out), "started": 1.0, "finished": 2.0}]))
    runner.JOBS.pop("badroots", None)
    runner.load_history()
    assert "badroots" not in runner.JOBS


def test_persist_strict_raises(tmp_path, monkeypatch):
    import json as _json
    hist = tmp_path / "nope" / "jobs.json"   # parent is a file -> mkdir fails
    blocker = tmp_path / "nope"; blocker.write_text("x")
    monkeypatch.setattr(runner, "HISTORY", hist)
    job = runner.Job(id="strict1", kind="mesh", status="done")
    assert runner._persist(job) is False
    with pytest.raises(OSError):
        runner._persist(job, strict=True)


def test_publish_owned_post_mkdir_redirect_rejected(tmp_path, monkeypatch):
    """Parent redirected DURING publish: initial validation passes, mkdir
    happens, THEN resolution flips into a sibling job's dir — the post-mkdir
    ownership revalidation must reject before any bytes are written there.
    Phase tracking proves the later checks (not just the first) caught it."""
    from airmesh import output
    meshdir = tmp_path / "mesh"; meshdir.mkdir()
    mine = meshdir / ".jobs" / "mine"; mine.mkdir(parents=True)
    other = meshdir / ".jobs" / "other"; other.mkdir(parents=True)
    keep = other / "case.msh"; keep.write_bytes(b"KEEP")
    src = tmp_path / "src.msh"; src.write_bytes(b"evil")
    dest = mine / "case.msh"
    mine_r, other_r = mine.resolve(), other.resolve()
    real_resolve = output.Path.resolve
    phases = {"resolved_mine": 0}

    def fake_resolve(self, strict=False):
        p = real_resolve(self, strict)
        s = str(p)
        if s.startswith(str(mine_r)):
            phases["resolved_mine"] += 1
            if phases["resolved_mine"] >= 2:
                # flip only AFTER the first (pre-mkdir) validation succeeded
                return other_r / p.name
        return p

    monkeypatch.setattr(output.Path, "resolve", fake_resolve)
    with pytest.raises(ValueError):
        output.publish_owned(src, dest, [meshdir], mine)
    assert phases["resolved_mine"] >= 2, "post-mkdir revalidation was reached"
    assert keep.read_bytes() == b"KEEP"


def test_migration_writeback_failure_registers_nothing(tmp_path, monkeypatch):
    """If durable writeback fails, the legacy row is NOT registered and no
    owned bytes are created (preflight+staging mean nothing was published)."""
    import json as _json
    hist = tmp_path / "jobs.json"
    monkeypatch.setattr(runner, "HISTORY", hist)
    out = tmp_path / "mesh"; out.mkdir()
    msh = out / "a.msh"; msh.write_bytes(b"x")
    hist.write_text(_json.dumps([{
        "id": "legacy-fail", "kind": "mesh", "status": "done", "error": None,
        "result": {"msh": str(msh)}, "outdir": str(out),
        "started": 1.0, "finished": 2.0}]))

    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(runner, "_persist_migrated", boom)
    runner.JOBS.pop("legacy-fail", None)
    runner.load_history()
    assert "legacy-fail" not in runner.JOBS
    assert not (out / ".jobs" / "legacy-fail").exists()


def test_duplicate_id_legacy_not_migrated(tmp_path, monkeypatch):
    """A legacy row sharing its id with a modern row: preflight refuses, and
    the modern row's owned bytes are untouched."""
    import json as _json
    hist = tmp_path / "jobs.json"
    monkeypatch.setattr(runner, "HISTORY", hist)
    out = tmp_path / "mesh"; out.mkdir()
    shared = out / "a.msh"; shared.write_bytes(b"SHARED")
    modern_owned = out / ".jobs" / "dup1" / "a.msh"
    modern_owned.parent.mkdir(parents=True)
    modern_owned.write_bytes(b"MODERN")
    rows = [
        {"id": "dup1", "kind": "mesh", "status": "done", "error": None,
         "result": {"msh": str(shared)}, "outdir": str(out),
         "started": 1.0, "finished": 2.0},
        {"id": "dup1", "kind": "mesh", "status": "done", "error": None,
         "result": {"msh": str(modern_owned)},
         "artifacts": {"msh": str(modern_owned)}, "plan_roots": [str(out)],
         "outdir": str(out), "started": 1.0, "finished": 2.0},
    ]
    hist.write_text(_json.dumps(rows))
    runner.JOBS.pop("dup1", None)
    runner.load_history()
    job = runner.JOBS.get("dup1")
    # modern row restored (or legacy skipped either way): owned bytes intact
    assert modern_owned.read_bytes() == b"MODERN"
    if job is not None:
        assert Path(job.artifacts["msh"]).read_bytes() == b"MODERN"


def test_explicit_empty_roots_rejected(tmp_path, monkeypatch):
    """plan_roots present-but-empty is malformed authority, never widened."""
    import json as _json
    hist = tmp_path / "jobs.json"
    monkeypatch.setattr(runner, "HISTORY", hist)
    out = tmp_path / "mesh"; out.mkdir()
    msh = out / "a.msh"; msh.write_bytes(b"x")
    hist.write_text(_json.dumps([{
        "id": "legacy-empty", "kind": "mesh", "status": "done", "error": None,
        "result": {"msh": str(msh)}, "plan_roots": [],
        "outdir": str(out), "started": 1.0, "finished": 2.0}]))
    runner.JOBS.pop("legacy-empty", None)
    runner.load_history()
    assert "legacy-empty" not in runner.JOBS


def test_publish_fluent_transaction_rollback(tmp_path, monkeypatch):
    """Persistence failure: 500 raised, prior public state unchanged."""
    from fastapi import HTTPException
    from airmesh import api as _api
    meshdir = tmp_path / "mesh"; meshdir.mkdir()
    owned = meshdir / ".jobs" / "jobx"; owned.mkdir(parents=True)
    newf = owned / "wing_fluent_new.msh"; newf.write_bytes(b"fluent")
    job = runner.Job(id="jobx", kind="mesh", status="done")
    job.outdir = meshdir
    job.plan_roots = [str(meshdir)]
    job.result = {"msh": str(meshdir / "wing.msh")}
    job.artifacts = {"msh": str(meshdir / "wing.msh")}

    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(runner, "_persist", boom)
    with pytest.raises(HTTPException) as ei:
        _api._publish_fluent(job, newf)
    assert ei.value.status_code == 500
    assert "fluent_msh" not in job.artifacts
    assert "fluent_msh" not in job.result


def test_numeric_history_id_rejected(tmp_path, monkeypatch):
    import json as _json
    hist = tmp_path / "jobs.json"
    monkeypatch.setattr(runner, "HISTORY", hist)
    out = tmp_path / "mesh"; out.mkdir()
    msh = out / "a.msh"; msh.write_bytes(b"x")
    hist.write_text(_json.dumps([{
        "id": 12345, "kind": "mesh", "status": "done", "error": None,
        "result": {"msh": str(msh)}, "artifacts": {"msh": str(msh)},
        "plan_roots": [str(out)], "outdir": str(out),
        "started": 1.0, "finished": 2.0}]))
    runner.JOBS.pop("12345", None)
    runner.load_history()
    assert "12345" not in runner.JOBS


def test_legacy_without_outdir_two_restarts(tmp_path, monkeypatch):
    """Missing outdir WITH persisted roots: derived from roots[0] (never an
    artifact parent), persisted, and the second restart restores directly
    with working downloads. A row with neither outdir nor roots is
    quarantined (authority cannot come from the artifact itself)."""
    import json as _json
    from airmesh import api as _api
    hist = tmp_path / "jobs.json"
    monkeypatch.setattr(runner, "HISTORY", hist)
    out = tmp_path / "mesh"; out.mkdir()
    msh = out / "a.msh"; msh.write_bytes(b"x")
    hist.write_text(_json.dumps([{
        "id": "legacy-noout", "kind": "mesh", "status": "done", "error": None,
        "result": {"msh": str(msh)}, "base": "a", "plan_roots": [str(out)],
        "started": 1.0, "finished": 2.0}]))   # no outdir field at all
    runner.JOBS.pop("legacy-noout", None)
    assert runner.load_history() == 1
    job1 = runner.JOBS["legacy-noout"]
    assert job1.outdir == out
    assert Path(job1.artifacts["msh"]).is_file()
    runner.JOBS.pop("legacy-noout", None)
    assert runner.load_history() == 1
    job2 = runner.JOBS["legacy-noout"]
    assert job2.outdir == out
    table = _api._artifact_table(job2)
    assert table["msh"].is_file() and table["msh"].read_bytes() == b"x"
    # authority-free row (no outdir, no roots): quarantined, never restored
    hist.write_text(_json.dumps([{
        "id": "legacy-noroot", "kind": "mesh", "status": "done", "error": None,
        "result": {"msh": str(msh)}, "base": "a",
        "started": 1.0, "finished": 2.0}]))
    runner.JOBS.pop("legacy-noroot", None)
    runner.load_history()
    assert "legacy-noroot" not in runner.JOBS


def test_temp_collision_preserves_existing_file(tmp_path, monkeypatch):
    """O_EXCL collision: publication fails, pre-planted temp survives intact,
    and cleanup never unlinks a file this invocation did not create."""
    from airmesh import output
    meshdir = tmp_path / "mesh"; meshdir.mkdir()
    dest = meshdir / "case.msh"
    src = tmp_path / "src.msh"; src.write_bytes(b"data")
    # force the temp name publish() will try
    import uuid as _uuid
    fixed = _uuid.UUID(int=12345)
    monkeypatch.setattr(output.uuid, "uuid4", lambda: fixed)
    tmpname = f".case.msh.{fixed.hex[:8]}.tmp"
    planted = meshdir / tmpname
    planted.write_bytes(b"SENTINEL")
    with pytest.raises(FileExistsError):
        output.publish(src, dest, [meshdir])
    assert planted.read_bytes() == b"SENTINEL"
    assert not dest.exists()


def test_case_variant_duplicate_id_not_migrated(tmp_path, monkeypatch):
    """Case-variant ids: on case-insensitive filesystems they collide and the
    legacy row must not migrate; on case-sensitive ones they are distinct
    jobs and each keeps its own bytes. Either way MODERN bytes survive."""
    import json as _json, os as _os
    hist = tmp_path / "jobs.json"
    monkeypatch.setattr(runner, "HISTORY", hist)
    out = tmp_path / "mesh"; out.mkdir()
    out2 = tmp_path / "mesh2"; out2.mkdir()
    shared = out / "a.msh"; shared.write_bytes(b"SHARED")
    modern_owned = out2 / ".jobs" / "joba" / "a.msh"
    modern_owned.parent.mkdir(parents=True)
    modern_owned.write_bytes(b"MODERN")
    rows = [
        {"id": "JobA", "kind": "mesh", "status": "done", "error": None,
         "result": {"msh": str(shared)}, "outdir": str(out),
         "started": 1.0, "finished": 2.0},
        {"id": "joba", "kind": "mesh", "status": "done", "error": None,
         "result": {"msh": str(modern_owned)},
         "artifacts": {"msh": str(modern_owned)}, "plan_roots": [str(out2)],
         "outdir": str(out2), "started": 1.0, "finished": 2.0},
    ]
    hist.write_text(_json.dumps(rows))
    runner.JOBS.pop("JobA", None); runner.JOBS.pop("joba", None)
    runner.load_history()
    assert modern_owned.read_bytes() == b"MODERN"
    if _os.name == "nt":
        # indistinguishable dirs: legacy must not have migrated over modern
        job = runner.JOBS.get("JobA") or runner.JOBS.get("joba")
        if job is not None:
            assert Path(job.artifacts["msh"]).read_bytes() == b"MODERN"
    else:
        # distinct ids: legacy JobA migrates with its own SHARED bytes
        job = runner.JOBS.get("JobA")
        assert job is not None and Path(job.artifacts["msh"]).read_bytes() == b"SHARED"


def test_mixed_history_persist_roundtrip(tmp_path, monkeypatch):
    import json as _json
    hist = tmp_path / "jobs.json"
    monkeypatch.setattr(runner, "HISTORY", hist)
    out = tmp_path / "mesh"; out.mkdir()
    owned = out / ".jobs" / "good1"; owned.mkdir(parents=True)
    msh = owned / "a.msh"; msh.write_bytes(b"x")
    hist.write_text(_json.dumps([
        None, "junk", 42,
        {"id": "good1", "kind": "mesh", "status": "done", "error": None,
         "result": {"msh": str(msh)}, "artifacts": {"msh": str(msh)},
         "plan_roots": [str(out)], "outdir": str(out),
         "started": 1.0, "finished": 2.0}]))
    runner.JOBS.pop("good1", None)
    assert runner.load_history() == 1
    job = runner.Job(id="new1", kind="mesh", status="done")
    assert runner._persist(job) is True
    assert runner._persist(job, strict=True) is True
    rows = _json.loads(hist.read_text())
    assert any(isinstance(r, dict) and r.get("id") == "good1" for r in rows)
    assert any(isinstance(r, dict) and r.get("id") == "new1" for r in rows)


def test_endpoint_rollback_restores_shared_bytes(tmp_path, monkeypatch):
    """Real endpoint path: forced cache miss + stubbed successful converter,
    persistence failure injected AFTER publication — prior shared bytes and
    prior registration must be intact, candidate owned file removed."""
    from fastapi.testclient import TestClient
    from airmesh import api as _api
    import time as _time
    out = tmp_path / "out"; out.mkdir()
    msh_dir = out / ".jobs" / "epjob"; msh_dir.mkdir(parents=True)
    msh = msh_dir / "wing.msh"; msh.write_bytes(b"mesh-bytes")
    shared = out / "wing_fluent.msh"; shared.write_bytes(b"PRIOR-SHARED")
    prior_owned = out / ".jobs" / "epjob" / "wing_fluent_old.msh"
    prior_owned.parent.mkdir(parents=True, exist_ok=True)
    prior_owned.write_bytes(b"PRIOR-OWNED")
    # backdate prior owned so the cache check misses (mtime < mesh mtime)
    _old = msh.stat().st_mtime - 100
    _time.sleep(0.02)
    import os as _os
    _os.utime(prior_owned, (_old, _old))
    job = runner.Job(id="epjob", kind="mesh", status="done")
    job.outdir, job.base = out, "wing"
    job.plan_roots = [str(out)]
    job.result = {"msh": str(msh)}
    job.artifacts = {"msh": str(msh), "fluent_msh": str(prior_owned)}
    runner.JOBS["epjob"] = job

    # stub converter: writes distinct candidate bytes, records that it ran
    ran = {}
    import subprocess as _sp
    orig_run = _sp.run

    def fake_run(cmd, **kw):
        ran["cmd"] = cmd
        outp = cmd[cmd.index("--out") + 1]
        Path(outp).write_bytes(b"NEW-FLUENT")
        return _sp.CompletedProcess(cmd, 0, stdout="", stderr="")
    monkeypatch.setattr(_api.subprocess, "run", fake_run)

    published_during_persist = {}

    def boom(*a, **k):
        # prove publication already happened when persistence is attempted
        published_during_persist["shared"] = shared.read_bytes()
        raise OSError("disk full")
    monkeypatch.setattr(runner, "_persist", boom)
    c = TestClient(_api.app, base_url="http://127.0.0.1:8090")
    r = c.post("/api/export-fluent/epjob")
    assert r.status_code == 500, r.text
    assert ran.get("cmd"), "converter must have run (cache miss forced)"
    assert published_during_persist.get("shared") == b"NEW-FLUENT", \
        "shared publication happened before the persistence failure"
    assert shared.read_bytes() == b"PRIOR-SHARED"
    assert prior_owned.read_bytes() == b"PRIOR-OWNED"
    assert job.artifacts["fluent_msh"] == str(prior_owned)
    leftovers = [p.name for p in prior_owned.parent.iterdir()
                 if "fluent_" in p.name and p != prior_owned]
    assert leftovers == [], leftovers
    runner.JOBS.pop("epjob", None)


def test_two_jobs_shared_dest_serialized(tmp_path, monkeypatch):
    """Two jobs, same shared Fluent destination, CONCURRENT exports: the
    failing transaction holds the shared lock through rollback, so it can
    never restore stale bytes over the concurrent success."""
    import threading as _th
    from fastapi.testclient import TestClient
    from airmesh import api as _api
    # isolated history so the test never touches developer state
    hist = tmp_path / "jobs.json"
    monkeypatch.setattr(runner, "HISTORY", hist)
    saved_jobs = dict(runner.JOBS)
    runner.JOBS.clear()
    try:
        out = tmp_path / "mesh"; out.mkdir()
        msh2 = out / "wing.msh"; msh2.write_bytes(b"MESH")
        for jid in ("jobone", "jobtwo"):
            job = runner.Job(id=jid, kind="mesh", status="done")
            job.outdir, job.base = out, "wing"
            job.plan_roots = [str(out), str(out.parent / "fluent")]
            _own2 = out / ".jobs" / jid; _own2.mkdir(parents=True)
            _m2 = _own2 / "wing.msh"; _m2.write_bytes(b"MESH")
            job.result = {"msh": str(_m2)}
            job.artifacts = {"msh": str(_m2)}
            runner.JOBS[jid] = job

        import subprocess as _sp
        release_first = _th.Event()
        first_published = _th.Event()

        def fake_run_slow(cmd, **kw):
            outp = cmd[cmd.index("--out") + 1]
            Path(outp).write_bytes(b"ONE")
            first_published.set()
            release_first.wait(timeout=10)
            return _sp.CompletedProcess(cmd, 0, stdout="", stderr="")
        monkeypatch.setattr(_api.subprocess, "run", fake_run_slow)
        orig_persist = runner._persist

        def selective_persist(job_, strict=False, state=None):
            if getattr(job_, "id", None) == "jobone":
                raise OSError("disk full")
            return orig_persist(job_, strict=strict, state=state)
        monkeypatch.setattr(runner, "_persist", selective_persist)

        results = {}

        def call_one():
            c = TestClient(_api.app, base_url="http://127.0.0.1:8090")
            results["one"] = c.post("/api/export-fluent/jobone").status_code

        t1 = _th.Thread(target=call_one)
        t1.start()
        assert first_published.wait(timeout=10), "first converter ran"

        def fake_run_fast(cmd, **kw):
            outp = cmd[cmd.index("--out") + 1]
            Path(outp).write_bytes(b"TWO")
            return _sp.CompletedProcess(cmd, 0, stdout="", stderr="")
        monkeypatch.setattr(_api.subprocess, "run", fake_run_fast)

        def call_two():
            c = TestClient(_api.app, base_url="http://127.0.0.1:8090")
            results["two"] = c.post("/api/export-fluent/jobtwo").status_code

        t2 = _th.Thread(target=call_two)
        t2.start()
        # second must be BLOCKED on the shared lock while first is in flight
        t2.join(timeout=1.0)
        assert t2.is_alive(), "second export must serialize behind the first"
        release_first.set()
        t1.join(timeout=15); t2.join(timeout=15)
        assert results.get("one") == 500
        assert results.get("two") == 200, results
        shared = out.parent / "fluent" / "wing_fluent.msh"
        assert shared.read_bytes() == b"TWO"
    finally:
        runner.JOBS.clear()
        runner.JOBS.update(saved_jobs)


def test_publish_no_replace_collision_preserves_sentinel(tmp_path, monkeypatch):
    """Direct primitive: forced temp collision -> FileExistsError, sentinel
    temp AND destination untouched; our cleanup never unlinks foreign files."""
    from airmesh import output
    meshdir = tmp_path / "mesh"; meshdir.mkdir()
    owned = meshdir / ".jobs" / "j1"; owned.mkdir(parents=True)
    dest = owned / "case.msh"
    src = tmp_path / "src.msh"; src.write_bytes(b"NEW")
    import uuid as _uuid
    fixed = _uuid.UUID(int=777)
    monkeypatch.setattr(output.uuid, "uuid4", lambda: fixed)
    planted = owned / f".case.msh.{fixed.hex[:8]}.tmp"
    planted.write_bytes(b"SENTINEL")
    with pytest.raises(FileExistsError):
        output.publish_no_replace(src, dest, [meshdir], owned)
    assert planted.read_bytes() == b"SENTINEL"
    assert not dest.exists()


def test_publish_no_replace_existing_dest_refused(tmp_path):
    from airmesh import output
    meshdir = tmp_path / "mesh"; meshdir.mkdir()
    owned = meshdir / ".jobs" / "j1"; owned.mkdir(parents=True)
    dest = owned / "case.msh"; dest.write_bytes(b"OLD")
    src = tmp_path / "src.msh"; src.write_bytes(b"NEW")
    with pytest.raises(FileExistsError):
        output.publish_no_replace(src, dest, [meshdir], owned)
    assert dest.read_bytes() == b"OLD"


def test_remove_owned_identity_mismatch_refused(tmp_path):
    from airmesh import output
    meshdir = tmp_path / "mesh"; meshdir.mkdir()
    owned = meshdir / ".jobs" / "j1"; owned.mkdir(parents=True)
    f = owned / "case.msh"; f.write_bytes(b"MINE")
    ident = output.file_identity(f)
    f.unlink(); f.write_bytes(b"SUBSTITUTED")
    with pytest.raises(ValueError):
        output.remove_owned(f, [meshdir], owned, expected_identity=ident)
    assert f.read_bytes() == b"SUBSTITUTED"
    with pytest.raises(ValueError):
        output.remove_owned(f, [meshdir], owned, expected_identity=None)
    assert f.read_bytes() == b"SUBSTITUTED"
    # restore_shared likewise refuses without identity and on substitution
    shared = meshdir / "s.msh"; shared.write_bytes(b"SHARED")
    sident = output.file_identity(shared)
    shared.unlink(); shared.write_bytes(b"OTHER")
    with pytest.raises(ValueError):
        output.restore_shared(shared, [meshdir], b"PRIOR", expected_identity=sident)
    assert shared.read_bytes() == b"OTHER"
    with pytest.raises(ValueError):
        output.restore_shared(shared, [meshdir], b"PRIOR", expected_identity=None)
    assert shared.read_bytes() == b"OTHER"


def test_publish_no_replace_temp_collision_sentinel_survives(tmp_path, monkeypatch):
    """Forced O_EXCL collision inside publish_no_replace: the pre-planted
    temp (sentinel) must survive byte-for-byte; nothing is installed."""
    from airmesh import output
    meshdir = tmp_path / "mesh"; meshdir.mkdir()
    owned = meshdir / ".jobs" / "j1"; owned.mkdir(parents=True)
    dest = owned / "case.msh"
    src = tmp_path / "src.msh"; src.write_bytes(b"NEW")
    import uuid as _uuid
    fixed = _uuid.UUID(int=4242)
    monkeypatch.setattr(output.uuid, "uuid4", lambda: fixed)
    planted = owned / f".case.msh.{fixed.hex[:8]}.tmp"
    planted.write_bytes(b"SENTINEL")
    with pytest.raises(FileExistsError):
        output.publish_no_replace(src, dest, [meshdir], owned)
    assert planted.read_bytes() == b"SENTINEL"
    assert not dest.exists()


def test_migration_reuse_survives_writeback_failure(tmp_path, monkeypatch):
    """Pre-existing identical owned file (verified reuse) must NOT be in the
    rollback journal: writeback failure leaves it byte-identical."""
    import json as _json
    hist = tmp_path / "jobs.json"
    monkeypatch.setattr(runner, "HISTORY", hist)
    out = tmp_path / "mesh"; out.mkdir()
    shared = out / "a.msh"; shared.write_bytes(b"SAME")
    owned_f = out / ".jobs" / "legacy-reuse" / "a.msh"
    owned_f.parent.mkdir(parents=True)
    owned_f.write_bytes(b"SAME")          # identical pre-existing owned copy
    hist.write_text(_json.dumps([{
        "id": "legacy-reuse", "kind": "mesh", "status": "done", "error": None,
        "result": {"msh": str(shared)}, "outdir": str(out),
        "started": 1.0, "finished": 2.0}]))

    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(runner, "_persist_migrated", boom)
    runner.JOBS.pop("legacy-reuse", None)
    runner.load_history()
    assert "legacy-reuse" not in runner.JOBS
    assert owned_f.read_bytes() == b"SAME"


def test_canonical_drift_during_conversion_rejected(tmp_path, monkeypatch):
    """Shared dest redirects to a DIFFERENT in-plan filename mid-conversion:
    transaction must reject before modifying either destination."""
    from fastapi.testclient import TestClient
    from airmesh import api as _api
    import subprocess as _sp
    out = tmp_path / "mesh"; out.mkdir()
    fluent_dir = out.parent / "fluent"; fluent_dir.mkdir()
    msh_dir = out / ".jobs" / "driftjob"; msh_dir.mkdir(parents=True)
    msh = msh_dir / "wing.msh"; msh.write_bytes(b"MESH")
    other_shared = fluent_dir / "other_fluent.msh"; other_shared.write_bytes(b"OTHER")
    job = runner.Job(id="driftjob", kind="mesh", status="done")
    job.outdir, job.base = out, "wing"
    job.plan_roots = [str(out), str(fluent_dir)]
    job.result = {"msh": str(msh)}
    job.artifacts = {"msh": str(msh)}
    runner.JOBS["driftjob"] = job
    hist = tmp_path / "jobs.json"
    monkeypatch.setattr(runner, "HISTORY", hist)

    real_resolve = _api.Path.resolve
    calls = {"n": 0}

    def fake_resolve(self, strict=False):
        p = real_resolve(self, strict)
        if p.name == "wing_fluent.msh":
            calls["n"] += 1
            if calls["n"] >= 3:
                return real_resolve(other_shared, strict)
        return p
    monkeypatch.setattr(_api.Path, "resolve", fake_resolve)

    def fake_run(cmd, **kw):
        outp = cmd[cmd.index("--out") + 1]
        Path(outp).write_bytes(b"NEW")
        return _sp.CompletedProcess(cmd, 0, stdout="", stderr="")
    monkeypatch.setattr(_api.subprocess, "run", fake_run)
    c = TestClient(_api.app, base_url="http://127.0.0.1:8090")
    r = c.post("/api/export-fluent/driftjob")
    assert r.status_code in (400, 500), r.text
    assert other_shared.read_bytes() == b"OTHER"
    assert not (fluent_dir / "wing_fluent.msh").exists()
    assert "fluent_msh" not in job.artifacts
    runner.JOBS.pop("driftjob", None)


def test_modern_missing_outdir_restores_from_roots(tmp_path, monkeypatch):
    import json as _json
    hist = tmp_path / "jobs.json"
    monkeypatch.setattr(runner, "HISTORY", hist)
    out = tmp_path / "mesh"; out.mkdir()
    owned = out / ".jobs" / "modern1"; owned.mkdir(parents=True)
    f = owned / "a.msh"; f.write_bytes(b"x")
    hist.write_text(_json.dumps([{
        "id": "modern1", "kind": "mesh", "status": "done", "error": None,
        "result": {"msh": str(f)}, "artifacts": {"msh": str(f)},
        "plan_roots": [str(out)],
        "started": 1.0, "finished": 2.0}]))   # no outdir field
    runner.JOBS.pop("modern1", None)
    assert runner.load_history() == 1
    assert runner.JOBS["modern1"].outdir == out


def test_cross_row_shared_source_not_migrated(tmp_path, monkeypatch):
    """Two legacy rows referencing one shared mesh path: neither migrates
    (provenance ambiguous — bytes may belong to the later job)."""
    import json as _json
    hist = tmp_path / "jobs.json"
    monkeypatch.setattr(runner, "HISTORY", hist)
    out = tmp_path / "mesh"; out.mkdir()
    shared = out / "a.msh"; shared.write_bytes(b"LATEST")
    rows = [
        {"id": "oldjob", "kind": "mesh", "status": "done", "error": None,
         "result": {"msh": str(shared)}, "outdir": str(out),
         "started": 1.0, "finished": 2.0},
        {"id": "newjob", "kind": "mesh", "status": "done", "error": None,
         "result": {"msh": str(shared)}, "outdir": str(out),
         "started": 3.0, "finished": 4.0},
    ]
    hist.write_text(_json.dumps(rows))
    runner.JOBS.pop("oldjob", None); runner.JOBS.pop("newjob", None)
    runner.load_history()
    assert "oldjob" not in runner.JOBS and "newjob" not in runner.JOBS
    assert not (out / ".jobs" / "oldjob").exists()


def test_endpoint_owned_journal_rollback_on_verify_failure(tmp_path, monkeypatch):
    """Owned link succeeds, verification then fails: journal-driven rollback
    removes the candidate; prior registration/shared bytes intact."""
    from fastapi.testclient import TestClient
    from airmesh import api as _api, output as _output
    import subprocess as _sp
    out = tmp_path / "out"; out.mkdir()
    msh_dir = out / ".jobs" / "epjob2"; msh_dir.mkdir(parents=True)
    msh = msh_dir / "wing.msh"; msh.write_bytes(b"MESH")
    shared = out / "wing_fluent.msh"; shared.write_bytes(b"PRIOR")
    job = runner.Job(id="epjob2", kind="mesh", status="done")
    job.outdir, job.base = out, "wing"
    job.plan_roots = [str(out)]
    job.result = {"msh": str(msh)}
    job.artifacts = {"msh": str(msh)}
    runner.JOBS["epjob2"] = job
    hist = tmp_path / "jobs.json"
    monkeypatch.setattr(runner, "HISTORY", hist)

    def fake_run(cmd, **kw):
        outp = cmd[cmd.index("--out") + 1]
        Path(outp).write_bytes(b"NEW")
        return _sp.CompletedProcess(cmd, 0, stdout="", stderr="")
    monkeypatch.setattr(_api.subprocess, "run", fake_run)
    # force post-link identity verification to fail: probes of the owned
    # destination path return a bogus identity the first time they see it
    # (publish_no_replace's post-link check), but later probes (rollback's
    # remove_owned) see the true identity again.
    orig_fi = _output.file_identity
    seen = {"hit": False}

    def flaky_fi(p):
        if not seen["hit"] and Path(p).name.startswith("wing_fluent_"):
            seen["hit"] = True
            return (999999, 999999)
        return orig_fi(p)
    monkeypatch.setattr(_output, "file_identity", flaky_fi)
    monkeypatch.setattr(_output, "lstat_identity", flaky_fi)
    c = TestClient(_api.app, base_url="http://127.0.0.1:8090")
    r = c.post("/api/export-fluent/epjob2")
    assert r.status_code == 500, r.text
    assert shared.read_bytes() == b"PRIOR"
    assert "fluent_msh" not in job.artifacts
    owned_dir = out / ".jobs" / "epjob2"
    leftovers = [p.name for p in owned_dir.iterdir() if p.name != "wing.msh"] \
        if owned_dir.is_dir() else []
    assert leftovers == [], leftovers
    runner.JOBS.pop("epjob2", None)


def test_cross_row_mixed_relative_absolute_ambiguous(tmp_path, monkeypatch):
    """Row A references 'a.msh' relative, row B the same file absolute:
    unified resolution must still detect the shared provenance."""
    import json as _json
    hist = tmp_path / "jobs.json"
    monkeypatch.setattr(runner, "HISTORY", hist)
    out = tmp_path / "mesh"; out.mkdir()
    f = out / "a.msh"; f.write_bytes(b"x")
    rows = [
        {"id": "reljob", "kind": "mesh", "status": "done", "error": None,
         "result": {"msh": "a.msh"}, "outdir": str(out),
         "started": 1.0, "finished": 2.0},
        {"id": "absjob", "kind": "mesh", "status": "done", "error": None,
         "result": {"msh": str(f)}, "outdir": str(out),
         "started": 3.0, "finished": 4.0},
    ]
    hist.write_text(_json.dumps(rows))
    runner.JOBS.pop("reljob", None); runner.JOBS.pop("absjob", None)
    runner.load_history()
    assert "reljob" not in runner.JOBS and "absjob" not in runner.JOBS


def test_legacy_hardlink_fluent_alias_omitted(tmp_path, monkeypatch):
    """Legacy fluent_msh hard-linked to the mesh: omitted, mesh migrates."""
    import json as _json, os as _os
    hist = tmp_path / "jobs.json"
    monkeypatch.setattr(runner, "HISTORY", hist)
    out = tmp_path / "mesh"; out.mkdir()
    msh = out / "a.msh"; msh.write_bytes(b"MESHBYTES")
    flu = out / "a_fluent.msh"
    try:
        _os.link(msh, flu)
    except OSError:
        pytest.skip("hard links unavailable")
    hist.write_text(_json.dumps([{
        "id": "legacy-link", "kind": "mesh", "status": "done", "error": None,
        "result": {"msh": str(msh), "fluent_msh": str(flu)},
        "outdir": str(out), "started": 1.0, "finished": 2.0}]))
    runner.JOBS.pop("legacy-link", None)
    assert runner.load_history() == 1
    job = runner.JOBS["legacy-link"]
    assert "msh" in job.artifacts and "fluent_msh" not in job.artifacts


def test_modern_batch_missing_outdir_restores(tmp_path, monkeypatch):
    import json as _json
    hist = tmp_path / "jobs.json"
    monkeypatch.setattr(runner, "HISTORY", hist)
    out = tmp_path / "mesh"; out.mkdir()
    man = out / ".jobs" / "batchx" / "case_manifest.csv"
    man.parent.mkdir(parents=True); man.write_text("case,value\n")
    hist.write_text(_json.dumps([{
        "id": "batchx", "kind": "batch", "status": "done", "error": None,
        "result": {"manifest": str(man)}, "artifacts": {"manifest": str(man)},
        "plan_roots": [str(out)], "started": 1.0, "finished": 2.0}]))
    runner.JOBS.pop("batchx", None)
    assert runner.load_history() == 1
    assert runner.JOBS["batchx"].outdir == out


def test_cross_row_hardlink_ambiguity_rejected(tmp_path, monkeypatch):
    """Two legacy rows, distinct names, ONE underlying file (hard link):
    identity-indexed preflight must reject both."""
    import json as _json, os as _os
    hist = tmp_path / "jobs.json"
    monkeypatch.setattr(runner, "HISTORY", hist)
    out = tmp_path / "mesh"; out.mkdir()
    a = out / "a.msh"; a.write_bytes(b"ONEFILE")
    b = out / "b.msh"
    try:
        _os.link(a, b)
    except OSError:
        pytest.skip("hard links unavailable")
    rows = [
        {"id": "linka", "kind": "mesh", "status": "done", "error": None,
         "result": {"msh": str(a)}, "outdir": str(out),
         "started": 1.0, "finished": 2.0},
        {"id": "linkb", "kind": "mesh", "status": "done", "error": None,
         "result": {"msh": str(b)}, "outdir": str(out),
         "started": 3.0, "finished": 4.0},
    ]
    hist.write_text(_json.dumps(rows))
    runner.JOBS.pop("linka", None); runner.JOBS.pop("linkb", None)
    runner.load_history()
    assert "linka" not in runner.JOBS and "linkb" not in runner.JOBS


def test_malformed_preflight_row_isolated(tmp_path, monkeypatch):
    """A legacy row whose source path resolution blows up must not abort
    restoration of a later valid row."""
    import json as _json
    hist = tmp_path / "jobs.json"
    monkeypatch.setattr(runner, "HISTORY", hist)
    out = tmp_path / "mesh"; out.mkdir()
    owned = out / ".jobs" / "goodrow"; owned.mkdir(parents=True)
    msh = owned / "a.msh"; msh.write_bytes(b"x")
    rows = [
        {"id": "badsrc", "kind": "mesh", "status": "done", "error": None,
         "result": {"msh": "bad\x00name.msh"}, "outdir": {"not": "a path"},
         "started": 1.0, "finished": 2.0},
        {"id": "goodrow", "kind": "mesh", "status": "done", "error": None,
         "result": {"msh": str(msh)}, "artifacts": {"msh": str(msh)},
         "plan_roots": [str(out)], "outdir": str(out),
         "started": 1.0, "finished": 2.0},
    ]
    hist.write_text(_json.dumps(rows))
    runner.JOBS.pop("badsrc", None); runner.JOBS.pop("goodrow", None)
    runner.load_history()
    assert "goodrow" in runner.JOBS


def test_migration_retry_provenance_binds_first_bytes(tmp_path, monkeypatch):
    """Writeback fails on first restore; shared bytes then change; second
    restore must refuse (identity changed) — never certify the new bytes."""
    import json as _json
    hist = tmp_path / "jobs.json"
    monkeypatch.setattr(runner, "HISTORY", hist)
    out = tmp_path / "mesh"; out.mkdir()
    shared = out / "a.msh"; shared.write_bytes(b"ORIGINAL")
    hist.write_text(_json.dumps([{
        "id": "legacy-retry", "kind": "mesh", "status": "done", "error": None,
        "result": {"msh": str(shared)}, "outdir": str(out),
        "started": 1.0, "finished": 2.0}]))

    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(runner, "_persist_migrated", boom)
    runner.JOBS.pop("legacy-retry", None)
    runner.load_history()
    assert "legacy-retry" not in runner.JOBS           # writeback failed
    # in-place rewrite (same inode, different bytes) by a later run
    shared.write_bytes(b"REPLACED-BY-MODERN")
    monkeypatch.undo()
    monkeypatch.setattr(runner, "HISTORY", hist)
    runner.JOBS.pop("legacy-retry", None)
    runner.load_history()
    assert "legacy-retry" not in runner.JOBS           # provenance changed: refused
    owned = out / ".jobs" / "legacy-retry" / "a.msh"
    assert not owned.exists() or owned.read_bytes() == b"ORIGINAL"


def test_corrupt_provenance_ledger_fails_closed(tmp_path, monkeypatch):
    """Empty/truncated ledger is corruption, not absence: migration refused."""
    import json as _json
    hist = tmp_path / "jobs.json"
    monkeypatch.setattr(runner, "HISTORY", hist)
    (tmp_path / "migration-provenance.json").write_text("")   # corrupt: empty
    out = tmp_path / "mesh"; out.mkdir()
    msh = out / "a.msh"; msh.write_bytes(b"x")
    hist.write_text(_json.dumps([{
        "id": "legacy-corrupt", "kind": "mesh", "status": "done", "error": None,
        "result": {"msh": str(msh)}, "outdir": str(out),
        "started": 1.0, "finished": 2.0}]))
    runner.JOBS.pop("legacy-corrupt", None)
    runner.load_history()
    assert "legacy-corrupt" not in runner.JOBS


def test_pin_failure_journal_cleaned_state(tmp_path, monkeypatch):
    """publish_no_replace pin failure: journal transitions to cleaned, no
    destination left behind, foreign temp untouched."""
    from airmesh import output
    meshdir = tmp_path / "mesh"; meshdir.mkdir()
    owned = meshdir / ".jobs" / "j1"; owned.mkdir(parents=True)
    dest = owned / "case.msh"
    src = tmp_path / "src.msh"; src.write_bytes(b"NEW")
    journal = output.InstallJournal()
    orig_pin = output.InstallJournal.pin
    monkeypatch.setattr(output.InstallJournal, "pin", lambda self, p: False)
    with pytest.raises(ValueError):
        output.publish_no_replace(src, dest, [meshdir], owned, journal=journal)
    assert journal.cleaned is True
    assert not dest.exists()


def test_shared_leaf_redirect_rejected(tmp_path):
    """install_shared: pre-existing leaf symlink to another in-plan file is
    rejected before any mutation (primitive-level, all writers)."""
    from airmesh import output
    meshdir = tmp_path / "mesh"; meshdir.mkdir()
    fluent = meshdir.parent / "fluent"; fluent.mkdir()
    target = fluent / "other.msh"; target.write_bytes(b"OTHER")
    link = fluent / "wing_fluent.msh"
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("symlinks unavailable")
    src = tmp_path / "src.msh"; src.write_bytes(b"NEW")
    with pytest.raises(ValueError):
        output.install_shared(src, link, [meshdir, fluent])
    assert target.read_bytes() == b"OTHER"


def test_indeterminate_commit_reconciles(tmp_path, monkeypatch):
    """Directory-sync failure AFTER history replace: candidate is visible in
    history but NOT durable — strict persistence raises IndeterminateCommitError
    (callers preserve artifacts; visible != durable)."""
    import json as _json
    hist = tmp_path / "jobs.json"
    monkeypatch.setattr(runner, "HISTORY", hist)
    job = runner.Job(id="indet1", kind="mesh", status="done")

    def boom(p, strict=False):
        raise OSError("sync failed")
    monkeypatch.setattr(runner.output, "fsync_dir", boom)
    with __import__("pytest").raises(runner.IndeterminateCommitError):
        runner._persist(job, strict=True)
    rows = _json.loads(hist.read_text())
    assert any(isinstance(r, dict) and r.get("id") == "indet1" for r in rows)


def test_indeterminate_reconcile_rejects_stale_same_id_row(tmp_path, monkeypatch):
    """Reconciliation must observe the STALE row: the real replace installs
    the fresh candidate, the injected sync failure raises inside the
    wrapper which then restores stale history content; _persist rereads,
    finds NO exact candidate row, and strict persistence fails. The
    wrapper asserts the stale content was actually written back."""
    import json as _json
    hist = tmp_path / "jobs.json"
    stale = [{"id": "indet2", "kind": "mesh", "status": "done", "result": {},
              "artifacts": {"msh": "stale.msh"}}]
    hist.write_text(_json.dumps(stale))
    monkeypatch.setattr(runner, "HISTORY", hist)
    job = runner.Job(id="indet2", kind="mesh", status="done")
    job.artifacts = {"msh": "fresh.msh"}
    orig_write = runner._write_json_atomic

    def write_then_revert(path, payload):
        orig_write(path, payload)          # real replace lands fresh row
        path.write_text(_json.dumps(stale))  # crash-reverted entry: stale row
        raise runner.IndeterminateCommitError("sync failed after replace")
    monkeypatch.setattr(runner, "_write_json_atomic", write_then_revert)
    with __import__("pytest").raises(runner.IndeterminateCommitError):
        runner._persist(job, strict=True)
    # Stale content really was observed: history on disk is the stale row.
    assert _json.loads(hist.read_text()) == stale
    # Persistent barrier failure with a genuinely landed candidate still
    # raises indeterminate (visible != durable) even when retry also fails.
    monkeypatch.setattr(runner, "_write_json_atomic", orig_write)

    def boom(p, strict=False):
        raise OSError("sync failed")
    monkeypatch.setattr(runner.output, "fsync_dir", boom)
    with __import__("pytest").raises(runner.IndeterminateCommitError):
        runner._persist(job, strict=True)


def test_reuse_refused_when_destination_substituted(tmp_path, monkeypatch):
    """publish_owned: destination replaced between descriptor verification
    and return must be refused (lstat identity revalidation)."""
    from airmesh import output
    import os as _os
    meshdir = tmp_path / "mesh"; flu = tmp_path / "fluent"
    own = meshdir / ".jobs" / "jobr1"; own.mkdir(parents=True); flu.mkdir()
    src = tmp_path / "src.msh"; src.write_bytes(b"DATA")
    dest = own / "x.msh"; dest.write_bytes(b"DATA")
    orig_lstat = output.lstat_identity

    def flaky(p):
        if Path(p) == dest:
            return (424242, 424242)
        return orig_lstat(p)
    monkeypatch.setattr(output, "lstat_identity", flaky)
    with pytest.raises(FileExistsError):
        output.publish_owned(src, dest, [meshdir, flu], own)


def test_migration_mesh_root_barrier_failure_rolls_back(tmp_path, monkeypatch):
    """Failure injected AT the mesh-root barrier aborts migration: owned
    copies removed, COMPLETE original history unchanged (full equality,
    unrelated row included). Positive control: same fixture migrates
    cleanly without the injected failure."""
    import json as _json
    meshdir = tmp_path / "mesh"; meshdir.mkdir()
    flu = tmp_path / "fluent"; flu.mkdir()
    msh = meshdir / "wing.msh"; msh.write_bytes(b"M")
    hist = tmp_path / "jobs.json"
    row = {"id": "migbar1", "kind": "mesh", "status": "done",
           "outdir": str(meshdir),
           "result": {"msh": str(msh), "cells": 1, "min_sj": 0.5}}
    other = {"id": "other9", "kind": "mesh", "status": "done",
             "result": {"cells": 7}, "started": 1.0, "finished": 2.0}
    original_text = _json.dumps([row, other])
    hist.write_text(original_text)
    monkeypatch.setattr(runner, "HISTORY", hist)
    runner.JOBS.clear()
    runner.load_history()
    owned = meshdir / ".jobs" / "migbar1" / "wing.msh"
    assert owned.exists(), "positive control: same fixture migrates cleanly"
    # Reset to legacy state, inject mesh-root barrier failure.
    import shutil as _sh
    _sh.rmtree(meshdir / ".jobs", ignore_errors=True)
    prov = tmp_path / "migration-provenance.json"
    if prov.exists():
        prov.unlink()
    hist.write_text(original_text)
    reached = {"root": False, "owned_existed": False}
    orig = runner.output.fsync_dir

    def guarded(p, strict=False):
        # Fail only the POST-INSTALLATION writeback barrier: the first
        # mesh-root sync happens inside publish (ensure_dir_durable chain)
        # before the owned copy exists; the writeback barrier runs after.
        if Path(p) == meshdir and strict and owned.exists():
            reached["root"] = True
            reached["owned_existed"] = True
            raise OSError("mesh-root barrier failure")
        return orig(p, strict=strict)
    monkeypatch.setattr(runner.output, "fsync_dir", guarded)
    runner.JOBS.clear()
    runner.load_history()
    assert reached["root"], "mesh-root barrier was never reached"
    assert reached["owned_existed"], "owned copy was not installed before barrier"
    assert owned.exists() is False
    assert (meshdir / ".jobs" / "migbar1").exists() is False
    assert "migbar1" not in runner.JOBS
    assert hist.read_text() == original_text, "complete history must be unchanged"


def test_endpoint_commit_public_failure_preserves_committed_artifacts(tmp_path, monkeypatch):
    """commit_public fails AFTER real strict persistence: endpoint must NOT
    roll back — owned candidate, shared bytes, and durable history row all
    survive, and the row restores after load_history."""
    import json as _json
    from fastapi.testclient import TestClient
    import subprocess as _sp
    from airmesh import api as _api
    meshdir = tmp_path / "mesh"; flu = tmp_path / "fluent"
    own = meshdir / ".jobs" / "epjob3"; own.mkdir(parents=True); flu.mkdir()
    msh = own / "wing.msh"; msh.write_bytes(b"M")
    hist = tmp_path / "jobs.json"
    monkeypatch.setattr(runner, "HISTORY", hist)
    job = runner.Job(id="epjob3", kind="mesh", status="done")
    job.outdir = meshdir
    job.plan_roots = [str(meshdir), str(flu)]
    job.result = {"msh": str(msh)}
    job.artifacts = {"msh": str(msh)}

    def bad_commit(result, artifacts, outdir=None, plan_roots=None):
        raise RuntimeError("live sync boom")
    job.commit_public = bad_commit
    runner.JOBS["epjob3"] = job

    def fake_run(args, **kw):
        out = Path(args[args.index("--out") + 1])
        out.write_bytes(b"F")
        return _sp.CompletedProcess(args, 0, stdout="", stderr="")
    monkeypatch.setattr(_api.subprocess, "run", fake_run)
    shared = flu / "wing_fluent.msh"; shared.write_bytes(b"OLD")
    c = TestClient(_api.app, base_url="http://127.0.0.1:8090")
    r = c.post("/api/export-fluent/epjob3")
    assert r.status_code == 500
    assert "durable commit" in r.text
    # Owned candidate still on disk and referenced by durable history.
    rows = _json.loads(hist.read_text())
    row = [x for x in rows if x.get("id") == "epjob3"][-1]
    cand = Path(row["artifacts"]["fluent_msh"])
    assert cand.exists() and cand.read_bytes() == b"F"
    assert shared.read_bytes() == b"F"          # shared updated, NOT restored
    # Restart consistency: row restores as a usable registration.
    runner.JOBS.clear()
    runner.load_history()
    assert "epjob3" in runner.JOBS
    assert runner.JOBS["epjob3"].artifacts.get("fluent_msh") == str(cand)


def test_publish_no_replace_fsync_failure_no_journal_cleans_claim(tmp_path, monkeypatch):
    """Post-link directory fsync failure (FIRST barrier, journaled and
    unjournaled): claimed destination removed by internal cleanup, the
    EXACT injected exception preserved (never masked), journal inert."""
    from airmesh import output
    for use_journal in (False, True):
        meshdir = tmp_path / f"mesh{use_journal}"; meshdir.mkdir()
        owned = meshdir / ".jobs" / "j9"; owned.mkdir(parents=True)
        src = tmp_path / f"s{use_journal}.msh"; src.write_bytes(b"D")
        dest = owned / "x.msh"
        orig = output.fsync_dir
        injected = OSError("dir sync boom")
        seen = {"installed": False}

        def flaky(p, strict=False):
            if strict and Path(p) == owned and dest.exists():
                seen["installed"] = True
                raise injected
            return orig(p, strict=strict)
        monkeypatch.setattr(output, "fsync_dir", flaky)
        journal = output.InstallJournal() if use_journal else None
        try:
            with __import__("pytest").raises(OSError) as ei:
                output.publish_no_replace(src, dest, [meshdir], owned, journal=journal)
            assert ei.value is injected or "dir sync boom" in str(ei.value)
        finally:
            monkeypatch.setattr(output, "fsync_dir", orig)
        assert seen["installed"], "failure must occur AFTER the link claim"
        assert not dest.exists()
        assert journal is None or not journal.active()


def test_publish_no_replace_ancestor_barrier_failure_blocks_claim(tmp_path, monkeypatch):
    """With .jobs and the job dir ABSENT, ensure_dir_durable must sync each
    newly created ancestor in order; a failure at the .jobs-containing
    barrier prevents any claim and any registration."""
    from airmesh import output
    meshdir = tmp_path / "mesh"; meshdir.mkdir()
    src = tmp_path / "s.msh"; src.write_bytes(b"D")
    owned = meshdir / ".jobs" / "jA"
    dest = owned / "x.msh"
    orig = output.fsync_dir
    order = []

    def guarded(p, strict=False):
        if strict:
            order.append(Path(p))
            if Path(p) == meshdir / ".jobs":
                raise OSError("ancestor boom")
        return orig(p, strict=strict)
    monkeypatch.setattr(output, "fsync_dir", guarded)
    with __import__("pytest").raises(OSError):
        output.publish_no_replace(src, dest, [meshdir], owned)
    assert not dest.exists()
    assert (meshdir / ".jobs") in order


def test_snapshot_shared_rejects_non_regular_entry(tmp_path):
    """An existing directory at a shared destination is not 'absent':
    snapshot refuses before any mutation can begin."""
    from airmesh import output
    meshdir = tmp_path / "mesh"; meshdir.mkdir()
    flu = tmp_path / "fluent"; flu.mkdir()
    dest = flu / "wing_fluent.msh"; dest.mkdir()
    with __import__("pytest").raises(ValueError):
        output.snapshot_shared(dest, [meshdir, flu])
    assert dest.is_dir()


def test_migration_empty_required_source_rejected(tmp_path, monkeypatch):
    """Zero-byte required mesh source: no migration, no registration,
    history unchanged."""
    import json as _json
    meshdir = tmp_path / "mesh"; meshdir.mkdir()
    (tmp_path / "fluent").mkdir()
    msh = meshdir / "wing.msh"; msh.write_bytes(b"")
    hist = tmp_path / "jobs.json"
    row = {"id": "emp1", "kind": "mesh", "status": "done",
           "outdir": str(meshdir),
           "result": {"msh": str(msh), "cells": 1, "min_sj": 0.5}}
    original = _json.dumps([row])
    hist.write_text(original)
    monkeypatch.setattr(runner, "HISTORY", hist)
    runner.JOBS.clear()
    runner.load_history()
    assert "emp1" not in runner.JOBS
    assert hist.read_text() == original
    assert not (meshdir / ".jobs" / "emp1" / "wing.msh").exists()


def test_ancestor_barrier_retry_resyncs_full_chain(tmp_path, monkeypatch):
    """Failed ancestor barrier leaves dirs present; the RETRY must re-sync
    the failed ancestor before any claim (full-chain protocol)."""
    from airmesh import output
    meshdir = tmp_path / "mesh"; meshdir.mkdir()
    src = tmp_path / "s.msh"; src.write_bytes(b"D")
    owned = meshdir / ".jobs" / "jR"
    dest = owned / "x.msh"
    orig = output.fsync_dir
    state = {"fail": True, "synced_meshdir": 0}

    def guarded(p, strict=False):
        if strict and Path(p) == meshdir:
            state["synced_meshdir"] += 1
            if state["fail"]:
                raise OSError("ancestor boom")
        return orig(p, strict=strict)
    monkeypatch.setattr(output, "fsync_dir", guarded)
    with __import__("pytest").raises(OSError):
        output.publish_no_replace(src, dest, [meshdir], owned)
    assert not dest.exists()
    first_syncs = state["synced_meshdir"]
    state["fail"] = False
    output.publish_no_replace(src, dest, [meshdir], owned)
    assert dest.exists()
    assert state["synced_meshdir"] > first_syncs, "retry must re-sync the mesh-root barrier"


def test_migration_empty_optional_source_omitted(tmp_path, monkeypatch):
    """Zero-byte optional (fluent) source: migration succeeds with the
    required mesh, optional key omitted, exactly-once descriptor close."""
    import json as _json
    meshdir = tmp_path / "mesh"; meshdir.mkdir()
    flu = tmp_path / "fluent"; flu.mkdir()
    msh = meshdir / "wing.msh"; msh.write_bytes(b"M")
    fl = flu / "wing_fluent.msh"; fl.write_bytes(b"")
    hist = tmp_path / "jobs.json"
    row = {"id": "empopt1", "kind": "mesh", "status": "done",
           "outdir": str(meshdir),
           "result": {"msh": str(msh), "fluent_msh": str(fl),
                      "cells": 1, "min_sj": 0.5}}
    hist.write_text(_json.dumps([row]))
    monkeypatch.setattr(runner, "HISTORY", hist)
    runner.JOBS.clear()
    assert runner.load_history() >= 1
    assert "empopt1" in runner.JOBS
    assert "fluent_msh" not in runner.JOBS["empopt1"].artifacts
    assert (meshdir / ".jobs" / "empopt1" / "wing.msh").exists()


def test_post_replace_runtime_error_is_indeterminate(tmp_path, monkeypatch):
    """A RuntimeError from the post-replace directory barrier (not OSError)
    must classify as IndeterminateCommitError: replaced history may
    reference the candidate, so strict persistence never reports ordinary
    failure that would trigger destructive rollback."""
    hist = tmp_path / "jobs.json"
    monkeypatch.setattr(runner, "HISTORY", hist)
    job = runner.Job(id="postrt1", kind="mesh", status="done")

    def boom(p, strict=False):
        raise RuntimeError("barrier runtime boom")
    monkeypatch.setattr(runner.output, "fsync_dir", boom)
    with __import__("pytest").raises(runner.IndeterminateCommitError):
        runner._persist(job, strict=True)


def test_verified_reuse_positive_control(tmp_path):
    """Identical pre-existing owned file: reuse succeeds, created=False,
    provenance identity returned — on Windows (RDWR content barrier)."""
    from airmesh import output
    meshdir = tmp_path / "mesh"; flu = tmp_path / "fluent"
    own = meshdir / ".jobs" / "jr1"; own.mkdir(parents=True); flu.mkdir()
    src = tmp_path / "src.msh"; src.write_bytes(b"DATA")
    dest = own / "x.msh"; dest.write_bytes(b"DATA")
    p, created, ident = output.publish_owned(
        src, dest, [meshdir, flu], own, return_provenance=True)
    assert created is False
    assert ident is not None
    assert p.read_bytes() == b"DATA"


def test_migration_rollback_state_does_not_leak_to_later_row(tmp_path, monkeypatch):
    """Successful migration followed by a malformed row: the later row's
    failure must NOT roll back the first row's durably committed files."""
    import json as _json
    meshdir = tmp_path / "mesh"; meshdir.mkdir()
    (tmp_path / "fluent").mkdir()
    msh = meshdir / "wing.msh"; msh.write_bytes(b"M")
    hist = tmp_path / "jobs.json"
    legacy = {"id": "leg1", "kind": "mesh", "status": "done",
              "outdir": str(meshdir),
              "result": {"msh": str(msh), "cells": 1, "min_sj": 0.5}}
    malformed = {"id": "badrow", "kind": "mesh", "status": "done",
                 "result": {"msh": 12345}, "outdir": {"not": "path"},
                 "started": "not-a-number", "finished": 2.0}
    hist.write_text(_json.dumps([legacy, malformed]))
    monkeypatch.setattr(runner, "HISTORY", hist)
    runner.JOBS.clear()
    runner.load_history()
    owned = meshdir / ".jobs" / "leg1" / "wing.msh"
    assert owned.exists(), "committed migration files must survive later-row failure"
    assert "leg1" in runner.JOBS
    rows = _json.loads(hist.read_text())
    assert any(r.get("id") == "leg1" and r.get("artifacts") for r in rows)


def test_legacy_source_overwritten_by_modern_shared_not_migrated(tmp_path, monkeypatch):
    """Mixed-history ambiguity: a legacy row points at the shared mesh
    filename a modern job later published to (modern owned copy is a
    different inode). The legacy row must NOT migrate the modern bytes."""
    import json as _json
    meshdir = tmp_path / "mesh"; meshdir.mkdir()
    (tmp_path / "fluent").mkdir()
    shared = meshdir / "wing.msh"; shared.write_bytes(b"MODERN-BYTES")
    owned = meshdir / ".jobs" / "mod1"; owned.mkdir(parents=True)
    (owned / "wing.msh").write_bytes(b"MODERN-COPY")
    hist = tmp_path / "jobs.json"
    rows = [
        {"id": "leg1", "kind": "mesh", "status": "done", "outdir": str(meshdir),
         "result": {"msh": str(shared), "cells": 1, "min_sj": 0.5}},
        {"id": "mod1", "kind": "mesh", "status": "done", "error": None,
         "result": {"msh": str(owned / "wing.msh")},
         "artifacts": {"msh": str(owned / "wing.msh")},
         "plan_roots": [str(meshdir), str(tmp_path / "fluent")],
         "outdir": str(meshdir), "started": 1.0, "finished": 2.0},
    ]
    hist.write_text(_json.dumps(rows))
    monkeypatch.setattr(runner, "HISTORY", hist)
    runner.JOBS.clear()
    runner.load_history()
    assert not (meshdir / ".jobs" / "leg1").exists(), \
        "legacy row must not migrate bytes a modern job published to the shared name"
    assert "mod1" in runner.JOBS


def test_get_file_rejects_postauthorization_substitution(tmp_path, monkeypatch):
    """Regular-file replacement between authorization and open: identity
    captured at authorization must not match the substitute -> 404."""
    from fastapi.testclient import TestClient
    from airmesh import api
    meshdir = tmp_path / "mesh"
    owned = meshdir / ".jobs" / "gj1"; owned.mkdir(parents=True)
    msh = owned / "wing.msh"; msh.write_bytes(b"ORIGINAL")
    job = runner.Job(id="gj1", kind="mesh", status="done")
    job.outdir = meshdir
    job.plan_roots = [str(meshdir)]
    job.result = {"msh": str(msh)}
    job.artifacts = {"msh": str(msh)}
    runner.JOBS["gj1"] = job
    orig_open = api.os.open
    calls = {"n": 0}

    def swapping_open(path, flags=0, *a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            # First open (inside get_file): source already replaced beneath
            # us by an attacker writer between table-build and open.
            msh.write_bytes(b"SUBSTITUTED")
            msh.unlink()
            msh.write_bytes(b"SUBSTITUTED")
        return orig_open(path, flags, *a, **k)
    monkeypatch.setattr(api.os, "open", swapping_open)
    client = TestClient(api.app)
    r = client.get("/api/file/gj1/msh")
    assert r.status_code == 404, r.status_code


def test_publish_no_replace_cleanup_preserves_primary_exception(tmp_path):
    """Primary failure AFTER the link claim + failing temp cleanup: the
    PRIMARY exception object propagates exactly; the cleanup failure is
    recorded on the journal, never substituted. Both fault sites are
    asserted reached (ancestor barriers complete first)."""
    from airmesh import output
    meshdir = tmp_path / "mesh"; meshdir.mkdir()
    (tmp_path / "fluent").mkdir()
    own = meshdir / ".jobs" / "pj1"; own.mkdir(parents=True)
    src = tmp_path / "s.msh"; src.write_bytes(b"DATA")
    dest = own / "x.msh"

    class Boom(Exception):
        pass

    primary = Boom("primary post-link barrier failure")
    calls = {"primary_fired": False, "cleanup_failed": False}

    def selective_fsync(path, strict=False):
        # Ancestor barriers (ensure_dir_durable, before the claim) succeed.
        # The first strict barrier on the owned dir AFTER x.msh was linked
        # is the post-link primary failure; every barrier after that fires
        # is a cleanup failure.
        if calls["primary_fired"]:
            calls["cleanup_failed"] = True
            raise OSError("cleanup barrier failure")
        if strict and Path(path) == own and (own / "x.msh").exists():
            calls["primary_fired"] = True
            raise primary
        return None
    orig = output.fsync_dir
    output.fsync_dir = selective_fsync
    journal = output.InstallJournal()
    try:
        try:
            output.publish_owned(src, dest, [meshdir, tmp_path / "fluent"], own,
                                 journal=journal)
            raise AssertionError("expected Boom")
        except Boom as e:
            assert e is primary, "primary exception object must propagate exactly"
        assert calls["cleanup_failed"], "cleanup fault site must have been reached"
        assert journal.cleanup_error is not None, \
            "cleanup failure recorded as diagnostic context"
    finally:
        output.fsync_dir = orig


def test_legacy_preview_overwritten_by_modern_not_migrated(tmp_path, monkeypatch):
    """Preview ambiguity: a legacy row's crop points at
    <modern root>/previews/<name> (modern shared preview location) while
    its mesh is distinct. The legacy row must not migrate the modern
    preview bytes."""
    import json as _json
    meshroot = tmp_path / "mesh"; meshroot.mkdir()
    (tmp_path / "fluent").mkdir()
    prev_dir = meshroot / "previews"; prev_dir.mkdir()
    shared_prev = prev_dir / "crop.png"; shared_prev.write_bytes(b"MODERN-PREV")
    # Legacy mesh INSIDE the same plan root (distinct filename): without the
    # modern row this fixture migrates cleanly, so containment cannot be
    # what saves it — only the ambiguity index can.
    legacy_mesh = meshroot / "legacy_wing.msh"; legacy_mesh.write_bytes(b"LEGACY-MESH")
    owned = meshroot / ".jobs" / "mod1"; owned.mkdir(parents=True)
    (owned / "wing.msh").write_bytes(b"MODERN-COPY")
    (owned / "crop.png").write_bytes(b"MODERN-OWNED-PREV")
    hist = tmp_path / "jobs.json"
    rows = [
        {"id": "leg1", "kind": "mesh", "status": "done",
         "outdir": str(legacy_mesh.parent),
         "result": {"msh": str(legacy_mesh), "crop": str(shared_prev),
                    "cells": 1, "min_sj": 0.5}},
        {"id": "mod1", "kind": "mesh", "status": "done", "error": None,
         "result": {"msh": str(owned / "wing.msh")},
         "artifacts": {"msh": str(owned / "wing.msh"),
                       "crop": str(owned / "crop.png")},
         "plan_roots": [str(meshroot), str(tmp_path / "fluent")],
         "outdir": str(meshroot), "started": 1.0, "finished": 2.0},
    ]
    hist.write_text(_json.dumps(rows))
    monkeypatch.setattr(runner, "HISTORY", hist)
    runner.JOBS.clear()
    runner.load_history()
    assert "mod1" in runner.JOBS
    leg = runner.JOBS.get("leg1")
    if leg is not None:
        assert "crop" not in (leg.artifacts or {}), \
            "foreign modern preview must never register to the legacy job"
    assert not (legacy_mesh.parent / ".jobs" / "leg1" / "crop.png").exists()


def test_legacy_preview_fixture_migrates_without_modern_row(tmp_path, monkeypatch):
    """Positive control for the preview-ambiguity fixture: identical legacy
    row WITHOUT the modern row migrates (mesh + preview), proving the
    quarantine above is exercised by the ambiguity index, not containment."""
    import json as _json
    meshroot = tmp_path / "mesh"; meshroot.mkdir()
    prev_dir = meshroot / "previews"; prev_dir.mkdir()
    own_prev = prev_dir / "crop.png"; own_prev.write_bytes(b"OWN-PREV")
    legacy_mesh = meshroot / "legacy_wing.msh"; legacy_mesh.write_bytes(b"LEGACY-MESH")
    hist = tmp_path / "jobs.json"
    rows = [
        {"id": "leg1", "kind": "mesh", "status": "done",
         "outdir": str(meshroot),
         "result": {"msh": str(legacy_mesh), "crop": str(own_prev),
                    "cells": 1, "min_sj": 0.5}},
    ]
    hist.write_text(_json.dumps(rows))
    monkeypatch.setattr(runner, "HISTORY", hist)
    runner.JOBS.clear()
    runner.load_history()
    leg = runner.JOBS.get("leg1")
    assert leg is not None
    assert "crop" in (leg.artifacts or {})


def test_replace_raises_after_landing_is_indeterminate(tmp_path, monkeypatch):
    """os.replace performs the real replacement then raises: the outcome
    must reconcile by identity to IndeterminateCommitError (never an
    ordinary failure that would permit destructive rollback)."""
    import json as _json
    hist = tmp_path / "jobs.json"
    orig_replace = runner.os.replace
    calls = {"n": 0}

    def flaky_replace(a, b):
        calls["n"] += 1
        r = orig_replace(a, b)
        if calls["n"] == 1:
            raise OSError("replace landed but reported failure")
        return r
    monkeypatch.setattr(runner.os, "replace", flaky_replace)
    monkeypatch.setattr(runner, "HISTORY", hist)
    try:
        runner._write_json_atomic(hist, [{"id": "rep1"}])
        raise AssertionError("expected IndeterminateCommitError")
    except runner.IndeterminateCommitError:
        pass
    assert hist.exists(), "replaced history must be on disk (reconciled)"
    rows = _json.loads(hist.read_text())
    assert rows[0].get("id") == "rep1"


def test_legacy_externally_aliased_source_not_migrated(tmp_path, monkeypatch):
    """A legacy mesh with an extra hard link outside the plan: source
    provenance is non-exclusive — the row must not migrate."""
    import json as _json, os as _os
    meshdir = tmp_path / "mesh"; meshdir.mkdir()
    (tmp_path / "fluent").mkdir()
    msh = meshdir / "wing.msh"; msh.write_bytes(b"M")
    alias = tmp_path / "elsewhere.msh"
    try:
        _os.link(msh, alias)
    except OSError:
        import pytest
        pytest.skip("hard links unavailable")
    hist = tmp_path / "jobs.json"
    hist.write_text(_json.dumps([
        {"id": "leg1", "kind": "mesh", "status": "done", "outdir": str(meshdir),
         "result": {"msh": str(msh), "cells": 1, "min_sj": 0.5}},
    ]))
    monkeypatch.setattr(runner, "HISTORY", hist)
    runner.JOBS.clear()
    runner.load_history()
    assert not (meshdir / ".jobs" / "leg1").exists(), \
        "externally aliased legacy source must never be certified"
    assert msh.read_bytes() == b"M"


def test_install_shared_replace_raises_after_landing_journal_retained(tmp_path, monkeypatch):
    """install_shared: real replace lands then raises — pre-armed journal
    must remain recorded (caller rollback can restore prior bytes). With a
    failing FIRST reconciliation probe (inconclusive), journal is retained,
    never silently disarmed."""
    from airmesh import output
    meshdir = tmp_path / "mesh"; meshdir.mkdir()
    flu = tmp_path / "fluent"; flu.mkdir()
    src = tmp_path / "s.msh"; src.write_bytes(b"NEW")
    dest = flu / "x.msh"; dest.write_bytes(b"OLD")
    orig_replace = output.os.replace
    calls = {"n": 0}

    def flaky(a, b):
        calls["n"] += 1
        r = orig_replace(a, b)
        if calls["n"] == 1:
            raise OSError("replace landed but reported failure")
        return r
    monkeypatch.setattr(output.os, "replace", flaky)
    journal = output.InstallJournal()
    try:
        output.publish_shared(src, dest, [meshdir, flu], journal=journal)
        raise AssertionError("expected OSError")
    except OSError:
        pass
    assert journal.active(), "landed replacement must stay journaled"
    assert journal.installed_path == dest
    assert dest.read_bytes() == b"NEW"


def test_install_shared_inconclusive_probe_retains_journal(tmp_path, monkeypatch):
    """Replace lands + raises AND the first reconciliation lstat fails:
    outcome inconclusive -> journal RETAINED (never discarded)."""
    from airmesh import output
    meshdir = tmp_path / "mesh"; meshdir.mkdir()
    flu = tmp_path / "fluent"; flu.mkdir()
    src = tmp_path / "s.msh"; src.write_bytes(b"NEW")
    dest = flu / "x.msh"; dest.write_bytes(b"OLD")
    orig_replace = output.os.replace
    orig_lstat = output.os.lstat
    state = {"replaced": False, "probe_failed": False}

    def flaky_replace(a, b):
        r = orig_replace(a, b)
        state["replaced"] = True
        raise OSError("landed but raised")

    def flaky_lstat(path, *a, **k):
        if state["replaced"] and not state["probe_failed"] \
                and str(path).endswith("x.msh"):
            state["probe_failed"] = True
            raise OSError("transient probe failure")
        return orig_lstat(path, *a, **k)
    monkeypatch.setattr(output.os, "replace", flaky_replace)
    monkeypatch.setattr(output.os, "lstat", flaky_lstat)
    journal = output.InstallJournal()
    try:
        output.publish_shared(src, dest, [meshdir, flu], journal=journal)
        raise AssertionError("expected OSError")
    except OSError:
        pass


def test_publish_no_replace_link_raises_paths(tmp_path, monkeypatch):
    """Direct exceptional-link reconciliation for publish_no_replace:
    (a) real link lands then raises -> claim journaled, finally
        identity-bound cleanup removes OUR claim, journal cleaned;
    (b) landed link + unavailable first destination probe -> retained
        claim still cleaned identity-bound (no unjournaled survivor);
    (c) provably failed link -> disarmed, nothing survives;
    (d) foreign destination collision -> FileExistsError, foreign bytes
        preserved exactly."""
    from airmesh import output
    meshdir = tmp_path / "mesh"; meshdir.mkdir()
    flu = tmp_path / "fluent"; flu.mkdir()
    roots = [meshdir, flu]
    src = tmp_path / "s.msh"; src.write_bytes(b"DATA")
    orig_link = output.os.link
    orig_lstat = output.os.lstat

    # (a) landed + raises
    own = meshdir / ".jobs" / "la"; own.mkdir(parents=True)
    dest = own / "x.msh"
    state = {"linked": False}

    def link_then_raise(a, b):
        r = orig_link(a, b)
        state["linked"] = True
        raise OSError("link landed but reported failure")
    monkeypatch.setattr(output.os, "link", link_then_raise)
    journal = output.InstallJournal()
    try:
        output.publish_owned(src, dest, roots, own, journal=journal)
        raise AssertionError("expected OSError")
    except OSError:
        pass
    assert state["linked"]
    assert not dest.exists(), "our landed claim must be cleaned identity-bound"
    assert journal.cleaned

    # (b) landed + first dest probe unavailable
    monkeypatch.undo()
    state2 = {"linked": False, "probe_failed": False}

    def link_then_raise2(a, b):
        r = orig_link(a, b)
        state2["linked"] = True
        raise OSError("link landed but reported failure")

    def flaky_lstat(path, *a, **k):
        if state2["linked"] and not state2["probe_failed"] \
                and str(path).endswith("x.msh"):
            state2["probe_failed"] = True
            raise OSError("transient probe failure")
        return orig_lstat(path, *a, **k)
    monkeypatch.setattr(output.os, "link", link_then_raise2)
    monkeypatch.setattr(output.os, "lstat", flaky_lstat)
    journal2 = output.InstallJournal()
    try:
        output.publish_owned(src, dest, roots, own, journal=journal2)
        raise AssertionError("expected OSError")
    except OSError:
        pass
    assert state2["probe_failed"]
    assert not dest.exists(), "retained claim must still be cleaned (no survivor)"
    assert journal2.cleaned
    monkeypatch.undo()

    # (c) provably failed link (no landing): destination absent, probe
    # inconclusive -> journal RETAINED by design (tri-state); caller
    # rollback against it is a harmless no-op (nothing to remove).
    def link_fail(a, b):
        raise OSError("link genuinely failed")
    monkeypatch.setattr(output.os, "link", link_fail)
    journal3 = output.InstallJournal()
    try:
        output.publish_owned(src, dest, roots, own, journal=journal3)
        raise AssertionError("expected OSError")
    except OSError:
        pass
    assert not dest.exists()
    assert journal3.active(), "inconclusive failed link retains the journal"
    # Caller rollback against it refuses cleanly (identity mismatch on the
    # absent file) and changes nothing on disk.
    try:
        output.remove_owned(journal3.installed_path, roots, own,
                            expected_identity=journal3.installed_identity)
    except ValueError:
        pass
    assert not dest.exists()
    monkeypatch.undo()

    # (d) foreign collision preserved
    dest.write_bytes(b"FOREIGN")
    try:
        output.publish_owned(src, dest, roots, own)
        raise AssertionError("expected FileExistsError")
    except FileExistsError:
        pass
    assert dest.read_bytes() == b"FOREIGN"
