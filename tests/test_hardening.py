"""H1 hardening: private staging, publish-after-accept, artifact registry, strict reports.

These tests never run gmsh: the script runner and the report renderer are faked, so
what is exercised is exactly the runner's staging / acceptance / publishing policy.
"""

from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from airmesh import mesher, output, runner

GOOD_GATES = [{"name": "mesh has cells", "value": 10.0, "limit": 1.0, "ok": True},
              {"name": "no inverted cells", "value": 0.0, "limit": 0.0, "ok": True}]


@pytest.fixture()
def env(tmp_path, monkeypatch):
    """Isolate job history (and therefore the staging root) inside tmp_path."""
    monkeypatch.setattr(runner, "HISTORY", tmp_path / "runs" / "jobs.json")
    monkeypatch.setattr(runner, "JOBS", {})
    return tmp_path


def _payload(outdir: Path, *, fluent: bool = False, base: str = "case") -> dict:
    return {"elements": [{"stack_aoa": 0.0}], "flow": {}, "sizing": {}, "mesh": {},
            "output": {"dir": str(outdir), "base_name": base, "fluent": fluent},
            "station": 0.3}


def _good_metrics(**over) -> dict:
    metrics = {"inverted": 0, "quads": 10, "tris": 0, "cells": 10, "nodes": 20, "zones": ["fluid"],
               "passed": True, "gates": [dict(g) for g in GOOD_GATES],
               "min_sj": 0.42, "min_sicn": 0.38, "warnings": []}
    metrics.update(over)
    return metrics


def _patch_pipeline(monkeypatch, metrics, *, ran=None, on_run=None):
    """Fake everything between the payload and a finished report; keep real policy."""
    spec = SimpleNamespace(chord_mm=200.0, n_per_surface=40, foil=None)

    def sizing_dict():
        return {"dy1_mm": 0.01, "total_mm": 0.4}

    size = SimpleNamespace(dy1_mm=0.01, y_plus=1.0, re_chord=1.2e6, as_dict=sizing_dict)
    points = [np.array([[0.0, 0.0], [200.0, 0.0], [200.0, 12.0], [0.0, 12.0]])]

    monkeypatch.setattr(runner, "build_elements", lambda payload: [spec])
    monkeypatch.setattr(runner, "resolve_sizing", lambda payload, specs: (size, [size]))
    monkeypatch.setattr(runner, "mesh_params", lambda *a, **k: mesher.MeshParams(
        topology="quad", dy1_mm=0.01, layers=8, growth=1.2, layered_core=False))
    monkeypatch.setattr(runner.placement, "place", lambda specs, **k: points)
    def fake_emit(path, **k):
        path = Path(path)
        path.write_text("# stub\n")
        return path

    monkeypatch.setattr(runner.script_emit, "emit", fake_emit)

    def fake_run(job, script, outdir, base):
        if on_run is not None:
            on_run(Path(script), Path(outdir), base)
        msh = Path(outdir) / f"{base}.msh"
        msh.write_text("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n", encoding="utf-8")
        if ran is not None:
            ran.append(Path(script))
        return msh, dict(metrics)

    def fake_finish(job, msh, outdir, base, doc, metrics):
        prev = Path(outdir) / "previews"
        prev.mkdir(exist_ok=True)
        crop, over = prev / f"{base}_crop.png", prev / f"{base}_overview.png"
        crop.write_bytes(b"crop")
        over.write_bytes(b"over")
        gates = metrics.get("gates") or []
        return {"msh": str(msh), "fluent_msh": None, "crop": str(crop), "overview": str(over),
                "_meta": doc["_meta"], "zones": metrics.get("zones") or [],
                "nodes": metrics.get("nodes", 0), "quads": metrics.get("quads", 0),
                "cells": metrics.get("cells"),
                "triangles": metrics.get("tris", 0),
                "min_sj": metrics.get("min_sj"), "min_sicn": metrics.get("min_sicn"),
                "inverted": metrics.get("inverted"), "passed": metrics.get("passed"),
                "gates": gates,
                "failed_gates": [g["name"] for g in gates if not runner._gate_ok(g)],
                "warnings": [], "preview_ok": True, "size_mb": 0.01}

    monkeypatch.setattr(runner, "_run_script", fake_run)
    monkeypatch.setattr(runner, "_finish", fake_finish)


# --------------------------------------------------------------------- staging

def test_scripts_run_in_a_private_stage_not_the_output_dir(env, monkeypatch):
    out = env / "output"
    seen = {}

    def on_run(script, stage, base):
        seen["script"] = script
        seen["stage"] = stage
        assert stage != out.resolve(), "case script must not run in the caller's output dir"
        assert not any(out.glob("*.msh")), "the .msh must not exist in outdir mid-run"
        (out / "previews").mkdir(parents=True, exist_ok=True)
        (out / "previews" / "someone_else_crop.png").write_bytes(b"theirs")

    _patch_pipeline(monkeypatch, _good_metrics(), on_run=on_run)
    job = runner.Job(id="stage1", kind="mesh")
    runner.run_job(job, _payload(out))

    assert job.status == "done", job.error
    assert seen["script"].parent == seen["stage"]
    assert not seen["stage"].exists(), "the private stage must be deleted after the run"
    published = out.resolve() / "case.msh"
    assert published.is_file()
    assert job.outdir == out.resolve()
    # registry points at the job-owned immutable copy; the shared plan name
    # is published alongside it for the file browser
    owned = out.resolve() / ".jobs" / "stage1" / "case.msh"
    assert job.artifacts["msh"] == str(owned)
    assert owned.is_file() and owned.read_bytes() == published.read_bytes()
    assert Path(job.artifacts["crop"]).is_file()
    assert Path(job.artifacts["overview"]).is_file()
    # publishing never glob-deletes the previews folder
    assert (out / "previews" / "someone_else_crop.png").is_file()
    assert json.loads((env / "runs" / "jobs.json").read_text())[-1]["artifacts"]["msh"] \
        == str(owned)


def test_same_base_concurrent_jobs_never_share_script_or_msh_paths(env, monkeypatch):
    barrier = threading.Barrier(2, timeout=10)
    paths: list[Path] = []
    lock = threading.Lock()

    def on_run(script, stage, base):
        with lock:
            paths.append(script)
        barrier.wait()          # both jobs are inside their run at the same time

    _patch_pipeline(monkeypatch, _good_metrics(), on_run=on_run)
    jobs = [runner.Job(id=f"conc{i}", kind="mesh") for i in range(2)]
    threads = [threading.Thread(target=runner.run_job,
                                args=(j, _payload(env / f"out{i}"))) for i, j in enumerate(jobs)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)

    assert [j.status for j in jobs] == ["done", "done"], [j.error for j in jobs]
    assert len(paths) == 2
    assert paths[0] != paths[1]
    assert paths[0].parent != paths[1].parent
    assert paths[0].name == paths[1].name == "case.py"     # same base, different folder


def test_a_rejected_run_publishes_nothing(env, monkeypatch):
    out = env / "output"
    _patch_pipeline(monkeypatch, _good_metrics(passed=False))
    job = runner.Job(id="reject1", kind="mesh")
    runner.run_job(job, _payload(out))

    assert job.status == "error"
    assert not (out / "case.msh").exists(), "a rejected mesh must not reach the output dir"
    assert job.artifacts == {}
    assert job.outdir is None


def test_a_retry_runs_in_a_fresh_attempt_folder(env, monkeypatch):
    out = env / "output"
    _patch_pipeline(monkeypatch, _good_metrics())
    attempts = [_good_metrics(inverted=2, passed=False), _good_metrics()]
    scripts: list[Path] = []

    def per_attempt(job, script, outdir, base):
        scripts.append(Path(script))
        msh = Path(outdir) / f"{base}.msh"
        msh.write_text("mesh", encoding="utf-8")
        return msh, dict(attempts[len(scripts) - 1])

    monkeypatch.setattr(runner, "_run_script", per_attempt)
    job = runner.Job(id="retry1", kind="mesh")
    runner.run_job(job, _payload(out))

    assert job.status == "done", job.error
    assert len(scripts) == 2
    assert scripts[0].parent != scripts[1].parent
    assert scripts[0].name == scripts[1].name == "case.py"


# ----------------------------------------------------------- publish / fluent

def test_fluent_is_only_converted_after_acceptance(env, monkeypatch):
    out = env / "output"
    calls: list[Path] = []
    monkeypatch.setattr(runner, "_to_fluent",
                        lambda msh, dest, job=None: calls.append(msh) or dest)
    _patch_pipeline(monkeypatch, _good_metrics(passed=False, inverted=3))

    job = runner.Job(id="fluent_reject", kind="mesh")
    runner.run_job(job, _payload(out, fluent=True))

    assert job.status == "error"
    assert calls == [], "Fluent conversion must not run for a rejected mesh"
    assert not (out / "case_fluent.msh").exists()


def test_fluent_failure_is_distinct_and_returns_no_stale_file(env, monkeypatch):
    out = env / "output"
    out.mkdir(parents=True)
    stale = out / "case_fluent.msh"
    stale.write_text("OLD CONVERSION", encoding="utf-8")
    monkeypatch.setattr(runner, "_to_fluent", lambda msh, dest, job=None: None)
    _patch_pipeline(monkeypatch, _good_metrics())

    job = runner.Job(id="fluent_fail", kind="mesh")
    runner.run_job(job, _payload(out, fluent=True))

    assert job.status == "error"
    assert "fluent" in (job.error or "").lower()
    assert job.result["fluent_msh"] is None
    assert "fluent_msh" not in job.artifacts
    assert job.artifacts["msh"].endswith("case.msh")   # the accepted mesh is still published
    assert stale.read_text(encoding="utf-8") == "OLD CONVERSION"  # untouched, not returned


def test_fluent_success_is_recorded_as_an_artifact(env, monkeypatch):
    out = env / "output"

    def fake_convert(msh, dest, job=None, **kw):
        Path(dest).write_text("FLUENT", encoding="utf-8")
        return Path(dest)

    monkeypatch.setattr(runner, "_to_fluent", fake_convert)
    _patch_pipeline(monkeypatch, _good_metrics())

    job = runner.Job(id="fluent_ok", kind="mesh")
    runner.run_job(job, _payload(out, fluent=True))

    assert job.status == "done", job.error
    assert job.result["fluent_msh"] == job.artifacts["fluent_msh"]
    assert Path(job.artifacts["fluent_msh"]).read_text(encoding="utf-8") == "FLUENT"


# ---------------------------------------------------------------- strict report

def _valid_report(**over) -> dict:
    report = {"passed": True, "inverted": 0, "quads": 10, "triangles": 0, "cells": 10,
              "gates": [dict(g) for g in GOOD_GATES], "min_sj": 0.3, "min_sicn": 0.3}
    report.update(over)
    return report


@pytest.mark.parametrize("report", [
    _valid_report(),
    _valid_report(gates=[{"name": "g", "passed": True}]),        # `passed` key accepted
])
def test_result_valid_accepts_a_real_pass(report, tmp_path):
    msh = tmp_path / "a.msh"
    msh.write_text("mesh")
    assert runner._result_valid({**report, "msh": str(msh)}) is True
    assert runner._report_problems(report) == []


@pytest.mark.parametrize("change, needle", [
    ({"passed": "false"}, "passed"),
    ({"passed": "true"}, "passed"),
    ({"passed": 1}, "passed"),
    ({"inverted": "0"}, "inverted"),
    ({"inverted": True}, "inverted"),
    ({"inverted": None}, "inverted"),
    ({"quads": 0, "triangles": 0}, "no cells"),
    ({"quads": "10"}, "cell counts"),
    ({"gates": []}, "gates"),
    ({"gates": None}, "gates"),
    ({"gates": [{"name": "sj", "ok": "true"}]}, "gate"),
    ({"gates": [{"name": "sj", "value": 0.01, "limit": 0.2, "ok": False}]}, "sj"),
    ({"min_sj": float("nan")}, "min_sj"),
    ({"min_sicn": float("inf")}, "min_sicn"),
    ({"min_sj": "high"}, "min_sj"),
])
def test_strict_report_rejects_every_ambiguity(change, needle):
    problems = runner._report_problems(_valid_report(**change))
    assert problems, f"{change!r} was accepted"
    assert any(needle in p for p in problems), problems


def test_contradictory_passed_true_with_a_failed_gate_is_rejected():
    report = _valid_report(gates=GOOD_GATES + [
        {"name": "worst quad (sj floor)", "value": 0.01, "limit": 0.1, "ok": False}])
    problems = runner._report_problems(report)
    assert problems and "worst quad" in problems[0]


@pytest.mark.parametrize("metrics", [
    {"passed": "false"},
    {"passed": 1},
    {"inverted": "0"},
    {"min_sj": float("nan")},
    {"gates": []},
    {"gates": [{"name": "sj", "ok": False}]},
])
def test_run_job_refuses_a_report_the_strict_check_rejects(env, monkeypatch, metrics):
    out = env / "output"
    _patch_pipeline(monkeypatch, _good_metrics(**metrics))
    job = runner.Job(id="strict", kind="mesh")
    runner.run_job(job, _payload(out))

    assert job.status == "error"
    assert not (out / "case.msh").exists()


# ------------------------------------------------------------- artifact registry

def test_artifacts_are_persisted_and_restored_on_reload(env, monkeypatch):
    out = env / "output"
    _patch_pipeline(monkeypatch, _good_metrics())
    job = runner.Job(id="persisted1", kind="mesh")
    runner.run_job(job, _payload(out))
    assert job.status == "done"
    saved = dict(job.artifacts)
    assert set(saved) == {"msh", "crop", "overview"}

    runner.JOBS.clear()
    assert runner.load_history() == 1
    restored = runner.JOBS["persisted1"]
    assert restored.artifacts == saved
    assert restored.outdir == out.resolve()
    assert restored.snapshot()["artifacts"]["msh"] == saved["msh"]


# ------------------------------------------------------------------ output.publish

def test_publish_replaces_atomically_without_leftover_temp_files(tmp_path):
    src1, src2 = tmp_path / "a.tmp", tmp_path / "b.tmp"
    src1.write_text("one")
    src2.write_text("two")
    dest = tmp_path / "dest" / "case.msh"

    output.publish(src1, dest)
    assert dest.read_text() == "one"
    output.publish(src2, dest)
    assert dest.read_text() == "two"
    assert sorted(p.name for p in dest.parent.iterdir()) == ["case.msh"]


def test_publish_refuses_a_missing_artifact(tmp_path):
    with pytest.raises(FileNotFoundError):
        output.publish(tmp_path / "nope.msh", tmp_path / "dest.msh")
    assert not (tmp_path / "dest.msh").exists()


# ---------------------------------------------------------------- batch manifest

def test_batch_publishes_its_manifest_artifact(env, monkeypatch):
    out = env / "output"
    _patch_pipeline(monkeypatch, _good_metrics())
    payload = _payload(out)
    payload["batch"] = {"knob": "stack_aoa", "start": 0.0, "stop": 5.0, "step": 5.0,
                        "fluent": False}
    job = runner.Job(id="batch1", kind="batch")
    runner._run_batch(job, payload)

    assert job.status == "done", job.error
    manifest = Path(job.artifacts["manifest"])
    assert manifest.is_file() and manifest.suffix == ".csv"
    # manifest registry entry is the job-owned copy; the shared operator
    # name sits directly in the sweep mesh folder with identical bytes
    assert manifest.parent == job.outdir / ".jobs" / "batch1"
    shared = job.outdir / manifest.name
    assert shared.is_file() and shared.read_bytes() == manifest.read_bytes()
    assert len(job.result["cases"]) == 2
