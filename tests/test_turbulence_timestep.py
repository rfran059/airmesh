"""Inlet turbulence inputs and the reference time-step readout.

Boundary presets do not alter turbulence; the Wing position switch sends
flow.turbulence_intensity_pct / flow.turbulent_viscosity_ratio and the journal
writes them. The time-step reference is computed from placed stack length and
freestream speed by /api/sizing and never reaches the journal.
"""
import pytest
from fastapi.testclient import TestClient

from airmesh import api, fluent_journal, runner, sizing


def test_payload_validation_accepts_and_rejects_turbulence():
    api._validate_payload_blocks({"flow": {"turbulence_intensity_pct": 4,
                                           "turbulent_viscosity_ratio": 15}})
    api._validate_payload_blocks({"flow": {}})
    with pytest.raises(ValueError, match="flow.turbulence_intensity_pct"):
        api._validate_payload_blocks({"flow": {"turbulence_intensity_pct": 0}})
    with pytest.raises(ValueError, match="flow.turbulent_viscosity_ratio"):
        api._validate_payload_blocks({"flow": {"turbulent_viscosity_ratio": 5000}})


def test_mesh_endpoint_rejects_bad_turbulence_without_a_job():
    before = set(runner.JOBS)
    client = TestClient(api.app)
    response = client.post("/api/mesh", json={"elements": [],
                                              "flow": {"turbulence_intensity_pct": -1}})
    assert response.status_code == 400
    assert "flow.turbulence_intensity_pct" in response.text
    assert "job" not in response.json()
    assert set(runner.JOBS) == before


def test_batch_endpoint_rejects_bad_turbulence_without_a_job():
    before = set(runner.JOBS)
    client = TestClient(api.app)
    response = client.post("/api/batch", json={
        "flow": {"turbulent_viscosity_ratio": 0},
        "batch": {"knob": "stack_aoa", "start": 0, "stop": 1, "step": 1},
    })
    assert response.status_code == 400
    assert "flow.turbulent_viscosity_ratio" in response.text
    assert "job" not in response.json()
    assert set(runner.JOBS) == before


def test_sizing_endpoint_reports_time_step_from_stack_length():
    client = TestClient(api.app)
    response = client.get("/api/sizing", params={
        "U": 30.0, "chord_mm": 100.0, "stack_length_mm": 150.0})
    assert response.status_code == 200
    ts = response.json()["time_step"]
    assert ts["length_mm"] == 150.0
    assert ts["convective_time_s"] == pytest.approx(0.15 / 30.0)
    assert ts["suggested_dt_s"] == pytest.approx(0.15 / 30.0 / 100)
    assert ts["flush_time_s"] == pytest.approx(10 * 0.15 / 30.0)

    # Without a placed stack the readout falls back to the main chord.
    fallback = client.get("/api/sizing", params={"U": 30.0, "chord_mm": 100.0}).json()["time_step"]
    assert fallback["length_mm"] == 100.0
    assert fallback["suggested_dt_s"] == pytest.approx(0.1 / 30.0 / 100)

    bad = client.get("/api/sizing", params={"U": 30.0, "stack_length_mm": 0})
    assert bad.status_code == 400
    assert "stack length" in bad.text


def test_turbulence_preset_values_are_valid_journal_inputs():
    # The UI presets: front wing clean air, rear wing wake air.
    for intensity, ratio in ((1, 10), (4, 15), (0.5, 5)):
        assert fluent_journal.parse_turbulence({
            "turbulence_intensity_pct": intensity,
            "turbulent_viscosity_ratio": ratio,
        }) == (float(intensity), float(ratio))
    reference = sizing.time_step_reference(30.0, 150.0)
    assert reference["suggested_dt_s"] == pytest.approx(reference["convective_time_s"] / 100)
