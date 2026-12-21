"""Positioning modes: absolute (from the main pivot) vs relative (to the previous element)."""
import numpy as np
import pytest

from airmesh import placement, runner
from airmesh.io_airfoil import Airfoil


def foil(chord=100.0, thickness=6.0):
    """Symmetric diamond with its leading edge at the origin, TE first."""
    c = np.array([[chord, 0.0], [0.5 * chord, thickness], [0.0, 0.0],
                  [0.5 * chord, -thickness], [chord, 0.0]])
    return Airfoil(name=f"diamond{chord:g}", coords=c, chord=chord, closed_te=True,
                   te_gap=0.0, points_in=len(c))


def spec(**kw):
    base = dict(path="", chord_mm=100.0, pivot_frac=0.25, foil=foil())
    base.update(kw)
    return placement.ElementSpec(**base)


def lead(pts):
    return pts[int(np.argmin(np.linalg.norm(pts, axis=1)))]


def trail(pts):
    return 0.5 * (pts[0] + pts[-1])


def angle_deg(pts):
    d = trail(pts) - lead(pts)
    return float(np.degrees(np.arctan2(d[1], d[0])))


def test_absolute_is_unchanged_by_the_new_modes():
    pts = placement.place([spec(), spec(dx_c=0.85, dy_c=-0.05, aoa_deg=0.0)])
    assert np.allclose(lead(pts[1]), [85.0, -5.0], atol=1e-9)


def test_relative_front_to_front_puts_the_le_at_the_previous_le():
    pts = placement.place([spec(), spec(mode="relative", anchor="front", dx_c=0.35)])
    assert np.allclose(lead(pts[1]), lead(pts[0]) + [35.0, 0.0], atol=1e-9)


def test_relative_tail_to_front_puts_the_le_at_the_previous_te():
    pts = placement.place([spec(), spec(mode="relative", anchor="tail", dx_c=0.02)])
    assert np.allclose(lead(pts[1]), trail(pts[0]) + [2.0, 0.0], atol=1e-9)
    # the flap is behind the main element, not on top of it
    assert np.allclose(trail(pts[0]), [100.0, 0.0], atol=1e-9)


def test_relative_aoa_adds_to_the_previous_angle():
    pts = placement.place([spec(aoa_deg=6.0),
                           spec(mode="relative", anchor="tail", dx_c=0.02, aoa_deg=4.0)])
    assert angle_deg(pts[0]) == pytest.approx(6.0, abs=1e-9)
    assert angle_deg(pts[1]) == pytest.approx(10.0, abs=1e-9)
    # changing the main incidence carries the whole downstream stack with it
    moved = placement.place([spec(aoa_deg=9.0),
                             spec(mode="relative", anchor="tail", dx_c=0.02, aoa_deg=4.0)])
    assert angle_deg(moved[1]) == pytest.approx(13.0, abs=1e-9)


def test_absolute_aoa_ignores_the_previous_element():
    pts = placement.place([spec(aoa_deg=9.0), spec(aoa_deg=2.0, dx_c=0.8)])
    assert angle_deg(pts[1]) == pytest.approx(2.0, abs=1e-9)


def test_relative_offsets_follow_the_previous_chord_frame():
    pts = placement.place([spec(aoa_deg=90.0),
                           spec(mode="relative", anchor="front", dx_c=0.0, dy_c=0.10)])
    # a +y gap is taken along the parent's chord normal, which points to -x at 90 deg
    assert np.allclose(lead(pts[1]) - lead(pts[0]), [-10.0, 0.0], atol=1e-9)


def test_three_element_stack_chains_angles_and_anchors():
    specs = [spec(aoa_deg=5.0),
             spec(mode="relative", anchor="tail", dx_c=0.02, aoa_deg=3.0, chord_mm=30.0,
                  foil=foil(30.0, 2.0)),
             spec(mode="relative", anchor="tail", dx_c=0.02, aoa_deg=-2.0, chord_mm=20.0,
                  foil=foil(20.0, 1.5))]
    pts = placement.place(specs)
    assert [angle_deg(p) for p in pts] == pytest.approx([5.0, 8.0, 6.0], abs=1e-9)
    for parent, child in zip(pts, pts[1:]):
        gap = np.linalg.norm(lead(child) - trail(parent))
        assert gap == pytest.approx(0.02 * 100.0, abs=1e-9)


def test_bad_mode_or_anchor_is_rejected():
    with pytest.raises(ValueError, match="absolute"):
        placement.place([spec(), spec(mode="floating")])
    with pytest.raises(ValueError, match="anchor"):
        placement.place([spec(), spec(mode="relative", anchor="middle")])


def test_payload_fields_reach_the_specs():
    payload = {"elements": [
        {"path": "a.dat", "chord_mm": 100},
        {"path": "b.dat", "chord_mm": 40, "mode": "relative", "anchor": "tail"},
    ]}
    specs = runner.build_elements(payload)
    assert (specs[0].mode, specs[0].anchor) == ("absolute", "front")
    assert (specs[1].mode, specs[1].anchor) == ("relative", "tail")


def test_payload_defaults_to_te_le_spacing_after_the_first_element(tmp_path):
    a = tmp_path / "a.dat"
    b = tmp_path / "b.dat"
    loop_a = [(5 * i, 6 * (i / 10) * (1 - i / 10)) for i in range(11)] + \
             [(5 * i, -6 * (i / 10) * (1 - i / 10)) for i in range(9, 0, -1)]
    loop_b = [(4 * i, 3 * (i / 10) * (1 - i / 10)) for i in range(11)] + \
             [(4 * i, -3 * (i / 10) * (1 - i / 10)) for i in range(9, 0, -1)]
    a.write_text("\n".join(f"{x:g} {y:.6g}" for x, y in loop_a) + "\n", encoding="utf-8")
    b.write_text("\n".join(f"{x:g} {y:.6g}" for x, y in loop_b) + "\n", encoding="utf-8")
    payload = {"elements": [{"path": str(a), "chord_mm": 100},
                            {"path": str(b), "chord_mm": 40}]}
    specs = runner.build_elements(payload)
    assert specs[0].nose_cluster == pytest.approx(0.8)
    assert (specs[1].mode, specs[1].anchor) == ("relative", "tail")
    assert (specs[0].mode, specs[0].anchor) == ("absolute", "front")
    # omitted dx/dy for the flap puts its leading edge on the main trailing edge
    pts = placement.place(specs)
    assert np.allclose(lead(pts[1]), [100.0, 0.0], atol=1e-6)
