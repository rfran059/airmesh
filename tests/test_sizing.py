import math

import pytest

from airmesh import sizing


@pytest.mark.parametrize("coefficient", [-0.01, 0.0, float("nan"), float("inf")])
def test_skin_friction_override_must_be_physical(coefficient):
    with pytest.raises(ValueError, match="skin-friction coefficient"):
        sizing.solve(sizing.Flow(), cf=coefficient)


def test_explicit_zero_viscosity_is_not_the_default():
    with pytest.raises(ValueError, match="viscosity"):
        sizing.solve(sizing.Flow(mu=0.0))
    with pytest.raises(ValueError, match="temperature"):
        sizing.solve(sizing.Flow(T_c=-275))


def test_flat_plate_sanity_reference():
    """U=50 m/s, chord=1 m, sea-level air, y+=1 -> dy1 ~7-8 um.

    Schlichting Cf at Re=3.4e6: Cf=0.0029 -> tau_w=4.5 Pa -> u_tau=1.9 m/s
    -> dy1 = 1 * nu / u_tau = 1.46e-5 / 1.9 = 7.7 um.
    """
    flow = sizing.Flow(U=50.0, rho=1.225, T_c=15.0, chord_mm=1000.0)
    s = sizing.solve(flow, mode="yplus", y_plus=1.0, layers=15, growth=1.2)
    assert 5e-3 < s.dy1_mm < 15e-3          # 5..15 um in mm
    assert s.re_chord == pytest.approx(1.225 * 50 * 1 / flow.viscosity(), rel=1e-9)
    assert s.u_tau == pytest.approx(math.sqrt(s.tau_w / flow.rho), rel=1e-12)


def test_modes_round_trip():
    flow = sizing.Flow(U=42.0, chord_mm=240.5)
    a = sizing.solve(flow, mode="yplus", y_plus=0.8, layers=18, growth=1.15)
    b = sizing.solve(flow, mode="height", dy1_mm=a.dy1_mm, layers=18, growth=1.15)
    assert b.y_plus == pytest.approx(0.8, rel=1e-4)


def test_total_thickness_is_geometric_sum():
    flow = sizing.Flow()
    s = sizing.solve(flow, y_plus=1.0, layers=10, growth=1.2)
    expect = s.dy1_mm * (1.2 ** 10 - 1) / (1.2 - 1)
    assert s.total_mm == pytest.approx(expect, rel=1e-12)
    assert s.last_layer_mm == pytest.approx(s.dy1_mm * 1.2 ** 9, rel=1e-12)


@pytest.mark.parametrize("growth", [0.9, 3.5])
def test_bad_growth_rejected(growth):
    with pytest.raises(ValueError):
        sizing.solve(sizing.Flow(), y_plus=1.0, growth=growth)


def test_time_step_reference_from_stack_length_and_speed():
    ts = sizing.time_step_reference(U=30.0, length_mm=150.0)
    assert ts["convective_time_s"] == pytest.approx(0.15 / 30.0)
    assert ts["suggested_dt_s"] == pytest.approx(0.15 / 30.0 / 100)
    assert ts["flush_time_s"] == pytest.approx(10 * 0.15 / 30.0)
    assert ts["steps_per_pass"] == 100
    assert ts["length_mm"] == 150.0 and ts["U"] == 30.0
    coarse = sizing.time_step_reference(U=30.0, length_mm=150.0, steps_per_pass=50,
                                        passes_to_flush=5)
    assert coarse["suggested_dt_s"] == pytest.approx(0.15 / 30.0 / 50)
    assert coarse["flush_time_s"] == pytest.approx(5 * 0.15 / 30.0)


@pytest.mark.parametrize(("U", "length", "message"), [
    (0.0, 100.0, "velocity"), (-5.0, 100.0, "velocity"),
    (float("nan"), 100.0, "velocity"),
    (30.0, 0.0, "stack length"), (30.0, -1.0, "stack length"),
    (30.0, float("inf"), "stack length"),
])
def test_time_step_reference_rejects_bad_inputs(U, length, message):
    with pytest.raises(ValueError, match=message):
        sizing.time_step_reference(U, length)


def test_aspect_ratio_warns_only_when_extreme():
    """A y+ ~ 1 wall cell is routinely 100-300x longer than thick: that is expected,
    so only a genuinely extreme aspect ratio should raise a note."""
    normal = sizing.solve(sizing.Flow(chord_mm=240.5), y_plus=1.0, surface_spacing_mm=1.0)
    assert normal.first_aspect and 100 < normal.first_aspect < 1000
    assert not any("aspect" in n for n in normal.notes)

    extreme = sizing.solve(sizing.Flow(chord_mm=240.5), y_plus=0.05, surface_spacing_mm=2.0)
    assert extreme.first_aspect > 1000
    assert any("aspect" in n for n in extreme.notes)


def test_each_element_sizes_at_its_own_chord_reynolds_number():
    from airmesh import sizing

    flow = sizing.Flow(U=30.0, rho=1.225, T_c=15.0)
    main, flap = sizing.solve_elements(flow, [100.0, 70.0], mode="yplus", y_plus=0.8,
                                       layers=16, growth=1.2)
    single = sizing.solve(sizing.Flow(U=30.0, rho=1.225, T_c=15.0, chord_mm=70.0),
                          mode="yplus", y_plus=0.8, layers=16, growth=1.2)
    assert main.re_chord == pytest.approx(205378, rel=1e-3)
    assert flap.re_chord == pytest.approx(main.re_chord * 0.7, rel=1e-6)
    assert flap.dy1_mm == pytest.approx(single.dy1_mm, rel=1e-12)
    # Lower Re -> higher Cf -> higher u_tau -> thinner first layer for equal y+.
    # dy1 ~ Re^0.1, so a 30 % shorter chord is only ~3.5 % thinner.
    assert flap.dy1_mm < main.dy1_mm
    assert flap.dy1_mm / main.dy1_mm == pytest.approx((70.0 / 100.0) ** 0.1, rel=2e-3)
    assert flap.total_mm < main.total_mm
