import numpy as np
import pytest
from fastapi.testclient import TestClient

from airmesh.api import app
from airmesh.thin_airfoil import section_lift


def test_symmetric_six_degrees_nose_up():
    # Left-to-right flow: the chord slopes down when the nose is up.
    assert section_lift([[0, 0], [100, -100 * np.tan(np.deg2rad(6))]])['cl'] == pytest.approx(0.6579736267)


def test_parabolic_camber_scale_translation_and_flip():
    x = np.linspace(0, 1, 1001)
    line = np.column_stack((x, .08*x*(1-x)))
    # For z/c = 4m(x/c)(1-x/c), alpha_L=0 = -2m radians.
    expected = 2*np.pi*.04
    assert section_lift(line)['cl'] == pytest.approx(expected, abs=1e-5)
    assert section_lift(line*250+[5, -10])['cl'] == pytest.approx(expected, abs=1e-5)
    assert section_lift(line*[1,-1])['cl'] == pytest.approx(-expected, abs=1e-5)


def test_the_linear_range_flag_follows_the_camber_not_the_angle():
    x = np.linspace(0, 1, 401)
    # z/c = k*x*(1-x) has max camber k/4 and alpha_L0 = -k/2 radians.
    mild = np.column_stack((x, .10*x*(1-x)))          # 2.5% camber, alpha_L0 ~ -2.9 deg
    steep = np.column_stack((x, .75*x*(1-x)))         # 18.8% camber, alpha_L0 ~ -21.5 deg
    assert section_lift(mild)['within_linear_range'] is True
    assert section_lift(steep)['within_linear_range'] is False
    assert section_lift(mild)['camber_pct'] == pytest.approx(2.5, abs=.02)


def test_preview_reports_inviscid_estimate_without_camber_display(tmp_path):
    source = tmp_path / 'symmetric.dat'
    source.write_text('1 0\n.75 .04\n.5 .06\n.25 .05\n0 0\n.25 -.05\n.5 -.06\n.75 -.04\n1 0\n')
    client = TestClient(app)
    body = {'elements': [{'path': str(source)}],
            'outline': {'path': str(source), 'chord_mm': 120, 'aoa_deg': 6, 'mirror': False}}
    response = client.post('/api/placement-preview', json=body)
    assert response.status_code == 200, response.text
    data = response.json()
    assert data['camber'] is False
    assert data['thin_airfoil']['alpha_deg'] == pytest.approx(-6)
    assert data['thin_airfoil']['cl'] == pytest.approx(-0.6579736267)
    assert data['thin_airfoil']['chord_mm'] == pytest.approx(120)
    body['outline']['camber'] = True
    assert client.post('/api/placement-preview', json=body).json()['thin_airfoil'] == data['thin_airfoil']


def test_outline_only_preview_draws_the_reference_section(tmp_path):
    source = tmp_path / 'symmetric.dat'
    source.write_text('1 0\n.75 .04\n.5 .06\n.25 .05\n0 0\n.25 -.05\n.5 -.06\n.75 -.04\n1 0\n')
    client = TestClient(app)
    body = {'elements': [], 'outline': {'path': str(source), 'chord_mm': 100, 'aoa_deg': 0}}
    data = client.post('/api/placement-preview', json=body).json()
    assert data['elements'] == 0
    assert data['outline'] is True
    assert 'outline (visual only)' in data['svg']
    assert data['thin_airfoil']['camber_pct'] == pytest.approx(0.0, abs=1e-6)
    assert data['thin_airfoil']['downforce_coefficient'] == pytest.approx(0.0, abs=1e-6)
    # no explicit chord: the outline's own chord sets the far field
    body['outline'].pop('chord_mm')
    assert client.post('/api/placement-preview', json=body).status_code == 200
    assert client.post('/api/placement-preview', json={'elements': []}).status_code == 400
