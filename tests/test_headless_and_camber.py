import subprocess

import numpy as np

from airmesh import placement_preview
from airmesh.processes import headless_kwargs


def test_windows_worker_requests_no_console(monkeypatch):
    monkeypatch.setattr(subprocess, 'CREATE_NO_WINDOW', 0x08000000, raising=False)
    assert headless_kwargs('nt') == {'creationflags': 0x08000000}
    assert headless_kwargs('posix') == {}


def test_reference_camber_uses_midpoints_at_matching_chord_stations(tmp_path):
    foil = tmp_path / 'offset-sampling.dat'
    foil.write_text('1 0\n.75 .08\n.5 .10\n.25 .08\n0 0\n.125 -.01\n.5 -.02\n.875 -.01\n1 0\n')
    line = placement_preview.outline_points(foil, chord_mm=100, mirror=False, camber=True)
    np.testing.assert_allclose(line[[0, -1]], [[0, 0], [100, 0]], atol=1e-9)
    np.testing.assert_allclose(line[np.argmin(abs(line[:, 0]-50))], [50, 4], atol=1e-9)
    flipped = placement_preview.outline_points(foil, chord_mm=100, mirror=True, camber=True)
    np.testing.assert_allclose(flipped, line * [1, -1])
