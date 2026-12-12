import numpy as np
import pytest
from fastapi.testclient import TestClient

from airmesh import api, mesher, runner


@pytest.mark.parametrize('endpoint', ['/api/mesh', '/api/batch'])
def test_mapped_multiple_elements_rejected_before_job_is_created(endpoint):
    body = {'elements': [{}, {}], 'mesh': {'topology': 'cgrid_blocks'},
            'batch': {'knob': 'stack_aoa'}}
    before = set(runner.JOBS)
    response = TestClient(api.app).post(endpoint, json=body)
    assert response.status_code == 400
    assert 'single element' in response.json()['detail']
    assert set(runner.JOBS) == before


def test_direct_mapped_build_rejects_multiple_elements_before_geometry():
    params = mesher.MeshParams(topology='cgrid_blocks')
    with pytest.raises(ValueError, match='single element'):
        mesher.build([np.empty((0, 2)), np.empty((0, 2))], params)
