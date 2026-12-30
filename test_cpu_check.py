"""Per-sample guards in the NumPy chain reducer."""
import kwant
import numpy as np
import pytest

from _kwantgpu import compiled
from _kwantgpu.scan import Scan
from benchmarks.integration import bulk
from test_kwantgpu import cuda


@pytest.mark.parametrize("gpu", [False, pytest.param(True, marks=cuda)])
@pytest.mark.parametrize("w", [8, 20, 33])
def test_chain_poles(monkeypatch, gpu, w):
    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda" if gpu else "cpu")
    fs = bulk(w, 2*w+1, 2)
    pole = 4. - 2*np.cos(np.pi/(w+1))
    es = np.r_[pole, np.linspace(1.31, 1.41, 39)]
    pts = [{}]*len(es)
    expected = kwant.smatrix(fs, pole).transmission(1, 0)
    scan = Scan(fs)
    t = scan.transmissions(es, params=pts)
    assert scan.stats["reduction"] == "chain"
    a = scan.surface_smatrix(es, params=pts)
    b = scan.batch_devices(es[:3], onsite_deltas=np.zeros((2, len(fs.sites))))
    np.testing.assert_allclose([t[0, 1, 0], a[0].transmission(1, 0), *b[:, 0, 1, 0]],
                               expected, rtol=0., atol=1.e-9)
    with pytest.warns(RuntimeWarning, match="flagged"):
        scan.transmissions(es, params=pts, retry=False)
    assert (0, 0) in scan.stats["flagged_indices"]


def test_cpu_flag_subset():
    pivots = np.ones((4, 2, 1, 1), complex)
    pivots[0, 0] = 0
    pivots[2, 1] = 1.e-13
    retry = np.zeros(4, np.int32)
    values = compiled._cpu_join_solve(pivots, np.ones_like(pivots), retry)
    np.testing.assert_array_equal(retry, [1, 0, 1, 0])
    np.testing.assert_equal(values[[1, 3]], 1.)
