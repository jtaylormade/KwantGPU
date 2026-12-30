"""Per-row guards for both packed first-level fallbacks and dense LU."""
import numpy as np
import pytest

from _kwantgpu import block_cuda, routing
from _kwantgpu.compiled import CompiledSweep
from _kwantgpu.surface import TransmissionBatch
from benchmarks.integration import bulk
from test_kwantgpu import cuda


@cuda
@pytest.mark.parametrize("tridiag", [False, True])
def test_packed_pivots(tridiag):
    import cupy as cp
    w, n = 8, 5
    diag = np.tile(2.*np.eye(w), (3, n+1, 1, 1))
    diag[0, 1, 0, 0] = diag[2, 3, 0, 0] = 1.e-14
    # Force a Thomas rejection at an invertible pivot in the good row.
    diag[1, 1, :2, :2] = [[0., 1.], [1., 0.]]
    packed = np.hstack((diag.reshape(3, -1), -np.ones((3, 2*n*w))))
    flags = cp.zeros(3, cp.int32)
    block_cuda.diagonal_join(cp.asarray(packed, complex), n, w,
                             tridiag=tridiag, retry=flags)
    np.testing.assert_array_equal(flags.get(), [1, 0, 1])


@cuda
@pytest.mark.parametrize("deltas", [True, False])
def test_packed_strip(deltas):
    w = 11
    fs = bulk(w, 13, 2)
    tb = TransmissionBatch(CompiledSweep(fs, {}, True, force_chain=True), cuda=True)
    assert tb.basis.ndim == 2 and tb.plan._diag_tridiag
    es = [4 - 2*np.cos(np.pi/(w+1)), 1.317]
    with routing.no_retry() as flags:
        if deltas:
            raw = tb.batch_devices(es, [{}, {}], onsite_deltas=np.zeros((2, len(fs.sites))),
                                   check_finite=False)
        else:
            raw = tb(es, [{}, {}])
    assert np.isfinite(raw[..., 1, :, :]).all()
    assert flags == ({(0, 0), (1, 0)} if deltas else {(0, 0)})
