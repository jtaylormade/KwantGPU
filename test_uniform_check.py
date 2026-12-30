"""FP64 pivot rejection survives a uniform or partially uniform chain."""
import kwant
import numpy as np
import pytest

from _kwantgpu import compiled, routing
from _kwantgpu.scan import Scan
from benchmarks.integration import bulk
from test_kwantgpu import cuda


@cuda
def test_uniform_step(monkeypatch):
    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda")
    fs = bulk(71, 141, 2)
    scan = Scan(fs, compile=True)
    tb = scan._device_transport_for(scan._prepare_chain({}), True)
    # 69 packed pairs include a 138-bond piece with a pole at E = 2.
    # Its final Schur block can look finite and perfectly conserving.
    es = np.array([1.93, 2., 2.07])
    values = tb(es, [{}]*3)
    assert tb.stats["order_retries"] == 1
    rank = kwant.smatrix(fs, 2.).num_propagating(0)
    assert rank in (35, 36)
    np.testing.assert_allclose(values[1], rank, atol=1.e-7, rtol=0.)
    with routing.no_retry() as flags:
        tb(es, [{}]*3)
    assert flags == {(0, 1)}


@cuda
@pytest.mark.parametrize("width", [2, 8, 34])
@pytest.mark.parametrize("length,uniform", [(4, True), (15, True), (15, False)])
def test_rejection_by_join_path(width, length, uniform):
    import cupy as cp
    # A unit hopping and zero diagonal on just the first orbital make
    # the two-edge pivot singular. The second sample is well conditioned.
    w = width
    edges = cp.zeros((2, length, 4, w, w), complex)
    edges[:, :, 0] = 3 * cp.eye(w)
    edges[:, :, 1:3] = -cp.eye(w)
    edges[0, :, 0, 0, 0] = 0.
    if not uniform:
        edges[0, 2, 0, 0, 0] = .4
    retry = cp.zeros(2, cp.int32)
    with routing.no_retry():
        compiled._reduce_maybe_uniform(edges, cp, hermitian=True, retry=retry)
    np.testing.assert_array_equal(retry.get(), [1, 0])
