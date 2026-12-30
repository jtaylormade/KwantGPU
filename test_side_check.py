"""Guards for equal, unequal, packed and dense side-contact reductions."""
import numpy as np
import pytest

from _kwantgpu import routing
from _kwantgpu.compiled import CompiledSweep, _reduce_side
from _kwantgpu.surface import TransmissionBatch
from test_kwantgpu import cuda
from test_multiterminal_chain import _three_terminal_custom_probe, _reference_transmissions


@cuda
@pytest.mark.parametrize("width", [3, 8, 34])
@pytest.mark.parametrize("first,second,hit", [(4, 4, 7), (3, 4, 1), (3, 7, 5), (3, 3, 3)])
def test_side_segments(width, first, second, hit):
    import cupy as cp
    w = width
    # No hopping lets us isolate a singular pivot in a side, gap or
    # the complement of a retained probe orbital.
    edges = cp.zeros((2, second+4, 4, w, w), complex)
    edges[:, :, 0] = 2.*cp.eye(w)
    edges[0, hit, 0, 0, 0] = 0.
    keep = tuple(np.array([w-1], int) if j in (first, second) else np.array([], int)
                 for j in range(first, second+1))
    elim = tuple(np.arange(w-len(k)) for k in keep)
    retry = cp.zeros(2, cp.int32)
    _reduce_side(edges, (first, second, keep, elim), cp, retry=retry)
    np.testing.assert_array_equal(retry.get(), [1, 0])


@cuda
@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("deltas", [False, True])
def test_probe_resonance(dense, deltas):
    w = 8
    fs = _three_terminal_custom_probe(width=w, length=15, x0=6, wt=3, diagonal_hop=dense)
    p = dict(vg=0.)
    tb = TransmissionBatch(CompiledSweep(fs, p, True, force_chain=True), cuda=True)
    assert tb.plan.side_info is not None
    assert isinstance(tb.basis, tuple) == (not dense)
    es = [1.317, 4 - 2*np.cos(np.pi/(w+1))]
    def call():
        if deltas:
            return tb.batch_devices(es, [p, p], onsite_deltas=np.zeros((1, len(fs.sites))),
                                    check_finite=False)[0]
        return tb(es, [p, p])
    with routing.no_retry() as flags:
        raw = call()
    assert np.isfinite(raw[0]).all()
    assert flags == {(0, 1)}
    got = call()
    for v, e in zip(got, es):
        np.testing.assert_allclose(v, _reference_transmissions(fs, e, p),
                                   rtol=0., atol=1.e-9)
