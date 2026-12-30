"""The public chain APIs detect poles, including perfectly unitary mistakes."""
import kwant
import numpy as np
import pytest

import kwantgpu
from _kwantgpu import block_cuda
from benchmarks.integration import bulk
from test_kwantgpu import cuda


@cuda
@pytest.mark.parametrize("precision", ["float64", "mixed", "float32"])
@pytest.mark.parametrize("w,length", [(3, 17), (8, 15), (20, 41), (34, 61), (71, 141)])
def test_surface_and_probabilities(monkeypatch, w, length, precision):
    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda")
    fs = bulk(w, length, 2)
    grid = np.r_[2., 1.317, 4 - 2*np.cos(np.pi*(w//3)/(w+1)), np.linspace(.51, 3.47, 29)]
    ref = np.array([kwant.smatrix(fs, e).transmission(1, 0) for e in grid[:3]])
    scan = kwantgpu.Scan(fs, precision=precision)
    amps = scan.surface_smatrix(grid, params=[{}]*len(grid))
    assert scan.stats["reduction"] == "chain"
    values = scan.transmissions(grid, params=[{}]*len(grid))
    calls = [[v.transmission(1, 0) for v in amps[:3]], values[:3, 1, 0]]
    if w < 71:  # A6000 uses a tree for this larger device batch.
        batch = scan.batch_devices(grid, params=[{}]*len(grid),
                                   onsite_deltas=np.zeros((2, len(fs.sites))))
        calls.extend(batch[:, :3, 1, 0])
    for tx in calls:
        # Kwant's threshold channel at width 71 is only accurate to ~1e-7.
        tol = 1.e-3 if precision == "float32" else (1.e-6 if w in (3, 71) else 1.e-9)
        np.testing.assert_allclose(tx, ref, rtol=0., atol=tol)


@cuda
def test_mixed_subset_and_converged_pivots(monkeypatch):
    import cupy as cp
    # Each of three samples owns two systems. Make the middle LU pair
    # singular and the last small but exactly solvable in single precision.
    w = 48
    a = cp.tile(cp.eye(w, dtype=complex), (3, 2, 1, 1))
    a[1, 1, 0, 0] = 0.
    a[2, 0, 0, 0] = 2.**-23
    # A well-refined FP32 LU above the FP64 gate must remain usable.
    a[0, 0, 0, 0] = 1.e-4
    flags = cp.zeros(3, cp.int32)
    monkeypatch.setattr(block_cuda, "_ozaki_chunk", lambda shape, bs: 3)
    block_cuda.batched_solve_mixed(a, a.copy(), bad_flag=(flags, 2))
    np.testing.assert_array_equal(flags.get(), [0, 1, 1])
