"""GPU checks shared by pytest and standalone benchmark jobs."""
import numpy as np

from _kwantgpu import merge4


def check_random_merge(n, *, paired=False):
    import cupy as cp
    from _kwantgpu.block_cuda import reduce_edges
    from _kwantgpu.compiled import _reduce

    rng = np.random.default_rng(7862+n)
    batch = 37
    shape = (1, n, 4, 4, 4)
    # General complex bonds, with independent left and right blocks.
    base = (rng.normal(size=shape) + 1j*rng.normal(size=shape))*.2
    base[:, :, 0] += 4*np.eye(4)
    base[:, 1, 0] = np.roll(4*np.eye(4), 1, axis=0)
    shifts = rng.normal(size=(batch, n+1))*.15
    coeff = np.array([1.+.3j, -.2, 1., -1.])
    formed = np.repeat(base, batch, axis=0)
    formed[:, :, 0] += shifts[:, :-1, None, None]*np.diag(coeff)
    formed[:, -1, 3] += shifts[:, -1, None, None]*np.diag(coeff)
    ref = _reduce(formed, np)
    before = cp.asarray(formed)
    flags = cp.zeros(batch, cp.int32)
    old = reduce_edges(before, guard=True, flags=flags)
    for args in [(before,), (cp.asarray(base), cp.asarray(shifts), cp.asarray(coeff))]:
        mask = cp.zeros_like(flags)
        got = merge4.reduce4(args[0], mask, *args[1:], paired=paired)
        cp.testing.assert_array_equal(mask, flags)
        cp.testing.assert_allclose(got, old, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(got.get(), ref, rtol=1e-12, atol=1e-12)


def check_pivot_flags(*, paired=False):
    import cupy as cp
    from _kwantgpu.block_cuda import reduce_edges

    a = cp.zeros((7, 3, 4, 4, 4), cp.complex128)
    a[:, :, 0] = cp.eye(4)
    a[:, :, 1:3] = .1*cp.eye(4)
    a[1, 1, 0, 1, 1] = 1.e-9
    a[3, 1, 0, 1, 1] = 0.
    a[5, 1, 0, 1, 1] = cp.nan
    flags = cp.zeros(7, cp.int32)
    flags[6] = 1
    mask = flags.copy()
    ref = reduce_edges(a, guard=True, flags=flags)
    got = merge4.reduce4(a, mask, paired=paired)
    cp.testing.assert_array_equal(mask, flags)
    assert mask.tolist() == [0, 1, 0, 1, 0, 1, 1]
    np.testing.assert_allclose(got.get(), ref.get(), rtol=1e-13, atol=1e-13, equal_nan=True)


def check_batch(variant='fused'):
    """Check dispatch, last partial chunk and mutable inputs on a reused Scan."""
    import os
    from unittest.mock import patch

    import cupy as cp
    import kwantgpu as kg
    from benchmarks.devices import TAU_Z, build_majorana_1d

    rng = np.random.default_rng(51)
    for n in (18, 19):
        system, spec = build_majorana_1d('large', n=n)
        p = spec['params'][68]
        scan = kg.Scan(system, compile=True, check_hermiticity=False, precision='float64')
        shifts = cp.asarray(rng.normal(0, .3, (35, 2*n)))[:, ::2]
        subset = np.arange(n)[::-1].copy()
        for src, sites, term, route in (
                (shifts, None, TAU_Z, 'fused'),
                (shifts, None, None, 'fused'),
                (shifts, subset, TAU_Z, 'lanes'),
                (shifts, None, np.roll(TAU_Z, 1, axis=0), 'lanes'),
                (shifts.astype(complex)+.02j, None, TAU_Z, 'lanes'),
                (shifts, None, -TAU_Z, 'fused')):
            def run(which):
                with patch.dict(os.environ, KWANTGPU_MERGE=which):
                    return scan.batch_devices(p['bias'], params=p, onsite_deltas=src,
                                              sites=sites, matrix_term=term, out='cupy',
                                              chunk_bytes=11*(n-1)*4*4*4*16)
            ref = run('baseline')
            got = run(variant)
            assert scan.stats['merge4'] == (variant if route == 'fused' else route), scan.stats
            cp.testing.assert_allclose(got, ref, rtol=0, atol=1e-10)
