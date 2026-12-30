"""Validate the two-sector transmission reduction on a NumPy stand-in and CUDA."""
from types import SimpleNamespace

import numpy as np
import pytest

from _kwantgpu import block_cuda, surface
from test_kwantgpu import cuda


def example(width, extra, shared):
    rng = np.random.default_rng(3491)
    m = 2 * width
    n = 3
    def random(shape):
        return rng.normal(size=shape) + 1j*rng.normal(size=shape)
    a = random((n, m+extra, m+extra))
    ends = a + a.conj().transpose(0, 2, 1)
    sigma = random((1 if shared else n, m, m))
    sigma[:, :width, width:] = 0
    sigma[:, width:, :width] = 0
    sigma = .1*sigma - 3j*np.eye(m)
    return ends, sigma, [width, width]


@pytest.mark.parametrize('width,extra,shared', [(16, 0, True), (20, 8, False), (32, 0, False)])
def test_dense_products(monkeypatch, width, extra, shared):
    ends, sigma, sizes = example(width, extra, shared)
    ref = surface.transmissions(ends, sigma, sizes)
    monkeypatch.setenv('KWANTGPU_CONTACT', 'dense')
    monkeypatch.delenv('KWANTGPU_LEGACY', raising=False)
    monkeypatch.setattr(block_cuda, 'batched_solve', np.linalg.solve)
    xp = SimpleNamespace(**vars(np))
    got = surface.transmissions(ends, sigma, sizes, xp=xp)
    np.testing.assert_allclose(got, ref, atol=1e-12, rtol=1e-12)


@cuda
@pytest.mark.parametrize('width,extra,shared', [(16, 0, True), (20, 8, False), (32, 0, False)])
def test_dense_cuda(monkeypatch, width, extra, shared):
    import cupy as cp
    ends, sigma, sizes = example(width, extra, shared)
    ref = surface.transmissions(ends, sigma, sizes)
    monkeypatch.setenv('KWANTGPU_CONTACT', 'dense')
    got = surface.transmissions(cp.asarray(ends), cp.asarray(sigma), sizes, xp=cp)
    np.testing.assert_allclose(got.get(), ref, atol=1e-11, rtol=1e-11)


@cuda
def test_fused_sectors(monkeypatch):
    from benchmarks.contact_sectors import check_products
    monkeypatch.setenv('KWANTGPU_CONTACT', 'fused')
    monkeypatch.setenv('KWANTGPU_MERGE', 'baseline')
    monkeypatch.delenv('KWANTGPU_LEGACY', raising=False)
    check_products()


@cuda
def test_real_pivot_checks(monkeypatch):
    from benchmarks.real_chain_trials import check_real
    monkeypatch.delenv('KWANTGPU_LEGACY', raising=False)
    check_real()


@pytest.mark.parametrize('mode', ['dense', 'fused'])
def test_contact_fallback(monkeypatch, mode):
    from _kwantgpu import routing
    ends, sigma, sizes = example(16, 4, True)
    ref = surface.transmissions(ends, sigma, sizes)
    monkeypatch.setenv('KWANTGPU_CONTACT', mode)
    monkeypatch.setattr(block_cuda, 'batched_solve', np.linalg.solve)
    xp = SimpleNamespace(**vars(np))
    with routing.legacy():
        got = surface.transmissions(ends, sigma, sizes, xp=xp)
        np.testing.assert_allclose(got, ref, atol=1e-12, rtol=1e-12)
    with block_cuda.mixed_fp64():
        got = surface.transmissions(ends, sigma, sizes, xp=xp)
        np.testing.assert_allclose(got, ref, atol=1e-12, rtol=1e-12)
    got = surface.transmissions(ends.astype(np.complex64), sigma, sizes, xp=xp)
    np.testing.assert_allclose(got, ref, atol=1e-5, rtol=1e-5)


@cuda
def test_real_direct_injection():
    from benchmarks.direct_chain_trials import check_injection
    check_injection()


@pytest.mark.parametrize('device,packed', [('rtd', True), ('graphene', False)])
def test_prepare_real_edges(monkeypatch, device, packed):
    import sys
    from _kwantgpu import real_chain
    from _kwantgpu.compiled import CompiledSweep
    from benchmarks.devices import build_device

    system, spec = build_device(device, 'large')
    p = spec['params'][len(spec['params'])//2]
    plan = CompiledSweep(system, p, True, affine=False, expressions=True, force_chain=True)
    w, n = plan._chain_width, plan._chain_edges
    dense = plan.basis[:1]
    base = dense.reshape(1, -1)
    if packed:
        bonds = dense[:, :, 1:3].diagonal(axis1=-2, axis2=-1)
        base = np.concatenate([dense[:, :, 0].reshape(1, -1), dense[:, -1, 3].reshape(1, -1),
                               bonds.swapaxes(1, 2).reshape(1, -1)], axis=1)
    monkeypatch.setitem(sys.modules, 'cupy', np)
    got, slots = real_chain.prepare(plan, base, packed)
    np.testing.assert_array_equal(got, dense)
    assert slots.shape == (n+1, w)
    np.testing.assert_array_equal(slots[plan._level, plan._slot], np.arange(len(system.sites)))
    assert np.count_nonzero(slots == -1) == slots.size - len(system.sites)
    assert real_chain.prepare(plan, base + 1.e-30j, packed) is None


@cuda
def test_real_direct_dispatch():
    import os
    from unittest.mock import patch
    from benchmarks.direct_chain_trials import check_dispatch
    with patch.dict(os.environ):
        check_dispatch()


def test_prepared_leaf_size(monkeypatch):
    from _kwantgpu.prepared import _leaf_size
    monkeypatch.delenv('KWANTGPU_TREE_LEAF', raising=False)
    assert _leaf_size(9999) == 24
    assert _leaf_size(10000) == 48
    for n in (12, 16, 24, 32, 48, 64):
        monkeypatch.setenv('KWANTGPU_TREE_LEAF', str(n))
        assert _leaf_size(600) == n
    monkeypatch.setenv('KWANTGPU_TREE_LEAF', '0')
    with pytest.raises(ValueError, match='KWANTGPU_TREE_LEAF'):
        _leaf_size(600)
