import numpy as np
import pytest

from _kwantgpu.surface_scattering import scattering_blocks
from test_kwantgpu import cuda


@pytest.fixture(params=[False, pytest.param(True, marks=cuda)])
def xp(request):
    if request.param:
        import cupy
        return cupy
    return np


def test_open_channels_and_extra_orbitals(xp):
    rng = np.random.default_rng(742)
    h = rng.normal(size=(4, 5, 5)) + 1j * rng.normal(size=(4, 5, 5))
    ends = h + h.conj().swapaxes(1, 2)
    ends[1] = 0  # singular but fully closed
    basis = np.eye(3, dtype=complex)
    basis[:2, :2] = [[.8, .6j], [.6j, .8]]
    gamma = np.array([[2, 0, 1], [0, 0, 0], [2, .3, 1], [0, 0, 1]])
    sigma = -.5j * (basis * gamma[:, None, :]) @ basis.conj().T
    sigma[3, :2, :2] -= 1.e-13j * np.eye(2)
    out = scattering_blocks(xp.asarray(ends), xp.asarray(sigma), [2, 0, 1], xp)
    assert [r for _, r in out] == [(1, 0, 1), (0, 0, 0), (2, 0, 1), (0, 0, 1)]
    for (s, counts), h, sig, g in zip(out, ends, sigma, gamma):
        assert isinstance(s, np.ndarray) and s.dtype == np.complex128
        assert s.shape == (sum(counts),) * 2
        if s.size:
            w = basis[:, g > 0] * np.sqrt(g[g > 0])
            green = np.linalg.inv(-h - np.pad(sig, ((0, 2), (0, 2))))[:3, :3]
            ref = np.eye(len(s)) - 1j * w.conj().T @ green @ w
            np.testing.assert_allclose(s, ref, atol=1.e-12, rtol=0)
            np.testing.assert_allclose(s.conj().T @ s, np.eye(len(s)), atol=1.e-11)


def test_shared_selfenergy(xp):
    ends = xp.asarray([0, 1, 2], dtype=xp.complex64)[:, None, None]
    sigma = xp.asarray([[[-1j]]])
    out = scattering_blocks(ends, sigma, [1], xp)
    assert [r for _, r in out] == [(1,)] * 3
    np.testing.assert_allclose([s.item() for s, _ in out], [-1, 1j, .6+.8j])
    closed = scattering_blocks(ends, sigma * 1.e-13, [1], xp)
    assert all(s.shape == (0, 0) and r == (0,) for s, r in closed)


def test_invalid_selfenergy():
    ends = np.ones((1, 1, 1))
    for value in (np.nan, 1j):
        with pytest.raises(ArithmeticError):
            scattering_blocks(ends, ends * value, [1])


@pytest.mark.parametrize("dtype, noise", [(np.complex64, 1.e-7), (complex, 1.e-11)])
def test_sector_local_rank(dtype, noise):
    sigma = -.5j * np.diag([1.e6, noise * 1.e6, 1.e-5, noise])
    [(s, counts)] = scattering_blocks(np.eye(4)[None], sigma[None].astype(dtype), [2, 2])
    assert counts == (1, 1)
    assert s.dtype == np.complex128
