"""Tests for batched wide retarded lead self-energies (`_kwantgpu.wide_surface`)."""
import functools
import os

import kwant
import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from _kwantgpu.wide_surface import wide_surface
from benchmark_standard import problem

cuda = pytest.mark.skipif(os.environ.get("KWANT_GPU_TESTS") != "1", reason="needs CUDA")


@pytest.fixture(params=[False, pytest.param(True, marks=cuda)], ids=["cpu", "gpu"])
def xp(request):
    if request.param:
        import cupy
        return cupy
    return np


def _adj(a):
    return a.swapaxes(-1, -2).conj()


def _kwant_ref(h, b):
    return np.stack([kwant.physics.selfenergy(hi, bi) for hi, bi in zip(h, b)])


def _random_unitary(rng, w):
    z = rng.normal(size=(w, w)) + 1j * rng.normal(size=(w, w))
    q, r = np.linalg.qr(z)
    phase = np.diag(r)
    phase = np.where(np.abs(phase) > 0, phase / np.abs(phase), 1.0)
    return q * phase.conj()


def _run_and_check(h, b, ref, xp, *, pass_xp_arrays=False, max_fallbacks=None, atol=1e-8):
    h_in = xp.asarray(h, dtype=np.complex128) if pass_xp_arrays else h.copy()
    b_in = xp.asarray(b, dtype=np.complex128) if pass_xp_arrays else b.copy()
    sigma, fallbacks = wide_surface(h_in, b_in, xp)
    assert isinstance(sigma, xp.ndarray)
    assert sigma.shape == h.shape
    assert sigma.dtype == np.complex128
    assert isinstance(fallbacks, (int, np.integer)) and not isinstance(fallbacks, bool)
    assert 0 <= int(fallbacks) <= len(h)
    if max_fallbacks is not None:
        assert int(fallbacks) <= max_fallbacks
    got = sigma if xp is np else sigma.get()
    assert np.isfinite(got).all()
    np.testing.assert_allclose(got, ref, rtol=0.0, atol=atol)
    return got, int(fallbacks)


@functools.lru_cache(maxsize=None)
def _random_nonuniform_case(width, n):
    rng = np.random.default_rng(1000 + width)
    a = rng.normal(size=(n, width, width)) + 1j * rng.normal(size=(n, width, width))
    h = (0.35 / np.sqrt(width)) * (a + _adj(a))
    half = n // 2
    b = np.empty((n, width, width), dtype=np.complex128)
    b[:half] = (
        (0.25 / np.sqrt(width))
        * (rng.normal(size=(half, width, width)) + 1j * rng.normal(size=(half, width, width)))
        - np.eye(width, dtype=np.complex128)
    )
    rest = n - half
    phases = np.exp(1j * rng.uniform(-np.pi, np.pi, size=(rest, width)))
    mags = rng.uniform(0.7, 1.3, size=(rest, width))
    diag_b = np.zeros((rest, width, width), dtype=np.complex128)
    idx = np.arange(width)
    diag_b[:, idx, idx] = -mags * phases
    b[half:] = diag_b + (0.35 / np.sqrt(width)) * (
        rng.normal(size=(rest, width, width)) + 1j * rng.normal(size=(rest, width, width))
    )
    return h, b, _kwant_ref(h, b)


@functools.lru_cache(maxsize=None)
def _dense_arbitrary_case(width, n):
    rng = np.random.default_rng(7000 + width)
    a = rng.normal(size=(n, width, width)) + 1j * rng.normal(size=(n, width, width))
    h = (0.3 / np.sqrt(width)) * (a + _adj(a))
    b = (0.6 / np.sqrt(width)) * (
        rng.normal(size=(n, width, width)) + 1j * rng.normal(size=(n, width, width))
    )
    return h, b, _kwant_ref(h, b)


@functools.lru_cache(maxsize=None)
def _rank_deficient_case(width):
    rng = np.random.default_rng(2000 + width)
    r = width // 2
    a = rng.normal(size=(width, width)) + 1j * rng.normal(size=(width, width))
    h_base = (0.3 / np.sqrt(width)) * (a + _adj(a)) + 1.5 * np.eye(width, dtype=np.complex128)

    # 1. Zero-padded subblock hopping (only r orbitals coupled).
    b_sub = np.zeros((width, width), dtype=np.complex128)
    b_sub[:r, :r] = -np.eye(r, dtype=np.complex128) + (0.2 / np.sqrt(r)) * (
        rng.normal(size=(r, r)) + 1j * rng.normal(size=(r, r))
    )

    # 2. Dense low-rank hopping with distinct left/right nullspaces (rank r).
    u = _random_unitary(rng, width)[:, :r]
    v = _random_unitary(rng, width)[:, :r]
    sv = rng.uniform(0.6, 1.3, size=r)
    b_low = (u * sv) @ v.conj().T

    # 3. Corank-1 hopping (single zero singular value).
    u3 = _random_unitary(rng, width)
    v3 = _random_unitary(rng, width)
    sv3 = rng.uniform(0.5, 1.2, size=width)
    sv3[-1] = 0.0
    b_corank1 = (u3 * sv3) @ v3.conj().T

    # 4. Rank-1 outer-product hopping.
    u1 = rng.normal(size=(width, 1)) + 1j * rng.normal(size=(width, 1))
    v1 = rng.normal(size=(width, 1)) + 1j * rng.normal(size=(width, 1))
    b_rank1 = (1.0 / width) * (u1 @ v1.conj().T)

    # 5. Zero hopping (rank 0, Sigma == 0).
    b_zero = np.zeros((width, width), dtype=np.complex128)

    bs = np.stack([b_sub, b_low, b_corank1, b_rank1, b_zero])
    hs = np.broadcast_to(h_base, bs.shape).copy()
    return hs, bs, _kwant_ref(hs, bs)


@functools.lru_cache(maxsize=None)
def _reversed_pairs_case(width, pairs=3):
    rng = np.random.default_rng(3000 + width)
    hs, bs = [], []
    for _ in range(pairs):
        a = rng.normal(size=(width, width)) + 1j * rng.normal(size=(width, width))
        h = (0.3 / np.sqrt(width)) * (a + _adj(a))
        b = -(
            np.diag(np.exp(1j * np.linspace(-0.7, 0.9, width)))
            + (0.25 / np.sqrt(width))
            * (rng.normal(size=(width, width)) + 1j * rng.normal(size=(width, width)))
        )
        hs.extend([h, h])
        bs.extend([b, b.conj().T])
    h_arr = np.stack(hs)
    b_arr = np.stack(bs)
    return h_arr, b_arr, _kwant_ref(h_arr, b_arr)


@functools.lru_cache(maxsize=None)
def _mixed_batch_scales_case():
    scales = np.array([1e-5, 1e-3, 1e-1, 1.0, 10.0, 1e2], dtype=np.float64)
    width = 12
    rng = np.random.default_rng(4000)
    a = rng.normal(size=(width, width)) + 1j * rng.normal(size=(width, width))
    h0 = (0.3 / np.sqrt(width)) * (a + _adj(a))
    b0 = -np.eye(width, dtype=np.complex128) + (0.2 / np.sqrt(width)) * (
        rng.normal(size=(width, width)) + 1j * rng.normal(size=(width, width))
    )
    h = scales[:, None, None] * h0
    b = scales[:, None, None] * b0
    return scales, h, b, _kwant_ref(h, b)


@functools.lru_cache(maxsize=None)
def _mixed_internal_scales_case():
    width = 16
    n = 4
    rng = np.random.default_rng(4001)
    d_scale = np.concatenate([np.full(width // 2, 1.0), np.full(width - width // 2, 1e-2)])
    hs, bs = [], []
    for _ in range(n):
        q = _random_unitary(rng, width)
        a = rng.normal(size=(width, width)) + 1j * rng.normal(size=(width, width))
        a = (a + _adj(a)) / (2.0 * np.sqrt(width))
        h_diag = np.diag(d_scale * np.linspace(-0.4, 0.4, width))
        h_core = h_diag + 0.05 * (d_scale[:, None] * a * d_scale[None, :])
        b_noise = (rng.normal(size=(width, width)) + 1j * rng.normal(size=(width, width))) / np.sqrt(width)
        b_core = -np.diag(d_scale * np.exp(1j * np.linspace(0.0, 1.0, width))) + 0.1 * (
            d_scale[:, None] * b_noise
        )
        h = q @ h_core @ q.conj().T
        h = 0.5 * (h + h.conj().T)
        b = q @ b_core @ q.conj().T
        hs.append(h)
        bs.append(b)
    h_arr = np.stack(hs)
    b_arr = np.stack(bs)
    return h_arr, b_arr, _kwant_ref(h_arr, b_arr)


@functools.lru_cache(maxsize=None)
def _analytic_threshold_case():
    width = 12
    rng = np.random.default_rng(5000)
    q = _random_unitary(rng, width)
    eps = np.linspace(-1.5, 1.5, width)
    t_mag = np.linspace(0.6, 1.3, width)
    t_phase = np.linspace(-0.8, 0.9, width)
    t_vec = -t_mag * np.exp(1j * t_phase)
    h_base = q @ np.diag(eps) @ q.conj().T
    h_base = 0.5 * (h_base + h_base.conj().T)
    b_base = q @ np.diag(t_vec) @ q.conj().T
    e_thresh = eps[5] + 2.0 * t_mag[5]
    offsets = (-1e-2, -1e-4, -1e-6, 1e-6, 1e-4, 1e-2)
    eye = np.eye(width, dtype=np.complex128)
    h = np.stack([h_base - (e_thresh + off) * eye for off in offsets])
    b = np.broadcast_to(b_base, h.shape).copy()
    return h, b, _kwant_ref(h, b)


@functools.lru_cache(maxsize=None)
def _rashba_threshold_case():
    syst, calls = problem("rashba12", 1)
    lead = syst.leads[0]
    p = calls[0]["params"]
    h_cell = np.asarray(lead.cell_hamiltonian(params=p), dtype=np.complex128)
    b_hop = np.asarray(lead.inter_cell_hopping(params=p), dtype=np.complex128)

    def band4(k):
        hk = h_cell + b_hop * np.exp(1j * k) + b_hop.conj().T * np.exp(-1j * k)
        return float(np.linalg.eigvalsh(hk)[4])

    opt = minimize_scalar(band4, bounds=(-0.2, 0.2), method="bounded", options={"xatol": 1e-14})
    e_thresh = float(opt.fun)
    offsets = (-1e-2, -1e-4, -1e-6, 1e-6, 1e-4, 1e-2)
    eye = np.eye(len(h_cell), dtype=np.complex128)
    h = np.stack([h_cell - (e_thresh + off) * eye for off in offsets])
    b = np.broadcast_to(b_hop, h.shape).copy()
    return h, b, _kwant_ref(h, b)


@functools.lru_cache(maxsize=None)
def _closed_bands_case(width):
    rng = np.random.default_rng(6000 + width)
    q = _random_unitary(rng, width)
    a = rng.normal(size=(width, width)) + 1j * rng.normal(size=(width, width))
    diag_clusters = np.concatenate([np.full(width // 2, -4.0), np.full(width - width // 2, 4.0)])
    h_core = np.diag(diag_clusters) + (0.2 / np.sqrt(width)) * (a + _adj(a))
    b_core = (0.35 / np.sqrt(width)) * (
        rng.normal(size=(width, width)) + 1j * rng.normal(size=(width, width))
    ) - 0.5 * np.eye(width, dtype=np.complex128)
    h_base = q @ h_core @ q.conj().T
    h_base = 0.5 * (h_base + h_base.conj().T)
    b_base = q @ b_core @ q.conj().T
    eye = np.eye(width, dtype=np.complex128)
    # Below all bands (H > 0), inside internal bulk gap (H indefinite), above all bands (H < 0).
    h = np.stack([h_base - e * eye for e in (-9.0, 0.0, 9.0)])
    b = np.broadcast_to(b_base, h.shape).copy()
    return h, b, _kwant_ref(h, b)


@functools.lru_cache(maxsize=None)
def _rashba_problem_case(case_name, n_points=6):
    syst, calls = problem(case_name, n_points)
    hs, bs = [], []
    for call in calls:
        params = call["params"]
        energy = call["energy"]
        for lead in syst.leads:
            h_cell = np.asarray(lead.cell_hamiltonian(params=params), dtype=np.complex128)
            b_hop = np.asarray(lead.inter_cell_hopping(params=params), dtype=np.complex128)
            hs.append(h_cell - energy * np.eye(len(h_cell), dtype=np.complex128))
            bs.append(b_hop)
    h = np.stack(hs)
    b = np.stack(bs)
    return h, b, _kwant_ref(h, b)


@pytest.mark.parametrize("width,n", [(5, 8), (8, 8), (13, 8), (24, 6), (48, 6), (96, 4)])
def test_random_complex_nonuniform_couplings(xp, width, n):
    h, b, ref = _random_nonuniform_case(width, n)
    _run_and_check(h, b, ref, xp, max_fallbacks=n // 2 - 1)


@pytest.mark.parametrize("width", [7, 16])
def test_dense_arbitrary_complex_hoppings(xp, width):
    h, b, ref = _dense_arbitrary_case(width, 6)
    _run_and_check(h, b, ref, xp, max_fallbacks=2)


def test_single_block_and_xp_array_inputs(xp):
    h, b, ref = _random_nonuniform_case(9, 2)
    _run_and_check(h[:1], b[:1], ref[:1], xp, pass_xp_arrays=True)


@pytest.mark.parametrize("width", [6, 16, 48])
def test_rank_deficient_contacts(xp, width):
    h, b, ref = _rank_deficient_case(width)
    _run_and_check(h, b, ref, xp)


@pytest.mark.parametrize("width", [5, 16, 48])
def test_reversed_orientation_pairs(xp, width):
    h, b, ref = _reversed_pairs_case(width)
    # Confirm forward/reversed self-energies are genuinely distinct.
    for i in range(0, len(h), 2):
        assert np.max(np.abs(ref[i] - ref[i + 1])) > 1e-2
    _run_and_check(h, b, ref, xp, max_fallbacks=len(h) // 2 - 1)


def test_mixed_scales(xp):
    scales, h, b, ref = _mixed_batch_scales_case()
    got, _ = _run_and_check(h, b, ref, xp, max_fallbacks=len(h) // 2 - 1)
    np.testing.assert_allclose(
        got / scales[:, None, None],
        ref / scales[:, None, None],
        rtol=0.0,
        atol=1e-8,
    )

    h_int, b_int, ref_int = _mixed_internal_scales_case()
    _run_and_check(h_int, b_int, ref_int, xp)


def test_selected_channel_thresholds(xp):
    for h, b, ref in (_analytic_threshold_case(), _rashba_threshold_case()):
        # Verify the fixture actually straddles a channel opening/closing.
        n_before = len(kwant.physics.modes(h[0], b[0])[0].velocities) // 2
        n_after = len(kwant.physics.modes(h[-1], b[-1])[0].velocities) // 2
        assert n_before != n_after
        _run_and_check(h, b, ref, xp)


@pytest.mark.parametrize("width", [5, 16, 48, 96])
def test_closed_bands(xp, width):
    h, b, ref = _closed_bands_case(width)
    got, _ = _run_and_check(h, b, ref, xp)
    # All modes evanescent => self-energy must be Hermitian (Gamma = 0).
    np.testing.assert_allclose(got, _adj(got), rtol=0.0, atol=1e-8)


@pytest.mark.parametrize("case_name,expected_width", [("rashba12", 48), ("rashba", 96)])
def test_rashba_benchmark_leads(xp, case_name, expected_width):
    h, b, ref = _rashba_problem_case(case_name, n_points=6)
    assert h.shape == (12, expected_width, expected_width)
    _run_and_check(h, b, ref, xp, max_fallbacks=len(h) // 2 - 1)
