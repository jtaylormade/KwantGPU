"""Tests for Scan.batch_devices multi-device ML batching and DLPack interop."""
import math
import kwant
import numpy as np
import pytest
from kwant.builder import HoppingKind

import kwantgpu as kg
import majorana
import standard_models as sm
from test_kwantgpu import cuda


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=cuda)])
def backend(monkeypatch, request):
    monkeypatch.setenv("KWANTGPU_BACKEND", request.param)
    return request.param


def _reference_transmissions(system, energy, params, *, check_hermiticity=True):
    """Build exact sector transmission matrix (N_i - R_ii on diagonal) from stock Kwant."""
    s = kwant.smatrix(system, energy, params=params, check_hermiticity=check_hermiticity)
    sectors = [(i, j) for i, sizes in enumerate(s.leads_block_sizes) for j in range(len(sizes))]
    t = np.array([[s.transmission(a, b) for b in sectors] for a in sectors], dtype=float)
    diag = np.diag_indices(len(sectors))
    t[diag] = np.concatenate(s.leads_block_sizes) - t[diag]
    return t


def _apply_majorana_delta(n, pot_delta, *, mat_term=None, full_delta=None, eta=1e-4, physical=False):
    """Build a stock Majorana wire with exact per-site interior onsite perturbations."""
    lat = kwant.lattice.chain(majorana.A_NM, norbs=4)
    t, alpha = majorana.T_MEV, majorana.ALPHA_R
    hopping = -t * majorana.TAU_Z - 1j * alpha * majorana.TAU_Z_SIGMA_Y

    def barrier_onsite(site, mu, vz):
        return (2.0 * t - mu + 10.0) * majorana.TAU_Z + vz * majorana.SIGMA_X

    def interior_onsite(site, mu, vz, s0r, s0i, sxr, sxi):
        k = site.tag[0] - 2
        base = (
            (2.0 * t - mu) * majorana.TAU_Z
            + vz * majorana.SIGMA_X
            + (s0r + 1j * (s0i - eta)) * majorana.I4
            + (sxr + 1j * sxi) * majorana.TAU_X
        )
        if full_delta is not None:
            return base + full_delta[k]
        return base + pot_delta[k] * (majorana.TAU_Z if mat_term is None else mat_term)

    def lead_onsite(site, vz):
        return (2.0 * t - 25.0) * majorana.TAU_Z + vz * majorana.SIGMA_X

    syst = kwant.Builder()
    for i in (0, 1, n - 2, n - 1):
        syst[lat(i)] = barrier_onsite
    for i in range(2, n - 2):
        syst[lat(i)] = interior_onsite
    syst[lat.neighbors()] = hopping
    for step in (-majorana.A_NM, majorana.A_NM):
        lead = kwant.Builder(kwant.TranslationalSymmetry((step,)), conservation_law=-majorana.TAU_Z)
        lead[lat(0)] = lead_onsite
        lead[lat(0), lat(1)] = hopping
        syst.attach_lead(lead)
    return syst.finalized()


def _make_strip(width=8, length=12, *, parameterized=False, delta_by_pos=None):
    """2D square-lattice strip (diagonal-packed chain path)."""
    lat = kwant.lattice.square(norbs=1)
    syst = kwant.Builder()
    if parameterized:
        def onsite(site, vg):
            val = 4.0 + vg
            if delta_by_pos is not None:
                key = (int(round(site.pos[0])), int(round(site.pos[1])))
                if key in delta_by_pos:
                    val = val + delta_by_pos[key]
            return val
        syst[(lat(x, y) for x in range(length) for y in range(width))] = onsite
    elif delta_by_pos is not None:
        for x in range(length):
            for y in range(width):
                syst[lat(x, y)] = 4.0 + delta_by_pos.get((x, y), 0.0)
    else:
        syst[(lat(x, y) for x in range(length) for y in range(width))] = 4.0
    syst[lat.neighbors()] = -1.0
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
    lead[(lat(0, y) for y in range(width))] = 4.0
    lead[lat.neighbors()] = -1.0
    syst.attach_lead(lead)
    syst.attach_lead(lead.reversed())
    return syst.finalized()


def _strip_delta_by_pos(strip, delta_map):
    return {(int(round(strip.sites[i].pos[0])), int(round(strip.sites[i].pos[1]))): v
            for i, v in delta_map.items()}


def _make_rashba_perturbed(width, base_vg, delta_sites, *, full_delta=None, mat_term=None):
    """Build stock rashba_system with exact per-site onsite deltas added."""
    lat = kwant.lattice.square(norbs=4)
    base = np.kron(sm._EPS, sm._S0) + sm._ZEEMAN * np.kron(np.eye(2), sm._SZ)
    eye = np.eye(4, dtype=complex)
    cx, cy = (width - 1) / 2, (width - 1) / 2
    sigma = width / 6

    def onsite(site, vg):
        x, y = site.pos
        key = (int(round(x)), int(round(y)))
        val = base + vg * sm._bump(x, y, cx, cy - width / 6, sigma, sigma) * eye
        if full_delta is not None and key in full_delta:
            return val + full_delta[key]
        if delta_sites is not None and key in delta_sites:
            return val + delta_sites[key] * (eye if mat_term is None else mat_term)
        return val

    def hop_x(a, b, alpha):
        return sm._rashba_hops(alpha)[0]

    def hop_y(a, b, alpha):
        return sm._rashba_hops(alpha)[1]

    syst = kwant.Builder()
    syst[(lat(x, y) for x in range(width) for y in range(width))] = onsite
    syst[HoppingKind((1, 0), lat)] = hop_x
    syst[HoppingKind((0, 1), lat)] = hop_y
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
    lead[(lat(0, y) for y in range(width))] = base
    lead[HoppingKind((1, 0), lat)] = hop_x
    lead[HoppingKind((0, 1), lat)] = hop_y
    syst.attach_lead(lead)
    syst.attach_lead(lead.reversed())
    return syst.finalized()


def _make_hall_perturbed(width, delta_by_pos):
    """Build stock hall_system with exact per-site onsite deltas added."""
    w = int(width)
    length = 2 * w
    lat = kwant.lattice.square(norbs=1)
    cx, cy = (length - 1) / 2, (w - 1) / 2

    def onsite(site):
        x, y = site.pos
        key = (int(round(x)), int(round(y)))
        val = 4.0 + sm.HALL_BUMP * sm._bump(x, y, cx + w / 6, cy - w / 8, w / 6, w / 6)
        if key in delta_by_pos:
            val = val + delta_by_pos[key]
        return val

    def hop_x(a, b, phi):
        return -np.exp(-1j * phi * b.pos[1])

    def hop_x_probe(a, b, phi):
        return -np.exp(-1j * phi * (w - 1))

    syst = kwant.Builder()
    syst[(lat(x, y) for x in range(length) for y in range(w))] = onsite
    syst[HoppingKind((1, 0), lat)] = hop_x
    syst[HoppingKind((0, 1), lat)] = -1.0

    for sym in ((-1, 0), (1, 0)):
        lead = kwant.Builder(kwant.TranslationalSymmetry(sym))
        lead[(lat(0, y) for y in range(w))] = 4.0
        lead[HoppingKind((1, 0), lat)] = hop_x
        lead[HoppingKind((0, 1), lat)] = -1.0
        syst.attach_lead(lead)

    wt = w // 2
    x0 = (length - wt) // 2
    probe = kwant.Builder(kwant.TranslationalSymmetry((0, 1)))
    probe[(lat(x, 0) for x in range(x0, x0 + wt))] = 4.0
    probe[HoppingKind((1, 0), lat)] = hop_x_probe
    probe[HoppingKind((0, 1), lat)] = -1.0
    syst.attach_lead(probe)
    return syst.finalized()


def _random_hermitian(rng, shape):
    re = rng.standard_normal(shape)
    im = rng.standard_normal(shape)
    m = re + 1j * im
    return 0.5 * (m + m.swapaxes(-1, -2).conj())


def test_majorana_scalar_and_matrix(backend):
    n = 16
    wire = majorana.make_wire(n=n, disorder=0.0, eta=1e-4)
    scan = kg.Scan(wire, affine=True, check_hermiticity=False)
    # Use site tags to find exact interior site indices.
    interior = np.array([i for i, s in enumerate(wire.sites) if 2 <= s.tag[0] < n - 2], dtype=np.intp)
    assert len(interior) == n - 4

    rng = np.random.default_rng(123)
    b = 5
    p0 = majorana.point(mu=0.5, vz=0.8, energy=0.0)
    V = 0.6 * rng.standard_normal((b, len(interior)))

    got = scan.batch_devices(
        0.0, params=p0, onsite_deltas=V, sites=interior, matrix_term=majorana.TAU_Z)
    assert got.shape == (b, 4, 4)
    assert scan.stats["backend"] == backend
    assert scan.stats["lead_groups"] == 1
    assert scan.stats["delta_mode"] == "scalar_site"

    for bi in range(b):
        # Map site index order back to tag order for reference wire.
        pot = np.zeros(n - 4)
        for col, sidx in enumerate(interior):
            pot[wire.sites[sidx].tag[0] - 2] = V[bi, col]
        ref_sys = _apply_majorana_delta(n, pot, mat_term=majorana.TAU_Z)
        expected = _reference_transmissions(ref_sys, 0.0, p0, check_hermiticity=False)
        np.testing.assert_allclose(got[bi], expected, rtol=0.0, atol=1e-8)

    # Full (B, K, 4, 4) Hermitian matrix perturbations.
    M = 0.15 * _random_hermitian(rng, (3, len(interior), 4, 4))
    got_m = scan.batch_devices(0.0, params=p0, onsite_deltas=M, sites=interior)
    assert got_m.shape == (3, 4, 4)
    assert scan.stats["delta_mode"] == "matrix_site"
    for bi in range(3):
        fd = np.zeros((n - 4, 4, 4), dtype=complex)
        for col, sidx in enumerate(interior):
            fd[wire.sites[sidx].tag[0] - 2] = M[bi, col]
        ref_sys = _apply_majorana_delta(n, None, full_delta=fd)
        expected = _reference_transmissions(ref_sys, 0.0, p0, check_hermiticity=False)
        np.testing.assert_allclose(got_m[bi], expected, rtol=0.0, atol=1e-8)


def test_strip_diagonal_packed_clean_and_param(backend):
    strip = _make_strip(width=8, length=12, parameterized=False)
    scan = kg.Scan(strip, affine=True)
    rng = np.random.default_rng(7)
    b = 6
    n_sites = len(strip.sites)
    V = 0.4 * rng.standard_normal((b, n_sites))
    energy = 1.65

    got = scan.batch_devices(energy, onsite_deltas=V)
    assert got.shape == (b, 2, 2)
    assert scan.stats["backend"] == backend
    assert scan.stats["lead_groups"] == 1

    for bi in range(b):
        by_pos = _strip_delta_by_pos(strip, {i: V[bi, i] for i in range(n_sites)})
        ref_sys = _make_strip(width=8, length=12, delta_by_pos=by_pos)
        expected = _reference_transmissions(ref_sys, energy, {})
        np.testing.assert_allclose(got[bi], expected, rtol=0.0, atol=1e-8)

    # Subset of sites and non-parameterized Scan(strip) default constructor.
    scan_plain = kg.Scan(strip)
    sub = np.array([3, 17, 42, 70, n_sites - 1], dtype=np.intp)
    V_sub = 0.5 * rng.standard_normal((4, len(sub)))
    got_sub = scan_plain.batch_devices(energy, onsite_deltas=V_sub, sites=sub)
    for bi in range(4):
        by_pos = _strip_delta_by_pos(strip, {int(sub[k]): V_sub[bi, k] for k in range(len(sub))})
        ref_sys = _make_strip(width=8, length=12, delta_by_pos=by_pos)
        expected = _reference_transmissions(ref_sys, energy, {})
        np.testing.assert_allclose(got_sub[bi], expected, rtol=0.0, atol=1e-8)


def test_rashba12_btri_scalar_orb_and_matrix(backend):
    w = 12
    syst = sm.rashba_system(w)
    scan = kg.Scan(syst, compile=True)
    e0 = -2.4
    p0 = dict(alpha=0.5, vg=1.5)
    n_sites = len(syst.sites)
    n_orbs = 4 * n_sites
    rng = np.random.default_rng(19)
    b = 4

    # Confirm btri packed layout is active.
    smap = scan.site_map(params=p0)
    assert smap["width"] == 4 * w
    assert smap["n_sites"] == n_sites
    assert smap["n_orbitals"] == n_orbs

    # 1. Scalar per-site (B, N_sites).
    V = 0.5 * rng.standard_normal((b, n_sites))
    got = scan.batch_devices(e0, params=p0, onsite_deltas=V)
    assert got.shape == (b, 2, 2)
    assert scan.stats["delta_mode"] == "scalar_site"
    for bi in range(b):
        by_pos = {(int(round(syst.sites[i].pos[0])), int(round(syst.sites[i].pos[1]))): V[bi, i]
                  for i in range(n_sites)}
        ref_sys = _make_rashba_perturbed(w, p0["vg"], by_pos)
        expected = _reference_transmissions(ref_sys, e0, p0)
        np.testing.assert_allclose(got[bi], expected, rtol=0.0, atol=1e-8)

    # 2. Full Hermitian matrix per-site (B, N_sites, 4, 4).
    M = 0.1 * _random_hermitian(rng, (b, n_sites, 4, 4))
    got_m = scan.batch_devices(e0, params=p0, onsite_deltas=M)
    assert got_m.shape == (b, 2, 2)
    assert scan.stats["delta_mode"] == "matrix_site"
    for bi in range(b):
        by_pos = {(int(round(syst.sites[i].pos[0])), int(round(syst.sites[i].pos[1]))): M[bi, i]
                  for i in range(n_sites)}
        ref_sys = _make_rashba_perturbed(w, p0["vg"], None, full_delta=by_pos)
        expected = _reference_transmissions(ref_sys, e0, p0)
        np.testing.assert_allclose(got_m[bi], expected, rtol=0.0, atol=1e-8)

    # 3. Diagonal per-orbital (B, N_orbitals).
    D = 0.3 * rng.standard_normal((2, n_orbs))
    got_d = scan.batch_devices(e0, params=p0, onsite_deltas=D)
    assert got_d.shape == (2, 2, 2)
    assert scan.stats["delta_mode"] == "diag_orb"
    for bi in range(2):
        by_pos = {(int(round(syst.sites[i].pos[0])), int(round(syst.sites[i].pos[1]))):
                  np.diag(D[bi, 4 * i:4 * i + 4]) for i in range(n_sites)}
        ref_sys = _make_rashba_perturbed(w, p0["vg"], None, full_delta=by_pos)
        expected = _reference_transmissions(ref_sys, e0, p0)
        np.testing.assert_allclose(got_d[bi], expected, rtol=0.0, atol=1e-8)


@pytest.mark.parametrize("width,energy", [(12, 1.37), (24, 0.944512)])
def test_hall_multiterminal_btri_side(backend, width, energy):
    syst = sm.hall_system(width)
    scan = kg.Scan(syst, compile=True)
    p0 = dict(phi=0.055)
    n_sites = len(syst.sites)
    rng = np.random.default_rng(100 + width)
    b = 3
    V = 0.35 * rng.standard_normal((b, n_sites))

    got = scan.batch_devices(energy, params=p0, onsite_deltas=V)
    assert got.shape == (b, 3, 3)
    assert scan.plan.side_info is not None
    assert scan.plan._packed_btri is not None
    assert scan.stats["backend"] == backend

    for bi in range(b):
        by_pos = {(int(round(syst.sites[i].pos[0])), int(round(syst.sites[i].pos[1]))): V[bi, i]
                  for i in range(n_sites)}
        ref_sys = _make_hall_perturbed(width, by_pos)
        expected = _reference_transmissions(ref_sys, energy, p0)
        np.testing.assert_allclose(got[bi], expected, rtol=0.0, atol=1e-8)


def test_multi_energy_and_params_broadcast(backend):
    w = 12
    syst = sm.rashba_system(w)
    scan = kg.Scan(syst, compile=True)
    n_sites = len(syst.sites)
    rng = np.random.default_rng(33)
    b = 3
    V = 0.3 * rng.standard_normal((b, n_sites))

    # 1. Vector of energies, single params dict.
    energies = [-2.55, -2.4, -2.25]
    p0 = dict(alpha=0.5, vg=1.2)
    got_e = scan.batch_devices(energies, params=p0, onsite_deltas=V)
    assert got_e.shape == (b, len(energies), 2, 2)
    for bi in range(b):
        by_pos = {(int(round(syst.sites[i].pos[0])), int(round(syst.sites[i].pos[1]))): V[bi, i]
                  for i in range(n_sites)}
        ref_sys = _make_rashba_perturbed(w, p0["vg"], by_pos)
        for ei, e in enumerate(energies):
            expected = _reference_transmissions(ref_sys, e, p0)
            np.testing.assert_allclose(got_e[bi, ei], expected, rtol=0.0, atol=1e-8)

    # 2. Vector of params, single energy.
    pts = [dict(alpha=0.35, vg=0.5), dict(alpha=0.65, vg=1.8)]
    got_p = scan.batch_devices(-2.4, params=pts, onsite_deltas=V)
    assert got_p.shape == (b, len(pts), 2, 2)
    for bi in range(b):
        by_pos = {(int(round(syst.sites[i].pos[0])), int(round(syst.sites[i].pos[1]))): V[bi, i]
                  for i in range(n_sites)}
        for pi, p in enumerate(pts):
            ref_sys = _make_rashba_perturbed(w, p["vg"], by_pos)
            expected = _reference_transmissions(ref_sys, -2.4, p)
            np.testing.assert_allclose(got_p[bi, pi], expected, rtol=0.0, atol=1e-8)

    # 3. Matching vector of energies and params.
    got_ep = scan.batch_devices([-2.5, -2.3], params=pts, onsite_deltas=V)
    assert got_ep.shape == (b, 2, 2, 2)
    for bi in range(b):
        by_pos = {(int(round(syst.sites[i].pos[0])), int(round(syst.sites[i].pos[1]))): V[bi, i]
                  for i in range(n_sites)}
        for pi, (e, p) in enumerate(zip([-2.5, -2.3], pts)):
            ref_sys = _make_rashba_perturbed(w, p["vg"], by_pos)
            expected = _reference_transmissions(ref_sys, e, p)
            np.testing.assert_allclose(got_ep[bi, pi], expected, rtol=0.0, atol=1e-8)


def test_non_hermitian_absorbing_deltas(backend):
    # Test on Majorana (dense), strip (diagonal), Rashba12 (btri), and Hall12 (btri_side).
    rng = np.random.default_rng(77)

    # Strip
    strip = _make_strip(width=8, length=10)
    scan_s = kg.Scan(strip, check_hermiticity=True)
    n_sites = len(strip.sites)
    V_abs = 0.2 * rng.standard_normal((3, n_sites)) - 1j * (0.05 + 0.1 * rng.random((3, n_sites)))
    with pytest.raises(ValueError, match="Hermitian"):
        scan_s.batch_devices(1.6, onsite_deltas=V_abs, check_hermiticity=True)
    got_s = scan_s.batch_devices(1.6, onsite_deltas=V_abs, check_hermiticity=False)
    for bi in range(3):
        by_pos = _strip_delta_by_pos(strip, {i: V_abs[bi, i] for i in range(n_sites)})
        ref_sys = _make_strip(width=8, length=10, delta_by_pos=by_pos)
        expected = _reference_transmissions(ref_sys, 1.6, {}, check_hermiticity=False)
        np.testing.assert_allclose(got_s[bi], expected, rtol=0.0, atol=1e-8)

    # Hall12
    hall = sm.hall_system(12)
    scan_h = kg.Scan(hall, compile=True, check_hermiticity=True)
    nh = len(hall.sites)
    Vh = 0.15 * rng.standard_normal((2, nh)) - 1j * (0.03 + 0.05 * rng.random((2, nh)))
    got_h = scan_h.batch_devices(1.37, params=dict(phi=0.055), onsite_deltas=Vh, check_hermiticity=False)
    for bi in range(2):
        by_pos = {(int(round(hall.sites[i].pos[0])), int(round(hall.sites[i].pos[1]))): Vh[bi, i]
                  for i in range(nh)}
        ref_sys = _make_hall_perturbed(12, by_pos)
        expected = _reference_transmissions(ref_sys, 1.37, dict(phi=0.055), check_hermiticity=False)
        np.testing.assert_allclose(got_h[bi], expected, rtol=0.0, atol=1e-8)

    # Rashba12
    rashba = sm.rashba_system(12)
    scan_r = kg.Scan(rashba, compile=True, check_hermiticity=True)
    nr = len(rashba.sites)
    Vr = 0.15 * rng.standard_normal((2, nr)) - 1j * (0.03 + 0.05 * rng.random((2, nr)))
    got_r = scan_r.batch_devices(-2.4, params=dict(alpha=0.5, vg=1.2), onsite_deltas=Vr,
                                 check_hermiticity=False)
    for bi in range(2):
        by_pos = {(int(round(rashba.sites[i].pos[0])), int(round(rashba.sites[i].pos[1]))): Vr[bi, i]
                  for i in range(nr)}
        ref_sys = _make_rashba_perturbed(12, 1.2, by_pos)
        expected = _reference_transmissions(ref_sys, -2.4, dict(alpha=0.5, vg=1.2),
                                            check_hermiticity=False)
        np.testing.assert_allclose(got_r[bi], expected, rtol=0.0, atol=1e-8)


@cuda
def test_btri_fallback_uses_perturbed_formed(monkeypatch):
    """Trigger invert_small failure on a perturbed sample and verify exactness vs Kwant."""
    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda")
    w = 12
    syst = sm.rashba_system(w)
    scan = kg.Scan(syst, compile=True)
    e0 = -2.4
    p0 = dict(alpha=0.5, vg=1.0)
    n_sites = len(syst.sites)
    rng = np.random.default_rng(55)
    V = 0.3 * rng.standard_normal((3, n_sites))
    # Huge perturbation on slice 1 creates extreme condition number (>1e4) in Thomas factor,
    # triggering btri_join ok==0 fallback on sample 1!
    for i, s in enumerate(syst.sites):
        if int(round(s.pos[0])) == 1 and int(round(s.pos[1])) == 3:
            V[1, i] = 1e6
        if int(round(s.pos[0])) == 1 and int(round(s.pos[1])) == 4:
            V[1, i] = -1e-2

    # Spy on block_tridiag_join to guarantee the ok==0 fallback actually fired.
    import _kwantgpu.block_cuda as bc
    orig_join = bc.block_tridiag_join
    saw_fail = []

    def spy_join(*args, **kwargs):
        edges, ok = orig_join(*args, **kwargs)
        saw_fail.append(int((ok == 0).sum()))
        return edges, ok

    monkeypatch.setattr(bc, "block_tridiag_join", spy_join)
    got = scan.batch_devices(e0, params=p0, onsite_deltas=V)
    assert saw_fail and sum(saw_fail) > 0, "Expected btri_join ok==0 fallback to trigger"
    for bi in range(3):
        by_pos = {(int(round(syst.sites[i].pos[0])), int(round(syst.sites[i].pos[1]))): V[bi, i]
                  for i in range(n_sites)}
        ref_sys = _make_rashba_perturbed(w, p0["vg"], by_pos)
        expected = _reference_transmissions(ref_sys, e0, p0)
        np.testing.assert_allclose(got[bi], expected, rtol=0.0, atol=1e-7)


@cuda
def test_zero_copy_cupy_and_dlpack(monkeypatch):
    import cupy as cp
    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda")

    class _DLPackWrapper:
        def __init__(self, arr):
            self._arr = arr

        def __dlpack__(self, *args, **kwargs):
            return self._arr.__dlpack__(*args, **kwargs)

        def __dlpack_device__(self):
            return self._arr.__dlpack_device__()

    w = 12
    syst = sm.rashba_system(w)
    scan = kg.Scan(syst, compile=True)
    e0 = -2.4
    p0 = dict(alpha=0.5, vg=1.2)
    n_sites = len(syst.sites)
    rng = np.random.default_rng(99)
    V_np = 0.4 * rng.standard_normal((8, n_sites))
    V_cp = cp.asarray(V_np)

    out_np = scan.batch_devices(e0, params=p0, onsite_deltas=V_np, out="numpy")
    assert isinstance(out_np, np.ndarray)

    out_cp = scan.batch_devices(e0, params=p0, onsite_deltas=V_cp, out="cupy")
    assert isinstance(out_cp, cp.ndarray)
    np.testing.assert_allclose(cp.asnumpy(out_cp), out_np, rtol=0.0, atol=1e-12)

    out_dl = scan.batch_devices(e0, params=p0, onsite_deltas=_DLPackWrapper(V_cp), out="dlpack")
    assert hasattr(out_dl, "__dlpack__")
    rt = cp.from_dlpack(out_dl)
    assert rt.data.ptr == out_dl.data.ptr  # strictly zero-copy on GPU
    np.testing.assert_allclose(cp.asnumpy(rt), out_np, rtol=0.0, atol=1e-12)


def test_edge_cases_and_validation(backend):
    strip = _make_strip(width=8, length=10)
    scan = kg.Scan(strip, affine=True)
    n_sites = len(strip.sites)
    rng = np.random.default_rng(2026)

    # B = 1 and onsite_deltas = None.
    V1 = 0.2 * rng.standard_normal((1, n_sites))
    t1 = scan.batch_devices(1.6, onsite_deltas=V1)
    assert t1.shape == (1, 2, 2)
    t0 = scan.batch_devices(1.6, onsite_deltas=None)
    assert t0.shape == (1, 2, 2)
    np.testing.assert_allclose(t0[0], _reference_transmissions(strip, 1.6, {}), rtol=0.0, atol=1e-8)

    # Forced tiny chunk_bytes triggers multi-chunk execution identically.
    V_many = 0.2 * rng.standard_normal((10, n_sites))
    ref = scan.batch_devices(1.6, onsite_deltas=V_many)
    chunked = scan.batch_devices(1.6, onsite_deltas=V_many, chunk_bytes=1)
    assert scan.stats["chunk_samples"] == 1
    np.testing.assert_allclose(chunked, ref, rtol=0.0, atol=1e-12)

    # Validation errors.
    with pytest.raises(ValueError):
        scan.batch_devices(1.6, onsite_deltas=np.zeros((2, n_sites + 5)))
    with pytest.raises(ValueError):
        scan.batch_devices(1.6, onsite_deltas=np.zeros(n_sites))
    with pytest.raises(ValueError):
        scan.batch_devices(1.6, onsite_deltas=np.zeros((0, n_sites)))
    with pytest.raises(ValueError):
        scan.batch_devices(1.6, onsite_deltas=V1, sites=[0, 0])
    with pytest.raises(ValueError):
        scan.batch_devices(1.6, onsite_deltas=V1, sites=[n_sites])
    with pytest.raises(ValueError):
        scan.batch_devices(1.6, onsite_deltas=V1, out="invalid")
    with pytest.raises(ValueError):
        scan.batch_devices([1.5, 1.6], params=[{}, {}, {}], onsite_deltas=V1)
    with pytest.raises(ValueError):
        scan.batch_devices(1.6, onsite_deltas=np.zeros((1, n_sites, 1, 1)), matrix_term=np.eye(1))
    with pytest.raises(ValueError):
        bad = V1.copy()
        bad[0, 0] = np.nan
        scan.batch_devices(1.6, onsite_deltas=bad)

    # Unsupported non-chain topology raises NotImplementedError cleanly.
    lat = kwant.lattice.square(norbs=1)
    blob = kwant.Builder()
    blob[(lat(x, y) for x in range(4) for y in range(4))] = 4.0
    blob[lat.neighbors()] = -1.0
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
    lead[(lat(0, y) for y in range(4))] = 4.0
    lead[lat.neighbors()] = -1.0
    blob.attach_lead(lead)
    # 1-lead system has no 2-terminal or multi-terminal chain.
    scan_bad = kg.Scan(blob.finalized(), affine=True)
    with pytest.raises(NotImplementedError):
        scan_bad.batch_devices(1.6, onsite_deltas=np.zeros((2, 16)))


def test_dense_non_btri_multiterminal(backend):
    """Multi-terminal chain with diagonal hoppings falls back to dense _reduce_side."""
    from test_multiterminal_chain import _three_terminal_custom_probe
    syst = _three_terminal_custom_probe(width=8, length=10, x0=4, wt=3, diagonal_hop=True)
    scan = kg.Scan(syst, compile=True)
    p0 = dict(vg=0.35)
    e0 = 1.65
    n_sites = len(syst.sites)
    rng = np.random.default_rng(314)
    V = 0.25 * rng.standard_normal((3, n_sites))
    got = scan.batch_devices(e0, params=p0, onsite_deltas=V)
    assert got.shape == (3, 3, 3)
    assert scan.plan._packed_btri is None
    assert scan.plan.side_info is not None

    for bi in range(3):
        lat = kwant.lattice.square(norbs=1)
        by_pos = {(int(round(syst.sites[i].pos[0])), int(round(syst.sites[i].pos[1]))): V[bi, i]
                  for i in range(n_sites)}

        def onsite(site, vg):
            x, y = site.pos
            return 4.0 + vg * (0.15 * np.sin(0.5 * x) + 0.1 * np.cos(0.4 * y)) + by_pos[(int(round(x)), int(round(y)))]

        b = kwant.Builder()
        b[(lat(x, y) for x in range(10) for y in range(8))] = onsite
        b[HoppingKind((1, 0), lat)] = -1.0
        b[HoppingKind((0, 1), lat)] = -1.0
        b[HoppingKind((1, 1), lat)] = -0.15
        b[HoppingKind((1, -1), lat)] = -0.12
        for sym in ((-1, 0), (1, 0)):
            lead = kwant.Builder(kwant.TranslationalSymmetry(sym))
            lead[(lat(0, y) for y in range(8))] = 4.0
            lead[HoppingKind((1, 0), lat)] = -1.0
            lead[HoppingKind((0, 1), lat)] = -1.0
            lead[HoppingKind((1, 1), lat)] = -0.15
            lead[HoppingKind((1, -1), lat)] = -0.12
            b.attach_lead(lead)
        probe = kwant.Builder(kwant.TranslationalSymmetry((0, 1)))
        probe[(lat(x, 0) for x in range(4, 7))] = 4.0
        probe[HoppingKind((1, 0), lat)] = -1.0
        probe[HoppingKind((0, 1), lat)] = -1.0
        b.attach_lead(probe)
        expected = _reference_transmissions(b.finalized(), e0, p0)
        np.testing.assert_allclose(got[bi], expected, rtol=0.0, atol=1e-8)


@pytest.mark.parametrize("gate", [math.sin, float, lambda v: v if v > .1 else .1])
@pytest.mark.parametrize("compile", [False, True])
def test_fixed_gate_batch(monkeypatch, gate, compile):
    from test_scan import gated_square
    monkeypatch.setenv("KWANTGPU_BACKEND", "cpu")
    system = gated_square(lambda s, V0: 4 + gate(V0))
    scan = kg.Scan(system, compile=compile)
    energies = [.8, 1.]
    points = [dict(V0=v) for v in (.2, -.3)]
    deltas = np.zeros((2, len(system.sites)))
    deltas[1] = .03
    shifted = gated_square(lambda s, V0: 4.03 + gate(V0))
    for p in points:
        got = scan.batch_devices(energies, params=[p, p.copy()], onsite_deltas=deltas)
        expected = [[_reference_transmissions(sys, e, p) for e in energies]
                    for sys in (system, shifted)]
        np.testing.assert_allclose(got, expected, atol=1e-10, rtol=0)
    with pytest.raises(NotImplementedError):
        scan.batch_devices(energies, params=points, onsite_deltas=deltas)
