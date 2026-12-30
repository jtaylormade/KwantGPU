"""Native batched cuDSS solver and general-Scan dispatch tests."""
import os

import numpy as np
import pytest

import kwant
import kwantgpu as kg
from _kwantgpu import cudss_batch
from _kwantgpu.cudss_batch import (
    BatchedCUDSS,
    batch_devices_cudss,
    scatter_batch_systems,
    transmissions_from_smatrix,
)
cuda = pytest.mark.skipif(os.environ.get("KWANT_GPU_TESTS") != "1",
                          reason="needs CUDA")

pytestmark = cuda


def _square_2d(width, length, norb=1, absorbing=0.0):
    lat = kwant.lattice.square(norbs=norb)
    syst = kwant.Builder()
    onsite = np.eye(norb) * 4.0
    device_onsite = np.eye(norb) * (4.0 - 1j * absorbing)
    syst[(lat(x, y) for x in range(length) for y in range(width))] = device_onsite
    syst[lat.neighbors()] = -np.eye(norb)
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
    lead[(lat(0, y) for y in range(width))] = onsite
    lead[lat.neighbors()] = -np.eye(norb)
    syst.attach_lead(lead)
    syst.attach_lead(lead.reversed())
    return syst.finalized()


def _square_3d(width_y, width_z, length):
    lat = kwant.lattice.cubic(norbs=1)
    syst = kwant.Builder()
    syst[(lat(x, y, z) for x in range(length)
          for y in range(width_y) for z in range(width_z))] = 6.0
    syst[lat.neighbors()] = -1.0
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0, 0)))
    lead[(lat(0, y, z) for y in range(width_y)
          for z in range(width_z))] = 6.0
    lead[lat.neighbors()] = -1.0
    syst.attach_lead(lead)
    syst.attach_lead(lead.reversed())
    return syst.finalized()


def _square_2d_magnetic(width, length, phase):
    """2D strip with a Hermitian Landau-gauge Peierls phase (lead periodic in x)."""
    lat = kwant.lattice.square(norbs=1)
    syst = kwant.Builder()
    syst[(lat(x, y) for x in range(length) for y in range(width))] = 4.0

    def hop(a, b):
        y = 0.5 * (a.pos[1] + b.pos[1])
        dx = b.pos[0] - a.pos[0]
        return -np.exp(-1j * phase * y * dx)

    syst[lat.neighbors()] = hop
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
    lead[(lat(0, y) for y in range(width))] = 4.0
    lead[lat.neighbors()] = hop
    syst.attach_lead(lead)
    syst.attach_lead(lead.reversed())
    return syst.finalized()


def _perturbed_ref(fsys, p0, *, delta=None, sites=None, matrix_term=None,
                   diag_delta=None, matrix_delta=None):
    """Build a stock Kwant FiniteSystem with onsite perturbations added."""
    b = kwant.Builder()
    sites_all = fsys.sites
    n_sites = len(sites_all)
    sel = np.arange(n_sites, dtype=np.intp) if sites is None else np.asarray(sites)
    pos = {int(s): k for k, s in enumerate(sel)}
    _, norb_raw, _ = fsys.hamiltonian_submatrix(
        params=p0, sparse=True, return_norb=True)
    norb_arr = np.asarray(norb_raw, dtype=int)
    offsets = np.r_[0, np.cumsum(norb_arr)]
    for i, site in enumerate(sites_all):
        h_ii = fsys.hamiltonian(i, i, params=p0)
        if np.ndim(h_ii) == 0:
            val = h_ii
            if delta is not None and i in pos:
                term = 1.0 if matrix_term is None else matrix_term.item()
                val = val + delta[pos[i]] * term
            if matrix_delta is not None and i in pos:
                val = val + matrix_delta[pos[i]].item()
        else:
            k = h_ii.shape[0]
            val = h_ii.copy()
            if delta is not None and i in pos:
                term = np.eye(k) if matrix_term is None else matrix_term
                val = val + delta[pos[i]] * term
            if diag_delta is not None:
                off = int(offsets[i])
                val = val + np.diag(diag_delta[off:off + k])
            if matrix_delta is not None and i in pos:
                val = val + matrix_delta[pos[i]]
        b[site] = val
    for i, j in fsys.graph:
        if i < j:
            b[sites_all[i], sites_all[j]] = fsys.hamiltonian(i, j, params=p0)
    ref = b.finalized()
    rmap = {s: idx for idx, s in enumerate(ref.sites)}
    ref.leads = list(fsys.leads)
    ref.lead_interfaces = [
        np.array([rmap[sites_all[i]] for i in iface], dtype=int)
        for iface in fsys.lead_interfaces
    ]
    ref.lead_paddings = [
        np.array([rmap[sites_all[i]] for i in pad], dtype=int)
        for pad in fsys.lead_paddings
    ]
    return ref


def _stock_t(fsys, energy, params=None, *, check_hermiticity=True):
    params = {} if params is None else params
    sm = kwant.smatrix(fsys, float(energy), params=params,
                       check_hermiticity=check_hermiticity)
    return transmissions_from_smatrix(sm)


@pytest.mark.parametrize("dim", ["2d", "3d"])
@pytest.mark.parametrize("precision", ["float64", "float32", "mixed"])
def test_general_sweep_exact(dim, precision):
    if dim == "2d":
        # width 170 > 160 forces the general path (no chain reduction).
        fsys = _square_2d(170, 3)
        energies = np.array([0.7, 1.5, 2.3])
    else:
        # 13x13 cross-section also has 169 > 160 interface orbitals.
        fsys = _square_3d(13, 13, 3)
        energies = np.array([1.0, 2.0, 3.0])
    points = [{}] * len(energies)
    scan = kg.Scan(fsys, check_hermiticity=True, precision=precision)
    got_t = scan.transmissions(energies, params=points)
    assert scan.stats["method"] == "general"
    assert scan.stats["batched_solver"] == "cudss"
    assert got_t.dtype == (np.float32 if precision == "float32" else np.float64)
    ref_t = np.stack([_stock_t(fsys, e, {}) for e in energies])
    tol = 5e-3 if precision == "float32" else 1e-10
    assert np.max(np.abs(got_t - ref_t)) <= tol

    # Full SMatrix path (Scan.__call__).
    mats = scan(energies, params=points)
    assert scan.stats["batched_solver"] == "cudss"
    for got, e in zip(mats, energies):
        ref = kwant.smatrix(fsys, float(e), params={})
        assert np.max(np.abs(got.data - ref.data)) <= tol
        if precision == "float32":
            assert got.data.dtype == np.complex64


@pytest.mark.parametrize("dim", ["2d", "3d"])
@pytest.mark.parametrize("precision", ["float64", "float32", "mixed"])
def test_general_batch_devices_exact(dim, precision):
    fsys = _square_2d(170, 3) if dim == "2d" else _square_3d(13, 13, 3)
    energy = 1.5 if dim == "2d" else 2.0
    rng = np.random.default_rng(123)
    B = 4
    deltas = (0.25 * rng.standard_normal((B, len(fsys.sites))))
    if precision == "float32":
        deltas = deltas.astype(np.float32)
    scan = kg.Scan(fsys, check_hermiticity=True, precision=precision)
    got = scan.batch_devices(energy, params={}, onsite_deltas=deltas)
    assert scan.stats["batched_solver"] == "cudss"
    assert scan.stats["delta_mode"] == "scalar_site"
    assert got.dtype == (np.float32 if precision == "float32" else np.float64)
    assert got.shape == (B, 2, 2)
    tol = 5e-3 if precision == "float32" else 1e-10
    for b in range(B):
        ref_sys = _perturbed_ref(fsys, {}, delta=deltas[b])
        ref = _stock_t(ref_sys, energy)
        assert np.max(np.abs(got[b] - ref)) <= tol


@pytest.mark.parametrize("precision", ["float64", "float32", "mixed"])
def test_general_batch_devices_modes_and_subsets(precision):
    # Multi-orbital general path: 90 sites * 2 orbitals = 180 contact orbitals.
    fsys = _square_2d(90, 2, norb=2)
    n_sites = len(fsys.sites)
    n_orbitals = 2 * n_sites
    sites_sub = np.array([0, 5, 19, n_sites - 1], dtype=np.intp)
    rng = np.random.default_rng(77)
    B = 3
    energy = 1.6
    scan = kg.Scan(fsys, check_hermiticity=True, precision=precision)
    tol = 5e-3 if precision == "float32" else 1e-10

    scalar = (0.2 * rng.standard_normal((B, n_sites))).astype(
        np.float32 if precision == "float32" else np.float64)
    got = scan.batch_devices(energy, params={}, onsite_deltas=scalar)
    assert got.shape == (B, 2, 2)
    for b in range(B):
        ref = _perturbed_ref(fsys, {}, delta=scalar[b])
        assert np.max(np.abs(got[b] - _stock_t(ref, energy))) <= tol

    # Selected sites + diagonal matrix_term.
    mat_term = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    got_sub = scan.batch_devices(energy, params={}, onsite_deltas=scalar[:, sites_sub],
                                 sites=sites_sub, matrix_term=mat_term)
    for b in range(B):
        ref = _perturbed_ref(fsys, {}, delta=scalar[b, sites_sub], sites=sites_sub,
                             matrix_term=mat_term)
        assert np.max(np.abs(got_sub[b] - _stock_t(ref, energy))) <= tol

    # Per-orbital diagonal perturbation.
    diag = (0.15 * rng.standard_normal((B, n_orbitals))).astype(
        np.float32 if precision == "float32" else np.float64)
    got_diag = scan.batch_devices(energy, params={}, onsite_deltas=diag)
    assert scan.stats["delta_mode"] == "diag_orb"
    for b in range(B):
        ref = _perturbed_ref(fsys, {}, diag_delta=diag[b])
        assert np.max(np.abs(got_diag[b] - _stock_t(ref, energy))) <= tol

    # Full 2x2 Hermitian site matrices.
    raw = rng.standard_normal((B, n_sites, 2, 2)) + 1j * rng.standard_normal((B, n_sites, 2, 2))
    herm = 0.1 * (raw + raw.conj().swapaxes(-1, -2))
    if precision == "float32":
        herm = herm.astype(np.complex64)
    got_mat = scan.batch_devices(energy, params={}, onsite_deltas=herm)
    assert scan.stats["delta_mode"] == "matrix_site"
    for b in range(B):
        ref = _perturbed_ref(fsys, {}, matrix_delta=herm[b])
        assert np.max(np.abs(got_mat[b] - _stock_t(ref, energy))) <= tol


def test_general_nonhermitian_complex_deltas():
    fsys = _square_2d(170, 3)
    rng = np.random.default_rng(9)
    B = 3
    V = (0.2 * rng.standard_normal((B, len(fsys.sites)))
         - 1j * (0.03 + 0.05 * rng.random((B, len(fsys.sites)))))
    scan = kg.Scan(fsys, check_hermiticity=True)
    with pytest.raises(ValueError, match="Hermitian"):
        scan.batch_devices(1.5, onsite_deltas=V)
    got = scan.batch_devices(1.5, onsite_deltas=V, check_hermiticity=False)
    for b in range(B):
        ref = _perturbed_ref(fsys, {}, delta=V[b])
        expected = _stock_t(ref, 1.5, check_hermiticity=False)
        assert np.max(np.abs(got[b] - expected)) <= 1e-10


def test_nonhermitian_absorbing_onsite_cudss_exact():
    fsys = _square_2d(170, 3, absorbing=0.1)
    energies = np.array([0.7, 1.5, 2.3])
    points = [{}] * len(energies)
    scan = kg.Scan(fsys, check_hermiticity=False)
    got = scan.transmissions(energies, params=points)
    assert scan.stats["method"] == "general"
    assert scan.stats["batched_solver"] == "cudss"
    ref = np.stack([_stock_t(fsys, e, {}, check_hermiticity=False)
                    for e in energies])
    assert np.max(np.abs(got - ref)) <= 1e-11

    base = _square_2d(170, 3)
    rng = np.random.default_rng(512)
    b_count = 3
    n_sites = len(base.sites)
    V = (0.1 * rng.standard_normal((b_count, n_sites))
         - 1j * (0.01 + 0.03 * rng.random((b_count, n_sites))))
    scan_b = kg.Scan(base, check_hermiticity=False)
    got_b = scan_b.batch_devices(
        1.5, params={}, onsite_deltas=V, check_hermiticity=False)
    assert scan_b.stats["batched_solver"] == "cudss"
    assert got_b.shape == (b_count, 2, 2)
    for b in range(b_count):
        ref_b = _stock_t(_perturbed_ref(base, {}, delta=V[b]), 1.5,
                         check_hermiticity=False)
        assert np.max(np.abs(got_b[b] - ref_b)) <= 1e-11


def test_scan_batch_devices_cudss_out_cupy_dlpack_zero_copy():
    import cupy as cp

    fsys = _square_2d(170, 3)
    rng = np.random.default_rng(615)
    b_count = 3
    V = 0.2 * rng.standard_normal((b_count, len(fsys.sites)))
    scan = kg.Scan(fsys, check_hermiticity=True)
    out_np = scan.batch_devices(
        1.5, params={}, onsite_deltas=V, out="numpy")
    assert scan.stats["batched_solver"] == "cudss"
    V_cp = cp.asarray(V, dtype=cp.float64)

    out_cp = scan.batch_devices(
        1.5, params={}, onsite_deltas=V_cp, out="cupy")
    assert isinstance(out_cp, cp.ndarray)
    assert out_cp.dtype == cp.float64
    assert out_cp.device.id == cp.cuda.Device().id
    assert np.max(np.abs(cp.asnumpy(out_cp) - out_np)) <= 1e-13

    out_dl = scan.batch_devices(
        1.5, params={}, onsite_deltas=V_cp, out="dlpack")
    assert isinstance(out_dl, cp.ndarray)
    assert out_dl.dtype == cp.float64
    assert out_dl.device.id == cp.cuda.Device().id
    roundtrip = cp.from_dlpack(out_dl)
    assert roundtrip.data.ptr == out_dl.data.ptr
    assert np.max(np.abs(cp.asnumpy(roundtrip) - out_np)) <= 1e-13

    class _DLWrap:
        def __init__(self, arr):
            self._arr = arr

        def __dlpack__(self, **kw):
            return self._arr.__dlpack__(**kw)

        def __dlpack_device__(self):
            return self._arr.__dlpack_device__()

    out_from_dl = scan.batch_devices(
        1.5, params={}, onsite_deltas=_DLWrap(V_cp), out="cupy")
    assert isinstance(out_from_dl, cp.ndarray)
    assert np.max(np.abs(cp.asnumpy(out_from_dl) - out_np)) <= 1e-13


def test_wide_cube_batch_routes_to_cudss_and_narrow_keeps_chain():
    # 12x12x2 has chain width 144 and few edges -> routes to batched cuDSS.
    wide = _square_3d(12, 12, 2)
    scan_w = kg.Scan(wide, compile=True)
    rng = np.random.default_rng(5)
    B = 8
    V = 0.2 * rng.standard_normal((B, len(wide.sites)))
    got = scan_w.batch_devices(1.8, params={}, onsite_deltas=V)
    assert scan_w.stats["batched_solver"] == "cudss"
    for b in range(2):
        ref = _perturbed_ref(wide, {}, delta=V[b])
        assert np.max(np.abs(got[b] - _stock_t(ref, 1.8))) <= 1e-10

    # A narrow 2D strip stays on the fast chain path.
    narrow = _square_2d(8, 12)
    scan_n = kg.Scan(narrow, affine=True)
    Vn = 0.2 * rng.standard_normal((B, len(narrow.sites)))
    _ = scan_n.batch_devices(1.5, onsite_deltas=Vn)
    assert scan_n.stats.get("batched_solver") != "cudss"
    assert scan_n.stats.get("reduction") in ("chain", "local")


def test_batched_cudss_low_level_refactor_and_chunking():
    assert cudss_batch.cudss_available()
    rng = np.random.default_rng(42)
    n = 44
    # Nonsymmetric complex banded matrix pattern.
    coo_rows, coo_cols, coo_vals = [], [], []
    for r in range(n):
        for d in (-1, 0, 1, 2):
            c = r + d
            if 0 <= c < n:
                coo_rows.append(r)
                coo_cols.append(c)
    from scipy import sparse
    pattern = sparse.coo_matrix(
        (np.ones(len(coo_rows)), (coo_rows, coo_cols)), shape=(n, n)
    ).tocsr()
    pattern.sort_indices()
    indptr, indices = pattern.indptr, pattern.indices
    nnz = pattern.nnz
    B = 5
    base = (rng.standard_normal(nnz) + 1j * rng.standard_normal(nnz))
    vals = np.tile(base, (B, 1))
    # make each batch matrix diagonally strong
    diag_pos = np.array([
        np.searchsorted(indices[indptr[r]:indptr[r + 1]], r) + indptr[r]
        for r in range(n)
    ])
    vals[:, diag_pos] += 5.0 + np.arange(B)[:, None]
    rhs = rng.standard_normal((B, 3, n)) + 1j * rng.standard_normal((B, 3, n))

    solver = BatchedCUDSS(indptr, indices, n, dtype=np.complex128)
    try:
        sol = solver.solve(vals, rhs)
        for b in range(B):
            A = sparse.csr_matrix((vals[b], indices, indptr), shape=(n, n)).toarray()
            expected = np.linalg.solve(A, rhs[b].T).T
            assert np.max(np.abs(sol[b] - expected)) <= 1e-10
        # Second call uses REFACTORIZATION with new values.
        vals2 = vals.copy()
        vals2[:, diag_pos] += 1.0
        sol2 = solver.solve(vals2, rhs)
        for b in range(B):
            A = sparse.csr_matrix((vals2[b], indices, indptr), shape=(n, n)).toarray()
            expected = np.linalg.solve(A, rhs[b].T).T
            assert np.max(np.abs(sol2[b] - expected)) <= 1e-10
        # Forced one-matrix chunks must match the unchunked solve.
        sol_chunked = solver.solve(vals, rhs, chunk_bytes=1)
        assert np.max(np.abs(sol_chunked - sol)) <= 1e-12
        rows = np.array([0, 5, 11, 29])
        restricted = solver.solve(vals, rhs, rows=rows)
        assert np.max(np.abs(restricted - sol[:, :, rows])) <= 1e-12
    finally:
        sessions = list(solver._sessions.values())
        solver.close()
        assert not solver._sessions
        assert all(s.handle is None for s in sessions)

    # complex64 path.
    solver64 = BatchedCUDSS(indptr, indices, n, dtype=np.complex64)
    try:
        sol64 = solver64.solve(vals.astype(np.complex64),
                               rhs.astype(np.complex64))
        assert sol64.dtype == np.complex64
        assert np.max(np.abs(sol64 - sol.astype(np.complex64))) <= 2e-4
    finally:
        solver64.close()


def test_scatter_batch_systems_direct_matches_scan():
    fsys = _square_2d(170, 3)
    energies = [0.9, 1.7]
    from collections import OrderedDict
    cache = OrderedDict()
    pcache = OrderedDict()
    mats, data = scatter_batch_systems(
        fsys, energies, [{}] * 2, check_hermiticity=True,
        precision="float64", cache=cache, point_cache=pcache)
    for sm, e, d in zip(mats, energies, data):
        ref = kwant.smatrix(fsys, e)
        assert np.max(np.abs(sm.data - ref.data)) <= 1e-10
        assert np.max(np.abs(d - ref.data)) <= 1e-10
    assert len(pcache) == 2
    for solver in cache.values():
        solver.close()


def test_batch_devices_cudss_direct_shape_and_dtype():
    fsys = _square_2d(170, 3)
    rng = np.random.default_rng(3)
    B = 3
    V = (0.2 * rng.standard_normal((B, len(fsys.sites)))).astype(np.float32)
    out, stats = batch_devices_cudss(
        fsys, [1.5], [{}], onsite_deltas=V, check_hermiticity=True,
        precision="float32")
    assert out.shape == (B, 1, 2, 2)
    assert out.dtype == np.float32
    assert stats["delta_mode"] == "scalar_site"
    assert stats["ir_steps"] == 0
    for b in range(B):
        ref = _perturbed_ref(fsys, {}, delta=V[b].astype(np.float64))
        assert np.max(np.abs(out[b, 0] - _stock_t(ref, 1.5))) <= 2e-4


@pytest.mark.parametrize("phase", [0.0, 0.08])
def test_two_lead_unitarity_shortcut_matches_stock(phase):
    fsys = _square_2d_magnetic(170, 3, phase)
    energies = np.array([0.7, 1.5, 2.3])
    scan = kg.Scan(fsys, check_hermiticity=True)
    got = scan.transmissions(energies, params=[{}] * len(energies))
    assert scan.stats["method"] == "general"
    assert scan.stats["batched_solver"] == "cudss"
    assert scan.stats.get("unitarity_shortcut") is True
    assert scan.stats.get("ir_steps") == 0
    ref = np.stack([_stock_t(fsys, e, {}) for e in energies])
    assert np.max(np.abs(got - ref)) <= 1e-11

    rng = np.random.default_rng(17)
    B = 3
    V = 0.15 * rng.standard_normal((B, len(fsys.sites)))
    scan_b = kg.Scan(fsys, check_hermiticity=True)
    got_b = scan_b.batch_devices(1.5, params={}, onsite_deltas=V)
    assert scan_b.stats["unitarity_shortcut"] is True
    assert scan_b.stats["ir_steps"] == 0
    for b in range(B):
        ref_b = _stock_t(_perturbed_ref(fsys, {}, delta=V[b]), 1.5)
        assert np.max(np.abs(got_b[b] - ref_b)) <= 1e-11


def test_two_lead_shortcut_guards():
    # check_hermiticity=False must disable the unitarity shortcut.
    fsys = _square_2d(170, 3)
    rng = np.random.default_rng(23)
    B = 2
    V = 0.15 * rng.standard_normal((B, len(fsys.sites)))
    out, stats = batch_devices_cudss(
        fsys, [1.5], [{}], onsite_deltas=V, check_hermiticity=False,
        precision="float64")
    assert stats["unitarity_shortcut"] is False
    for b in range(B):
        ref = _perturbed_ref(fsys, {}, delta=V[b])
        assert np.max(np.abs(out[b, 0] - _stock_t(ref, 1.5,
                                                   check_hermiticity=False))) <= 1e-10

    # A two-sector-per-lead conservation law (4x4 S matrix) must skip it too.
    lat = kwant.lattice.chain(norbs=2)
    syst = kwant.Builder()
    for i in range(6):
        syst[lat(i)] = np.zeros((2, 2))
    syst[lat.neighbors()] = -np.eye(2)
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1,)),
                         conservation_law=np.diag([1.0, -1.0]))
    lead[lat(0)] = np.zeros((2, 2))
    lead[lat.neighbors()] = -np.eye(2)
    syst.attach_lead(lead)
    syst.attach_lead(lead.reversed())
    fsys_sector = syst.finalized()
    out_s, stats_s = batch_devices_cudss(
        fsys_sector, [0.0], [{}], check_hermiticity=True, precision="float64")
    assert stats_s["unitarity_shortcut"] is False
    assert np.max(np.abs(out_s[0, 0] - _stock_t(fsys_sector, 0.0))) <= 1e-10
    st_scatter = {}
    tmats, _ = scatter_batch_systems(
        fsys_sector, [0.0], [{}], check_hermiticity=True,
        precision="float64", transmission_only=True, stats=st_scatter)
    assert st_scatter["unitarity_shortcut"] is False
    assert np.max(np.abs(tmats[0] - _stock_t(fsys_sector, 0.0))) <= 1e-10


def test_adaptive_ir_defaults_and_unitarity_fallback(monkeypatch):
    monkeypatch.delenv("KWANTGPU_CUDSS_IR_STEPS", raising=False)
    fsys = _square_2d(170, 3)
    rng = np.random.default_rng(31)
    B = 3
    V = 0.15 * rng.standard_normal((B, len(fsys.sites)))

    scan = kg.Scan(fsys, check_hermiticity=True)
    got = scan.batch_devices(1.5, params={}, onsite_deltas=V)
    assert scan.stats["ir_steps"] == 0
    ref = np.stack([_stock_t(_perturbed_ref(fsys, {}, delta=V[b]), 1.5)
                    for b in range(B)])
    assert np.max(np.abs(got - ref)) <= 1e-11

    scan32 = kg.Scan(fsys, check_hermiticity=True, precision="float32")
    got32 = scan32.batch_devices(1.5, params={}, onsite_deltas=V.astype(np.float32))
    assert scan32.stats["ir_steps"] == 0
    assert got32.dtype == np.float32

    # Only the rejected row is solved again with IR_N_STEPS=1. Check
    # unitarity on the initial and corrected solutions.
    calls = {"n": 0}
    orig = cudss_batch._unitarity_error

    def fake_unitarity(mat):
        calls["n"] += 1
        return orig(mat) + (1.0 if calls["n"] == 1 else 0.0)

    monkeypatch.setattr(cudss_batch, "_unitarity_error", fake_unitarity)
    scan2 = kg.Scan(fsys, check_hermiticity=True)
    got2 = scan2.batch_devices(1.5, params={}, onsite_deltas=V)
    assert scan2.stats["ir_steps"] == 1
    assert calls["n"] == 2 * B
    assert scan2.stats["unitarity_retries"] == 1
    assert np.max(np.abs(got2 - ref)) <= 1e-11

    # Same promotion for the transmissions-only cuDSS path.
    calls["n"] = 0
    scan3 = kg.Scan(fsys, check_hermiticity=True)
    got3 = scan3.transmissions(np.array([1.5]), params=[{}])
    assert scan3.stats["ir_steps"] == 1
    assert calls["n"] == 2
    assert scan3.stats["unitarity_retries"] == 1
    ref_plain = _stock_t(fsys, 1.5, {})
    assert np.max(np.abs(got3[0] - ref_plain)) <= 1e-11


def test_fp32_pivot_epsilon_default(monkeypatch):
    monkeypatch.delenv("KWANTGPU_CUDSS_PIVOT_EPSILON", raising=False)
    assert cudss_batch._pivot_epsilon_default(
        np.dtype(np.complex64)) == 1e-5
    assert cudss_batch._pivot_epsilon_default(
        np.dtype(np.complex128)) == 1e-6
    monkeypatch.setenv("KWANTGPU_CUDSS_PIVOT_EPSILON", "1e-4")
    assert cudss_batch._pivot_epsilon_default(
        np.dtype(np.complex64)) == 1e-4
    assert cudss_batch._pivot_epsilon_default(
        np.dtype(np.complex128)) == 1e-4


def test_fp32_adaptive_ir_and_fp64_bad_sample_retry(monkeypatch):
    monkeypatch.delenv("KWANTGPU_CUDSS_IR_STEPS", raising=False)
    fsys = _square_2d(170, 3)
    rng = np.random.default_rng(137)
    B = 3
    V = (0.15 * rng.standard_normal((B, len(fsys.sites)))).astype(np.float32)
    ref = np.stack([
        _stock_t(_perturbed_ref(fsys, {}, delta=V[b].astype(np.float64)), 1.5)
        for b in range(B)
    ])

    # Failure sequence for one FP32 shell:
    #   IR_N_STEPS=0 -> fail (first sample)
    #   IR_N_STEPS=1 -> fail (first sample)
    #   IR_N_STEPS=2 -> only device 1 fails the per-sample unitarity mask
    calls = {"n": 0}
    orig = cudss_batch._unitarity_error

    def fake_unitarity(mat):
        calls["n"] += 1
        if calls["n"] in (1, 2, 4):
            return float("inf")
        return orig(mat)

    monkeypatch.setattr(cudss_batch, "_unitarity_error", fake_unitarity)
    scan = kg.Scan(fsys, check_hermiticity=True, precision="float32")
    got = scan.batch_devices(1.5, params={}, onsite_deltas=V)
    assert scan.stats["ir_steps"] == 2
    assert scan.stats["fp32_fp64_retries"] == 1
    assert got.shape == (B, 2, 2)
    assert np.max(np.abs(got - ref)) <= 5e-3
    assert calls["n"] >= 8


def test_fp32_scatter_adaptive_ir_and_selective_fp64_retry(monkeypatch):
    monkeypatch.delenv("KWANTGPU_CUDSS_IR_STEPS", raising=False)
    fsys = _square_2d(170, 3)
    energies = np.array([0.9, 1.7])
    points = [{}] * len(energies)
    ref = np.stack([_stock_t(fsys, e, {}) for e in energies])

    # IR0: both points fail; IR1: both fail; IR2: only point 1 fails and
    # must be the sole sample retried in FP64.
    calls = {"n": 0}
    orig = cudss_batch._unitarity_error

    def fake_unitarity(mat):
        calls["n"] += 1
        if calls["n"] in (1, 2, 3, 4, 6):
            return float("inf")
        return orig(mat)

    monkeypatch.setattr(cudss_batch, "_unitarity_error", fake_unitarity)
    stats = {}
    mats, _ = scatter_batch_systems(
        fsys, energies, points, check_hermiticity=True,
        precision="float32", transmission_only=True, stats=stats)
    got = np.stack([np.asarray(m, dtype=np.float64) for m in mats])
    assert stats["ir_steps"] == 2
    assert stats["fp32_fp64_retries"] == 1
    assert np.max(np.abs(got - ref)) <= 5e-3
    # 2 points x 3 validation passes + 1 FP64 retry validation = 7 calls.
    assert calls["n"] == 7


def test_cudss_batch_mixed_sweep_and_batch_exact_3d_cube():
    fsys = _square_3d(6, 6, 6)
    energies = np.array([1.0, 2.0, 3.0])
    points = [{}] * len(energies)
    stats = {}
    mats, _ = scatter_batch_systems(
        fsys, energies, points, check_hermiticity=True, precision="mixed",
        transmission_only=True, stats=stats)
    assert stats["unitarity_shortcut"] is True
    assert stats["mixed_fp64_fallbacks"] == 0
    assert 1 <= stats["mixed_ir_steps"] <= 4
    assert mats[0].dtype == np.float64
    got = np.stack([np.asarray(m, dtype=np.float64) for m in mats])
    ref = np.stack([_stock_t(fsys, e, {}) for e in energies])
    assert np.max(np.abs(got - ref)) <= 1e-10

    rng = np.random.default_rng(2026)
    B = 3
    deltas = 0.2 * rng.standard_normal((B, len(fsys.sites)))
    out, bstats = batch_devices_cudss(
        fsys, [2.0], [{}], onsite_deltas=deltas, check_hermiticity=True,
        precision="mixed")
    assert out.shape == (B, 1, 2, 2)
    assert out.dtype == np.float64
    assert bstats["mixed_fp64_fallbacks"] == 0
    assert 1 <= bstats["mixed_ir_steps"] <= 4
    for b in range(B):
        ref_b = _stock_t(_perturbed_ref(fsys, {}, delta=deltas[b]), 2.0)
        assert np.max(np.abs(out[b, 0] - ref_b)) <= 1e-10


def test_scan_mixed_routes_to_cudss_3d():
    fsys = _square_3d(12, 12, 2)
    energies = np.array([0.8, 1.8, 2.8])
    points = [{}] * len(energies)
    scan = kg.Scan(fsys, check_hermiticity=True, precision="mixed")
    got = scan.transmissions(energies, params=points)
    assert scan.stats["method"] == "general"
    assert scan.stats["batched_solver"] == "cudss"
    assert scan.stats["precision"] == "mixed"
    assert scan.stats["mixed_fp64_fallbacks"] == 0
    assert 1 <= scan.stats["mixed_ir_steps"] <= 4
    assert got.dtype == np.float64
    ref = np.stack([_stock_t(fsys, e, {}) for e in energies])
    assert np.max(np.abs(got - ref)) <= 1e-10

    # Full SMatrix path also carries the mixed cuDSS stats.
    scan_s = kg.Scan(fsys, check_hermiticity=True, precision="mixed")
    smats = scan_s(energies, params=points)
    assert scan_s.stats["method"] == "general"
    assert scan_s.stats["batched_solver"] == "cudss"
    assert scan_s.stats["precision"] == "mixed"
    assert scan_s.stats["mixed_fp64_fallbacks"] == 0
    for got_sm, e in zip(smats, energies):
        ref_sm = kwant.smatrix(fsys, float(e), params={})
        assert np.max(np.abs(got_sm.data - ref_sm.data)) <= 1e-10

    rng = np.random.default_rng(404)
    B = 8
    deltas = 0.2 * rng.standard_normal((B, len(fsys.sites)))
    scan_b = kg.Scan(fsys, check_hermiticity=True, precision="mixed")
    got_b = scan_b.batch_devices(1.5, params={}, onsite_deltas=deltas)
    assert scan_b.stats["batched_solver"] == "cudss"
    assert scan_b.stats["precision"] == "mixed"
    assert scan_b.stats["mixed_fp64_fallbacks"] == 0
    assert 1 <= scan_b.stats["mixed_ir_steps"] <= 4
    assert got_b.dtype == np.float64
    for b in range(B):
        ref_b = _stock_t(_perturbed_ref(fsys, {}, delta=deltas[b]), 1.5)
        assert np.max(np.abs(got_b[b] - ref_b)) <= 1e-10


def test_fp64_residual_per_system_and_rhs():
    import cupy as cp
    from _kwantgpu import cudss_residual

    rng = np.random.default_rng(13)
    n = 259  # Includes a partial last tile.
    ia = np.arange(n+1, dtype=np.int32)
    ja = np.roll(ia[:-1], 1)
    a = rng.normal(size=(4, n)) + 1j*rng.normal(size=(4, n))
    x = rng.normal(size=(4, 3, n)) + 1j*rng.normal(size=(4, 3, n))
    b = a[:, None] * x[:, :, ja]
    b[1, 2, -1] += .07j
    b[2:] = 0
    x[3] = 0
    got = cudss_residual.relative(*map(cp.asarray, [a, ia, ja, x, b])).get()
    expected = [0., .07/np.linalg.norm(b[1]), np.inf, 0.]
    np.testing.assert_allclose(got, expected, atol=1e-15)


@pytest.mark.parametrize("ir", [0, 1])
def test_fp64_persistent_residual_uses_stock(monkeypatch, ir):
    # Corrupt only the first sample and only an interior DOF. Looking at
    # retained rows alone would not detect it. Check the refined solve too.
    system = _square_2d(5, 7)
    monkeypatch.setenv("KWANTGPU_CUDSS_IR_STEPS", str(ir))
    run = cudss_batch._Session.run
    calls = []

    def corrupt(self, count):
        run(self, count)
        self.x[0, 0, 16] += 1
        calls.append(count)

    monkeypatch.setattr(cudss_batch._Session, "run", corrupt)
    energies = [1.37, 1.46, 1.75]
    stats = {}
    mats, _ = scatter_batch_systems(system, energies, [{}]*3, stats=stats)
    assert calls == ([3, 1] if ir == 0 else [3])
    assert stats["residual_retries"] == 1-ir
    assert stats["stock_retries"] == 1
    for sm, e in zip(mats, energies):
        np.testing.assert_allclose(sm.data, kwant.smatrix(system, e).data,
                                   atol=1e-11, rtol=0)


def test_cudss_repeat_64800_seed32_row10(monkeypatch):
    # One rejected row reaches cuDSS alone. A uniform batch of 32 has
    # a different factorization and does not reproduce this outlier.
    from benchmarks.cudss_guard import problem
    from _kwantgpu import cudss_residual

    system, energy, p, delta, _ = problem("s65_one", 32)
    monkeypatch.delenv("KWANTGPU_CUDSS_IR_STEPS", raising=False)
    scores = []
    relative = cudss_residual.relative

    def record(*args):
        ratio = relative(*args)
        scores.extend(ratio.get())
        return ratio

    monkeypatch.setattr(cudss_residual, "relative", record)
    got, stats = batch_devices_cudss(system, [energy], [p], onsite_deltas=delta)
    ref = _stock_t(_perturbed_ref(system, p, delta=delta[0]), energy)
    np.testing.assert_allclose(got[0, 0], ref, atol=1e-9, rtol=0)
    assert scores and scores[-1] <= cudss_residual.LIMIT
    if scores[0] > cudss_residual.LIMIT:
        assert stats["residual_retries"] == 1


@pytest.mark.parametrize("batch", [False, True])
def test_direct_cudss_guard(monkeypatch, batch):
    from _kwantgpu import cudss_residual
    import cupy as cp

    system = _square_2d(6, 9)
    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda")
    seen = []
    stock = cudss_residual.stock

    def fallback(*args):
        seen.append(True)
        return stock(*args)

    monkeypatch.setattr(cudss_residual, "stock", fallback)
    monkeypatch.setattr(cudss_residual, "relative", lambda *args: cp.asarray([np.nan]))
    energies = [1.25, 1.75] if batch else [1.25]
    got = kg.smatrix(system, energies) if batch else [kg.smatrix(system, energies[0])]
    assert len(seen) == len(energies)
    for e, sm in zip(energies, got):
        np.testing.assert_allclose(sm.data, kwant.smatrix(system, e).data,
                                   atol=1e-11, rtol=0)


def test_ir_not_converged_uses_stock(monkeypatch):
    def fail(self, count):
        raise ArithmeticError("NOT_CONVERGED")

    monkeypatch.setattr(cudss_batch._Session, "run", fail)
    system = _square_2d(6, 9)
    delta = np.random.default_rng(52).normal(0, .1, (2, len(system.sites)))
    t, stats = batch_devices_cudss(system, [1.2], [{}], onsite_deltas=delta)
    assert stats["stock_retries"] == 2
    for i, row in enumerate(delta):
        ref = _perturbed_ref(system, {}, delta=row)
        np.testing.assert_allclose(t[i, 0], _stock_t(ref, 1.2), atol=1e-11, rtol=0)


@pytest.mark.parametrize("precision", ["float32", "mixed"])
def test_lower_precision_retry_checks_full_fp64(monkeypatch, precision):
    from _kwantgpu import cudss_residual
    import cupy as cp

    system = _square_2d(5, 7)
    monkeypatch.delenv("KWANTGPU_CUDSS_IR_STEPS", raising=False)
    calls = []
    unitarity = cudss_batch._unitarity_error

    def reject_before_fp64(x):
        return unitarity(x) if calls else np.inf

    def reject_fp64(a, ia, ja, x, b):
        calls.append(len(a))
        return cp.full(len(a), cp.inf)

    monkeypatch.setattr(cudss_batch, "_unitarity_error", reject_before_fp64)
    monkeypatch.setattr(cudss_residual, "relative", reject_fp64)
    got, stats = batch_devices_cudss(system, [1.25], [{}], precision=precision)
    assert stats["fp32_fp64_retries"] == 1
    assert stats["residual_retries"] == stats["stock_retries"] == 1
    assert calls == [1, 1, 1]
    np.testing.assert_allclose(got[0, 0], _stock_t(system, 1.25), atol=1e-6, rtol=0)
