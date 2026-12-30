"""Exactness and batching tests for the 2D quadtree Schur reduction."""
import os

import kwant
import numpy as np
import pytest

from _kwantgpu.cudss_batch import transmissions_from_smatrix
from _kwantgpu.quadtree import QuadTreePlan

cuda = pytest.mark.skipif(os.environ.get("KWANT_GPU_TESTS") != "1",
                          reason="needs CUDA")
pytestmark = cuda


def _stock_t(fsys, energy, params=None, *, check_hermiticity=True):
    sm = kwant.smatrix(fsys, float(energy),
                       params={} if params is None else params,
                       check_hermiticity=check_hermiticity)
    return transmissions_from_smatrix(sm)


def _square_2d(width, length, *, onsite=4.0, disorder=0.0, seed=123, norb=1):
    lat = kwant.lattice.square(norbs=norb)
    syst = kwant.Builder()
    base = np.eye(norb) * float(onsite)
    hopping = -np.eye(norb)
    rng = np.random.default_rng(seed)
    for x in range(length):
        for y in range(width):
            val = base
            if disorder:
                val = base + disorder * rng.standard_normal() * np.eye(norb)
            syst[lat(x, y)] = val
    syst[lat.neighbors()] = hopping
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
    lead[(lat(0, y) for y in range(width))] = base
    lead[lat.neighbors()] = hopping
    syst.attach_lead(lead)
    syst.attach_lead(lead.reversed())
    return syst.finalized()


def _square_2d_magnetic(width, length, phase=0.08):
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


def _qpc_irregular(width, length):
    lat = kwant.lattice.square(norbs=1)
    syst = kwant.Builder()
    cy = 0.5 * (width - 1)
    for x in range(length):
        for y in range(width):
            # Full contact columns at both ends, a smooth constriction inside.
            if (x in (0, length - 1)
                    or abs(y - cy) <= 1.0 + min(x, length - 1 - x)):
                syst[lat(x, y)] = 4.0
    syst[lat.neighbors()] = -1.0
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
    lead[(lat(0, y) for y in range(width))] = 4.0
    lead[lat.neighbors()] = -1.0
    syst.attach_lead(lead)
    syst.attach_lead(lead.reversed())
    return syst.finalized()


def _cross_three_lead():
    lat = kwant.lattice.square(norbs=1)
    syst = kwant.Builder()
    sites = set()
    for x in range(-3, 10):
        for y in range(2, 5):
            sites.add((x, y))
    for x in range(2, 5):
        for y in range(-3, 10):
            sites.add((x, y))
    for x, y in sites:
        syst[lat(x, y)] = 4.0
    syst[lat.neighbors()] = -1.0
    left = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
    left[(lat(0, y) for y in range(2, 5))] = 4.0
    left[lat.neighbors()] = -1.0
    right = kwant.Builder(kwant.TranslationalSymmetry((1, 0)))
    right[(lat(0, y) for y in range(2, 5))] = 4.0
    right[lat.neighbors()] = -1.0
    top = kwant.Builder(kwant.TranslationalSymmetry((0, 1)))
    top[(lat(x, 0) for x in range(2, 5))] = 4.0
    top[lat.neighbors()] = -1.0
    syst.attach_lead(left)
    syst.attach_lead(right)
    syst.attach_lead(top)
    return syst.finalized()


def _perturbed_ref(fsys, delta=None):
    """Stock finalized system with an optional scalar onsite delta per site."""
    builder = kwant.Builder()
    sites_all = fsys.sites
    for i, site in enumerate(sites_all):
        h_ii = fsys.hamiltonian(i, i)
        if delta is not None:
            if np.ndim(h_ii) == 0:
                h_ii = h_ii + delta[i]
            else:
                h_ii = h_ii + delta[i] * np.eye(h_ii.shape[0])
        builder[site] = h_ii
    for i, j in fsys.graph:
        if i < j:
            builder[sites_all[i], sites_all[j]] = fsys.hamiltonian(i, j)
    ref = builder.finalized()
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


@pytest.mark.parametrize("disorder", [0.0, 0.35])
def test_square_clean_and_disordered_exact(disorder):
    fsys = _square_2d(6, 10, disorder=disorder)
    plan = QuadTreePlan.from_system(fsys, leaf_max=12)
    energies = np.array([0.7, 1.5, 2.8])
    got = plan.transmissions(energies, params=[{}] * len(energies))
    ref = np.stack([_stock_t(fsys, e) for e in energies])
    assert plan.stats["method"] == "quadtree"
    assert plan.stats["depth"] >= 2
    assert got.shape == ref.shape == (len(energies), 2, 2)
    assert np.max(np.abs(got - ref)) <= 1e-11


def test_magnetic_peierls_exact():
    fsys = _square_2d_magnetic(6, 10, phase=0.08)
    plan = QuadTreePlan.from_system(fsys, leaf_max=12)
    energies = np.array([0.7, 1.5, 2.8])
    got = plan.transmissions(energies, params=[{}] * len(energies))
    ref = np.stack([_stock_t(fsys, e) for e in energies])
    assert np.max(np.abs(got - ref)) <= 1e-11


def test_qpc_irregular_geometry_exact():
    fsys = _qpc_irregular(7, 15)
    plan = QuadTreePlan.from_system(fsys, leaf_max=12)
    energies = np.array([0.8, 1.4, 2.3])
    got = plan.transmissions(energies, params=[{}] * len(energies))
    ref = np.stack([_stock_t(fsys, e) for e in energies])
    assert np.max(np.abs(got - ref)) <= 1e-11


@pytest.mark.parametrize("precision,tol", [("float64", 1e-11), ("float32", 5e-3)])
def test_batch_devices_onsite_disorder(precision, tol):
    fsys = _square_2d(6, 10)
    N = len(fsys.sites)
    rng = np.random.default_rng(123)
    B = 4
    deltas = rng.uniform(-0.25, 0.25, size=(B, N))
    plan = QuadTreePlan.from_system(fsys, leaf_max=12)
    got = plan.batch_devices(1.5, params={}, onsite_deltas=deltas,
                             precision=precision)
    assert got.shape == (B, 2, 2)
    assert got.dtype == (np.float32 if precision == "float32" else np.float64)
    assert plan.stats["method"] == "quadtree"
    assert plan.stats["delta_mode"] == "scalar_site"
    assert plan.stats["devices"] == B
    for b in range(B):
        ref_fsys = _perturbed_ref(fsys, deltas[b])
        ref = _stock_t(ref_fsys, 1.5)
        assert np.max(np.abs(got[b] - ref)) <= tol


@pytest.mark.parametrize("precision,tol", [("float64", 1e-11), ("float32", 5e-3)])
def test_multiorbital_sweep(precision, tol):
    fsys = _square_2d(4, 6, norb=2)
    plan = QuadTreePlan.from_system(fsys, leaf_max=12)
    energies = np.array([0.7, 1.6])
    got = plan.transmissions(energies, params=[{}] * len(energies),
                             precision=precision)
    ref = np.stack([_stock_t(fsys, e) for e in energies])
    assert got.shape == ref.shape
    assert np.max(np.abs(got - ref)) <= tol


def test_three_lead_disjoint_exact():
    fsys = _cross_three_lead()
    plan = QuadTreePlan.from_system(fsys, leaf_max=12)
    got = plan.transmissions([1.5], params=[{}])
    ref = np.asarray(_stock_t(fsys, 1.5))[None, :, :]
    assert got.shape == (1, 3, 3)
    assert np.max(np.abs(got - ref)) <= 1e-11


def _perforated_corbino(width=9, length=19, radius=2.2):
    """2D conductor with a central hole (non-simply-connected geometry)."""
    lat = kwant.lattice.square(norbs=1)
    syst = kwant.Builder()
    cx, cy = (length - 1) / 2.0, (width - 1) / 2.0
    for x in range(length):
        for y in range(width):
            if (x - cx) ** 2 + (y - cy) ** 2 <= radius ** 2:
                continue
            syst[lat(x, y)] = 4.0
    syst[lat.neighbors()] = -1.0
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
    lead[(lat(0, y) for y in range(width))] = 4.0
    lead[lat.neighbors()] = -1.0
    syst.attach_lead(lead)
    syst.attach_lead(lead.reversed())
    return syst.finalized()


def _ab_ring_flux(width=9, length=23, hole_x=(8, 14), hole_y=(2, 6),
                  flux=0.23):
    """Aharonov-Bohm ring with a central hole and branch-cut Peierls phase."""
    lat = kwant.lattice.square(norbs=1)
    syst = kwant.Builder()
    xcut = (hole_x[0] + hole_x[1]) // 2
    theta = 2.0 * np.pi * flux

    def hop(a, b):
        xa, ya = a.pos
        xb, yb = b.pos
        if ya == yb and yb > hole_y[1]:
            if xa == xcut and xb == xcut + 1:
                return -np.exp(1j * theta)
            if xa == xcut + 1 and xb == xcut:
                return -np.exp(-1j * theta)
        return -1.0

    for x in range(length):
        for y in range(width):
            if hole_x[0] <= x <= hole_x[1] and hole_y[0] <= y <= hole_y[1]:
                continue
            syst[lat(x, y)] = 4.0
    syst[lat.neighbors()] = hop
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
    lead[(lat(0, y) for y in range(width))] = 4.0
    lead[lat.neighbors()] = -1.0
    syst.attach_lead(lead)
    syst.attach_lead(lead.reversed())
    return syst.finalized()


def _honeycomb_graphene_ribbon(width=6, length=12):
    """Two-sublattice honeycomb ribbon with periodic leads along x."""
    lat = kwant.lattice.honeycomb(norbs=1)
    a, b = lat.sublattices
    syst = kwant.Builder()
    for i in range(length):
        for j in range(width):
            syst[a(i, j)] = 0.0
            syst[b(i, j)] = 0.0
    syst[lat.neighbors()] = -1.0
    lead = kwant.Builder(kwant.TranslationalSymmetry(lat.vec((-1, 0))))
    for j in range(width):
        lead[a(0, j)] = 0.0
        lead[b(0, j)] = 0.0
    lead[lat.neighbors()] = -1.0
    syst.attach_lead(lead)
    syst.attach_lead(lead.reversed())
    return syst.finalized()


def _six_terminal_hall_bar(width=9, length=25):
    """Hall bar with source/drain plus four side voltage probes (6 leads)."""
    lat = kwant.lattice.square(norbs=1)
    syst = kwant.Builder()
    syst[(lat(x, y) for x in range(length) for y in range(width))] = 4.0
    syst[lat.neighbors()] = -1.0

    def probe_lead(sym, xs):
        lead = kwant.Builder(kwant.TranslationalSymmetry(sym))
        lead[(lat(x, 0) for x in xs)] = 4.0
        lead[lat.neighbors()] = -1.0
        return lead

    left = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
    left[(lat(0, y) for y in range(width))] = 4.0
    left[lat.neighbors()] = -1.0
    right = kwant.Builder(kwant.TranslationalSymmetry((1, 0)))
    right[(lat(0, y) for y in range(width))] = 4.0
    right[lat.neighbors()] = -1.0
    syst.attach_lead(left)
    syst.attach_lead(right)
    syst.attach_lead(probe_lead((0, 1), (5, 6)))
    syst.attach_lead(probe_lead((0, 1), (15, 16)))
    syst.attach_lead(probe_lead((0, -1), (8, 9)))
    syst.attach_lead(probe_lead((0, -1), (18, 19)))
    return syst.finalized()


def _periodic_cylinder(width=6, length=11):
    """Square-lattice cylinder with explicit y=0 <-> y=W-1 hoppings."""
    lat = kwant.lattice.square(norbs=1)
    syst = kwant.Builder()
    syst[(lat(x, y) for x in range(length) for y in range(width))] = 4.0
    syst[lat.neighbors()] = -1.0
    for x in range(length):
        syst[lat(x, 0), lat(x, width - 1)] = -1.0
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
    lead[(lat(0, y) for y in range(width))] = 4.0
    lead[lat.neighbors()] = -1.0
    lead[lat(0, 0), lat(0, width - 1)] = -1.0
    syst.attach_lead(lead)
    syst.attach_lead(lead.reversed())
    return syst.finalized()


def _bdg_four_sector(width=6, length=10):
    """2D 4-orbital BdG system with electron/hole conservation sectors."""
    lat = kwant.lattice.square(norbs=4)
    syst = kwant.Builder()
    i2 = np.eye(2)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]])
    sx = np.array([[0.0, 1.0], [1.0, 0.0]])
    tau_z = np.kron(sz, i2)
    tau_x = np.kron(sx, i2)
    base = 0.5 * tau_z
    hop = -tau_z

    def onsite(site):
        x, _ = site.pos
        if x in (0, length - 1):
            return base
        return base + 0.35 * tau_x

    syst[(lat(x, y) for x in range(length) for y in range(width))] = onsite
    syst[lat.neighbors()] = hop
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)),
                         conservation_law=tau_z)
    lead[(lat(0, y) for y in range(width))] = base
    lead[lat.neighbors()] = hop
    syst.attach_lead(lead)
    syst.attach_lead(lead.reversed())
    return syst.finalized()


def _square_2d_absorbing(width=6, length=10, eta=0.1):
    """Hermitian leads coupled to a device with an absorbing -i*eta onsite."""
    lat = kwant.lattice.square(norbs=1)
    syst = kwant.Builder()
    syst[(lat(x, y) for x in range(length) for y in range(width))] = 4.0 - 1j * eta
    syst[lat.neighbors()] = -1.0
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
    lead[(lat(0, y) for y in range(width))] = 4.0
    lead[lat.neighbors()] = -1.0
    syst.attach_lead(lead)
    syst.attach_lead(lead.reversed())
    return syst.finalized()


def _square_3d_guard(width_y=3, width_z=2, length=4):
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


def test_perforated_corbino_geometry_exact():
    fsys = _perforated_corbino()
    plan = QuadTreePlan.from_system(fsys, leaf_max=12)
    energies = np.array([0.7, 1.5, 2.3])
    got = plan.transmissions(energies, params=[{}] * len(energies))
    ref = np.stack([_stock_t(fsys, e) for e in energies])
    assert got.shape == ref.shape == (len(energies), 2, 2)
    assert np.max(np.abs(got - ref)) <= 1e-11


def test_aharonov_bohm_ring_peierls_flux_exact():
    fsys = _ab_ring_flux(flux=0.23)
    plan = QuadTreePlan.from_system(fsys, leaf_max=12)
    energies = np.array([0.7, 1.5, 2.3])
    got = plan.transmissions(energies, params=[{}] * len(energies))
    ref = np.stack([_stock_t(fsys, e) for e in energies])
    assert got.shape == ref.shape == (len(energies), 2, 2)
    assert np.max(np.abs(got - ref)) <= 1e-11


def test_honeycomb_graphene_ribbon_exact():
    fsys = _honeycomb_graphene_ribbon()
    plan = QuadTreePlan.from_system(fsys, leaf_max=12)
    energies = np.array([0.5, 1.2, 2.0])
    got = plan.transmissions(energies, params=[{}] * len(energies))
    ref = np.stack([_stock_t(fsys, e) for e in energies])
    assert got.shape == ref.shape == (len(energies), 2, 2)
    assert np.max(np.abs(got - ref)) <= 1e-11


def test_six_terminal_hall_bar_exact():
    fsys = _six_terminal_hall_bar()
    assert len(fsys.leads) == 6
    plan = QuadTreePlan.from_system(fsys, leaf_max=12)
    energies = np.array([1.2, 1.9])
    got = plan.transmissions(energies, params=[{}] * len(energies))
    ref = np.stack([_stock_t(fsys, e) for e in energies])
    assert got.shape == ref.shape == (len(energies), 6, 6)
    assert np.max(np.abs(got - ref)) <= 1e-11


def test_periodic_cylinder_wrap_hoppings_exact():
    fsys = _periodic_cylinder()
    plan = QuadTreePlan.from_system(fsys, leaf_max=12)
    energies = np.array([0.7, 1.5, 2.3])
    got = plan.transmissions(energies, params=[{}] * len(energies))
    ref = np.stack([_stock_t(fsys, e) for e in energies])
    assert got.shape == ref.shape == (len(energies), 2, 2)
    assert np.max(np.abs(got - ref)) <= 1e-11


def test_scan_quadtree_2d_ok_guard_regression():
    import kwantgpu

    sys_2d = _square_2d(4, 6)
    sys_3d = _square_3d_guard()
    assert kwantgpu.Scan(sys_2d)._quadtree_2d_ok() is True
    assert kwantgpu.Scan(sys_3d)._quadtree_2d_ok() is False


def test_bdg_four_sector_transmissions_and_batch_exact():
    fsys = _bdg_four_sector()
    plan = QuadTreePlan.from_system(fsys, leaf_max=12)
    energies = np.array([0.0, 0.3])
    got = plan.transmissions(energies, params=[{}] * len(energies))
    ref = np.stack([_stock_t(fsys, e) for e in energies])
    assert got.shape == ref.shape == (len(energies), 4, 4)
    assert np.max(np.abs(got - ref)) <= 1e-11

    rng = np.random.default_rng(314)
    b_count = 3
    deltas = rng.uniform(-0.2, 0.2, size=(b_count, len(fsys.sites)))
    got_b = plan.batch_devices(1.2, params={}, onsite_deltas=deltas)
    assert got_b.shape == (b_count, 4, 4)
    for b in range(b_count):
        ref_b = _stock_t(_perturbed_ref(fsys, deltas[b]), 1.2)
        assert np.max(np.abs(got_b[b] - ref_b)) <= 1e-11


def test_nonhermitian_absorbing_quadtree_exact():
    fsys = _square_2d_absorbing(6, 10, eta=0.1)
    plan = QuadTreePlan.from_system(
        fsys, leaf_max=12, check_hermiticity=False)
    energies = np.array([0.7, 1.5, 2.3])
    got = plan.transmissions(energies, params=[{}] * len(energies))
    ref = np.stack([_stock_t(fsys, e, check_hermiticity=False)
                    for e in energies])
    assert np.max(np.abs(got - ref)) <= 1e-11

    base = _square_2d(6, 10)
    plan_h = QuadTreePlan.from_system(base, leaf_max=12)
    rng = np.random.default_rng(271)
    b_count = 3
    n_sites = len(base.sites)
    deltas = (0.2 * rng.standard_normal((b_count, n_sites))
              - 1j * (0.05 + 0.1 * rng.random((b_count, n_sites))))
    with pytest.raises(ValueError, match="Hermitian"):
        plan_h.batch_devices(1.5, params={}, onsite_deltas=deltas)
    got_b = plan_h.batch_devices(
        1.5, params={}, onsite_deltas=deltas, check_hermiticity=False)
    assert got_b.shape == (b_count, 2, 2)
    for b in range(b_count):
        ref_b = _stock_t(_perturbed_ref(base, deltas[b]), 1.5,
                         check_hermiticity=False)
        assert np.max(np.abs(got_b[b] - ref_b)) <= 1e-11


def test_quadtree_batch_devices_out_cupy_and_dlpack_zero_copy():
    import cupy as cp

    fsys = _square_2d(6, 10)
    rng = np.random.default_rng(415)
    b_count = 3
    deltas = rng.uniform(-0.2, 0.2, size=(b_count, len(fsys.sites)))
    plan = QuadTreePlan.from_system(fsys, leaf_max=12)
    out_np = plan.batch_devices(
        1.5, params={}, onsite_deltas=deltas, out="numpy")
    deltas_cp = cp.asarray(deltas, dtype=cp.float64)

    out_cp = plan.batch_devices(
        1.5, params={}, onsite_deltas=deltas_cp, out="cupy")
    assert isinstance(out_cp, cp.ndarray)
    assert out_cp.dtype == cp.float64
    assert out_cp.device.id == cp.cuda.Device().id
    assert np.max(np.abs(cp.asnumpy(out_cp) - out_np)) <= 1e-13

    out_dl = plan.batch_devices(
        1.5, params={}, onsite_deltas=deltas_cp, out="dlpack")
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

    out_from_dl = plan.batch_devices(
        1.5, params={}, onsite_deltas=_DLWrap(deltas_cp), out="cupy")
    assert np.max(np.abs(cp.asnumpy(out_from_dl) - out_np)) <= 1e-13


def test_scan_auto_quadtree_paths(monkeypatch):
    import kwantgpu
    from _kwantgpu import scan as scanmod

    monkeypatch.setattr(scanmod, "_QUADTREE_MIN_SWEEP_SITES", 1)
    monkeypatch.setattr(scanmod, "_QUADTREE_MIN_BATCH_SITES", 1)
    fsys = _square_2d(6, 10)
    energies = np.linspace(0.6, 2.4, 9)
    scan = kwantgpu.Scan(fsys)
    got = scan.transmissions(energies, params=[{}] * len(energies))
    assert scan.stats["method"] == "quadtree"
    ref = np.stack([_stock_t(fsys, e) for e in energies])
    assert np.max(np.abs(got - ref)) <= 1e-11

    rng = np.random.default_rng(321)
    B = 3
    deltas = rng.uniform(-0.2, 0.2, size=(B, len(fsys.sites)))
    scan_b = kwantgpu.Scan(fsys)
    got_b = scan_b.batch_devices(1.5, params={}, onsite_deltas=deltas)
    assert scan_b.stats["method"] == "quadtree"
    for b in range(B):
        ref_b = _stock_t(_perturbed_ref(fsys, deltas[b]), 1.5)
        assert np.max(np.abs(got_b[b] - ref_b)) <= 1e-11


def test_fp32_pivot_and_unitarity_retries_in_fp64(monkeypatch):
    from _kwantgpu import quadtree as quadtree_mod

    monkeypatch.setattr(quadtree_mod, "_FP32_SCORE_LIMIT", float("inf"))
    fsys = _square_2d(6, 10, disorder=0.35)
    plan = QuadTreePlan.from_system(fsys, leaf_max=12)
    energies = np.array([0.7, 1.5, 2.8])
    ref = np.stack([_stock_t(fsys, e) for e in energies])

    base = plan.transmissions(energies, params=[{}] * len(energies),
                              precision="float32")
    assert base.dtype == np.float32
    assert plan.stats["fp32_fp64_retries"] == 0
    assert plan.stats["fallbacks"] == 0
    assert np.max(np.abs(base - ref)) <= 5e-3

    # Force the pivot-ratio gate to flag every sample.
    monkeypatch.setattr(quadtree_mod, "_ILL_PIV_LIMIT_FP32", 2.0)
    got = plan.transmissions(energies, params=[{}] * len(energies),
                             precision="float32")
    assert plan.stats["fp32_fp64_retries"] == len(energies)
    assert plan.stats["fallbacks"] == 0
    assert np.max(np.abs(got - ref)) <= 1e-4

    # Keep the pivot gate quiet and fail unitarity for one sample only.
    monkeypatch.setattr(quadtree_mod, "_ILL_PIV_LIMIT_FP32", 1e-5)
    orig_cons = quadtree_mod._conservation_errors
    state = {"n": 0}

    def fake_cons(res):
        out = orig_cons(res)
        state["n"] += 1
        if state["n"] == 1:
            out = np.asarray(out, dtype=np.float64).copy()
            out[1] = 2.0
        return out

    monkeypatch.setattr(quadtree_mod, "_conservation_errors", fake_cons)
    got_u = plan.transmissions(energies, params=[{}] * len(energies),
                               precision="float32")
    assert plan.stats["fp32_fp64_retries"] == 1
    assert plan.stats["fallbacks"] == 0
    assert np.max(np.abs(got_u - ref)) <= 5e-3

    # Score gate alone also triggers the FP64 quadtree retry.
    monkeypatch.setattr(quadtree_mod, "_conservation_errors", orig_cons)
    monkeypatch.setattr(quadtree_mod, "_FP32_SCORE_LIMIT", -1.0)
    got_s = plan.transmissions(energies, params=[{}] * len(energies),
                               precision="float32")
    assert plan.stats["fp32_fp64_retries"] == len(energies)
    assert np.max(np.abs(got_s - ref)) <= 1e-4


def test_fp32_batch_devices_retries_only_bad_samples(monkeypatch):
    from _kwantgpu import quadtree as quadtree_mod

    monkeypatch.setattr(quadtree_mod, "_FP32_SCORE_LIMIT", float("inf"))
    fsys = _square_2d(6, 10)
    N = len(fsys.sites)
    rng = np.random.default_rng(123)
    B = 3
    deltas = rng.uniform(-0.25, 0.25, size=(B, N)).astype(np.float32)
    plan = QuadTreePlan.from_system(fsys, leaf_max=12)
    ref = np.stack([
        _stock_t(_perturbed_ref(fsys, deltas[b].astype(np.float64)), 1.5)
        for b in range(B)
    ])

    base = plan.batch_devices(1.5, params={}, onsite_deltas=deltas,
                              precision="float32")
    assert base.dtype == np.float32
    assert plan.stats["fp32_fp64_retries"] == 0
    assert plan.stats["fallbacks"] == 0
    assert np.max(np.abs(base - ref)) <= 5e-3

    # Force every device through the FP64 quadtree retry.
    monkeypatch.setattr(quadtree_mod, "_ILL_PIV_LIMIT_FP32", 2.0)
    got = plan.batch_devices(1.5, params={}, onsite_deltas=deltas,
                             precision="float32")
    assert plan.stats["fp32_fp64_retries"] == B
    assert plan.stats["fallbacks"] == 0
    assert np.max(np.abs(got - ref)) <= 1e-4

    # Selective unitarity-triggered retry: only device 1 is ill-conditioned.
    monkeypatch.setattr(quadtree_mod, "_ILL_PIV_LIMIT_FP32", 1e-5)
    orig_cons = quadtree_mod._conservation_errors

    def fake_cons(res):
        out = np.asarray(orig_cons(res), dtype=np.float64).copy()
        out[1] = 2.0
        return out

    monkeypatch.setattr(quadtree_mod, "_conservation_errors", fake_cons)
    got_u = plan.batch_devices(1.5, params={}, onsite_deltas=deltas,
                               precision="float32")
    assert plan.stats["fp32_fp64_retries"] == 1
    assert plan.stats["fallbacks"] == 0
    assert np.max(np.abs(got_u - ref)) <= 5e-3


def test_mixed_transmissions_and_batch_devices_exact_wide():
    from _kwantgpu.block_cuda import MIXED_STATS

    # 30 x 50 sites: the root separator is 2 * 30 = 60 orbitals, wide enough
    # to exercise the FP32-LU + Ozaki mixed solve and Int8 GEMM thresholds.
    fsys = _square_2d(30, 50)
    plan = QuadTreePlan.from_system(fsys, leaf_max=48)
    energies = np.array([0.7, 1.5, 2.3])
    solves_before = MIXED_STATS["solves"]
    slices_before = MIXED_STATS["slices"]
    got = plan.transmissions(energies, params=[{}] * len(energies),
                             precision="mixed")
    assert plan.stats["method"] == "quadtree"
    assert plan.stats["precision"] == "mixed"
    assert plan.stats["fallbacks"] == 0
    assert got.dtype == np.float64
    assert MIXED_STATS["solves"] > solves_before
    assert MIXED_STATS["slices"] > slices_before
    ref = np.stack([_stock_t(fsys, e) for e in energies])
    assert got.shape == ref.shape == (len(energies), 2, 2)
    assert np.max(np.abs(got - ref)) <= 1e-10

    rng = np.random.default_rng(234)
    b_count = 2
    deltas = rng.uniform(-0.25, 0.25, size=(b_count, len(fsys.sites)))
    solves_before = MIXED_STATS["solves"]
    got_b = plan.batch_devices(1.5, params={}, onsite_deltas=deltas,
                               precision="mixed")
    assert got_b.dtype == np.float64
    assert plan.stats["method"] == "quadtree"
    assert plan.stats["precision"] == "mixed"
    assert plan.stats["delta_mode"] == "scalar_site"
    assert plan.stats["devices"] == b_count
    assert plan.stats["fallbacks"] == 0
    assert MIXED_STATS["solves"] > solves_before
    assert got_b.shape == (b_count, 2, 2)
    for b in range(b_count):
        ref_b = _stock_t(_perturbed_ref(fsys, deltas[b]), 1.5)
        assert np.max(np.abs(got_b[b] - ref_b)) <= 1e-10


def test_scan_mixed_routes_to_quadtree(monkeypatch):
    import kwantgpu
    from _kwantgpu import scan as scanmod
    from _kwantgpu.block_cuda import MIXED_STATS

    monkeypatch.setattr(scanmod, "_QUADTREE_MIN_SWEEP_SITES", 1)
    monkeypatch.setattr(scanmod, "_QUADTREE_MIN_BATCH_SITES", 1)
    fsys = _square_2d(30, 50)
    energies = np.linspace(0.7, 2.0, 8)
    solves_before = MIXED_STATS["solves"]
    scan = kwantgpu.Scan(fsys, precision="mixed")
    got = scan.transmissions(energies, params=[{}] * len(energies))
    assert scan.stats["method"] == "quadtree"
    assert scan.stats["reduction"] == "quadtree"
    assert scan.stats["precision"] == "mixed"
    assert scan.stats["backend"] == "cuda"
    assert MIXED_STATS["solves"] > solves_before
    assert got.dtype == np.float64
    ref = np.stack([_stock_t(fsys, e) for e in energies])
    assert np.max(np.abs(got - ref)) <= 1e-10

    rng = np.random.default_rng(345)
    b_count = 2
    deltas = rng.uniform(-0.25, 0.25, size=(b_count, len(fsys.sites)))
    solves_before = MIXED_STATS["solves"]
    scan_b = kwantgpu.Scan(fsys, precision="mixed")
    got_b = scan_b.batch_devices(1.5, params={}, onsite_deltas=deltas)
    assert scan_b.stats["method"] == "quadtree"
    assert scan_b.stats["precision"] == "mixed"
    assert scan_b.stats["backend"] == "cuda"
    assert MIXED_STATS["solves"] > solves_before
    assert got_b.shape == (b_count, 2, 2)
    for b in range(b_count):
        ref_b = _stock_t(_perturbed_ref(fsys, deltas[b]), 1.5)
        assert np.max(np.abs(got_b[b] - ref_b)) <= 1e-10


@pytest.mark.parametrize("precision,tol", [("float64", 1e-10), ("mixed", 1e-8),
                                            ("float32", 2e-4)])
@pytest.mark.parametrize("compile", [False, True])
def test_scan_traced_gates(monkeypatch, precision, tol, compile):
    import kwantgpu
    from test_scan import gated_square
    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda")
    monkeypatch.setattr("_kwantgpu.scan._QUADTREE_MIN_SWEEP_SITES", 1)
    monkeypatch.setattr("_kwantgpu.scan._QUADTREE_MIN_BATCH_SITES", 1)
    system = gated_square(lambda s, V0: 4 + np.where(V0 > .1, V0, .1),
                          lambda s, V0, u: 4 + .1 * V0 + u)
    points = [dict(V0=v, u=.01*i) for i, v in enumerate(
        (.2, .4, .3, -.5, -.3, .25, -.1, .15))]
    expected = [_stock_t(system, 1., p) for p in points]
    scan = kwantgpu.Scan(system, compile=compile, precision=precision)
    got = scan.transmissions(1., params=points)
    assert scan.stats["method"] == "quadtree"
    np.testing.assert_allclose(got, expected, atol=tol, rtol=0)
    batch = scan.batch_devices(1., params=points,
                               onsite_deltas=np.zeros((2, len(system.sites))))
    assert scan.stats["method"] == "quadtree"
    np.testing.assert_allclose(batch, [expected, expected], atol=tol, rtol=0)
