"""Exact lead-grid reuse and selective FP64 reordering and refinement."""
from collections import OrderedDict
import sys
from types import SimpleNamespace

import kwant
import numpy as np
import pytest
from scipy import sparse

from _kwantgpu import cudss_batch as cb, delayed
from _kwantgpu.quadtree import QuadTreePlan
from _kwantgpu.scan import Scan
from _kwantgpu.surface import TransmissionBatch
from benchmarks import paper_majorana as maps
from benchmarks.devices import build_majorana_1d
from benchmarks.integration import bulk
from test_kwantgpu import cuda


def test_grid_retention_and_chunk_headroom(monkeypatch):
    # Model the largest grid without requiring a 309 MiB test allocation.
    free = 24 * 2**30
    pool_limit = 0
    pool = SimpleNamespace(get_limit=lambda: pool_limit, used_bytes=lambda: 2**30)
    runtime = SimpleNamespace(memGetInfo=lambda: (free, 24 * 2**30))
    tb = object.__new__(TransmissionBatch)
    tb.xp = SimpleNamespace(cuda=SimpleNamespace(runtime=runtime),
                            get_default_memory_pool=lambda: pool)
    tb.plan = SimpleNamespace(method="chain", program=True, size=448,
                              lead_names=[], _chunk_size=lambda *a, **k: 50)
    tb._wide_gpu_leads = True
    tb.basis, tb.lead_programs = None, {}
    es = np.linspace(.5, 2.5, 101)
    sigma = SimpleNamespace(nbytes=101 * 448**2 * 16)
    groups = {((), e): i for i, e in enumerate(es)}
    tb._remember_surfaces(groups, sigma, np.arange(101), True)
    old, idx = tb._begin_leads([{}]*101, es, overlap=True)()
    assert old is sigma
    np.testing.assert_array_equal(idx, np.arange(len(es)))
    assert not tb._surface_fits(513 * 2**20, 101, False)
    assert tb._cached_surfaces([()]*100, es[1:], False) is None
    assert tb._cached_surfaces([()]*101, es[::-1], False) is None
    free = 11 * 2**30  # enough memory for retention but not the normal chunk
    assert tb._surface_fits(sigma.nbytes, 101, False)
    assert not tb._surface_fits(sigma.nbytes, 101, True)
    pool_limit = 3 * 2**30
    assert not tb._surface_fits(sigma.nbytes, 101, False)

    def fresh(*args, **kw):
        assert tb._last_surfaces is None
        return 'fresh'

    monkeypatch.setattr(tb, "_begin_wide_gpu_leads", fresh)
    assert tb._begin_leads([{}]*101, es) == 'fresh'


def test_clear_compact_tree_grid():
    fs = bulk(4, 12, 2)
    scan = Scan(fs)
    tree = scan._quadtree_plan_obj = QuadTreePlan.from_system(fs)
    engine = tree._transport(False)
    grid = [1.21, 1.39, 1.21]
    sigma, rows = engine.leads([{}]*3, grid)
    second, reuse = engine.leads([{}]*3, grid)
    assert sigma is second and len(sigma) == 2
    np.testing.assert_array_equal(rows, [0, 1, 0])
    np.testing.assert_array_equal(rows, reuse)
    tree._retry_points[1] = scan._cudss_points[1] = 2
    scan.clear_leads()
    assert engine.tb._last_surfaces is None
    assert not tree._retry_points and not scan._cudss_points


@pytest.mark.parametrize("gpu", [False, pytest.param(True, marks=cuda)])
def test_flagged_absorbing_wire(monkeypatch, gpu):
    fs, params = build_majorana_1d("small", n=10000, points=101)
    e = .07200000000000001
    p = dict(params["params"][0], bias=e)
    scan = Scan(fs, compile=True, check_hermiticity=False)
    scan._prepare(p)
    tb = TransmissionBatch(scan.plan, cuda=gpu)
    monkeypatch.setattr(tb, "_retry_mask", lambda shape: tb.xp.ones(shape, np.int32))
    expected = cb.transmissions_from_smatrix(
        kwant.smatrix(fs, e, params=p, check_hermiticity=False))
    np.testing.assert_allclose(tb([e], [p])[0], expected, atol=1.e-10, rtol=0.)
    # The inward fold uses current conservation, unavailable with absorption.
    assert tb.stats["order_retries"] == 1
    assert tb.stats["stock_retries"] == 0


@pytest.mark.parametrize("w,length,channels", [
    (39, 77, 20), (71, 141, 36), (122, 246, 61), (180, 360, 90), (224, 448, 112)])
def test_separable_strip_pole(w, length, channels):
    fs = bulk(w, length, 2)
    tree = QuadTreePlan.from_system(fs)
    grid = np.linspace(.5, 2.5, 101)
    np.testing.assert_array_equal(tree._strip.candidates(grid), [75])
    got = tree.transmissions([2.], params=[{}])
    # Independent ballistic channel count. At odd widths there is a jump
    # exactly at E=2. Follow the rank selected by the actual lead solver.
    if w % 2:
        rank = kwant.smatrix(fs, 2.).num_propagating(0)
        assert rank in (channels-1, channels)
        channels = rank
    np.testing.assert_allclose(got, channels, atol=1.e-9, rtol=0.)
    assert tree.stats["delayed_points"] == 1 and tree.stats["fallbacks"] == 0


def test_delayed_mixed_grid():
    tree = QuadTreePlan.from_system(bulk(39, 77, 2))
    es = np.array([1.999999, 2., 2.000001])
    got = tree.transmissions(es, params=[{}]*3)
    assert tree.stats["delayed_points"] == 1
    np.testing.assert_allclose(got[0], 19., atol=1.e-9, rtol=0.)
    np.testing.assert_allclose(got[2], 20., atol=1.e-9, rtol=0.)
    # An arbitrary change to the hopping must disable the separable route.
    tree.basis_csr[0][0, 1] += 1.e-14
    assert delayed.strip(tree, object()) is None


def test_delayed_resonance_and_residual(monkeypatch):
    # Weak, wide-band leads. Compare with an unreduced dense resolvent
    # across a narrow resonance, then corrupt the solution before validation.
    w, length = 3, 12
    strip = delayed.Strip(length, w, 4., -1., -1., None)
    h = bulk(w, length, 2).hamiltonian_submatrix()
    contacts = np.r_[0:w, len(h)-w:len(h)]
    eps = 1.e-5
    sig = -1j * eps * np.eye(2*w)[None]
    h[contacts, contacts] -= 1j * eps
    e0 = strip.levels[0] - 2*np.cos(3*np.pi/(length+1))
    for e in (e0 - 1.e-6, e0, e0 + 1.e-6, strip.interior[0, 1]):
        g = np.linalg.inv(e*np.eye(len(h)) - h)
        expected = (2*eps)**2 * np.linalg.norm(g[-w:, :w])**2
        np.testing.assert_allclose(strip.solve(e, sig, np), expected,
                                   atol=1.e-9, rtol=0.)
    # S=I conserves perfectly, yet the residual is one.
    monkeypatch.setattr(np.linalg, "solve", lambda a, b: np.zeros_like(b))
    assert strip.solve(e0, sig, np) is None


def test_disorder_bank_and_all_call_counts():
    seeds = [8, 12, 9]
    sites = np.arange(2, 10)
    bank = maps._generate_disorder_bank(3, 12, sites, 1., 30., 8, seeds)
    for i, seed in enumerate(seeds):
        row = maps._generate_disorder_bank(1, 12, sites, 1., 30., seed)
        np.testing.assert_array_equal(bank[i], row[0])

    class FakeScan:
        counts = iter([8, 0, 2, 1, 0])

        def batch_devices(self, e, *, onsite_deltas, **kw):
            self.stats = dict(order_retries=next(self.counts))
            return np.zeros((len(onsite_deltas), len(e), 4, 4))

    result = maps._run_dataset_precision(FakeScan(), bank, sites, [.1], [.2, .3],
                                         np.array([0.]), precision="float64",
                                         use_cuda=False, batch_chunk=2)
    assert result["retries_per_call"] == [0, 2, 1, 0]
    assert result["total_retries"] == 3


@pytest.fixture
def reduced_cpu(monkeypatch):
    """Use a dense oracle for just the linear solve, keeping API assembly,
    RHS indexing, mode recovery, validation and retry selection intact.
    """
    calls = []

    class Solver:
        _refine_rows = cb.BatchedCUDSS._refine_rows
        ir_steps = 0
        ir_adaptive = True
        cp = np

        def __init__(self, ia, ja, n, dtype, **kw):
            self._indptr_g, self._indices_g, self.n = ia, ja, n
            self.dtype = np.dtype(dtype)

        def solve(self, values, rhs, rows, chunk_bytes=None):
            self.refined = self.stock_retries = 0
            self._residual_ids = []
            calls.append((self.ir_steps, len(values)))
            buf = np.zeros((len(values), rhs.nrhs, self.n), complex)
            rhs(buf, 0, len(values))
            out = np.stack([linear(a, self._indptr_g, self._indices_g, b)[:, rows]
                            for a, b in zip(values, buf)])
            if len(calls) == 1:
                out[0] *= .8
                out[-1] = np.nan
            return out

        def close(self):
            pass

    def linear(a, ia, ja, b):
        mat = sparse.csr_matrix((a, ja, ia), shape=(b.shape[1],)*2)
        return np.linalg.solve(mat.toarray(), b.T).T

    monkeypatch.setitem(sys.modules, "cupy", np)
    monkeypatch.setattr(cb, "BatchedCUDSS", Solver)
    monkeypatch.setattr(cb.cudss_residual, "stock", linear)
    monkeypatch.delenv("KWANTGPU_CUDSS_IR_STEPS", raising=False)
    return calls


@pytest.mark.parametrize("transmission_only", [True, False])
def test_selective_sweep(reduced_cpu, transmission_only):
    fs = bulk(3, 7, 2)
    grid = [1.27, 1.61, 2.44]
    points = OrderedDict()
    for n in range(2):
        stats = {}
        got, _ = cb.scatter_batch_systems(
            fs, grid, [{}]*len(grid), stats=stats, point_cache=points,
            transmission_only=transmission_only)
        for e, v in zip(grid, got):
            ref = kwant.smatrix(fs, e)
            if transmission_only:
                np.testing.assert_allclose(v, cb.transmissions_from_smatrix(ref),
                                           rtol=0., atol=1.e-11)
            else:
                np.testing.assert_allclose(v.data, ref.data, rtol=0., atol=1.e-11)
        assert stats["stock_retries"] == 0
        assert stats["unitarity_retries"] == (0 if n else 2)
        assert stats["preemptive_refinements"] == (2 if n else 0)
    assert reduced_cpu == [(0, 3), (1, 2), (1, 2), (0, 1)]


def test_selective_disorder(reduced_cpu):
    from benchmarks.batch_large import _build_perturbed_ref
    fs = bulk(3, 7, 2)
    grid = [1.23, 2.36]
    shifts = np.random.default_rng(9).normal(0, .1, (3, len(fs.sites)))
    got, stats = cb.batch_devices_cudss(fs, grid, [{}, {}], onsite_deltas=shifts)
    assert reduced_cpu == [(0, 6), (1, 2)]
    assert stats["unitarity_retries"] == 2 and stats["stock_retries"] == 0
    for i, row in enumerate(shifts):
        ref = _build_perturbed_ref(fs, {}, row, None)
        for j, e in enumerate(grid):
            want = cb.transmissions_from_smatrix(kwant.smatrix(ref, e))
            np.testing.assert_allclose(got[i, j], want, rtol=0., atol=1.e-11)


@pytest.mark.parametrize("batch", [True, False])
def test_recheck_after_ir(reduced_cpu, monkeypatch, batch):
    fs = bulk(3, 7, 2)
    monkeypatch.setattr(cb, "_unitarity_error", lambda x: np.inf)
    stats = {}
    with pytest.warns(RuntimeWarning, match="Stock Kwant"):
        if batch:
            got, stats = cb.batch_devices_cudss(fs, [1.23], [{}])
            got = got[0, 0]
        else:
            got, _ = cb.scatter_batch_systems(fs, [1.23], [{}], stats=stats,
                                              transmission_only=True)
            got = got[0]
    assert stats["stock_unitarity_failures"] == 1
    assert reduced_cpu == [(0, 1), (1, 1)]
    assert stats["stock_retries"] == 1
    want = cb.transmissions_from_smatrix(kwant.smatrix(fs, 1.23))
    np.testing.assert_allclose(got, want, rtol=0., atol=1.e-11)


@pytest.mark.parametrize("active", [0, 1, None])
def test_flux_in_physical_basis(active):
    fs = bulk(3, 7, 2)
    sm = kwant.smatrix(fs, 2.38)
    n = sm.num_propagating(0)
    scale = 1 + 2.e-9
    point = {"lead_info": sm.lead_info}
    # Changing the normalization of an incident mode scales the
    # corresponding column of the exact S matrix by the same amount.
    lead = active or 0
    sm.lead_info[lead].wave_functions[:, 0] *= scale
    offset = lead*n if active is not None else 0
    data = sm.data[:, offset:offset + (n if active is not None else 2*n)].copy()
    data[:, 0] *= scale
    counts = dict(flux_checks=0, flux_passes=0)
    assert cb._unitarity_error(data) > 1.e-9
    assert not cb._conservation_bad(data, 1.e-9, fs, point, {}, active, counts)
    assert counts == dict(flux_checks=1, flux_passes=1)
    # The cached current matrix is computed from the lead independently
    # of S. An incorrect solution and a poorly normalized lead must fail.
    data[:, 0] *= 1.00000001
    assert cb._conservation_bad(data, 1.e-9, fs, point, {}, active, counts)
    sm.lead_info[lead].wave_functions[:, 0] *= .1
    assert cb._mode_currents(fs, point, {}) is None


def test_reuse_current_factors(monkeypatch):
    # A bad solution to an identity system and a second, accepted solution.
    # One extra correction reuses the existing factors and restores B.
    a = np.ones((2, 3), complex)
    b = np.arange(6, dtype=complex).reshape(2, 1, 3)
    x = b.copy()
    x[0, 0, 1] += 1.
    x[1, 0, 2] += 1.e-14
    untouched = x[1].copy()
    session = SimpleNamespace(vals=a, x=x, rhs=b.copy(), chunk=2, nrhs=1)
    solver = object.__new__(cb.BatchedCUDSS)
    solver.cp = np
    solver.n = 3
    solver._indptr_g = np.arange(4)
    solver._indices_g = np.arange(3)
    solver.dtype = np.dtype(complex)
    solver.stock_retries = 0
    solver.ir_adaptive = True

    def relative(a, ia, ja, x, rhs):
        err = np.linalg.norm(x-rhs, axis=(1, 2)) / np.linalg.norm(rhs, axis=(1, 2))
        return SimpleNamespace(get=lambda: err)

    def residual(cp, data, ia, ja, x, rhs, r, n, nrhs):
        r[:] = rhs - x

    def correct(count):
        session.x[:] = session.rhs

    session.solve_only = correct
    monkeypatch.setattr(cb.cudss_residual, "relative", relative)
    monkeypatch.setattr(cb, "_csr_residual", residual)
    solver._check_fp64(session, 2, 1)
    np.testing.assert_array_equal(x[1], untouched)
    np.testing.assert_array_equal(x[0], b[0])
    np.testing.assert_array_equal(session.rhs, b)
    assert solver.stock_retries == 0
