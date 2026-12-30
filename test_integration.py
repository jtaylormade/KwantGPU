"""Regression tests for selected transport algorithms and exceptional rows."""
from types import SimpleNamespace

import kwant
import numpy as np
import pytest

from _kwantgpu import routing
from _kwantgpu.scan import Scan
from benchmarks.batch_large import DEVICE_CONFIG, _build_perturbed_ref
from benchmarks.devices import TAU_Z, build_device, smatrix_transmission_matrix
from benchmarks.integration import bulk
from test_kwantgpu import cuda


def test_memory_budget(monkeypatch):
    monkeypatch.delenv("KWANTGPU_LEGACY", raising=False)
    gib = 2**30
    assert routing.chain_budget(12*gib, "float64") == 2*gib
    assert routing.chain_budget(80*gib, "float64") == 8*gib
    assert routing.chain_budget(80*gib, "float32") == 2*gib
    with routing.legacy():
        assert routing.chain_budget(80*gib, "float64") == 2*gib


@pytest.mark.parametrize("sites,dim,n,contacts,batch,choice", [
    (8192, 2, 1, [64, 64], 256, "real"),
    (5760, 2, 1, [48, 48, 12, 12, 12, 12], 128, "fused"),
    (1440, 2, 1, [64]*4, 64, "apf"),
    (1440, 2, 1, [64]*4, 1, None),
    (1502, 2, 1, [20, 20], 512, None),
    (1728, 3, 1, [144, 144], 64, "apf"),
    (1000, 3, 4, [25, 25], 512, None),
    (300, 1, 4, [1, 1], 512, None),
])
def test_tree_rule(monkeypatch, sites, dim, n, contacts, batch, choice):
    monkeypatch.setattr(routing, "is_low_fp64_gpu", lambda: False)
    s = SimpleNamespace(pos=(0,)*dim, family=SimpleNamespace(norbs=n))
    f = SimpleNamespace(sites=[s]*sites, leads=contacts, lead_interfaces=list(map(range, contacts)))
    assert routing.fixed_tree(f, batch) == choice


def test_early_tree_opt_in(monkeypatch):
    monkeypatch.setattr(routing, "is_low_fp64_gpu", lambda: False)
    monkeypatch.delenv("KWANTGPU_EARLY_TREE", raising=False)
    site = SimpleNamespace(pos=(0, 0), family=SimpleNamespace(norbs=2))
    system = SimpleNamespace(sites=[site]*1536, leads=[1, 2], lead_interfaces=[range(24)]*2)
    batches = (31, 32, 64, 127, 128, 512)
    assert [routing.fixed_tree(system, n) for n in batches] == [None]*4 + ["fused", None]
    monkeypatch.setenv("KWANTGPU_EARLY_TREE", "1")
    assert [routing.fixed_tree(system, n) for n in batches] == [None] + ["fused"]*4 + [None]
    with routing.skip_tree():
        assert routing.fixed_tree(system, 64) is None
    system.lead_interfaces = [range(19)]*2
    assert routing.fixed_tree(system, 64) is None


def _stock(sys, e, p, delta, term, check=True):
    ref = _build_perturbed_ref(sys, p, delta, term)
    return smatrix_transmission_matrix(kwant.smatrix(ref, e, params=p, check_hermiticity=check))


@cuda
@pytest.mark.parametrize("name,index", [("graphene", 29100), ("rashba_spin", 2912)])
def test_isolated_slice_near_resonance(monkeypatch, name, index):
    """Extract one ill-conditioned row without materializing the full benchmark."""
    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda")
    f, spec = build_device(name, size="large")
    mid = len(spec["params"]) // 2
    e, p = spec["energies"][mid], spec["params"][mid]
    rng = np.random.default_rng(20261219 + sum(map(ord, name))*131)
    std = DEVICE_CONFIG[name]["disorder"]
    delta = rng.normal(0, std, (3, len(f.sites)))
    for pos in range(3, index, 256):
        rng.normal(0, std, (min(256, index-pos), len(f.sites)))
    delta[1] = rng.normal(0, std, len(f.sites))
    scan = Scan(f, compile=True)
    result = scan.batch_devices(e, params=p, onsite_deltas=delta)
    assert scan.stats["order_retries"] == 1
    for t, row in zip(result, delta):
        np.testing.assert_allclose(t, _stock(f, e, p, row, None), rtol=0, atol=1.e-8)


@cuda
def test_nonhermitian_near_resonance(monkeypatch):
    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda")
    f, spec = build_device("majorana_1d", size="large")
    p = dict(spec["params"][0], bias=0.)
    # Cancel one barrier eigenvalue in the first isolated odd slice.
    h = f.hamiltonian(1, 1, params=p)
    shifts = np.zeros((3, len(f.sites)))
    shifts[1, 1] = -np.linalg.eigvalsh(h @ TAU_Z)[0] + 1.e-10
    scan = Scan(f, compile=True, check_hermiticity=False)
    result = scan.batch_devices(0., params=p, onsite_deltas=shifts, matrix_term=TAU_Z)
    assert scan.stats["order_retries"] == 1
    np.testing.assert_allclose(result[1], _stock(f, 0., p, shifts[1], TAU_Z, False),
                               rtol=0, atol=1.e-8)


@cuda
@pytest.mark.parametrize("kind", ["real", "apf", "fused"])
def test_prepared_tree(monkeypatch, kind):
    import cupy as cp
    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda")
    monkeypatch.setattr(routing, "fixed_tree", lambda *_: None if routing._skip_tree.get() else kind)
    f = bulk(6, 24, 2)
    scan = Scan(f, compile=True)
    delta = np.random.default_rng(7).normal(0, .1, (32, len(f.sites)))
    a = scan.batch_devices(1.3, onsite_deltas=cp.asarray(delta), out="cupy")
    assert scan.stats["algorithm"] == kind
    assert not scan.stats["reused_preparation"]
    b = scan.batch_devices(1.3, onsite_deltas=delta[:32][::-1])
    assert scan.stats["reused_preparation"]
    np.testing.assert_allclose(a.get(), b[::-1], rtol=0, atol=1.e-10)
    np.testing.assert_allclose(b[0], _stock(f, 1.3, {}, delta[-1], None), rtol=0, atol=1.e-10)
    if kind == "fused":
        # Tune a single leaf of a single row to singularity. A spatial
        # Schur reduction fails here but a lead-connected solve is regular.
        eng = scan._prepared_tree[1][1]
        tree = eng.plan
        s = tree.s_levels[-1]
        ids = tree.pre_globals[-1][0, :s]
        ids = ids[ids >= 0]
        h = f.hamiltonian_submatrix(to_sites=ids, from_sites=ids)
        delta[3, ids] = 1.3 - np.linalg.eigvalsh(h)[0]
        got = scan.batch_devices(1.3, onsite_deltas=delta)
        assert scan.stats["fallbacks"] == 1
        assert scan.stats["tree_retries"] == 1
        assert scan.stats["cudss_retries"] == scan.stats["stock_retries"] == 0
        np.testing.assert_allclose(got[3], _stock(f, 1.3, {}, delta[3], None),
                                   rtol=0, atol=1.e-8)
    monkeypatch.setenv("KWANTGPU_LEGACY", "1")
    scan.batch_devices(1.3, onsite_deltas=delta[:2])
    assert scan.stats["algorithm"] == "chain"


@pytest.mark.parametrize("width,batch,bond,low,kernel", [
    (48, 512, 2, False, "fused"), (68, 512, 2, False, "fused"),
    (100, 64, 2, False, "fused"), (144, 256, 4, False, "fused"),
    (100, 64, 2, True, "native"), (100, 16, 2, False, "native"),
    (32, 512, 1, False, "native"), (68, 512, 8, False, "native")])
def test_fold_selection(width, batch, bond, low, kernel):
    assert routing.fold_kernel(width, batch, bond, low) == kernel


@cuda
def test_real_sweep_and_empty_delta_map(monkeypatch):
    from _kwantgpu import scan as scan_module
    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda")
    monkeypatch.setattr(scan_module, "_QUADTREE_MIN_BATCH_SITES", 1)
    monkeypatch.setattr(routing, "real_tree", lambda *_: routing.enabled())
    f = bulk(6, 24, 2)
    s = Scan(f, compile=True)
    es = np.linspace(.93, 1.4, 4)
    expected = [smatrix_transmission_matrix(kwant.smatrix(f, e)) for e in es]
    got = s.batch_devices(es)
    assert s.stats["algorithm"] == "real_quadtree"
    assert got.shape == (1, 4, 2, 2)
    np.testing.assert_allclose(got[0], expected, rtol=0, atol=1.e-10)
    with routing.legacy():
        np.testing.assert_allclose(s.batch_devices(es)[0], expected, rtol=0, atol=1.e-10)


@cuda
def test_cache_input_mutation_and_unsupported_routes(monkeypatch):
    from benchmarks.devices import build_majorana_3d
    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda")
    f, spec = build_majorana_3d("large", length=8, width_y=3, width_z=3)
    p, e = spec["params"][12], .05
    delta = np.random.default_rng(91).normal(0, .1, (3, 2))
    term = TAU_Z.copy()
    sites = np.array([4, 6])
    scan = Scan(f, compile=True)
    for i in range(3):
        actual = scan.batch_devices(e, params=p, onsite_deltas=delta, sites=sites,
                                    matrix_term=term)
        assert scan.stats["reused_preparation"] == (i == 1)
        for got, row in zip(actual, delta):
            full = np.zeros(len(f.sites))
            full[sites] = row
            np.testing.assert_allclose(got, _stock(f, e, p, full, term), atol=1.e-9, rtol=0)
        if i == 1:
            sites[0] = 8
            term *= -.5
    def unexpected(*args):
        pytest.fail("unsupported inputs must not enter the fixed tree")
    monkeypatch.setattr(routing, "fixed_tree", unexpected)
    scan.batch_devices(e, params=p, onsite_deltas=np.tile(delta, (16, 1)),
                       sites=sites, matrix_term=term)
    scan.batch_devices(e, params=p, onsite_deltas=np.zeros((32, len(f.sites))),
                       check_hermiticity=False)
    scan.batch_devices([e, e+.01], params=p, onsite_deltas=np.zeros((32, len(f.sites))))


def test_direct_tree_global_delta_order():
    from _kwantgpu.quadtree import QuadTreePlan
    f = bulk(5, 12, 2)
    plan = QuadTreePlan.from_system(f, leaf_max=12)
    shifts = np.linspace(-.2, .3, plan.n_orbitals)
    got = plan.reduce_hamiltonians([1.31], deltas=shifts[None], xp=np)[0]
    h = f.hamiltonian_submatrix() + np.diag(shifts - 1.31)
    c = plan.contact_order
    a = np.setdiff1d(np.arange(len(h)), c)
    expected = h[np.ix_(c, c)] - h[np.ix_(c, a)] @ np.linalg.solve(
        h[np.ix_(a, a)], h[np.ix_(a, c)])
    np.testing.assert_allclose(got, expected, atol=1.e-10, rtol=0)


@cuda
@pytest.mark.parametrize("batch", [False, True])
def test_tree_retry_sweep(monkeypatch, batch):
    """One failing energy or device must keep the correct leads and gate."""
    from test_scan import gated_square
    from _kwantgpu.quadtree import QuadTreePlan
    f = gated_square(lambda s, v: 4 + v**2 + .003*s.tag[0],
                     lambda s, v: 4 + .1*v)
    points = [dict(v=v) for v in (.1, .2, -.3)]
    energies = np.array([1.23, 1.35, 1.57])
    tree = QuadTreePlan.from_system(f, points[0], leaf_max=24)
    original = tree.reduce_hamiltonians
    monkeypatch.setattr(routing, "real_tree", lambda *_: True)
    shifts = np.random.default_rng(5).normal(0, .1, (2, 2))
    sites = np.array([14, 37])
    def run():
        if batch:
            return tree.batch_devices(energies, params=points, sites=sites,
                                      onsite_deltas=shifts, matrix_term=np.array([[.3]]))
        return tree.transmissions(energies, params=points)

    good = run()
    assert tree._retry_plan is None

    def failure(es, **kw):
        ends, g, p = original(es, **kw)
        if not batch or es[0] == energies[1]:
            ends[1] = 0.
            g[1] = np.inf
        return ends, g, p

    monkeypatch.setattr(tree, "reduce_hamiltonians", failure)
    for first in (True, False):
        got = run()
        assert tree.stats["tree_retries"] == 1
        assert tree.stats["cudss_retries"] == tree.stats["stock_retries"] == 0
        assert (tree.stats["retry_build_s"] > 0) == first
        np.testing.assert_allclose(got, good, atol=1.e-9, rtol=0)
    if batch:
        delta = np.zeros(len(f.sites))
        delta[sites] = .3*shifts[1]
        ref = _stock(f, energies[1], points[1], delta, None)
        np.testing.assert_allclose(got[1, 1], ref, atol=1.e-9, rtol=0)
    else:
        ref = smatrix_transmission_matrix(kwant.smatrix(f, energies[1], params=points[1]))
        np.testing.assert_allclose(got[1], ref, atol=1.e-9, rtol=0)


@cuda
@pytest.mark.parametrize("sparse_fails", [False, True])
def test_tree_last_resort(monkeypatch, sparse_fails):
    from _kwantgpu import cudss_batch
    from _kwantgpu.quadtree import QuadTreePlan
    f = bulk(6, 19, 2)
    plan = QuadTreePlan.from_system(f, leaf_max=24)
    monkeypatch.setattr(routing, "PIVOT_LIMIT", 2.)
    monkeypatch.setattr(cudss_batch, "cudss_available", lambda: True)
    if sparse_fails:
        def reject(*args, **kwargs):
            raise ArithmeticError("failed second ordering and sparse solve")
        monkeypatch.setattr(cudss_batch, "batch_devices_cudss", reject)
    delta = np.random.default_rng(12).normal(0, .1, (2, len(f.sites)))
    got = plan.batch_devices(1.3, onsite_deltas=delta)
    assert plan.stats["tree_retries"] == plan.stats["cudss_retries"] == 2
    assert plan.stats["stock_retries"] == (2 if sparse_fails else 0)
    for row, value in zip(delta, got):
        np.testing.assert_allclose(value, _stock(f, 1.3, {}, row, None),
                                   rtol=0, atol=1.e-9)


@pytest.mark.parametrize("n,w,m,precision,expect", [
    (7900, 64, 64, "float64", False), (8192, 64, 64, "float64", True),
    (10080, 24, 32, "float64", False), (10080, 56, 32, "float64", True),
    (10080, 56, 4, "float64", False), (10080, 56, 32, "mixed", False),
    (10080, 56, 32, "float32", False)])
def test_real_sweep_rule(monkeypatch, n, w, m, precision, expect):
    f = SimpleNamespace(sites=[SimpleNamespace(family=SimpleNamespace(norbs=1))]*n,
                        leads=[0, 1], lead_interfaces=[range(w)]*2)
    monkeypatch.setattr(routing, "_hopper", lambda: True)
    assert routing.early_tree_sweep(f, precision, m) == expect
    with routing.legacy():
        assert not routing.early_tree_sweep(f, precision, m)
    monkeypatch.setattr(routing, "_hopper", lambda: False)
    assert not routing.early_tree_sweep(f, precision, m)


@cuda
def test_hopper_real_sweep_dispatch(monkeypatch):
    monkeypatch.setattr(routing, "_hopper", lambda: True)
    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda")
    f = bulk(64, 128, 2)
    scan = Scan(f, compile=True)
    es = np.linspace(.5, 2.5, 8)
    result = scan.transmissions(es, params=[{}]*len(es))
    assert scan.stats["algorithm"] == "real_quadtree"
    for i in (0, 4, 7):
        ref = smatrix_transmission_matrix(kwant.smatrix(f, es[i]))
        np.testing.assert_allclose(result[i], ref, rtol=0, atol=1.e-9)
    scan._quadtree_plan_obj.real_basis = False
    assert scan._try_quadtree_transmissions(es, [{}]*len(es), True, 20000) is None
