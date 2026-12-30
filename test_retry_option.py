"""Diagnostic no-repeat calls preserve both the checks and rejected indices."""
import warnings
from collections import OrderedDict

import numpy as np
import pytest

from _kwantgpu import cudss_batch as cb, oneway, routing, surface, tree_retry
from _kwantgpu.scan import Scan
from _kwantgpu.surface import TransmissionBatch
from benchmarks.integration import bulk
from test_batch_devices import _make_strip
from test_kwantgpu import cuda
from test_lead_retries import reduced_cpu


def forbidden(*a, **kw):
    pytest.fail("diagnostic call attempted to repeat a flagged solve")


@pytest.mark.parametrize("gpu", [False, pytest.param(True, marks=cuda)])
def test_unrepaired_pairs(monkeypatch, gpu):
    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda" if gpu else "cpu")
    fs = _make_strip(3, 17, parameterized=True)
    scan = Scan(fs, compile=True)
    grid = [1.21, 1.35, 1.41]
    pts = [dict(vg=.02*i) for i in range(len(grid))]
    delta = np.random.default_rng(17).normal(0, .2, (4, len(fs.sites)))
    opts = dict(params=pts, onsite_deltas=delta)
    expected = scan.batch_devices(grid, **opts)
    flags = np.zeros((4, 3), np.int32)
    flags[0, 2] = flags[3, 1] = 1

    def mask(tb, shape):
        return tb.xp.asarray(flags.copy())

    monkeypatch.setattr(TransmissionBatch, "_retry_mask", mask)
    for retry in ({}, {"retry": True}):
        actual = scan.batch_devices(grid, **opts, **retry)
        assert scan.stats["order_retries"] == 2
        np.testing.assert_allclose(actual, expected, rtol=0., atol=1.e-9)
    for method in ("_retry_pairs", "_shifted_values", "_stock_retry"):
        monkeypatch.setattr(TransmissionBatch, method, forbidden)
    monkeypatch.setattr(oneway, "_oneway", forbidden)
    with pytest.warns(RuntimeWarning, match="2 flagged") as rec:
        actual = scan.batch_devices(grid, **opts, retry=False)
    assert len(rec) == 1 and scan.stats["flagged_indices"] == [(0, 2), (3, 1)]
    assert scan.stats["order_retries"] == scan.stats["stock_retries"] == 0
    np.testing.assert_allclose(actual, expected, rtol=0., atol=1.e-9)
    flags.fill(0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        scan.batch_devices(grid, **opts, retry=False)
    assert scan.stats["flagged_indices"] == []
    assert routing.retry_enabled()


@pytest.mark.parametrize("check", [True, False])
def test_nonfinite(monkeypatch, check):
    monkeypatch.setenv("KWANTGPU_BACKEND", "cpu")
    fs = _make_strip(3, 17, parameterized=True)
    scan = Scan(fs, compile=True)
    delta = np.zeros((2, len(fs.sites)))
    original = surface.transmissions

    def corrupt(*args):
        tx = original(*args)
        tx[1, 0, 1] = np.inf
        return tx

    monkeypatch.setattr(surface, "transmissions", corrupt)
    monkeypatch.setattr(TransmissionBatch, "_retry_pairs", forbidden)
    with pytest.warns(RuntimeWarning, match="1 flagged") as rec:
        opts = dict(onsite_deltas=delta, check_finite=check, retry=False, params={"vg": .1})
        tx = scan.batch_devices(1.31, **opts)
        assert np.isnan(tx[1]).all() and np.isfinite(tx[0]).all()
    assert len(rec) == 1 and scan.stats["flagged_indices"] == [(1, 0)]
    assert routing.retry_enabled()


@cuda
def test_aborted_join_keeps_other_rows(monkeypatch):
    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda")
    fs = bulk(8, 100, 2)
    scan = Scan(fs)
    # Move just off the pole so the rejected pivot is nonzero.
    grid = [2. + 1.e-10, 1.317]
    delta = np.random.default_rng(211).normal(0, .15, (3, len(fs.sites)))
    delta[1] = 0
    with pytest.warns(RuntimeWarning, match="1 flagged"):
        values = scan.batch_devices(grid, onsite_deltas=delta, retry=False)
    assert scan.stats["flagged_indices"] == [(1, 0)]
    assert np.isfinite(values).all()
    np.testing.assert_allclose(values[1, 0], 4., rtol=0., atol=1.e-3)
    es = np.r_[grid[0], np.linspace(1.31, 1.41, 12)]
    with pytest.warns(RuntimeWarning, match="1 flagged"):
        raw = scan.transmissions(es, params=[{}]*len(es), retry=False)
    assert scan.stats["flagged_indices"] == [(0, 0)]
    np.testing.assert_allclose(raw[0], 4., rtol=0., atol=1.e-3)
    delta[0, 0] = np.nan
    with pytest.raises(ValueError):
        scan.batch_devices(grid, onsite_deltas=delta, retry=False)


def test_sweep_no_second_tree(monkeypatch):
    monkeypatch.setenv("KWANTGPU_BACKEND", "cpu")
    fs = bulk(3, 17, 2)
    scan = Scan(fs, compile=True)
    tree = scan._get_quadtree_plan({})
    evaluate = tree.reduce_hamiltonians

    def flagged(*a, **kw):
        ends, growth, pivots = evaluate(*a, **kw)
        growth[1] = 1.e20
        return ends, growth, pivots

    def route(es, pts, *a):
        tx = tree.transmissions(es, params=pts)
        scan.stats = dict(tree.stats)
        return tx

    monkeypatch.setattr(tree, "reduce_hamiltonians", flagged)
    monkeypatch.setattr(tree, "_stock_transmissions", forbidden)
    monkeypatch.setattr(tree_retry, "repeat", forbidden)
    monkeypatch.setattr(scan, "_try_quadtree_transmissions", route)
    with pytest.warns(RuntimeWarning, match="1 flagged") as rec:
        tx = scan.transmissions([1.2, 1.32, 1.45], params=[{}]*3, retry=False)
    assert len(rec) == 1 and scan.stats["flagged_indices"] == [(0, 1)]
    assert np.isfinite(tx).all() and not scan.stats["fallbacks"]


def test_raw_cudss_sweep(reduced_cpu, monkeypatch):
    fs = bulk(3, 7, 2)
    pts = OrderedDict()
    stats = {}
    monkeypatch.setattr(cb.BatchedCUDSS, "_refine_rows", forbidden)
    monkeypatch.setattr(cb.cudss_residual, "stock", forbidden)
    with pytest.warns(RuntimeWarning, match="2 flagged") as rec:
        tx, _ = cb.scatter_batch_systems(
            fs, [1.27, 1.61, 2.44], [{}]*3, stats=stats, point_cache=pts,
            transmission_only=True, retry=False)
    assert len(rec) == 1 and stats["flagged_indices"] == [(0, 0), (0, 2)]
    assert not stats["stock_retries"] and not stats["unitarity_retries"]
    assert reduced_cpu == [(0, 3)]
    assert np.isnan(tx[-1]).all()
    assert all("_refine_first" not in p for p in pts.values())


@cuda
@pytest.mark.parametrize("w,dtype", [(1, complex), (5, complex), (16, complex),
                                      (17, complex), (32, complex), (8, np.complex64)])
def test_diagnostic_guarded_pivot(w, dtype):
    import cupy as cp
    from _kwantgpu.compiled import _reduce
    edges = np.zeros((4, 2, 4, w, w), dtype)
    edges[:, 0, 3] = np.eye(w)
    edges[1, 1, 0, 0, 0] = -1 + (1.e-6 if dtype == np.complex64 else 1.e-8)
    edges[3, 1, 0, 0, 0] = -1
    edges[:, :, 1:3] = -np.eye(w)
    flags = cp.zeros(4, cp.int32)
    with routing.no_retry():
        got = _reduce(cp.asarray(edges), cp, retry=flags)
    np.testing.assert_array_equal(flags.get(), [0, 1, 0, 1])
    assert np.isnan(got[3].get()).all()
    np.testing.assert_allclose(got[:3].get(), _reduce(edges[:3], np),
                               rtol=1.e-6 if dtype == np.complex64 else 1.e-10)


def test_unsupported_tree_falls_through(monkeypatch):
    monkeypatch.setenv("KWANTGPU_BACKEND", "cpu")
    fs = _make_strip(6, 12, parameterized=True)
    points = [dict(vg=.1, unused=1.), dict(vg=.3, unused=1.)]
    results = []
    for retry in (True, False):
        scan = Scan(fs, compile=False, affine=False)
        scan._prepare(dict(vg=.1))
        plan = scan._get_quadtree_plan(dict(vg=.1))
        original = plan.transmissions

        def unsupported(*args, **kw):
            if not routing.retry_enabled():
                routing.record_flags([True, False])
            return original(*args, **kw)

        def force_tree(es, pts, gpu, minimum):
            return Scan._try_quadtree_transmissions(scan, es, pts, True, 0)

        monkeypatch.setattr(plan, "transmissions", unsupported)
        monkeypatch.setattr(scan, "_try_quadtree_transmissions", force_tree)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            results.append(scan.transmissions([.5, .6], params=points, retry=retry))
        assert scan.stats["method"] == "general"
        if not retry:
            assert scan.stats["flagged_indices"] == []
    np.testing.assert_allclose(*results, rtol=0., atol=1.e-12)


@pytest.mark.parametrize("error", [ArithmeticError, np.linalg.LinAlgError])
def test_numerical_failure_still_raises(error, monkeypatch):
    monkeypatch.setenv("KWANTGPU_BACKEND", "cpu")
    scan = Scan(bulk(3, 17, 2), compile=True)
    tree = scan._get_quadtree_plan({})

    def fail(*args, **kwargs):
        raise error("failed factorization")

    def force_tree(es, pts, gpu, minimum):
        return Scan._try_quadtree_transmissions(scan, es, pts, True, 0)

    monkeypatch.setattr(tree, "transmissions", fail)
    monkeypatch.setattr(scan, "_try_quadtree_transmissions", force_tree)
    with pytest.raises(error, match="failed factorization"):
        scan.transmissions([.5, .6], params=[{}, {}], retry=False)
    assert routing.retry_enabled()
