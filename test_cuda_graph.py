"""Regression tests for opt-in graph replay. CPU tests require no CUDA imports."""
import os

import kwant
import numpy as np
import pytest

from _kwantgpu import graph_plan
from _kwantgpu.cuda_graph import _delta_indices
from _kwantgpu.scan import Scan
from test_quadtree import (_ab_ring_flux, _bdg_four_sector, _cross_three_lead,
                           _perturbed_ref, _square_2d, _square_3d_guard, _stock_t)

cuda = pytest.mark.skipif(os.environ.get("KWANT_GPU_TESTS") != "1", reason="needs CUDA")


@pytest.mark.parametrize("make", [_ab_ring_flux, _bdg_four_sector, _square_3d_guard])
def test_planner_keeps_site_order(make, monkeypatch):
    monkeypatch.setattr(graph_plan, "_metis_splitter", lambda *args: None)
    system = make()
    plan, name, scores = graph_plan.plan_tree(system, {}, 4, 2**29)
    assert name.startswith("spatial-")
    assert scores[name]["work"] == min(s["work"] for s in scores.values())
    slots = plan.orb_leaf_node * plan.leaf_D**2 + plan.orb_leaf_slot * (plan.leaf_D+1)
    np.testing.assert_array_equal(plan.leaf_diag_idx, np.sort(slots))
    np.testing.assert_array_equal(_delta_indices(plan),
                                  np.repeat(np.arange(plan.n_sites), plan.norb)[slots.argsort()])
    with pytest.raises(MemoryError):
        graph_plan.plan_tree(system, {}, 4, 1)


def test_gpu_required(monkeypatch):
    monkeypatch.setenv("KWANTGPU_BACKEND", "cpu")
    scan = Scan(_cross_three_lead())
    with pytest.raises(RuntimeError, match="CUDA backend"):
        scan.cuda_graph(1.7, batch_size=2)
    with pytest.raises(ValueError, match="positive batch"):
        scan.cuda_graph(1.7, batch_size=0)


@cuda
@pytest.mark.parametrize("make,energy", [(_ab_ring_flux, 1.77), (_bdg_four_sector, 0.31),
                                         (_cross_three_lead, 1.4), (_square_3d_guard, 1.77)])
def test_replay_changed_onsites_and_cleanup(make, energy):
    import cupy as cp

    system = make()
    scan = Scan(system, compile=True)
    values = np.random.default_rng(9).normal(0, .06, (3, len(system.sites)))
    with scan.cuda_graph(energy, batch_size=3) as graph:
        assert graph.stats["method"] == "cuda_graph"
        for d in (values, values[::-1], -values):
            # Force unrelated allocations between launches.
            scratch = cp.full(100000, 123, dtype=complex)
            result = graph(d)
            ref = np.stack([_stock_t(_perturbed_ref(system, x), energy) for x in d])
            np.testing.assert_allclose(result, ref, atol=1e-8, rtol=0)
            del scratch
        assert graph.stats["replays"] == 3 and graph.stats["fallbacks"] == 0
        for invalid in (values[:1], values*1j, values*np.nan):
            with pytest.raises(ValueError):
                graph(invalid)
    graph.close()
    with pytest.raises(RuntimeError, match="closed"):
        graph(values)


@cuda
def test_failed_replay_uses_cudss(monkeypatch):
    system = _square_2d(4, 10)
    delta = np.zeros((1, len(system.sites)))

    def fail(_):
        raise ArithmeticError("unstable")

    with Scan(system).cuda_graph(1.7, batch_size=1) as graph:
        monkeypatch.setattr(graph.replay, "run", fail)
        for _ in range(2):
            np.testing.assert_allclose(graph(delta)[0], _stock_t(system, 1.7), atol=1.e-9, rtol=0)
        assert graph.stats["method"] == "cudss" and graph.stats["fallbacks"] == 1


@cuda
def test_tuning_is_once_with_fixed_params():
    lat = kwant.lattice.chain(norbs=1)
    system = kwant.Builder()
    system[(lat(i) for i in range(75))] = lambda site, gate: gate**2
    system[lat.neighbors()] = -1.
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1,)))
    lead[lat(0)] = 0.
    lead[lat.neighbors()] = -1.
    system.attach_lead(lead)
    system.attach_lead(lead.reversed())
    system = system.finalized()
    scan = Scan(system, compile=True)
    d = np.zeros((4, len(system.sites)))
    params = dict(gate=.34)
    with scan.cuda_graph(.23, batch_size=4, params=params, tune=True) as graph:
        result = graph(d)
        np.testing.assert_allclose(result[0], _stock_t(system, .23, params), atol=1e-9, rtol=0)
        timing = graph.stats['calibration_ms']
        assert {"cudss", "chain_replay", "tree_replay", "auto"} == timing.keys()
        assert len(graph._graphs) <= 1
        d[:, 17] = np.arange(4) * .2
        np.testing.assert_allclose(graph(d), scan.batch_devices(.23, params=params, onsite_deltas=d),
                                   rtol=0, atol=1e-8)
        assert graph.stats['calibration_ms'] is timing


@cuda
def test_singular_interior_with_open_leads():
    # At E=0 the middle site's isolated pivot vanishes. The open system
    # remains invertible because the two end sites couple to reservoirs.
    lat = kwant.lattice.chain(norbs=1)
    device = kwant.Builder()
    device[(lat(i) for i in range(3))] = 0.
    device[lat.neighbors()] = -1.
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1,)))
    lead[lat(0)] = 0.
    lead[lat.neighbors()] = -1.
    device.attach_lead(lead)
    device.attach_lead(lead.reversed())
    system = device.finalized()
    with Scan(system).cuda_graph(0., batch_size=2) as graph:
        assert graph.stats['method'] == 'cuda_graph'
        d = np.array([[0., 0., 0.], [0., .23, 0.]])
        values = graph(d)
        ref = np.stack([_stock_t(_perturbed_ref(system, row), 0.) for row in d])
        np.testing.assert_allclose(values, ref, atol=1e-9, rtol=0)
        assert graph.stats['fallbacks'] == 1 and graph.stats['method'] == 'cudss'


@cuda
@pytest.mark.parametrize("make,energy", [
    (lambda: _square_2d(4, 18), 1.7),
    (lambda: _square_2d(10, 30), .45),
    (lambda: _square_2d(36, 9), 1.25),
    (_ab_ring_flux, 1.77),
    (_bdg_four_sector, .31),
    (_square_3d_guard, 1.77),
])
def test_chain_replay_matches_stock(make, energy):
    system = make()
    values = np.random.default_rng(42).normal(0, .05, (2, len(system.sites)))
    with Scan(system, compile=True).cuda_graph(energy, batch_size=2, algorithm="chain") as graph:
        for delta in (values, -values[::-1]):
            result = graph(delta)
            ref = np.stack([_stock_t(_perturbed_ref(system, d), energy) for d in delta])
            np.testing.assert_allclose(result, ref, atol=1e-8, rtol=0)
        assert graph.stats["algorithm"] == "chain" and graph.stats["replays"] == 2
        assert not graph.stats["fallbacks"]


@cuda
def test_chain_replay_deferred_pivot_check():
    # At E=4 a width-five isolated middle slice has an eigenvalue at E.
    # The open device has five propagating channels in each lead.
    system = _square_2d(5, 3)
    delta = np.zeros((2, len(system.sites)))
    delta[1] += .23
    with Scan(system, compile=True).cuda_graph(4., batch_size=2, algorithm="chain") as graph:
        assert graph.stats["method"] == "cuda_graph"
        ref = np.stack([_stock_t(_perturbed_ref(system, d), 4.) for d in delta])
        np.testing.assert_allclose(graph(delta), ref, atol=1e-8, rtol=0)
        assert graph.stats["method"] == "cudss" and graph.stats["fallbacks"] == 1


def test_experimental_guards_without_gpu():
    from _kwantgpu import replay_real, replay_oneway

    with pytest.raises(ValueError, match="Expected chain"):
        Scan(_cross_three_lead()).cuda_graph(1.4, batch_size=2, algorithm="unknown")
    for make, module in [(_ab_ring_flux, replay_real), (_cross_three_lead, replay_oneway),
                         (_bdg_four_sector, replay_oneway)]:
        plan, _, _ = graph_plan.plan_tree(make(), {}, 2, 2**29)
        with pytest.raises(NotImplementedError):
            module.make(plan, 1.4, 2, 2**29)
    with pytest.raises(ArithmeticError):
        replay_oneway._probabilities(np.array([[[.2], [.7]]]))


@cuda
@pytest.mark.parametrize("algorithm,make,energy", [
    ("real", _square_3d_guard, 1.77),
    ("real", _bdg_four_sector, .31),
    ("oneway", _ab_ring_flux, 1.77),
    ("fused", _ab_ring_flux, 1.77),
    ("fused", _cross_three_lead, 1.4),
    ("apf", _cross_three_lead, 1.4),
    ("apf", _bdg_four_sector, .31),
])
def test_explicit_replay(algorithm, make, energy):
    system = make()
    shifts = np.random.default_rng(31).normal(0, .04, (2, len(system.sites)))
    with Scan(system).cuda_graph(energy, batch_size=2, algorithm=algorithm) as graph:
        assert list(graph._graphs) == [algorithm]
        for delta in (shifts, -shifts[::-1]):
            ref = np.stack([_stock_t(_perturbed_ref(system, d), energy) for d in delta])
            np.testing.assert_allclose(graph(delta), ref, atol=1e-8, rtol=0)
        assert graph.stats['algorithm'] == algorithm and graph.stats['replays'] == 2
        assert not graph.stats['fallbacks']


@cuda
@pytest.mark.parametrize("algorithm,make,energy", [
    ("real", _ab_ring_flux, 1.77), ("oneway", _cross_three_lead, 1.4),
    ("oneway", _bdg_four_sector, .31),
])
def test_unsupported_replay_uses_cudss(algorithm, make, energy):
    system = make()
    with Scan(system).cuda_graph(energy, batch_size=1, algorithm=algorithm) as graph:
        assert graph.stats["method"] == "cudss" and algorithm in graph.stats["unavailable"]
        assert not graph._graphs
        delta = np.zeros((1, len(system.sites)))
        np.testing.assert_allclose(graph(delta)[0], _stock_t(system, energy), atol=1e-8, rtol=0)


@cuda
def test_explicit_tuning_restricts_graphs():
    system = _square_2d(6, 18)
    with Scan(system).cuda_graph(1.7, batch_size=2, algorithm="real", tune=True) as graph:
        delta = np.zeros((2, len(system.sites)))
        np.testing.assert_allclose(graph(delta)[0], _stock_t(system, 1.7), atol=1e-8, rtol=0)
        assert set(graph.stats['calibration_ms']) == {'real_replay', 'cudss', 'auto'}
