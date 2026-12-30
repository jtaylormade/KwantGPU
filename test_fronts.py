"""Test the full reduced operator, including contact terms and repeated orbitals."""
import numpy as np
import pytest

from _kwantgpu.fronts import fronts
from _kwantgpu.quadtree import QuadTreePlan
from test_quadtree import (_ab_ring_flux, _bdg_four_sector, _cross_three_lead,
                           _square_2d, _square_3d_guard)


@pytest.mark.parametrize("make", [_ab_ring_flux, _bdg_four_sector, _cross_three_lead,
                                  _square_3d_guard, lambda: _square_2d(7, 11)])
@pytest.mark.parametrize("method", ["spatial", "metis", "distance"])
def test_fronts_schur(make, method):
    _check_schur(make, method)


def _check_schur(make, method):
    if method == "metis":
        pytest.importorskip("pymetis")
    sys = make()
    plan = QuadTreePlan.from_system(sys, {}, affine=False)
    energy = .873
    delta = np.random.default_rng(17).normal(0, .07, plan.n_sites)
    h = plan.basis_csr[0].toarray() + np.diag(np.repeat(delta, plan.norb) - energy)
    keep = plan.contact_order
    elim = np.setdiff1d(np.arange(len(h)), keep)
    ref = h[np.ix_(keep, keep)] - h[np.ix_(keep, elim)] @ np.linalg.solve(
        h[np.ix_(elim, elim)], h[np.ix_(elim, keep)])
    for limit in (8, 48, len(h)):
        prev = np.empty(0, complex)
        for level in fronts(plan, energy, method, limit):
            a = level.base.copy()
            m = level.shifts >= 0
            a[m] += delta[level.shifts[m]]
            for pos in level.children.transpose(3, 0, 1, 2):
                m = pos >= 0
                a[m] += prev.ravel()[pos[m]]
            s = level.s
            prev = a[:, s:, s:] - a[:, s:, :s] @ np.linalg.solve(a[:, :s, :s], a[:, :s, s:])
        np.testing.assert_allclose(prev[0], ref, rtol=0, atol=1e-9)


def test_long_range_bonds():
    from itertools import product
    from benchmarks.cuda_graph import _build
    # A cut across this strip must also cover all the second-neighbor hoppings.
    def make():
        return _build(list(product(range(23), range(6))),
                      [((-1, 0), product([0], range(6))),
                       ((1, 0), product([22], range(6)))], second_neighbor=True)
    _check_schur(make, "spatial")


@pytest.mark.parametrize("method", ["spatial", "distance", "metis"])
def test_gpu_fronts(method):
    import os
    if os.environ.get("KWANT_GPU_TESTS") != "1":
        pytest.skip("needs CUDA")
    if method == "metis":
        pytest.importorskip("pymetis")
    from _kwantgpu.fronts import FrontReplay
    from test_quadtree import _perturbed_ref, _stock_t
    system = _cross_three_lead()
    plan = QuadTreePlan.from_system(system, {}, affine=False)
    graph = FrontReplay(plan, 1.4, 3, 2**29, method, 16)
    try:
        shifts = np.random.default_rng(17).normal(0, .05, (3, len(system.sites)))
        for d in (shifts, -shifts):
            ref = np.stack([_stock_t(_perturbed_ref(system, row), 1.4) for row in d])
            np.testing.assert_allclose(graph.run(d), ref, rtol=0, atol=1e-8)
    finally:
        graph.close()
