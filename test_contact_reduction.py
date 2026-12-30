"""Dense and Kwant reference tests for contact block reduction."""
import numpy as np
import pytest
from kwant.solvers import mumps
from scipy import sparse

from affine import AffinePlan
from benchmark_pipeline import device
from contact_reduction import ContactReduction


def check_reduction(r, lhs, rhs, keep, num_orb):
    full = lhs.toarray()
    h = full[:num_orb, :num_orb]
    i = r.indices
    j = np.setdiff1d(np.arange(num_orb), i)
    s = h[np.ix_(i, i)] - h[np.ix_(i, j)] @ np.linalg.solve(
        h[np.ix_(j, j)], h[np.ix_(j, i)])
    result = r.offset - r.projection @ np.linalg.solve(s - r.correction, r.rhs)
    direct = np.linalg.solve(full, rhs.toarray())[keep]
    np.testing.assert_allclose(result, direct, atol=1e-11, rtol=1e-11)
    return result


def test_affine_pipeline_matches_mumps():
    energy = 0.37
    system = device(12).precalculate(energy, what="modes")
    n = len(system.sites)
    base = dict(gate=0., bond=0.)
    plan = AffinePlan(system, energy, params=base, names=("gate", "bond"))
    lhs, rhs, keep, _ = plan.assemble(base)
    r = ContactReduction(lhs, rhs, keep, n)
    assert rhs.shape[1] >= 4
    for point in (base, dict(gate=-0.04, bond=0.08), dict(gate=0.04, bond=-0.06)):
        lhs, rhs, keep, _ = plan.assemble(point)
        result = check_reduction(r, lhs, rhs, keep, n)
        expected = mumps.smatrix(system, energy, params=point)
        np.testing.assert_allclose(result, expected.data, atol=1e-10, rtol=0)


def test_disjoint_supports_and_permuted_outputs():
    rng = np.random.default_rng(4)

    def draw(*shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    h = draw(6, 6) + 6 * np.eye(6)
    e = draw(3, 3) + 4 * np.eye(3)
    c = np.zeros((6, 3), complex)
    d = np.zeros((3, 6), complex)
    f = np.zeros((6, 2), complex)
    c[4], d[:, 1], f[3] = draw(3), draw(3), draw(2)
    lhs = sparse.csr_matrix(np.block([[h, c], [d, e]]))
    rhs = sparse.csc_matrix(np.vstack((f, draw(3, 2))))
    keep = np.array([8, 6])
    r = ContactReduction(lhs, rhs, keep, 6)
    np.testing.assert_array_equal(r.indices, [1, 3, 4])
    check_reduction(r, lhs, rhs, keep, 6)


def test_singular_auxiliary_rejected():
    lhs = sparse.csr_matrix([[2, 1j, 0], [-1j, 3, 1], [0, 1, 0]])
    rhs = sparse.csc_matrix([[0], [0], [1]], dtype=complex)
    with pytest.raises(ValueError, match="singular auxiliary block"):
        ContactReduction(lhs, rhs, np.array([2]), 2)


@pytest.mark.parametrize("keep, n", [([1], 2), ([3], 2), ([2.0], 2), ([2], 3)])
def test_invalid_partition_or_keep(keep, n):
    lhs = sparse.csr_matrix([[2, 1j, 0], [-1j, 3, 1], [0, 1, 2]])
    rhs = sparse.csc_matrix([[0], [0], [1]], dtype=complex)
    with pytest.raises(ValueError):
        ContactReduction(lhs, rhs, np.array(keep), n)
