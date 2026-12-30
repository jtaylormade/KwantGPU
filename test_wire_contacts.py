"""wire_contacts against fresh stock Kwant on the full benchmark wire."""
import numpy as np
import pytest
from kwant.solvers import mumps
from scipy import sparse

from affine import _equations
from benchmark_pipeline import device
from contact_reduction import ContactReduction
from reuse import ReusingSolver
from wire_contacts import wire_contacts

ENERGY = 0.37


def device_schur(system, params, width):
    """Dense Schur complement of H - E onto first then last columns."""
    h = system.hamiltonian_submatrix(params=params, sparse=True).tocsr()
    h = (h - ENERGY * sparse.identity(h.shape[0])).toarray()
    i = np.r_[np.arange(width), np.arange(h.shape[0] - width, h.shape[0])]
    j = np.setdiff1d(np.arange(h.shape[0]), i)
    return h[np.ix_(i, i)] - h[np.ix_(i, j)] @ np.linalg.solve(h[np.ix_(j, j)], h[np.ix_(j, i)])


@pytest.mark.parametrize("width", [6, 12])
@pytest.mark.parametrize("params", [dict(gate=0., bond=0.), dict(gate=-0.04, bond=0.08),
                                    dict(gate=0.04, bond=-0.06), dict(gate=0.3, bond=0.5)])
def test_matches_stock_smatrix(width, params):
    system = device(width)
    contacts = wire_contacts(width, ENERGY)
    s = device_schur(system, params, width)
    data = contacts.solve(s)
    stock = mumps.smatrix(system, ENERGY, params=params)
    np.testing.assert_allclose(data, stock.data, atol=1e-10, rtol=0)  # includes phases
    result = contacts.smatrix(data)
    for lead in (0, 1):
        np.testing.assert_array_equal(result.lead_info[lead].momenta, stock.lead_info[lead].momenta)
        np.testing.assert_array_equal(result.lead_info[lead].velocities,
                                      stock.lead_info[lead].velocities)
        assert result.num_propagating(lead) == stock.num_propagating(lead)
    assert result.transmission(1, 0) == pytest.approx(stock.transmission(1, 0), abs=1e-10)
    np.testing.assert_allclose(result.submatrix(1, 0), stock.submatrix(1, 0), atol=1e-10, rtol=0)


@pytest.mark.parametrize("width", [8, 20])
def test_contact_arrays_match_full_system(width):
    energy = ENERGY
    system = device(width).precalculate(energy, what="modes")
    params = dict(gate=0.02, bond=0.03)
    lhs, rhs, keep, num_orb, _ = _equations(ReusingSolver(), system, [0, 1], energy, params)
    full = ContactReduction(lhs, rhs, keep, num_orb)
    c = wire_contacts(width, energy)
    np.testing.assert_array_equal(full.indices, np.r_[np.arange(width),
                                  np.arange(num_orb - width, num_orb)])
    for name in ("correction", "rhs", "projection", "offset"):
        a = getattr(c, name)
        assert a.dtype == np.complex128 and a.flags.c_contiguous
        np.testing.assert_allclose(a, getattr(full, name), atol=1e-12, rtol=0)
    assert c.correction.shape == (2 * width,) * 2
    assert c.rhs.shape == c.projection.T.shape == (2 * width, c.offset.shape[0])


def test_reused_and_independent_leads_match():
    a, b = wire_contacts(10, ENERGY, reuse=True), wire_contacts(10, ENERGY, reuse=False)
    for name in ("correction", "rhs", "projection", "offset"):
        # A w by w LU and a 2w by 2w LU round differently.
        np.testing.assert_allclose(getattr(a, name), getattr(b, name), atol=5e-15, rtol=0)
    for left, right in zip(a._info, b._info):
        np.testing.assert_array_equal(left.wave_functions, right.wave_functions)
