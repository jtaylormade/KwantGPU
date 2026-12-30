"""Check the prepared equations and full scattering matrices against Kwant."""
import kwant
import numpy as np
import pytest
from kwant.solvers import mumps
from kwant.solvers.common import SMatrix
from scipy import sparse

from affine import AffinePlan
from reuse import ReusingSolver


REFERENCE = dict(gate=0.25, hop=-0.5, offset=0.0)
NAMES = ("gate", "hop")


@pytest.fixture
def device():
    lat = kwant.lattice.chain(norbs=1)

    def potential(site, gate, hop):
        return (site.tag[0] - 2) * (gate - 0.25) + 0.1 * (hop + 0.5)

    def bond(a, b, hop):
        # Absent at the reference, complex at the unit shift.
        return (-1 + 0.3j) * (hop + 0.5)

    def lead_onsite(site, offset):
        return offset

    system = kwant.Builder()
    system[(lat(i) for i in range(5))] = potential
    system[lat.neighbors()] = -1
    system[lat(2), lat(3)] = bond
    lead = kwant.Builder(kwant.TranslationalSymmetry([-1]))
    lead[lat(0)] = lead_onsite
    lead[lat.neighbors()] = -1
    system.attach_lead(lead)
    right = kwant.Builder(kwant.TranslationalSymmetry([1]))
    right[lat(0)] = 2.25
    right[lat.neighbors()] = -1
    system.attach_lead(right)
    return system.finalized()


@pytest.mark.parametrize("energy, channels", [(1.0, 2), (0.0, 1), (6.0, 0)])
def test_equations_and_mumps(device, energy, channels):
    plan = AffinePlan(device, energy, params=REFERENCE, names=NAMES)
    solver = mumps.Solver()
    first, _, _, first_s = plan.assemble({})
    for point in ({"hop": 0.2}, {"gate": -0.1, "hop": 0.3}, {"gate": 0.1}, {}):
        lhs, rhs, keep, smatrix = plan.assemble(point)
        params = {**REFERENCE, **point}
        fresh, _ = ReusingSolver()._make_linear_sys(device, [0, 1], energy, params=params)
        assert sparse.isspmatrix_csr(lhs) and lhs.has_canonical_format
        assert sparse.isspmatrix_csc(rhs) and rhs.has_canonical_format
        assert lhs.dtype == rhs.dtype == smatrix.data.dtype == np.complex128
        assert not rhs.data.flags.writeable and not keep.flags.writeable
        np.testing.assert_array_equal(lhs.indices, first.indices)
        np.testing.assert_array_equal(lhs.indptr, first.indptr)
        assert not np.shares_memory(lhs.data, first.data)
        assert smatrix is not first_s and not np.shares_memory(smatrix.data, first_s.data)
        np.testing.assert_allclose(lhs.toarray(), fresh.lhs.toarray(), atol=1e-14)
        blocks = [b.toarray() if sparse.issparse(b) else b for b in fresh.rhs]
        np.testing.assert_allclose(rhs.toarray(), np.hstack(blocks))
        np.testing.assert_array_equal(keep, np.concatenate(fresh.indices))
        assert isinstance(smatrix, SMatrix) and smatrix.current_conserving
        assert smatrix.in_leads == smatrix.out_leads == [0, 1]
        assert smatrix.data.shape == (channels, channels)
        if channels:
            smatrix.data[:] = solver._solve_linear_sys(solver._factorized(lhs), rhs, keep)
        expected = mumps.smatrix(device, energy, params=params)
        np.testing.assert_allclose(smatrix.data, expected.data, atol=1e-11)
        np.testing.assert_allclose(smatrix.conductance_matrix(),
                                   expected.conductance_matrix(), atol=1e-11)


@pytest.mark.parametrize("kernel", ["callable", "cython"])
def test_kernels(device, kernel):
    def custom(base, coeffs, delta, out):
        assert all(a.flags.c_contiguous for a in (base, coeffs, delta, out))
        assert coeffs.shape == (2, base.size)
        np.testing.assert_allclose(delta, [-0.25, 0.9])
        out[:] = base + delta @ coeffs

    if kernel == "cython":
        pytest.importorskip("affine_kernel")
    else:
        kernel = custom
    plan = AffinePlan(device, 1.0, params=REFERENCE, names=NAMES, kernel=kernel)
    reference = AffinePlan(device, 1.0, params=REFERENCE, names=NAMES)
    point = dict(gate=0, hop=0.4)
    np.testing.assert_allclose(plan.assemble(point)[0].data,
                               reference.assemble(point)[0].data, atol=1e-14)


@pytest.mark.parametrize("energy", [1.0, 6.0])
def test_changing_lead_rejected(device, energy):
    with pytest.raises(ValueError, match="fixed leads"):
        AffinePlan(device, energy, params=REFERENCE, names=["offset"])


def test_invalid_parameters(device):
    for names in (["gate", "gate"], ["missing"]):
        with pytest.raises(ValueError):
            AffinePlan(device, 1.0, params=REFERENCE, names=names)
    plan = AffinePlan(device, 1.0, params=REFERENCE, names=NAMES)
    for point in ({"offset": 0}, {"gate": 1j}, {"hop": np.nan}):
        with pytest.raises(ValueError):
            plan.assemble(point)
