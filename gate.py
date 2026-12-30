"""CPU updates for a uniform real onsite shift at fixed energy and leads."""
import numpy as np
from kwant.solvers.common import SMatrix
from scipy import sparse


class DiagonalShift:
    """Own a fixed CSR pattern and shift its first n diagonal entries in place."""

    def __init__(self, matrix, n, *, cython=False):
        self.a = sparse.csr_matrix(matrix, dtype=np.complex128, copy=True)
        if not 0 < n <= min(self.a.shape):
            raise ValueError("Invalid number of device orbitals")
        self.a.sum_duplicates()
        # Ensure every device diagonal has a slot even when H_ii - E is zero.
        self.a.setdiag(self.a.diagonal()[:n])
        self.a.sort_indices()
        rows = np.repeat(np.arange(n), np.diff(self.a.indptr[:n + 1]))
        self.slots = np.flatnonzero(self.a.indices[:len(rows)] == rows)
        self.original = self.a.data[self.slots]
        self.kernel = None
        if cython:
            from onsite_kernel import shift
            self.kernel = shift

    def update(self, gate):
        if self.kernel is None:
            self.a.data[self.slots] = self.original + float(gate)
        else:
            self.kernel(self.a.data, self.slots, self.original, float(gate))
        return self.a


class UniformGate:
    """Reuse Kwant's mode-matching equations. Pass a solver and zero-gate device.

    gate adds the same energy to each device orbital. All hopping, contact
    and lead terms stay fixed. The solver's context must outlive this object.
    """

    def __init__(self, solver, system, energy, *, params=None, cython=False):
        self.solver = solver
        self.leads = list(range(len(system.leads)))
        equations, self.info = solver._make_linear_sys(
            system, self.leads, energy, params=params)
        self.shift = DiagonalShift(equations.lhs, equations.num_orb, cython=cython)
        self.rhs = sparse.hstack([sparse.csc_matrix(b) for b in equations.rhs], format="csc")
        self.keep = np.concatenate(equations.indices)

    def smatrix(self, gate):
        if len(self.keep) == 0 or self.rhs.shape[1] == 0:
            data = np.zeros((len(self.keep), self.rhs.shape[1]), complex)
        else:
            lhs = self.solver._factorized(self.shift.update(gate))
            data = self.solver._solve_linear_sys(lhs, self.rhs, self.keep)
        return SMatrix(data, self.info, self.leads, self.leads, True)
