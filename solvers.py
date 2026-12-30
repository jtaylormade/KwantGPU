"""Experimental Kwant 1.5 scattering solvers. No implicit CPU fallback."""
from ctypes import CDLL, c_int
from pathlib import Path
from time import perf_counter

import numpy as np
from kwant.solvers.common import SparseSolver
from numpy.ctypeslib import ndpointer


class TransportSolver(SparseSolver):
    """A fresh direct solve for every smatrix call, including all incoming modes."""

    lhsformat = "csr"
    rhsformat = "csc"
    nrhs = 6  # Kwant uses this for LDOS only.

    def __init__(self, backend):
        self.backend = backend
        self.stats = {}
        if backend in ("mumps-cpu", "mumps-gpu"):
            self.native = CDLL(str(Path(__file__).with_name("libtransport.so"))).transport_solve
            index = ndpointer(np.int32, ndim=1, flags="C_CONTIGUOUS")
            self.native.argtypes = [
                c_int, c_int, index, index, ndpointer(np.complex128, 1, flags="C_CONTIGUOUS"),
                c_int, ndpointer(np.complex128, 2, flags="F_CONTIGUOUS,WRITEABLE"),
                c_int, ndpointer(np.float64, 1, flags="C_CONTIGUOUS,WRITEABLE"),
            ]
            self.native.restype = c_int
        elif backend != "cudss":
            raise ValueError(backend)

    def _factorized(self, a):
        # nvmath needs B at construction. Both implementations will factor in
        # _solve_linear_sys, which Kwant calls exactly once for an S matrix.
        a.sum_duplicates()
        a.sort_indices()
        return a.astype(np.complex128, copy=False)

    def _solve_linear_sys(self, a, b, kept_vars):
        start = perf_counter()
        rhs = b.astype(np.complex128, copy=False).toarray(order="F")
        if self.backend == "cudss":
            solution = self._cudss(a, rhs, kept_vars)
        else:
            solution = self._mumps(a, rhs, kept_vars)
        self.stats.update(n=a.shape[0], nnz=a.nnz, rhs=b.shape[1],
                          backend_s=perf_counter() - start)
        if not np.isfinite(solution).all():
            raise ArithmeticError("Non-finite scattering amplitudes")
        return solution

    def _mumps(self, a, rhs, keep):
        a = a.tocoo()
        if max(a.nnz, a.shape[0], rhs.shape[1]) > np.iinfo(np.int32).max:
            raise OverflowError("The MUMPS bridge uses 32-bit indices")
        row = a.row.astype(np.int32, copy=False) + 1
        col = a.col.astype(np.int32, copy=False) + 1
        stats = np.zeros(7)
        status = self.native(a.shape[0], a.nnz, row, col, a.data, rhs.shape[1],
                             rhs, int(self.backend == "mumps-gpu"), stats)
        if status:
            raise ArithmeticError(f"ZMUMPS INFOG(1) = {status}")
        self.stats = dict(zip(("analysis_s", "factor_s", "solve_s", "offloaded_flops",
                               "offload_s", "max_front", "ordering"), stats))
        return rhs[keep, :]

    def _cudss(self, a, rhs, keep):
        import cupy as cp
        from cupyx.scipy.sparse import csr_matrix
        from nvmath.sparse.advanced import DirectSolver
        from cuda_lane import prepare_status

        prepare_status()
        # Kwant's mode matching makes this matrix general, even for Hermitian H.
        with DirectSolver(csr_matrix(a), cp.asarray(rhs, order="F"),
                          options={"blocking": True}) as solver:
            start = perf_counter()
            solver.plan()
            planned = perf_counter()
            status = solver.factorize().info
            if status:
                raise ArithmeticError(f"cuDSS factorization info = {status}")
            factored = perf_counter()
            x = solver.solve()
            self.stats = dict(analysis_s=planned - start, factor_s=factored - planned,
                              solve_s=perf_counter() - factored)
            rows = keep if isinstance(keep, slice) else cp.asarray(keep)
            return cp.asnumpy(x[rows, :])
