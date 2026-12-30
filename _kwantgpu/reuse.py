"""Reuse the symbolic analysis for Kwant 1.5 S matrices of the same pattern."""
from time import perf_counter

import numpy as np
from kwant.solvers.common import SparseSolver


def refinement_steps(system):
    """Matrix-valued sites can give inaccurate LU solves even far from a pole.

    Use iterative refinement for multiorbital and unknown orbital layouts.
    site_ranges ends with a zero-orbital sentinel in Kwant 1.5.
    """
    ranges = getattr(system, "site_ranges", None)
    if ranges is None or len(ranges) < 2 or any(r[1] != 1 for r in ranges[:-1]):
        return 2
    return 0


class ReusingSolver(SparseSolver):
    """Serial context manager. Every new system gets a numerical factorization."""

    lhsformat = "csr"
    rhsformat = "csc"
    nrhs = 6

    def __init__(self, backend="cudss"):
        if backend not in ("cudss", "mumps"):
            raise ValueError(backend)
        self.backend = backend
        self.refinement = 0
        self.analysis_count = 0
        self.direct = None
        self.pattern = None
        self.context = None
        self.last_cuda_times = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self.direct is not None:
            self.direct.free()
        self.direct = self.context = self.pattern = None
        self.lhs = self.rhs = None

    def _factorized(self, a):
        a.sum_duplicates()
        a.sort_indices()
        return a.astype(np.complex128, copy=False)

    def _solve_linear_sys(self, a, b, kept_vars):
        if self.pattern is not None:
            shape, indptr, indices = self.pattern
            if (shape != b.shape or not np.array_equal(indptr, a.indptr)
                    or not np.array_equal(indices, a.indices)):
                self.close()
        new = self.pattern is None
        try:
            if new:
                self.pattern = (b.shape, a.indptr.copy(), a.indices.copy())
                self.analysis_count += 1
            if self.backend == "cudss":
                result = self._cuda(a, b, kept_vars, new)
            else:
                import mumps

                if new:
                    self.context = mumps.Context()
                self.context.factor(a.tocoo(), ordering="metis", reuse_analysis=not new)
                rhs = b.toarray(order="F")
                result = self.context.solve(rhs, overwrite_b=True)[kept_vars, :]
            if not np.isfinite(result).all():
                raise ArithmeticError("Non-finite amplitudes")
            return result
        except Exception:
            self.close()
            raise

    def _cuda(self, a, b, keep, new):
        start = perf_counter()
        import cupy as cp
        from cupyx.scipy.sparse import csr_matrix
        from nvmath.sparse.advanced import DirectSolver
        from .cuda_lane import prepare_status, set_refinement

        if new:
            prepare_status()
            self.lhs = csr_matrix(a)
            self.rhs = cp.empty(b.shape, dtype=cp.complex128, order="F")
        else:
            # Preserve the device pointers registered with cuDSS.
            self.lhs.data.set(a.data)

        # Injected modes occupy few rows. Transfer just the nonzero entries.
        b.sum_duplicates()
        coo = b.tocoo()
        self.rhs.fill(0)
        self.rhs[cp.asarray(coo.row), cp.asarray(coo.col)] = cp.asarray(coo.data)
        if new:
            self.direct = DirectSolver(self.lhs, self.rhs, options={"blocking": True})
            self.direct.plan()
        prepared = perf_counter()
        info = self.direct.factorize()
        status = info.info
        if status:
            raise ArithmeticError(f"cuDSS factorization info = {status}")
        factored = perf_counter()
        set_refinement(self.direct, info, self.refinement)
        from .cudss_residual import checked_solve
        x = checked_solve(self.direct, self.lhs, self.rhs)
        solved = perf_counter()
        result = cp.asnumpy(x[keep if isinstance(keep, slice) else cp.asarray(keep), :])
        self.last_cuda_times = dict(prepare_s=prepared-start, factor_s=factored-prepared,
                                    solve_s=solved-factored, return_s=perf_counter()-solved)
        return result


def _equations(solver, system, leads, energy, params):
    from scipy import sparse

    equations, info = solver._make_linear_sys(system, leads, energy, params=params)
    lhs = sparse.csr_matrix(equations.lhs, dtype=np.complex128)
    lhs.sum_duplicates()
    # Kwant represents closed leads with dense, zero-column arrays.
    rhs = sparse.hstack([sparse.csc_matrix(b) for b in equations.rhs],
                        format="csc", dtype=np.complex128)
    rhs.sum_duplicates()
    keep = (np.concatenate(equations.indices) if equations.indices
            else np.empty(0, dtype=np.intp))
    return lhs, rhs, keep, equations.num_orb, info
