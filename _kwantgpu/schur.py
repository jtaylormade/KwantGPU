"""Opt-in cuDSS contact Schur complement for a fixed-lead AffinePlan."""
import numpy as np

from .contact_reduction import ContactReduction
from .cuda_lane import SparseLane


class SchurPlan:
    """One host reduction shared across streams for one fixed CSR pattern."""

    def __init__(self, lhs, rhs, keep, num_orb):
        self.contacts = ContactReduction(lhs, rhs, keep, num_orb)
        self.device = lhs[:num_orb, :num_orb].tocsr()
        # Slicing a canonical CSR preserves the row-major order of device slots.
        self.slots = np.flatnonzero(lhs.indices[:lhs.indptr[num_orb]] < num_orb)
        self.size = lhs.nnz
        if not np.array_equal(self.device.data, lhs.data[self.slots]):
            raise ValueError("Unexpected CSR slot ordering")


class SchurLane(SparseLane):
    """Eliminate the interior with cuDSS and solve only for contact amplitudes."""

    def __init__(self, plan, stack, nd_levels):
        import cupy as cp
        from cupyx import empty_pinned
        from cupyx.scipy.sparse import csr_matrix
        from nvmath.bindings import cudss
        from nvmath.sparse.advanced import DirectSolver

        r = plan.contacts
        self.stream = cp.cuda.Stream(non_blocking=True)
        with self.stream:
            self.lhs = csr_matrix(plan.device)
            self.slots = cp.asarray(plan.slots)
            self.values = cp.empty(plan.size, dtype=cp.complex128)
            self.correction = cp.asarray(r.correction)
            self.rhs = cp.asarray(r.rhs, order="F")
            self.projection = cp.asarray(r.projection)
            self.offset = cp.asarray(r.offset)
            self.host = empty_pinned(r.offset.shape, dtype=np.complex128)
            # DirectSolver requires B, but this mode never performs a full solve.
            dummy = cp.zeros((self.lhs.shape[0], 1), dtype=cp.complex128)
            solver = self.solver = stack.enter_context(DirectSolver(
                self.lhs, dummy, options={"blocking": "auto"}))
            if nd_levels is not None:
                solver.plan_config.nd_min_levels = nd_levels
            solver.plan_config.matching_algorithm = cudss.MatchingAlg.NONE
            mode = np.array([1], dtype=np.int32)
            mask = np.zeros(self.lhs.shape[0], dtype=self.lhs.indices.dtype)
            mask[r.indices] = 1
            # nvmath 1.1 exposes Schur mode through the low-level bindings only.
            cudss.config_set(solver.config_ptr, cudss.ConfigParam.SCHUR_MODE,
                             mode.ctypes.data, mode.nbytes)
            cudss.data_set(solver.handle, solver.data_ptr, cudss.DataParam.USER_SCHUR_INDICES,
                           mask.ctypes.data, mask.nbytes)
            solver.plan()
            n = len(r.indices)
            self.schur = cp.empty((n, n), dtype=cp.complex128, order="F")
            handle = cudss.matrix_create_dn(n, n, n, self.schur.data.ptr,
                                            solver.cuda_value_type, cudss.Layout.COL_MAJOR)
            stack.callback(cudss.matrix_destroy, handle)
            stack.callback(self.stream.synchronize)
            self.descriptor = np.array([handle], dtype=np.uintp)
            self.written = np.empty(1, dtype=np.uintp)

    def factor(self, point):
        with self.stream:
            self.values.set(point.lhs.data, stream=self.stream)
            self.values.take(self.slots, out=self.lhs.data)
            self.info = self.solver.factorize()

    def solve(self):
        import cupy as cp
        import cupyx
        from nvmath.bindings import cudss

        with self.stream:
            status = self.info.info
            if status:
                raise ArithmeticError(f"cuDSS interior factorization info = {status}")
            cudss.data_get(self.solver.handle, self.solver.data_ptr,
                           cudss.DataParam.SCHUR_MATRIX, self.descriptor.ctypes.data,
                           self.descriptor.nbytes, self.written.ctypes.data)
            # All sources are on the contacts, so the eliminated interior
            # has zero RHS. No sparse forward/backward solves are required.
            with cupyx.errstate(linalg="raise"):
                contact = cp.linalg.solve(self.schur - self.correction, self.rhs)
            self.rows = self.offset - self.projection @ contact
            self.rows.get(out=self.host, stream=self.stream, blocking=False)

    def read(self):
        rows = super().read()
        # A singular interior can make elimination unstable even when the
        # complete open system is nonsingular. Never publish a nonunitary S.
        error = abs(rows.conj().T @ rows - np.eye(len(rows))).max()
        if not error < 1e-8:
            raise ArithmeticError(f"Schur unitarity error {error}, retry with schur=False")
        return rows
