"""Shared cuDSS worker setup and per-stream storage for transport sweeps."""
from threading import Lock

import numpy as np


# cuDSS can run independent streams, but concurrent host calls are unsafe.
active = Lock()


def set_refinement(solver, info, minimum):
    """Perturbed cuDSS pivots can spoil even single-orbital scattering.

    Choose again after every factorization. Matching sparsity does not imply
    that the same pivots will be perturbed at another energy or gate.
    """
    solver.solution_config.ir_num_steps = max(6, minimum) if info.npivots else minimum


def prepare_status():
    from nvmath.sparse._internal import cudss_config_ifc, cudss_data_ifc

    # nvmath-python 1.1.0 initializes its status buffer only on import.
    for module in (cudss_config_ifc, cudss_data_ifc):
        tls = getattr(module, "_tls", None)
        if tls is not None and not hasattr(tls, "size_written"):
            tls.size_written = np.empty(1, dtype=np.uint64)


def select_device(device):
    import cupy as cp

    prepare_status()
    cp.cuda.Device(device).use()


class SparseLane:
    """One stream, one sparse analysis and one in-flight factorization."""

    refinement = 0

    def __init__(self, lhs, rhs, keep, stack, nd_levels=None):
        import cupy as cp
        from cupyx import empty_pinned
        from cupyx.scipy.sparse import csr_matrix
        from nvmath.sparse.advanced import DirectSolver

        self.stream = cp.cuda.Stream(non_blocking=True)
        with self.stream:
            self.lhs = csr_matrix(lhs)
            self.keep = cp.asarray(keep)
            self.host = empty_pinned((len(keep), rhs.shape[1]), dtype=np.complex128)
            self.rhs = cp.empty(rhs.shape, dtype=cp.complex128, order="F")
            self.upload_rhs(rhs)
            self.solver = stack.enter_context(DirectSolver(
                self.lhs, self.rhs, options={"blocking": "auto"}))
            stack.callback(self.stream.synchronize)
            if nd_levels is not None:
                self.solver.plan_config.nd_min_levels = nd_levels
            self.solver.plan()

    def upload_rhs(self, rhs):
        import cupy as cp

        b = rhs.tocoo()
        self.rhs.fill(0)
        self.rhs[cp.asarray(b.row), cp.asarray(b.col)] = cp.asarray(b.data)

    def ready(self):
        # Distinguish delayed CUDA failures from a busy stream.
        from cuda.bindings import runtime
        status, = runtime.cudaStreamQuery(self.stream.ptr)
        if status == runtime.cudaError_t.cudaErrorNotReady:
            return False
        if status != runtime.cudaError_t.cudaSuccess:
            raise RuntimeError(f"CUDA stream query failed: {status}")
        return True

    def solve(self):
        with self.stream:
            status = self.info.info
            if status:
                raise ArithmeticError(f"cuDSS factorization info = {status}")
            set_refinement(self.solver, self.info, self.refinement)
            from .cudss_residual import checked_solve
            self.rows = checked_solve(self.solver, self.lhs, self.rhs)[self.keep, :]
            self.rows.get(out=self.host, stream=self.stream, blocking=False)

    def read(self):
        if not np.isfinite(self.host).all():
            raise ArithmeticError("Non-finite amplitudes")
        return self.host
