"""Relative FP64 residual for full cuDSS solutions, before contact extraction."""
from functools import lru_cache


@lru_cache(None)
def _kernel():
    import cupy as cp
    return cp.RawKernel(r"""
    extern "C" __global__ void residual(
        const double2* a, const int* ia, const int* ja,
        const double2* x, const double2* b, double2* sums, int n, int nrhs) {
        // One 256-row tile of one RHS. Keep only two sums per block.
        const int j = blockIdx.x;
        const int i = blockIdx.y * blockDim.x + threadIdx.x;
        const int t = threadIdx.x;
        const long long off = (long long)j*n;
        const long long base = (long long)(j/nrhs)*ia[n];
        double rr=0., bb=0.;
        if (i < n) {
            double re=0., im=0.;
            for (int p = ia[i]; p < ia[i+1]; ++p) {
                const double2 z=a[base+p], y=x[off+ja[p]];
                re += z.x*y.x-z.y*y.y;
                im += z.x*y.y+z.y*y.x;
            }
            const double2 rhs=b[off+i];
            re -= rhs.x;
            im -= rhs.y;
            rr = re*re+im*im;
            bb = rhs.x*rhs.x+rhs.y*rhs.y;
        }
        __shared__ double2 tile[256];
        tile[t]=make_double2(rr,bb);
        __syncthreads();
        for (int k=128; k; k>>=1) {
            if (t<k) {
                tile[t].x += tile[t+k].x;
                tile[t].y += tile[t+k].y;
            }
            __syncthreads();
        }
        if (t==0) sums[(long long)j*gridDim.y + blockIdx.y]=tile[0];
    }
    """, "residual")


def relative(a, ia, ja, x, b):
    """Return ||AX-B||_F / ||B||_F per system. RHS layout is (batch, nrhs, n)."""
    import cupy as cp
    count, nrhs, n = x.shape
    if (ia.dtype != cp.int32 or ja.dtype != cp.int32 or a.dtype != cp.complex128
            or x.dtype != a.dtype or b.dtype != a.dtype or x.shape != b.shape
            or not all(v.flags.c_contiguous for v in (a, ia, ja, x, b))):
        raise ValueError("Expected contiguous complex128 arrays and int32 CSR indices")
    tiles = (n+255)//256
    sums = cp.empty((count, nrhs*tiles, 2), dtype=cp.float64)
    _kernel()((count*nrhs, tiles), (256,),
              (a, ia, ja, x, b, sums, cp.int32(n), cp.int32(nrhs)))
    rr, bb = sums.sum(axis=1).T
    ratio = cp.sqrt(rr / cp.where(bb == 0, 1., bb))
    return cp.where(((bb == 0) & (rr != 0)) | ~cp.isfinite(bb), cp.inf, ratio)


# Empirical relative tolerance, see results/treecheck.
LIMIT = 5e-11


def ir_failed(exc):
    return "IR_FAILED" in str(exc) or "NOT_CONVERGED" in str(exc)


def stock(a, ia, ja, b):
    """Run stock Kwant's sparse backend on the same equations, without GPU dispatch."""
    import numpy as np
    from scipy import sparse
    from kwant.solvers.default import hidden_instance as solver

    n = len(ia) - 1
    lhs = sparse.csr_matrix((a.get(), ja.get(), ia.get()), shape=(n, n))
    dense_rhs = b.get().T
    rhs = sparse.csc_matrix(dense_rhs)
    factor = solver._factorized(lhs.asformat(solver.lhsformat))
    x = solver._solve_linear_sys(factor, rhs.asformat(solver.rhsformat), slice(None))
    if not np.isfinite(x).all():
        raise ArithmeticError("Non-finite result from stock Kwant")
    # Diagnose a poor final reference too, without materializing AX for
    # every incident channel at once on a large system.
    rr = 0.
    for i in range(0, x.shape[1], 16):
        sl = slice(i, i+16)
        rr += np.linalg.norm(lhs @ x[:, sl] - dense_rhs[:, sl])**2
    if not np.sqrt(rr) <= LIMIT * np.linalg.norm(dense_rhs):
        import warnings
        warnings.warn("Stock Kwant also failed the FP64 residual check.",
                      RuntimeWarning, stacklevel=2)
    return np.ascontiguousarray(x.T)


def checked_solve(solver, lhs, rhs):
    """Guard nvmath DirectSolver, retaining its pivot-dependent IR minimum."""
    import cupy as cp

    a, ia, ja = lhs.data, lhs.indptr, lhs.indices

    def good(x):
        score = relative(a[None], ia, ja, cp.ascontiguousarray(x.T)[None], rhs.T[None])
        return float(score[0]) <= LIMIT

    try:
        x = solver.solve()
        if not rhs.size or good(x):
            return x
        if not solver.solution_config.ir_num_steps:
            solver.solution_config.ir_num_steps = 1
            x = solver.solve()
            if good(x):
                return x
    except Exception as exc:
        if not ir_failed(exc):
            raise
    return cp.asarray(stock(a, ia, ja, rhs.T)).T
