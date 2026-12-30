"""Reduce two dense complex FP64 contact products to all sector probabilities."""
from functools import lru_cache
from itertools import accumulate

_SRC = r"""
extern "C" __global__ void contract(const double2* x, const double2* y,
                                    double* out) {
    const int offsets[] = {OFFSETS};
    const int p = blockIdx.y;
    const int a = p / SECTORS, b = p % SECTORS;
    const int rows = offsets[a+1] - offsets[a], cols = offsets[b+1] - offsets[b];
    const long long base = (long long)blockIdx.x * WIDTH * WIDTH
                           + offsets[a] * WIDTH + offsets[b];
    double prob = 0., trace = 0.;
    for (int k = threadIdx.x; k < rows * cols; k += blockDim.x) {
        int i = k / cols, j = k % cols;
        long long idx = base + i * WIDTH + j;
        double2 u = x[idx], v = y[idx];
        prob += u.x * v.x + u.y * v.y;
        if (a == b && i == j) trace += u.y;
    }
    // Keep the two terms separate until the last addition on the diagonal.
    for (int d = 16; d; d >>= 1) {
        prob += __shfl_down_sync(0xffffffff, prob, d);
        trace += __shfl_down_sync(0xffffffff, trace, d);
    }
    __shared__ double sums[4], traces[4];
    if (threadIdx.x % 32 == 0) {
        sums[threadIdx.x / 32] = prob;
        traces[threadIdx.x / 32] = trace;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        prob = (sums[0]+sums[1]) + (sums[2]+sums[3]);
        trace = (traces[0]+traces[1]) + (traces[2]+traces[3]);
        out[(long long)blockIdx.x * SECTORS * SECTORS + p] =
            a == b ? -2. * trace - prob : prob;
    }
}
"""


@lru_cache(maxsize=32)
def _kernel(sizes):
    import cupy as cp
    offsets = ','.join(map(str, accumulate(sizes, initial=0)))
    src = _SRC.replace('OFFSETS', offsets)
    return cp.RawKernel(src, 'contract', options=(
        f'-DWIDTH={sum(sizes)}', f'-DSECTORS={len(sizes)}'))


def contract(x, y, sizes):
    """Return T from x = Gamma G and y = G Gamma, including reflection deficits."""
    import cupy as cp
    sizes = tuple(map(int, sizes))
    n, m, _ = x.shape
    if (x.dtype != cp.complex128 or x.dtype != y.dtype or x.shape != y.shape
            or x.shape != (n, m, m) or sum(sizes) != m or min(sizes) < 1):
        raise ValueError('Invalid FP64 contact products')
    s = len(sizes)
    out = cp.empty((n, s, s), dtype=cp.float64)
    if n:
        _kernel(sizes)((n, s*s), (128,), (cp.ascontiguousarray(x),
                                          cp.ascontiguousarray(y), out))
    return out
