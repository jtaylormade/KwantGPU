"""Residual-checked complex128 inverse for one-way solves."""

from functools import lru_cache

import cupy as cp
import numpy as np
from cupy.cuda import cublas, device

from . import block_cuda as bc

# In-place Gauss-Jordan with a logical row permutation. Lane i holds
# original row i. The physical row selected for column j determines the
# destination column of the j-th inverse entry when undoing row swaps.
_WARP = r"""
#include <cupy/complex.cuh>
using Z = complex<double>;
constexpr int N=LEAF;
extern "C" __global__ void leaf(const Z *a, Z *out, int ld, int stride, int batch) {
    int lane=threadIdx.x%32, m=(blockDim.x*blockIdx.x+threadIdx.x)/32;
    if(m>=batch) return;
    a+=m*stride;
    out+=m*stride;
    Z x[N];
    int col[N];
    #pragma unroll
    for(int j=0;j<N;j++) x[j]=lane<N ? a[lane*ld+j] : Z(0,0);
    int row=-1;
    #pragma unroll 1
    for(int j=0;j<N;j++) {
        Z t=Z(0,0);
        #pragma unroll
        for(int c=0;c<N;c++) if(c==j) t=x[c];
        double v=lane<N && row<0 ? fabs(t.real())+fabs(t.imag()) : -1;
        if(!isfinite(v)) v=-1;
        int q=lane;
        for(int step=16;step;step/=2){
            double u=__shfl_xor_sync(~0u,v,step);
            int p=__shfl_xor_sync(~0u,q,step);
            if(u>v || (u==v && p<q)) {v=u; q=p;}
        }
        // Every lane sees the same maximum, even on a failed tile.
        if(!(v>0)) {
            if(lane<N) out[lane*ld+lane]=Z(__longlong_as_double(0x7ff8000000000000LL),0);
            return;
        }
        Z d=Z(__shfl_sync(~0u,t.real(),q),__shfl_sync(~0u,t.imag(),q));
        Z mult=lane==q ? Z(1,0)/d : -t/d;
        if(lane==q) row=j;
        #pragma unroll
        for(int c=0;c<N;c++) {
            if(j==c) col[c]=q;
            Z pivot=Z(__shfl_sync(~0u,x[c].real(),q),__shfl_sync(~0u,x[c].imag(),q));
            if(c==j) pivot=Z(1,0);
            x[c]=(c==j || lane==q ? Z(0,0) : x[c])+mult*pivot;
        }
    }
    if(lane<N && row>=0) {
        #pragma unroll
        for(int j=0;j<N;j++) out[row*ld+col[j]]=x[j];
    }
}
"""


@lru_cache(None)
def kernel(n):
    return cp.RawKernel(_WARP.replace("LEAF", str(n)), "leaf")


_ONE = np.array(1, dtype=complex)
_NEG = np.array(-1, dtype=complex)
_ZERO = np.array(0, dtype=complex)


def gemm(a, b, c=None, neg=False, add=False):
    """Compute C = (+/- A @ B) + (C or 0) on row-major submatrices.

    Strides are measured in complex elements by cuBLAS, in bytes by
    CuPy. Transpose all operands implicitly to call column-major GEMM.
    """
    m, n, k = a.shape
    r = b.shape[-1]
    if c is None:
        c = cp.empty((m, n, r), a.dtype)
    cublas.zgemmStridedBatched(
        device.get_cublas_handle(),
        0,
        0,
        r,
        n,
        k,
        (_NEG if neg else _ONE).ctypes.data,
        b.data.ptr,
        b.strides[1] // 16,
        b.strides[0] // 16,
        a.data.ptr,
        a.strides[1] // 16,
        a.strides[0] // 16,
        (_ONE if add else _ZERO).ctypes.data,
        c.data.ptr,
        c.strides[1] // 16,
        c.strides[0] // 16,
        m,
    )
    return c


def invert(a):
    """Overwrite a uniformly strided batch with its block inverse."""
    m, n, _ = a.shape
    if n <= 32:
        args = tuple(map(np.int32, (a.strides[1] // 16, a.strides[0] // 16, m)))
        kernel(n)(((m + 3) // 4,), (128,), (a, a, *args))
        return
    h = n // 2
    p, u, v, s = a[:, :h, :h], a[:, :h, h:], a[:, h:, :h], a[:, h:, h:]
    # P <- A^-1, X = P B, Y = C P, S <- (D - C X)^-1.
    # The inverse quadrants are P + X S Y, -X S, -S Y and S.
    invert(p)
    x = gemm(p, u)
    y = gemm(v, p)
    gemm(v, x, s, neg=True, add=True)
    invert(s)
    gemm(x, s, u, neg=True)
    gemm(s, y, v, neg=True)
    gemm(u, y, p, neg=True, add=True)


_check = cp.RawKernel(
    r"""
extern "C" __global__ void residual(const double2* p, int* bad, int n, int w){
    int k=blockDim.x*blockIdx.x+threadIdx.x;
    if(k>=n) return;
    double2 v=p[k];
    double d=fabs(v.x-double((k%w)==(k/w)%w))+fabs(v.y);
    if(!(d<=1e-11)) atomicExch(bad+k/(w*w),1);
}
""",
    "residual",
)


def checked_inverse(a, flag, stats=None, *, rhs=None, condition=None):
    """Compute a checked inverse, or a solve when rhs is supplied.

    A @ inv must approximate I entrywise with real plus imaginary
    absolute errors at most 1e-11. Recompute failures via cuBLAS LU
    with unrestricted partial row pivoting on the original right-hand
    side, using identity only for an inversion request.
    """
    # A failed diagonal tile need not mean A is singular. Only report
    # failures from the retry, which pivots over the entire matrix.
    inv = a.copy(order="C")
    invert(inv)
    product = gemm(a, inv)
    bad = cp.zeros(len(a), cp.int32)
    _check(
        ((product.size + 255) // 256,),
        (256,),
        (product, bad, np.int32(product.size), np.int32(a.shape[1])),
    )
    if condition is not None:
        # The quadtree benchmark requests a per-node health signal.
        norm = lambda x: cp.abs(x).sum(axis=2).max(axis=1)
        condition[:] = 1 / (norm(a) * norm(inv))
        bad |= (~cp.isfinite(condition)).astype(cp.int32)
    out = inv if rhs is None else inv @ rhs
    if bool(bad.any()):
        ids = cp.flatnonzero(bad)
        if stats is not None:
            stats["retries"] += len(ids)
        retry = (
            cp.broadcast_to(cp.eye(a.shape[1], dtype=complex), (len(ids), *a.shape[1:]))
            if rhs is None
            else rhs[ids]
        )
        piv = None if condition is None else cp.empty(len(ids), condition.dtype)
        out[ids] = bc.batched_solve_native(a[ids], retry, flag, piv_out=piv)
        if condition is not None:
            condition[ids] = piv
    return out


def batched_solve(a, b, bad_flag=None):
    """Opt-in complex128 batched solve, preserving both inputs.

    Accept (..., n, n) and (..., n, r) matrices in either layout. The
    fast path packs row-major matrices, checks the inverse on the GPU
    and synchronizes once to decide whether a retry is needed. Singular
    systems set the existing int32 device flag, or raise when omitted.
    Vector RHS, other dtypes and widths above 512 use native LU.
    """
    if (
        a.ndim < 3
        or a.shape[-2] != a.shape[-1]
        or a.shape[-1] > 512
        or a.size > 2**31 - 1
        or a.shape[:-1] != b.shape[:-1]
        or a.dtype != cp.complex128
        or b.dtype != cp.complex128
        or not b.size
    ):
        return bc.batched_solve_native(a, b, bad_flag)
    n = a.shape[-1]
    aa = cp.ascontiguousarray(a.reshape(-1, n, n))
    return checked_inverse(aa, bad_flag, rhs=b.reshape(len(aa), n, -1)).reshape(b.shape)
