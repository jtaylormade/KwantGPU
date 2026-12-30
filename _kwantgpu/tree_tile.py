"""Pivoted FP64 Schur complements for small prepared tree nodes."""

from functools import lru_cache

import numpy as np

_SRC = r"""
#include <cupy/complex.cuh>
#if REAL_TILE
using Z = double;
__device__ inline double adj(double v) {return v;}
__device__ inline double mag(double v) {return fabs(v);}
#else
using Z = complex<double>;
__device__ inline Z adj(Z v) {return conj(v);}
__device__ inline double mag(Z v) {return abs(v);}
#endif
constexpr int S = TILE_S, B = TILE_B, D = S+B, P = D|1;
extern "C" __global__ void tile(
    const Z *base, const int *code, const double *delta, const Z *child,
    Z *out, int *flags, int n, int stride, int leaf, double growth, double pivot) {
    __shared__ double buf[D*P*(sizeof(Z)/sizeof(double))];
    Z *a = reinterpret_cast<Z *>(buf);
    int t = threadIdx.x;
    long long node = blockIdx.x, device = node/n;
    int off = (node % n)*D*D;
    for (int k=t; k<D*D; k+=blockDim.x) {
        int i=k/D, j=k%D;
        // The cuBLAS fallback stores A.T, B.T, C, D contiguously.
        int p = i<S ? (j*S+i) : S*D+(j<S ? (i-S)*S+j : B*S+(i-S)*B+j-S);
        int id = code[off+p];
        Z v;
        if (leaf) {
            v = base[off+p];
            if (id>=0) v += delta[device*stride+id];
        } else {
            v = id<0 ? base[-1-id] : child[device*stride+id];
        }
        a[i*P+j]=v;
    }
    __syncthreads();
    double lo=1.7976931348623157e308, hi=0.;
    // The first warp pivots within the eliminated block. Apply that row
    // operation to the entire trailing matrix, including the retained rows.
    #pragma unroll 1
    for (int k=0; k<S; ++k) {
        if (t<32) {
            double best = t>=k && t<S ? mag(a[t*P+k]) : -1.;
            int row=t;
            bool bad=__any_sync(0xffffffff,!isfinite(best));
            // Even on invalid data, all lanes must select the same in-bounds row.
            if (!isfinite(best)) best=0.;
            for (int m=16;m;m>>=1) {
                double v=__shfl_xor_sync(0xffffffff,best,m);
                int r=__shfl_xor_sync(0xffffffff,row,m);
                if (v>best || (v==best && r<row)) {best=v; row=r;}
            }
            lo=fmin(lo,best);
            hi=fmax(hi,best);
            if (t==0 && (bad || !(best>0.))) atomicExch(flags+device,1);
            Z diag = a[row*P+k];
            __syncwarp();
            for (int j=k+t; j<D; j+=32) {
                Z value = a[row*P+j];
                if (row!=k) a[row*P+j]=a[k*P+j];
                if (j>k) a[k*P+j]=value/diag;
            }
        }
        __syncthreads();
        for (int idx=(k+1)*D+t; idx<D*D; idx+=blockDim.x) {
            int i=idx/D, j=idx%D;
            if (j>k) a[i*P+j]-=a[i*P+k]*a[k*P+j];
        }
        __syncthreads();
    }
    if (!t && !(lo / fmax(hi,2.2250738585072014e-308) >= pivot))
        atomicExch(flags+device,1);
    for (int k=t; k<B*B; k+=blockDim.x) {
        int i=S+k/B, j=S+k%B;
        Z v=(a[i*P+j]+adj(a[j*P+i]))*.5;
        if (!(mag(v)<=growth)) atomicExch(flags+device,1);
        out[node*B*B+k]=v;
    }
}
"""


def eligible(s, b):
    # First warp selects the pivot. Even the largest complex tile stays
    # below the 48 KiB portable shared-memory limit with row padding.
    return 0 < s <= 32 and 0 < b and s + b <= 50


@lru_cache(maxsize=64)
def _kernel(s, b, real):
    import cupy as cp

    return cp.RawKernel(
        _SRC, "tile", options=(f"-DTILE_S={s}", f"-DTILE_B={b}", f"-DREAL_TILE={int(real)}")
    )


def step(engine, cp, child, s, b, n, stride, base, code):
    count = n * len(engine.delta)
    out = cp.empty((count, b, b), base.dtype)
    _kernel(int(s), int(b), engine.real)(
        (count,),
        (128,),
        (
            base,
            code,
            engine.delta,
            child,
            out,
            engine.flag,
            np.int32(n),
            np.int32(stride),
            np.int32(child is engine.zero),
            np.float64(engine.growth_limit),
            np.float64(engine.pivot_limit),
        ),
    )
    return out
