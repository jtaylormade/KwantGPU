"""FP64 cyclic reduction with four CUDA lanes per pair of width-four edges."""
from functools import lru_cache

import numpy as np

_SRC = r"""
#include <cupy/complex.cuh>
using Z = complex<double>;

// All four columns follow the same pivot sequence, even at the end of
// a partial warp. A group always exits together.
__device__ __forceinline__ Z column(unsigned mask, Z z, int k) {
    return Z(__shfl_sync(mask,z.real(),k,4), __shfl_sync(mask,z.imag(),k,4));
}
template<bool FUSED>
__device__ __forceinline__ void pair_step(const Z *a, Z *c, long long n,
        long long i, long long sample, int *flags, const double *delta, const Z *coef) {
    const Z *b = a + 64;
    const int j = threadIdx.x % 4;
    const unsigned mask = 15u << (threadIdx.x & 28);
    Z u(0), v(0), w(0);
    if (FUSED) {
        delta += sample*(n+1)+i;
        Z weight = coef ? coef[j] : Z(1.);
        u = delta[0]*weight;
        v = delta[1]*weight;
        if (i+2 == n) w = delta[2]*weight;
    }
    if (i+1 == n) {
        for (int p=j; p<64; p+=4) c[p]=a[p];
        if (FUSED) {
            c[5*j] += u;
            c[48+5*j] += v;
        }
        return;
    }
    Z d[4], x[4], y[4];
    double scale=0.;
    #pragma unroll
    for (int r=0;r<4;r++) {
        int p=r*4+j;
        Z l=a[48+p], h=b[p];
        if (FUSED && j==r) h+=v;
        d[r]=l+h;
        x[r]=a[32+p];
        y[r]=b[16+p];
        scale=fmax(scale,fmax(abs(l),abs(h)));
    }
    scale=fmax(scale,__shfl_xor_sync(mask,scale,1,4));
    scale=fmax(scale,__shfl_xor_sync(mask,scale,2,4));
    Z piv[4];
    #pragma unroll
    for (int k=0;k<4;k++) {
        Z col[4];
        int pivot=k;
        double mag=0.;
        #pragma unroll
        for (int r=k;r<4;r++) {
            col[r]=column(mask,d[r],k);
            double m=abs(col[r]);
            if (r==k || m>mag) { mag=m; pivot=r; }
        }
        if (!isfinite(mag) || mag<=1.e-6*scale) {
            if (j==0) atomicExch(flags+sample,1);
            if (!isfinite(mag) || mag==0.) {
                for(int p=j;p<64;p+=4) c[p]=Z(nan(""),nan(""));
                return;
            }
        }
        // Fixed row indices allow register allocation after unrolling.
        #pragma unroll
        for (int r=k+1;r<4;r++) {
            if (pivot==r) {
                Z z=d[k]; d[k]=d[r]; d[r]=z;
                z=x[k]; x[k]=x[r]; x[r]=z;
                z=y[k]; y[k]=y[r]; y[r]=z;
                z=col[k]; col[k]=col[r]; col[r]=z;
            }
        }
        piv[k]=col[k];
        #pragma unroll
        for (int r=k+1;r<4;r++) {
            Z f=col[r]/piv[k];
            if (j>k) d[r]-=f*d[k];
            x[r]-=f*x[k];
            y[r]-=f*y[k];
        }
    }
    #pragma unroll
    for (int r=3;r>=0;r--) {
        #pragma unroll
        for (int k=r+1;k<4;k++) {
            Z f=column(mask,d[r],k);
            x[r]-=f*x[k];
            y[r]-=f*y[k];
        }
        x[r]/=piv[r];
        y[r]/=piv[r];
    }
    #pragma unroll
    for (int r=0;r<4;r++) {
        int p=r*4+j;
        Z ll=a[p], lr(0), rl(0), rr=b[48+p];
        if (FUSED && j==r) { ll+=u; rr+=w; }
        #pragma unroll
        for (int k=0;k<4;k++) {
            Z left=a[16+r*4+k], right=b[32+r*4+k];
            ll-=left*x[k]; lr-=left*y[k];
            rl-=right*x[k]; rr-=right*y[k];
        }
        c[p]=ll; c[16+p]=lr; c[32+p]=rl; c[48+p]=rr;
    }
}
"""

_SINGLE = r"""extern "C" __global__ void merge4(
        const Z *edges, Z *out, long long n, long long count, int *flags,
        const double *delta, const Z *coef) {
    const long long t = ((long long)blockIdx.x * blockDim.x + threadIdx.x) / 4;
    if (t >= count) return;
    const long long pairs = (n+1)/2, sample = t/pairs, i = 2*(t%pairs);
    const Z *a = edges + (SHIFT ? i : sample*n+i)*64;
    Z *c = out + t*64;
    pair_step<SHIFT>(a, c, n, i, sample, flags, delta, coef);
}
"""

_DOUBLE = r"""extern "C" __global__ void two_rounds(
        const Z *edges, Z *out, long long n, long long count, int *flags,
        const double *delta, const Z *coef) {
    extern __shared__ double scratch[];
    // Keep the second pass on whole warps. Padding offsets adjacent groups
    // in the shared memory banks, while a pair of edges stays contiguous.
    const int groups = blockDim.x / 8;
    const int group = (threadIdx.x / 4) % groups;
    const int side = threadIdx.x / (4 * groups);
    const long long t = (long long)blockIdx.x * groups + group;
    const long long width = (n+3)/4, sample = t/width, i = 4*(t%width);
    const long long start = i + 2*side;
    Z *tmp = reinterpret_cast<Z*>(scratch) + group * 132;
    if (t < count && start < n) {
        const Z *a = edges + (SHIFT ? start : sample*n+start)*64;
        pair_step<SHIFT>(a, tmp+64*side, n, start, sample, flags, delta, coef);
    }
    __syncthreads();
    if (t < count && !side)
        pair_step<false>(tmp, out+t*64, (n+1)/2, i/2, sample, flags, nullptr, nullptr);
}
"""


@lru_cache(None)
def kernel(fused):
    import cupy as cp
    return cp.RawKernel(_SRC + _SINGLE, "merge4", options=(f"-DSHIFT={int(fused)}",))


@lru_cache(None)
def paired_kernel(fused):
    import cupy as cp
    return cp.RawKernel(_SRC + _DOUBLE, "two_rounds", options=(f"-DSHIFT={int(fused)}",))


def reduce4(edges, flags, delta=None, coef=None, *, paired=False):
    import cupy as cp
    if (edges.dtype != cp.complex128 or edges.ndim != 5 or edges.shape[2:] != (4, 4, 4)
            or not edges.flags.c_contiguous or flags.dtype != cp.int32
            or flags.ndim != 1 or not flags.flags.c_contiguous):
        raise ValueError("Invalid width-four edge or retry buffer")
    batch, n = len(flags), edges.shape[1]
    if delta is None:
        if len(edges) != batch:
            raise ValueError("Expected one edge chain per device")
    elif (delta.dtype != cp.float64 or not delta.flags.c_contiguous
          or delta.shape != (batch, n+1) or len(edges) != 1 or n < 2
          or (coef is not None and (coef.dtype != cp.complex128 or coef.size < 4
                                    or not coef.flags.c_contiguous))):
        raise ValueError("Invalid four-orbital onsite shift layout")
    if paired:
        # A100 reached higher throughput with 64 threads, H100 with 128.
        threads = 64 if cp.cuda.Device().compute_capability == "80" else 128
        groups = threads // 8
    while n > 1:
        double = paired and n >= 3
        pairs = (n+3)//4 if double else (n+1)//2
        count = batch*pairs
        out = cp.empty((batch, pairs, 4, 4, 4), dtype=cp.complex128)
        extra = (np.uint64(0) if delta is None else delta,
                 np.uint64(0) if coef is None else coef)
        args = edges, out, np.int64(n), np.int64(count), flags, *extra
        if double:
            # Two 64-entry edges and four entries of padding per group.
            grid = ((count + groups - 1) // groups,)
            paired_kernel(delta is not None)(grid, (threads,), args,
                                             shared_mem=groups*132*16)
        else:
            kernel(delta is not None)(((count+31)//32,), (128,), args)
        edges, n, delta = out, pairs, None
    return edges[:, 0]


def can_fuse(plan, term, sites, mode):
    """Each site fills one slice, with a real scalar multiplying a diagonal."""
    if term is not None and (term.shape != (4, 4) or np.count_nonzero(term) != 4
                             or not np.all(np.diag(term))):
        return False
    if (sites is not None or mode != 'scalar_site' or len(plan._norb) != plan._chain_edges + 1 or
            not np.all(plan._norb == 4)):
        return False
    return (np.all(plan._level.reshape(-1, 4) == np.arange(len(plan._norb))[:, None])
            and np.all(plan._slot.reshape(-1, 4) == np.arange(4)))


def endpoints(plan, base, shifts, table, flags, fused, *, paired=False):
    """Reduce one fixed working point to the two contact blocks."""
    import cupy as cp
    if fused:
        # The validated slice order makes the first four scatter coefficients
        # the diagonal shared by all sites. None denotes the identity.
        delta, coef = cp.ascontiguousarray(shifts), table[2]
    else:
        base = plan._inject_segment(base, shifts, table, len(shifts), 1, cp)
        delta = coef = None
    edges = base.reshape(-1, plan._chain_edges, 4, 4, 4)
    blocks = reduce4(edges, flags, delta, coef, paired=paired)
    return blocks.reshape(-1, 2, 2, 4, 4).swapaxes(2, 3).reshape(-1, 8, 8)
