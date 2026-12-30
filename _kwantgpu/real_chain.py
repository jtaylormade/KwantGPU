"""Opt-in pivoted FP64 cyclic reduction for real device interiors."""
from functools import lru_cache

import numpy as np

_SRC = r"""
constexpr int D = W*W, P = W+1, R = 2*W;
__device__ __forceinline__ double onsite(const double* shifts, const int* slots,
                                          int level, int row) {
    int i=slots[level*W+row];
    return i<0 ? 0. : shifts[i];
}
extern "C" __global__ void join(const double* edges, double* out, int* flags,
                                int n, int herm, int raw,
                                const double* shifts, const int* slots, int stride) {
    int pairs = (n+1)/2, t = threadIdx.x;
    long long pair = blockIdx.x, sample = pair / pairs;
    int left = 2 * (pair % pairs);
    const double *a = edges + ((INJECT ? 0 : sample*n) + left)*4*D, *b = a + 4*D;
    if (INJECT) shifts += sample*stride;
    double *c = out + pair*4*D;
    if (left+1 == n) {
        for (int idx=t; idx<4*D; idx+=NT) {
            double val=a[idx];
            if (INJECT && (idx<D || idx>=3*D) && (idx%D)%(W+1)==0)
                val+=onsite(shifts,slots,left+(idx>=3*D),idx%W);
            c[idx]=val;
        }
        return;
    }
    __shared__ double p[W*P], rhs[W*R], scale[NT/32];
    __shared__ int pivot;
    double mx=0;
    for (int idx=t; idx<D; idx+=NT) {
        int r=idx/W, j=idx%W;
        double ar=a[3*D+idx], bl=b[idx];
        if (INJECT && r==j) bl+=onsite(shifts,slots,left+1,r);
        double v=ar+bl;
        mx=fmax(mx, fmax(fabs(ar), fabs(bl)));
        if (herm && r!=j) v=.5*(v+(a[3*D+j*W+r]+b[j*W+r]));
        p[r*P+j]=v;
        rhs[r*R+j]=a[2*D+idx];
        rhs[r*R+W+j]=b[D+idx];
    }
    for (int d=16; d; d>>=1) mx=fmax(mx,__shfl_xor_sync(0xffffffff,mx,d));
    if (t%32==0) scale[t/32]=mx;
    __syncthreads();
    mx=scale[0];
    for (int j=1; j<NT/32; ++j) mx=fmax(mx,scale[j]);
    for (int k=0; k<W; ++k) {
        if (t<32) {
            int row=t;
            double best = (t>=k && t<W) ? fabs(p[t*P+k]) : -1.;
            bool invalid = __any_sync(0xffffffff, !isfinite(best));
            for (int d=16; d; d>>=1) {
                double v=__shfl_xor_sync(0xffffffff,best,d);
                int r=__shfl_xor_sync(0xffffffff,row,d);
                if (v>best || (v==best && r<row)) {best=v; row=r;}
            }
            if (t==0) {
                bool bad=invalid || !isfinite(mx) || best<=1.e-7*mx;
                if (bad) atomicExch(flags+sample,1);
                pivot=bad && (!raw || invalid || best<=0. || !isfinite(mx)) ? -1 : row;
            }
        }
        __syncthreads();
        int pr=pivot;
        if (pr<0) {
            for (int idx=t; idx<4*D; idx+=NT) c[idx]=raw ? nan("") : 0.;
            return;
        }
        if (pr!=k) {
            if (t>=k && t<W) {
                double v=p[k*P+t]; p[k*P+t]=p[pr*P+t]; p[pr*P+t]=v;
            }
            if (t<R) {
                double v=rhs[k*R+t]; rhs[k*R+t]=rhs[pr*R+t]; rhs[pr*R+t]=v;
            }
            __syncthreads();
        }
        double inv=1./p[k*P+k];
        if (t>k && t<W) p[k*P+t]*=inv;
        if (t<R) rhs[k*R+t]*=inv;
        __syncthreads();
        for (int idx=(k+1)*R+t; idx<W*R; idx+=NT)
            rhs[idx]-=p[(idx/R)*P+k]*rhs[k*R+idx%R];
        for (int idx=(k+1)*W+t; idx<D; idx+=NT) {
            int j=idx%W, r=idx/W;
            if (j>k) p[r*P+j]-=p[r*P+k]*p[k*P+j];
        }
        __syncthreads();
    }
    for (int k=W-1; k>=1; --k) {
        for (int idx=t; idx<k*R; idx+=NT)
            rhs[idx]-=p[(idx/R)*P+k]*rhs[k*R+idx%R];
        __syncthreads();
    }
    for (int idx=t; idx<D; idx+=NT) {
        int i=idx/W, j=idx%W;
        double ll=0.,lr=0.,rl=0.,rr=0.;
        #pragma unroll
        for (int k=0; k<W; ++k) {
            double u=a[D+i*W+k], v=b[2*D+i*W+k], x=rhs[k*R+j], y=rhs[k*R+W+j];
            ll+=u*x; lr+=u*y; rr+=v*y;
            if (!herm) rl+=v*x;
        }
        double dl=a[idx], dr=b[3*D+idx];
        if (INJECT && i==j) {
            dl+=onsite(shifts,slots,left,i);
            if (left+2==n) dr+=onsite(shifts,slots,n,i);
        }
        c[idx]=dl-ll;
        c[D+idx]=-lr;
        if (herm) c[2*D+j*W+i]=-lr;
        else c[2*D+idx]=-rl;
        c[3*D+idx]=dr-rr;
    }
    if (herm) {
        __syncthreads();
        for (int idx=t; idx<D; idx+=NT) {
            int i=idx/W, j=idx%W, ji=j*W+i;
            if (i<j) {
                c[idx]=c[ji]=.5*(c[idx]+c[ji]);
                c[3*D+idx]=c[3*D+ji]=.5*(c[3*D+idx]+c[3*D+ji]);
            }
        }
    }
}
"""


@lru_cache(None)
def kernel(w, threads, inject):
    import cupy as cp
    return cp.RawKernel(_SRC, 'join', options=(
        f'-DW={w}', f'-DNT={threads}', f'-DINJECT={int(inject)}'))


def reduce_real(edges, flags, hermitian, raw, threads, shifts=None, slots=None):
    import cupy as cp
    batch, n, _, w, _ = edges.shape
    count = batch if shifts is None else len(shifts)
    if (w not in (16, 20) or threads not in (64, 128, 256) or n < 2 or
            flags.dtype != cp.int32 or flags.shape != (count,) or not flags.flags.c_contiguous):
        raise ValueError('Invalid real chain arguments')
    if shifts is not None:
        if (batch != 1 or shifts.dtype != cp.float64 or shifts.ndim != 2 or
                slots.shape != (n+1, w) or slots.dtype != cp.int32 or not slots.flags.c_contiguous):
            raise ValueError('Invalid shift layout')
        batch = len(shifts)
        shifts = cp.ascontiguousarray(shifts)
    data = cp.ascontiguousarray(edges.real, dtype=cp.float64)
    while n > 1:
        pairs = (n+1)//2
        out = cp.empty((batch, pairs, 4, w, w), dtype=cp.float64)
        args = ((np.uint64(0), np.uint64(0), np.int32(0)) if shifts is None else
                (shifts, slots, np.int32(shifts.shape[1])))
        kernel(w, threads, shifts is not None)(
            (batch*pairs,), (threads,),
            (data, out, flags, np.int32(n), np.int32(hermitian), np.int32(raw), *args))
        shifts = None
        data, n = out, pairs
    return data[:, 0].astype(cp.complex128)


def prepare(plan, base, packed):
    """Unpack only the single shared device. Keep dummy orbitals unshifted."""
    import cupy as cp
    if bool(cp.any(base.imag)):
        return None
    n, w = plan._chain_edges, plan._chain_width
    if packed:
        cut = (n+1)*w*w
        diag = base.real[:, :cut].reshape(1, n+1, w, w)
        bonds = base.real[:, cut:].reshape(1, 2, n, w)
        edges = cp.zeros((1, n, 4, w, w), dtype=cp.float64)
        edges[:, :, 0] = diag[:, :-1]
        edges[:, -1, 3] = diag[:, -1]
        ids = cp.arange(w)
        edges[:, :, 1:3, ids, ids] = bonds.transpose(0, 2, 1, 3)
    else:
        edges = cp.ascontiguousarray(base.real.reshape(1, n, 4, w, w))
    slots = np.full((n+1, w), -1, np.int32)
    slots[plan._level, plan._slot] = np.repeat(np.arange(len(plan._norb)), plan._norb)
    return edges, cp.asarray(slots)


def endpoints(prepared, shifts, flags, hermitian):
    from . import routing
    from .compiled import _guard_contacts
    import cupy as cp
    edges, slots = prepared
    w = edges.shape[-1]
    blocks = reduce_real(edges, flags, hermitian, not routing.retry_enabled(),
                         64 if w == 16 else 128, shifts, slots)
    blocks = _guard_contacts(blocks, flags, cp)
    return blocks.reshape(-1, 2, 2, w, w).swapaxes(2, 3).reshape(-1, 2*w, 2*w)
