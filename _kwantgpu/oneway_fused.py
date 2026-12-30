"""Two-sided inward update with block-diagonal bonds and a checked inverse."""

from functools import lru_cache

import cupy as cp
import numpy as np

from . import recursive_cuda as rc

_SOURCE = r"""
#include <cupy/complex.cuh>
using Z=complex<double>;

// Each thread updates one entry of the Schur complement. The top-left
// block uses one block from each bond, with the remaining dot
// products reduced to one bond times the projected mode matrices.
extern "C" __global__ void fold(const Z *edges, const Z *p,
                                const Z *pc,const Z *rp,
                                Z *d,Z *c,Z *r,int k,int batch,int last,int step) {
    constexpr int W=WIDTH, D=W*W, BS=BOND;
    const int t=blockIdx.x*blockDim.x+threadIdx.x;
    int batch_id=blockIdx.y;
    bool right=batch_id>=batch;
    int edge=right ? last-1-step : step;
    const Z *e=edges+((batch_id%batch)*last+edge)*4*D;
    const Z *upper=e+(right?2:1)*D;
    const Z *lower=e+(right?1:2)*D;
    const Z *diag=e+(right?0:4)*D;
    if(t<D) {
        int i=t/W, j=t%W;
        p+=batch_id*D;
        Z v=diag[t];
        #pragma unroll
        for(int l=0;l<BS;l++) {
            int h=(i/BS)*BS+l;
            Z s(0,0);
            #pragma unroll
            for(int u=0;u<BS;u++) {
                int q=(j/BS)*BS+u;
                s+=p[h*W+q]*upper[q*W+j];
            }
            v-=lower[i*W+h]*s;
        }
        d[batch_id*D+t]=v;
    } else if(t<D+W*k) {
        int idx=t-D,i=idx/k,j=idx%k;
        pc+=batch_id*W*k;
        Z x(0,0);
        #pragma unroll
        for(int t=0;t<BS;t++){
            int h=(i/BS)*BS+t;
            x-=lower[i*W+h]*pc[h*k+j];
        }
        c[batch_id*W*k+idx]=x;
    } else if(t<D+2*W*k) {
        int idx=t-D-W*k,i=idx/W,j=idx%W;
        rp+=batch_id*W*k;
        Z x(0,0);
        #pragma unroll
        for(int t=0;t<BS;t++){
            int q=(j/BS)*BS+t;
            x-=rp[i*W+q]*upper[q*W+j];
        }
        r[batch_id*W*k+idx]=x;
    }
}
"""


@lru_cache(None)
def _update(w, bs):
    return cp.RawKernel(_SOURCE.replace("WIDTH", str(w)).replace("BOND", str(bs)), "fold")


def fold(edges, d, c, r, accum, flag, bs):
    """Eliminate matching slices from both leads, overwriting scratch.

    The two orientations have independent self-energies and mode
    couplings. In each step P = D^-1, so the inward Schur complement
    has D' = diag - lower P upper, C' = -lower P C, R' = -R P upper
    and accumulator' = accumulator - R P C. Reuse the projected modes
    and read only the nonzero blocks of the original dense bonds.
    """
    batch, last = edges.shape[:2]
    w, k = c.shape[-2:]
    a = d.reshape(2 * batch, w, w)
    u = c.reshape(2 * batch, w, k)
    v = cp.ascontiguousarray(r).reshape(2 * batch, k, w)
    acc = accum.reshape(2 * batch, k, k)
    for i in range(last // 2):
        inv = rc.checked_inverse(a, flag)
        pc = rc.gemm(inv, u)
        rp = rc.gemm(v, inv)
        rc.gemm(v, pc, acc, neg=True, add=True)
        _update(w, bs)(
            ((w * w + 2 * w * k + 255) // 256, 2 * batch),
            (256,),
            (edges, inv, pc, rp, a, u, v, *map(np.int32, (k, batch, last, i))),
        )
    return a.reshape(d.shape), u.reshape(c.shape), v.reshape(r.shape), accum
