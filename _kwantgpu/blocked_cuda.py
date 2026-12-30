"""Experimental right-looking partial-pivot LU on row-major [A | B]."""

import cupy as cp
import numpy as np
from cupy.cuda import cublas, device

_source = r"""
#include <cupy/complex.cuh>
using Z = complex<double>;
constexpr int W=16;

// One matrix per CTA. Store just the active panel in shared memory.
// Rows of previously eliminated columns need no swaps since the RHS
// is updated in lockstep and only U is used during back substitution.
extern "C" __global__ void panel(Z *a, int *piv, int *bad,
                                  int n, int ld, int k, int w) {
    int i = threadIdx.x, rows = n-k;
    a += (size_t)blockIdx.x*n*ld + k*ld+k;
    piv += blockIdx.x*W;
    extern __shared__ double storage[];
    Z *p = reinterpret_cast<Z *>(storage);
    __shared__ double mag[256];
    __shared__ int idx[256];
    if (i<rows)
        for (int j=0;j<w;j++) p[j*rows+i]=a[i*ld+j];
    __syncthreads();
    for (int j=0;j<w;j++) {
        Z *v=p+j*rows;
        mag[i]=i>=j && i<rows ? fabs(v[i].real())+fabs(v[i].imag()) : -1.;
        idx[i]=i;
        __syncthreads();
        for (int h=blockDim.x/2;h;h/=2) {
            if(i<h && mag[i+h]>mag[i]) {
                mag[i]=mag[i+h];
                idx[i]=idx[i+h];
            }
            __syncthreads();
        }
        int q=idx[0];
        if(i==0) {
            piv[j]=q;
            if(mag[0]==0. || !isfinite(mag[0])) atomicExch(bad,1);
        }
        if(i<w) {
            Z *col=p+i*rows;
            Z t=col[j]; col[j]=col[q]; col[q]=t;
        }
        __syncthreads();
        if(i>j && i<rows) {
            Z scale=v[i]/v[j];
            v[i]=scale;
            for(int c=j+1;c<w;c++) p[c*rows+i]-=scale*p[c*rows+j];
        }
        __syncthreads();
    }
    if(i<rows)
        for(int j=0;j<w;j++) a[i*ld+j]=p[j*rows+i];
}

// One thread per trailing column. First apply the panel permutation,
// then forward substitute the diagonal tile. Reverse mode solves U.
extern "C" __global__ void triangular(Z *a, int *piv, int n, int ld,
                                      int k, int w, int reverse) {
    int c=blockIdx.x*blockDim.x+threadIdx.x+(reverse?n:k+w);
    if(c>=ld) return;
    a+=(size_t)blockIdx.y*n*ld+k*ld;
    Z *b=a+c;
    piv+=blockIdx.y*W;
    if(!reverse) {
        for(int j=0;j<w;j++) {
            int q=piv[j];
            Z t=b[j*ld]; b[j*ld]=b[q*ld]; b[q*ld]=t;
        }
    }
    Z x[W];
    for(int t=0;t<w;t++) {
        int i=reverse?w-1-t:t;
        Z s=b[i*ld];
        for(int u=0;u<t;u++) s-=a[i*ld+k+(reverse?w-1-u:u)]*x[u];
        x[t]=reverse?s/a[i*ld+k+i]:s;
        b[i*ld]=x[t];
    }
}
"""
_panel = cp.RawKernel(_source, "panel")
_tri = cp.RawKernel(_source, "triangular")


def blocked(a, b, flag):
    batch, n, r = b.shape
    if n > 256:
        raise ValueError("panel supports at most 256 rows")
    if n * 256 > 44000:
        _panel.max_dynamic_shared_size_bytes = n * 256
    ld = n + r
    aug = cp.empty((batch, n, ld), cp.complex128)
    aug[:, :, :n] = a
    aug[:, :, n:] = b
    piv = cp.empty((batch, 16), cp.int32)
    one = np.array(1, np.complex128)
    neg = np.array(-1, np.complex128)

    def update(left, right, out):
        rows, cols = out.shape[1:]
        if rows:
            # Row-major C -= A @ B is column-major C.T -= B.T @ A.T.
            cublas.zgemmStridedBatched(
                device.get_cublas_handle(),
                0,
                0,
                cols,
                rows,
                left.shape[2],
                neg.ctypes.data,
                right.data.ptr,
                ld,
                n * ld,
                left.data.ptr,
                ld,
                n * ld,
                one.ctypes.data,
                out.data.ptr,
                ld,
                n * ld,
                batch,
            )

    for k in range(0, n, 16):
        w = min(16, n - k)
        j = k + w
        dims = tuple(map(np.int32, (n, ld, k, w)))
        _panel(
            (batch,),
            (max(16, 1 << (n - k - 1).bit_length()),),
            (aug, piv, flag, *dims),
            shared_mem=16 * (n - k) * w,
        )
        _tri(((ld - j + 127) // 128, batch), (128,), (aug, piv, *dims, np.int32(0)))
        update(aug[:, j:, k:j], aug[:, k:j, j:], aug[:, j:, j:])
    for k in reversed(range(0, n, 16)):
        w = min(16, n - k)
        j = k + w
        _tri(((r + 127) // 128, batch), (128,), (aug, piv, *map(np.int32, (n, ld, k, w, 1))))
        update(aug[:, :k, k:j], aug[:, k:j, n:], aug[:, :k, n:])
    return aug[:, :, n:]


def batched_solve(a, b, bad_flag=None):
    """Solve (..., n, n) @ X = (..., n, r) with partial pivoting.

    For complex128 batches through n=256, work in row-major augmented
    storage. X is a view retaining the LU buffer. A and B are unchanged.
    A device int32 bad_flag accumulates singularities asynchronously. With
    no flag supplied, synchronize and raise on singularity as in block_cuda.
    Delegate other types, vector RHS and unsupported shapes to native LU.
    """
    from .block_cuda import batched_solve_native, check_bad_flag

    if (
        a.ndim < 3
        or a.ndim != b.ndim
        or a.shape[:-1] != b.shape[:-1]
        or a.shape[-1] != a.shape[-2]
        or not a.size
        or not b.size
        or a.dtype != cp.complex128
        or b.dtype != cp.complex128
        or a.shape[-1] > 256
        or np.prod(a.shape[:-2]) > 65535
        or a.shape[-1] * 256 + 3072 > cp.cuda.Device().attributes["MaxSharedMemoryPerBlockOptin"]
    ):
        return batched_solve_native(a, b, bad_flag)
    flag = bad_flag if bad_flag is not None else cp.zeros(1, cp.int32)
    n = a.shape[-1]
    x = blocked(a.reshape(-1, n, n), b.reshape(-1, n, b.shape[-1]), flag)
    if bad_flag is None:
        check_bad_flag(flag, msg="Singular matrix in blocked LU")
    return x.reshape(b.shape)
