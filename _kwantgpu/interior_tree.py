"""Pack a reversible tree directly into batched LU and GEMM layouts."""
from functools import lru_cache

import cupy as cp
import numpy as np
from cupy.cuda import cublas, device

from .block_cuda import _lu_solve_colmajor


@lru_cache(None)
def _pack(real):
    return cp.RawKernel(r"""
    #if REAL
    typedef double value;
    __device__ inline double load(double2 x) { return x.x; }
    #else
    typedef double2 value;
    __device__ inline double2 load(double2 x) { return x; }
    #endif

    extern "C" __global__ void pack(
        const int* map, const double2* csr, const value* child,
        value* a, value* b, value* c, value* d, int na, int nb, int nd,
        int nnz, int stride) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= na + nb*2 + nd) return;
        long long row = blockIdx.y;
        // Nonnegative indices select child entries. The two sentinels
        // represent zero and identity padding. Remaining codes address CSR.
        int k = map[i];
        value v;
        if (k >= 0) v = child[row * stride + k];
        else if (k < -2) v = load(csr[row * nnz - 3 - k]);
        else v = load(make_double2(k == -2, 0.));
        if (i < na) a[row*na + i] = v;
        else if (i < na + nb) b[row*nb + i-na] = v;
        else if (i < na + 2*nb) c[row*nb + i-na-nb] = v;
        else d[row*nd + i-na-2*nb] = v;
    }
    """, "pack", options=(f"-DREAL={int(real)}",))


def layout(n, s, e, stride, gather, pad, dst, src):
    """One static code per output element. Only A and B use column order."""
    if max(int(n) * (s + e)**2, stride + 2, int(src.max(initial=0)) + 3) >= 2**31:
        raise ValueError("Tree layout requires 32-bit indices")
    if gather is None:
        codes = np.full(n * (s + e)**2, -1, dtype=np.int32)
        codes[pad] = -2
    else:
        codes = gather.astype(np.int32, copy=True)
        codes[codes == stride] = -1
        codes[codes == stride+1] = -2
    codes[dst] = -3 - src
    m = codes.reshape(n, s+e, s+e)
    return cp.asarray(np.concatenate([a.ravel() for a in (
        m[:, :s, :s].transpose(0, 2, 1), m[:, :s, s:].transpose(0, 2, 1),
        m[:, s:, :s], m[:, s:, s:])]))


def reduce(levels, data, tape, health, real):
    batch, nnz = data.shape
    dtype = np.float64 if real else np.complex128
    prefix = "d" if real else "z"
    getrf = getattr(cublas, prefix + "getrfBatched")
    getrs = getattr(cublas, prefix + "getrsBatched")
    gemm = getattr(cublas, prefix + "gemmStridedBatched")
    handle = device.get_cublas_handle()
    minus, one = np.array(-1, dtype), np.array(1, dtype)
    child = cp.empty((batch, 0), dtype)
    for n, s, e, codes in reversed(levels):
        count = n * batch
        a = cp.empty((count, s, s), dtype)
        b = cp.empty((count, e, s), dtype)
        c = cp.empty((count, e, s), dtype)
        d = cp.empty((count, e, e), dtype)
        _pack(real)(((codes.size + 255)//256, batch), (256,),
                    (codes, data, child, a, b, c, d, np.int32(n*s*s),
                     np.int32(n*s*e), np.int32(n*e*e), np.int32(nnz),
                     np.int32(child.size//batch)))
        if s and e:
            ratio = cp.empty(count, dtype=np.float32)
            _lu_solve_colmajor(a, b, count, s, e, health.flag, getrf, getrs, ratio)
            # B holds T = inv(A) B in column order. D and C use row order.
            # Update D.T -= T.T C.T in place, retaining T for the reverse pass.
            gemm(handle, 1, 0, e, e, s, minus.ctypes.data, b.data.ptr, s, e*s,
                 c.data.ptr, s, e*s, one.ctypes.data, d.data.ptr, e, e*e, count)
            tape.append(b.reshape(batch, n, e, s).swapaxes(-1, -2))
            health.update(ratio, d)
        elif e:
            health.update(cp.ones(count), d)
        child = d
    return child
