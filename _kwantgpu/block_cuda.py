"""Batched Schur reduction of short, dense interface blocks."""
import os
import threading
from contextlib import contextmanager
from functools import lru_cache

import numpy as np

from . import routing

# Opt-in FP64-via-FP32 ("mixed") linear algebra: thread-local so concurrent
# Scans with other precisions are unaffected. Defaults to off everywhere.
class _MixedLocal(threading.local):
    on = False


_MIXED_STATE = _MixedLocal()
OZAKI_GEMM_MIN_W = 33
MIXED_SOLVE_MIN_W = 48


@contextmanager
def mixed_fp64(enabled=True):
    """Route complex128 batched solves / GEMMs through the mixed-precision kernels."""
    prev = _MIXED_STATE.on
    _MIXED_STATE.on = bool(enabled)
    try:
        yield
    finally:
        _MIXED_STATE.on = prev


def mixed_active():
    return _MIXED_STATE.on


def fp64_matmul(a, b):
    """``a @ b``, via the Ozaki INT8 product in mixed mode for wide batched complex128."""
    if (_MIXED_STATE.on and a.ndim >= 3 and a.dtype == np.complex128 and b.dtype == np.complex128
            and a.shape[:-2] == b.shape[:-2] and a.shape[-1] >= OZAKI_GEMM_MIN_W):
        return zgemm_ozaki(a, b)
    return a @ b


_SOURCE = r"""
#include <cupy/complex.cuh>
using R = REAL_T;
using Z = complex<R>;
constexpr int W = BLOCK_WIDTH;
constexpr R PIVOT_TOL = (sizeof(R) == 4 || CHECK_RESONANCE) ? R(1e-6) : R(1e-12);

extern "C" __global__ void merge_edges(const Z* edges, Z* out,
                                       long long n, long long count
#if REPORT_PIVOTS
                                       , int *flags
#endif
                                       ) {
    constexpr int D = W * W;
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count) return;
    // n == 0 joins each lead segment to an identical copy.
    const long long pairs = n ? (n + 1) / 2 : 1;
    const long long i = 2 * (t % pairs);
    const Z* a = edges + (n ? t / pairs * n + i : t) * 4 * D;
    Z* c = out + t * 4 * D;
    if (i + 1 == n) {
        for (int j = 0; j < 4 * D; ++j) c[j] = a[j];
        return;
    }
    const Z* b = n ? a + 4 * D : a;

    // Augmented system [A.RR + B.LL | A.RL | B.LR].
    Z m[W][3 * W];
    R scale = R(0);
    for (int r = 0; r < W; ++r)
        for (int j = 0; j < W; ++j) {
            int p = r * W + j;
            m[r][j] = a[3 * D + p] + b[p];
            m[r][W + j] = a[2 * D + p];
            m[r][2 * W + j] = b[D + p];
            // Include both summands to detect cancellation even for W=1.
            scale = fmax(scale, fmax(abs(a[3 * D + p]), abs(b[p])));
        }

    for (int k = 0; k < W; ++k) {
        int pivot = k;
        for (int r = k + 1; r < W; ++r)
            if (abs(m[r][k]) > abs(m[pivot][k])) pivot = r;
        R mag = abs(m[pivot][k]);
        if (!isfinite(mag) || mag <= PIVOT_TOL * scale) {
#if REPORT_PIVOTS
            // Record the same rejection but keep computing the primary
            // answer when division is possible. Never substitute a dummy.
            atomicExch(flags + t / pairs, 1);
            if (!isfinite(mag) || mag == R(0))
#endif
            {
                R qnan = (sizeof(R) == 4) ? R(nanf("")) : R(nan(""));
                for (int j = 0; j < 4 * D; ++j) c[j] = Z(qnan, qnan);
                return;
            }
        }
        if (pivot != k)
            for (int j = k; j < 3 * W; ++j) {
                Z tmp = m[k][j];
                m[k][j] = m[pivot][j];
                m[pivot][j] = tmp;
            }
        for (int r = k + 1; r < W; ++r) {
            Z factor = m[r][k] / m[k][k];
            for (int j = k + 1; j < 3 * W; ++j)
                m[r][j] -= factor * m[k][j];
        }
    }
    for (int r = W - 1; r >= 0; --r)
        for (int j = W; j < 3 * W; ++j) {
            for (int k = r + 1; k < W; ++k)
                m[r][j] -= m[r][k] * m[k][j];
            m[r][j] /= m[r][r];
        }

    for (int r = 0; r < W; ++r)
        for (int j = 0; j < W; ++j) {
            int p = r * W + j;
            Z ll = a[p], lr = Z(R(0)), rl = Z(R(0)), rr = b[3 * D + p];
            for (int k = 0; k < W; ++k) {
                Z left = a[D + r * W + k], right = b[2 * D + r * W + k];
                Z x = m[k][W + j], y = m[k][2 * W + j];
                ll -= left * x;
                lr -= left * y;
                rl -= right * x;
                rr -= right * y;
            }
            c[p] = ll;
            c[D + p] = lr;
            c[2 * D + p] = rl;
            c[3 * D + p] = rr;
        }
}
"""


@lru_cache(maxsize=8)
def _kernel(width, is_float=False, guard=False, report=False):
    import cupy as cp

    real_t = "float" if is_float else "double"
    return cp.RawKernel(_SOURCE, "merge_edges",
                        options=(f"-DBLOCK_WIDTH={width}", f"-DREAL_T={real_t}",
                                 f"-DCHECK_RESONANCE={int(guard)}",
                                 f"-DREPORT_PIVOTS={int(report)}"))


def reduce_edges(edges, *, guard=False, flags=None):
    """Reduce (batch, n, 4, w, w) CuPy edges to one [LL, LR, RL, RR] per chain."""
    import cupy as cp

    if not isinstance(edges, cp.ndarray) or edges.dtype not in (cp.complex128, cp.complex64):
        raise TypeError("edges must be a CuPy complex128 or complex64 array")
    w = edges.shape[-1] if edges.ndim else 0
    if (edges.ndim != 5 or not 1 <= w <= 4 or edges.shape[2:] != (4, w, w)
            or not edges.shape[1] or not edges.flags.c_contiguous):
        raise ValueError("expected contiguous (batch, n>=1, 4, w, w), 1 <= w <= 4")
    batch, n = edges.shape[:2]
    dtype = edges.dtype
    is_float = (dtype == cp.complex64)
    if flags is not None and (not isinstance(flags, cp.ndarray) or flags.shape != (batch,)
                              or flags.dtype != cp.int32 or not flags.flags.c_contiguous):
        raise ValueError("Expected a contiguous per-chain int32 flag buffer")
    kernel = _kernel(w, is_float, guard, flags is not None)
    extra = () if flags is None else (flags,)
    with edges.device:
        while batch and n > 1:
            pairs = (n + 1) // 2
            count = batch * pairs
            out = cp.empty((batch, pairs, 4, w, w), dtype=dtype)
            kernel(((count + 127) // 128,), (128,),
                   (edges, out, np.int64(n), np.int64(count)) + extra)
            edges, n = out, pairs
    return edges[:, 0]



_DOUBLE_SELF_SRC = r"""
#include <cupy/complex.cuh>
using R = double;
using Z = complex<R>;
constexpr int W = BLOCK_WIDTH;
constexpr int D = W * W;
constexpr R PIVOT_TOL = R(1e-12);

__device__ __forceinline__ void merge_self(Z* a) {
    Z m[W][3 * W];
    R scale = R(0);
    for (int r = 0; r < W; ++r)
        for (int j = 0; j < W; ++j) {
            int p = r * W + j;
            m[r][j] = a[3 * D + p] + a[p];
            m[r][W + j] = a[2 * D + p];
            m[r][2 * W + j] = a[D + p];
            scale = fmax(scale, fmax(abs(a[3 * D + p]), abs(a[p])));
        }
    for (int k = 0; k < W; ++k) {
        int pivot = k;
        for (int r = k + 1; r < W; ++r)
            if (abs(m[r][k]) > abs(m[pivot][k])) pivot = r;
        R mag = abs(m[pivot][k]);
        if (!isfinite(mag) || mag <= PIVOT_TOL * scale) {
            R qnan = R(nan(""));
            for (int j = 0; j < 4 * D; ++j) a[j] = Z(qnan, qnan);
            return;
        }
        if (pivot != k)
            for (int j = k; j < 3 * W; ++j) {
                Z tmp = m[k][j];
                m[k][j] = m[pivot][j];
                m[pivot][j] = tmp;
            }
        for (int r = k + 1; r < W; ++r) {
            Z factor = m[r][k] / m[k][k];
            for (int j = k + 1; j < 3 * W; ++j)
                m[r][j] -= factor * m[k][j];
        }
    }
    for (int r = W - 1; r >= 0; --r)
        for (int j = W; j < 3 * W; ++j) {
            for (int k = r + 1; k < W; ++k)
                m[r][j] -= m[r][k] * m[k][j];
            m[r][j] /= m[r][r];
        }
    Z nxt[4 * D];
    for (int r = 0; r < W; ++r)
        for (int j = 0; j < W; ++j) {
            int p = r * W + j;
            Z ll = a[p], lr = Z(R(0), R(0)), rl = Z(R(0), R(0)), rr = a[3 * D + p];
            for (int k = 0; k < W; ++k) {
                Z left = a[D + r * W + k], right = a[2 * D + r * W + k];
                Z x = m[k][W + j], y = m[k][2 * W + j];
                ll -= left * x;
                lr -= left * y;
                rl -= right * x;
                rr -= right * y;
            }
            nxt[p] = ll;
            nxt[D + p] = lr;
            nxt[2 * D + p] = rl;
            nxt[3 * D + p] = rr;
        }
    for (int j = 0; j < 4 * D; ++j) a[j] = nxt[j];
}

extern "C" __global__ void double_segments_loop(
        Z* edges, int levels, long long count) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count) return;
    Z* a = edges + t * 4 * D;
    for (int lev = 0; lev < levels; ++lev) merge_self(a);
}
"""


@lru_cache(maxsize=8)
def _double_kernel(width):
    import cupy as cp
    return cp.RawKernel(_DOUBLE_SELF_SRC, "double_segments_loop",
                        options=(f"-DBLOCK_WIDTH={width}",))


def double_segments(edges, levels):
    """Decimate homogeneous leads without materializing the repeated cells."""
    import cupy as cp
    edges = cp.ascontiguousarray(edges, dtype=cp.complex128)
    n, parts, w, v = edges.shape
    if parts != 4 or w != v or not 1 <= w <= 4 or not n:
        raise ValueError("Expected nonempty (batch, 4, w, w) with 1 <= w <= 4")
    if levels <= 0:
        return edges
    out = cp.array(edges, copy=True)
    kernel = _double_kernel(w)
    kernel(((n + 127) // 128,), (128,),
           (out, np.int32(levels), np.int64(n)))
    return out


# When all couplings between adjacent slices are diagonal, four Schur
# products reduce to row and column scalings. The last edge owns both
# diagonals. Copy an unpaired trailing edge without eliminating a slice.
_DIAGONAL_JOIN = r"""
#include <cupy/complex.cuh>
using R = REAL_T;
using Z = complex<R>;
extern "C" __global__ void diagonal_join(
        const Z* packed, const Z* solved, Z* out, int width, int edges,
        long long entries) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= entries) return;
    int w = width, d = w*w;
    int k = (edges+1)/2;
    long long sample = t/(k*d);
    int left = 2*((t/d)%k);
    int rc = t%d, i = rc/w, j = rc%w;
    const Z* diag = packed + sample*((edges+1)*d + 2*edges*w);
    const Z* forward = diag + (edges+1)*d;
    const Z* reverse = forward + edges*w;
    Z* dest = out + (t/d)*4*d + rc;
    Z ll = diag[left*d+rc], rr = Z(R(0));
    if (left+2 >= edges) rr = diag[edges*d+rc];
    if (left+1 == edges) {
        dest[0] = ll;
        dest[d] = i==j ? forward[left*w+i] : Z(R(0));
        dest[2*d] = i==j ? reverse[left*w+i] : Z(R(0));
        dest[3*d] = rr;
        return;
    }
    long long block = sample*(edges/2)+left/2;
    const Z* xy = solved + block*2*d + i*2*w + j;
    Z x = xy[0], y = xy[w];
    Z l = forward[left*w+i], r = reverse[(left+1)*w+i];
    dest[0] = ll - l*x;
    dest[d] = -l*y;
    dest[2*d] = -r*x;
    dest[3*d] = rr - r*y;
}
"""


@lru_cache(maxsize=2)
def _diagonal_kernel(is_float=False):
    import cupy as cp
    real_t = "float" if is_float else "double"
    return cp.RawKernel(_DIAGONAL_JOIN, "diagonal_join", options=(f"-DREAL_T={real_t}",))


def _cublas_dtype_prefix(dtype):
    import cupy as cp
    dt = cp.dtype(dtype)
    if dt == cp.complex128:
        return "z"
    if dt == cp.complex64:
        return "c"
    if dt == cp.float64:
        return "d"
    if dt == cp.float32:
        return "s"
    raise TypeError(f"Unsupported dtype for batched_solve: {dt}")


_BAD_FLAG_SRC = r"""
extern "C" __global__ void mark_bad_info(const int* __restrict__ dinfo,
                                         int* __restrict__ bad_flag, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && dinfo[i] != 0) *bad_flag = 1;
}
"""


@lru_cache(maxsize=1)
def _mark_bad_kernel():
    import cupy as cp
    return cp.RawKernel(_BAD_FLAG_SRC, "mark_bad_info")


def check_bad_flag(bad_flag, *, msg="Singular matrix reported by cuBLAS batched solve"):
    """Raise LinAlgError if any deferred cuBLAS solve recorded nonzero dinfo."""
    if bad_flag is not None and int(bad_flag[0]) != 0:
        raise np.linalg.LinAlgError(msg)


@lru_cache(None)
def _pivot_guard(is_float=False, mixed=False):
    import cupy as cp
    return cp.RawKernel(r"""
    extern "C" __global__ void guard(const Z *lu, const int *info,
                                     int *retry, int count, int w, int pairs) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count) return;
        double lo = 1.7976931348623157e308, hi = 0;
        bool ok = info[i] == 0;
        for (int j = 0; j < w; ++j) {
            Z a = lu[(long long)i*w*w+j*(w+1)];
            double z = fabs(a.x) + fabs(a.y);
            ok &= isfinite(z);
            lo = fmin(lo, z);
            hi = fmax(hi, z);
        }
        if (!ok || lo <= PIVOT_TOL*hi) atomicExch(retry + i/pairs, 1);
    }
    """, "guard", options=("-DZ=float2" if is_float else "-DZ=double2",
                           "-DPIVOT_TOL=3.5e-4" if is_float and not mixed else "-DPIVOT_TOL=1.e-6"))


def _lu_solve_colmajor(a_col, b_col, bs, n, nrhs, bad_flag, getrf, getrs, piv_out=None):
    """In-place cuBLAS getrf+getrs on column-major (bs, n, n) / (bs, nrhs, n) buffers."""
    import cupy as cp
    from cupy.cuda import cublas, device

    handle = device.get_cublas_handle()
    a_step = n * n * a_col.itemsize
    b_step = n * nrhs * b_col.itemsize
    a_ptrs = cp.arange(a_col.data.ptr, a_col.data.ptr + a_step * bs, a_step, dtype=cp.uintp)
    b_ptrs = cp.arange(b_col.data.ptr, b_col.data.ptr + b_step * bs, b_step, dtype=cp.uintp)
    piv = cp.empty((bs, n), dtype=np.int32)
    dinfo = cp.empty((bs,), dtype=np.int32)
    info = np.empty((1,), dtype=np.int32)

    getrf(handle, n, a_ptrs.data.ptr, n, piv.data.ptr, dinfo.data.ptr, bs)
    if piv_out is not None:
        diag = cp.abs(cp.diagonal(a_col, axis1=1, axis2=2))
        tiny = cp.finfo(a_col.real.dtype).tiny
        piv_out[:] = diag.min(axis=1) / cp.maximum(diag.max(axis=1), tiny)
    if isinstance(bad_flag, tuple):
        retry, pairs = bad_flag
        _pivot_guard(a_col.dtype == cp.complex64)(((bs + 127) // 128,), (128,),
                       (a_col, dinfo, retry, np.int32(bs), np.int32(n), np.int32(pairs)))
    elif bad_flag is None:
        if bool((dinfo != 0).any()):
            raise np.linalg.LinAlgError(f"Error reported by {getrf.__name__} in cuBLAS.")
    else:
        _mark_bad_kernel()(((bs + 255) // 256,), (256,), (dinfo, bad_flag, np.int32(bs)))
    getrs(handle, cublas.CUBLAS_OP_N, n, nrhs, a_ptrs.data.ptr, n,
          piv.data.ptr, b_ptrs.data.ptr, n, info.ctypes.data, bs)
    if info[0] != 0:
        raise np.linalg.LinAlgError(
            f"Error reported by {getrs.__name__} in cuBLAS. info={info[0]}")


def batched_solve(a, b, bad_flag=None):
    """Batched LU solve Ax = b (native cuBLAS; FP32-LU + Ozaki refinement in mixed mode)."""
    if (_MIXED_STATE.on and a.ndim >= 3 and a.ndim == b.ndim and a.dtype == np.complex128
            and a.shape[:-2] == b.shape[:-2] and a.shape[-1] >= MIXED_SOLVE_MIN_W):
        left = _MIXED_COOLDOWN.get(a.shape[-1], 0)
        if left <= 0:
            return batched_solve_mixed(a, b, bad_flag=bad_flag)
        _MIXED_COOLDOWN[a.shape[-1]] = left - 1
        MIXED_STATS["cooldown_solves"] += 1
    return batched_solve_native(a, b, bad_flag=bad_flag)


def batched_solve_native(a, b, bad_flag=None, piv_out=None):
    """Batched cuBLAS LU solve Ax = b without per-call GPU->CPU info sync.

    When bad_flag is a 1-element int32 CuPy array, any nonzero getrf dinfo
    sets bad_flag[0] = 1 asynchronously; callers must call check_bad_flag once
    after a batch of solves. When bad_flag is None, dinfo is checked immediately.
    """
    import cupy as cp
    from cupy.cuda import cublas, device
    from cupy.cublas import get_batched_gesv_limit

    if a.ndim <= 2 or a.shape[-1] > get_batched_gesv_limit():
        from cupyx import errstate
        with errstate(linalg="raise"):
            out = cp.linalg.solve(a, b)
        if piv_out is not None:
            piv_out.fill(1.0)
        return out

    dtype = cp.result_type(a, b)
    if dtype.kind not in "fc":
        dtype = cp.result_type(dtype, np.float64)
    prefix = _cublas_dtype_prefix(dtype)
    getrf = getattr(cublas, prefix + "getrfBatched")
    getrs = getattr(cublas, prefix + "getrsBatched")

    bs = int(np.prod(a.shape[:-2]))
    n = int(a.shape[-1])
    nrhs = int(b.shape[-1]) if a.ndim == b.ndim else 1
    b_shape = b.shape
    if b.size == 0 or bs == 0:
        return cp.empty(b_shape, dtype=dtype)

    a_ptr0 = a.data.ptr
    b_ptr0 = b.data.ptr
    a_col = cp.ascontiguousarray(a.reshape(bs, n, n).transpose(0, 2, 1), dtype=dtype)
    b_col = cp.ascontiguousarray(b.reshape(bs, n, nrhs).transpose(0, 2, 1), dtype=dtype)
    if a_col.data.ptr == a_ptr0:
        a_col = a_col.copy()
    if b_col.data.ptr == b_ptr0:
        b_col = b_col.copy()

    _lu_solve_colmajor(a_col, b_col, bs, n, nrhs, bad_flag, getrf, getrs,
                       piv_out=piv_out)
    return b_col.transpose(0, 2, 1).reshape(b_shape)


_TRIDIAG_DIAGONAL_JOIN = r"""
#include <cupy/complex.cuh>
using R = REAL_T;
using Z = complex<R>;

extern "C" __global__ void tridiag_diag_join(
        const Z* __restrict__ packed,
        Z* __restrict__ out,
        int* __restrict__ ok_out,
        int* __restrict__ bad_flag,
        int w, int edges) {
    const int d = w * w;
    const int pairs = (edges + 1) / 2;
    const int p_idx = blockIdx.x;
    const int sample = blockIdx.y;
    const int left = 2 * p_idx;
    const long long diag_total = (long long)(edges + 1) * d;
    const Z* diag_all = packed + (long long)sample * (diag_total + 2LL * edges * w);
    const Z* fwd_all = diag_all + diag_total;
    const Z* rev_all = fwd_all + (long long)edges * w;

    Z* dest = out + ((long long)sample * pairs + p_idx) * 4 * d;
    Z* ll = dest;
    Z* lr = dest + d;
    Z* rl = dest + 2 * d;
    Z* rr = dest + 3 * d;

    if (left + 1 == edges) {
        const Z* dl = diag_all + (long long)left * d;
        const Z* dr = diag_all + (long long)edges * d;
        const Z* f = fwd_all + (long long)left * w;
        const Z* rv = rev_all + (long long)left * w;
        for (int idx = threadIdx.x; idx < d; idx += blockDim.x) {
            int r = idx / w, c = idx % w;
            ll[idx] = dl[idx];
            rr[idx] = dr[idx];
            lr[idx] = (r == c) ? f[r] : Z(R(0), R(0));
            rl[idx] = (r == c) ? rv[r] : Z(R(0), R(0));
        }
        if (threadIdx.x == 0) ok_out[(long long)sample * pairs + p_idx] = 1;
        return;
    }

    extern __shared__ Z shmem[];
    Z* inv_piv = shmem;
    Z* cp_u = shmem + w;
    Z* low = shmem + 2 * w;
    Z* f_l = shmem + 3 * w;
    Z* r_r = shmem + 4 * w;
    Z* rhs_l = shmem + 5 * w;
    Z* rhs_r = shmem + 6 * w;
    __shared__ int ok;

    const int mid = left + 1;
    const Z* dm = diag_all + (long long)mid * d;
    const Z* fl = fwd_all + (long long)left * w;
    const Z* rl_h = rev_all + (long long)left * w;
    const Z* fr = fwd_all + (long long)mid * w;
    const Z* rr_h = rev_all + (long long)mid * w;

    for (int i = threadIdx.x; i < w; i += blockDim.x) {
        f_l[i] = fl[i];
        r_r[i] = rr_h[i];
        rhs_l[i] = rl_h[i];
        rhs_r[i] = fr[i];
    }
    if (threadIdx.x == 0) {
        R scale = R(0);
        for (int i = 0; i < w; ++i) {
            scale = fmax(scale, abs(dm[i * w + i]));
            if (i + 1 < w) {
                scale = fmax(scale, abs(dm[i * w + (i + 1)]));
                Z lv = dm[(i + 1) * w + i];
                low[i] = lv;
                scale = fmax(scale, abs(lv));
            }
        }
        bool good = isfinite(scale) && scale > R(0);
        if (good) {
            Z cur = dm[0];
            for (int i = 0; i < w; ++i) {
                R mag = abs(cur);
                if (!isfinite(mag) || mag <= R(1e-4) * scale) { good = false; break; }
                Z ip = Z(R(1), R(0)) / cur;
                inv_piv[i] = ip;
                if (i + 1 < w) {
                    Z cu = ip * dm[i * w + (i + 1)];
                    R cm = abs(cu);
                    if (!isfinite(cm) || cm > R(1e4)) { good = false; break; }
                    cp_u[i] = cu;
                    Z nv = dm[(i + 1) * w + (i + 1)] - low[i] * cu;
                    R nm = abs(nv);
                    if (!isfinite(nm) || nm > R(1e4) * scale) { good = false; break; }
                    cur = nv;
                }
            }
        }
        ok = good ? 1 : 0;
        ok_out[(long long)sample * pairs + p_idx] = ok;
        if (!ok) *bad_flag = 1;
    }
    __syncthreads();
    if (!ok) return;

    const Z* dl = diag_all + (long long)left * d;
    const bool has_rr = (left + 2 >= edges);
    const Z* dr = diag_all + (long long)edges * d;

    for (int col_idx = threadIdx.x; col_idx < 2 * w; col_idx += blockDim.x) {
        int side = (col_idx >= w);
        int col = side ? (col_idx - w) : col_idx;
        Z* x_buf = side ? lr : ll;
        Z* y_buf = side ? rr : rl;
        Z v = inv_piv[col] * (side ? rhs_r[col] : rhs_l[col]);
        for (int r = 0; r < col; ++r) {
            x_buf[r * w + col] = side ? Z(R(0), R(0)) : dl[r * w + col];
            y_buf[r * w + col] = (side && has_rr) ? dr[r * w + col] : Z(R(0), R(0));
        }
        x_buf[col * w + col] = v;
        for (int i = col + 1; i < w; ++i) {
            v = -inv_piv[i] * low[i - 1] * v;
            x_buf[i * w + col] = v;
        }
        int last = w - 1;
        Z xval = v;
        {
            Z add_l = (!side) ? dl[last * w + col] : Z(R(0), R(0));
            Z add_r = (side && has_rr) ? dr[last * w + col] : Z(R(0), R(0));
            x_buf[last * w + col] = add_l - f_l[last] * xval;
            y_buf[last * w + col] = add_r - r_r[last] * xval;
        }
        for (int i = w - 2; i >= 0; --i) {
            Z t = (i >= col ? x_buf[i * w + col] : Z(R(0), R(0))) - cp_u[i] * xval;
            xval = t;
            Z add_l = (!side) ? dl[i * w + col] : Z(R(0), R(0));
            Z add_r = (side && has_rr) ? dr[i * w + col] : Z(R(0), R(0));
            x_buf[i * w + col] = add_l - f_l[i] * xval;
            y_buf[i * w + col] = add_r - r_r[i] * xval;
        }
    }
}
"""


@lru_cache(maxsize=2)
def _tridiag_diagonal_kernel(is_float=False):
    import cupy as cp
    real_t = "float" if is_float else "double"
    return cp.RawKernel(_TRIDIAG_DIAGONAL_JOIN, "tridiag_diag_join",
                        options=(f"-DREAL_T={real_t}",))


def diagonal_join(packed, n, w, *, tridiag=False, bad_flag=None, graph_blas=None,
                  retry=None):
    """First elimination for a packed batch of diagonal inter-slice bonds."""
    import cupy as cp
    is_float = (packed.dtype == cp.complex64)
    dtype = cp.complex64 if is_float else cp.complex128
    itemsize = 8 if is_float else 16
    packed = cp.ascontiguousarray(packed, dtype=dtype)
    batch = len(packed)
    length = (n + 1) * w * w
    pairs = (n + 1) // 2
    if tridiag and n >= 2 and batch > 0:
        out = cp.empty((batch, pairs, 4, w, w), dtype=dtype)
        ok = cp.empty((batch, pairs), dtype=np.int32)
        # During capture, report any failed pivot after the entire launch.
        local_bad = bad_flag if graph_blas is not None else cp.zeros((1,), dtype=np.int32)
        threads = 64 if 2 * w <= 64 else (128 if 2 * w <= 128 else 256)
        shmem = 7 * w * itemsize
        _tridiag_diagonal_kernel(is_float)(
            (pairs, batch), (threads,),
            (packed, out, ok, local_bad, np.int32(w), np.int32(n)),
            shared_mem=shmem)
        if graph_blas is not None or int(local_bad[0]) == 0:
            return out
        # Dense pivoted fallback only for ill-conditioned (sample, pair) entries.
        bad_s, bad_p = np.nonzero(cp.asnumpy(ok == 0))
        diagonal = packed[:, :length].reshape(batch, n + 1, w, w)
        forward, reverse = cp.split(packed[:, length:].reshape(batch, 2 * n, w), 2, axis=1)
        bs_g = cp.asarray(bad_s)
        bp_g = cp.asarray(bad_p)
        left_g = 2 * bp_g
        pivot = diagonal[bs_g, left_g + 1]
        rhs = cp.zeros((len(bad_s), w, 2 * w), dtype=dtype)
        idx = cp.arange(w)
        rhs[:, idx, idx] = reverse[bs_g, left_g]
        rhs[:, idx, idx + w] = forward[bs_g, left_g + 1]
        # Thomas elimination can reject an invertible tridiagonal block.
        # Check its pivoted LU before marking the parent sample unsafe.
        if retry is None:
            solved = batched_solve(pivot, rhs, bad_flag=bad_flag)
        else:
            failed = cp.zeros(len(bad_s), dtype=cp.int32)
            solved = batched_solve(pivot, rhs, bad_flag=(failed, 1))
            cp.maximum.at(retry, bs_g, failed)
        x, y = solved[:, :, :w], solved[:, :, w:]
        lf = forward[bs_g, left_g][:, :, None]
        rr_h = reverse[bs_g, left_g + 1][:, :, None]
        dl = diagonal[bs_g, left_g]
        has_rr = (2 * bad_p + 2 >= n)
        dr = cp.where(cp.asarray(has_rr)[:, None, None], diagonal[bs_g, n], 0)
        out[bs_g, bp_g, 0] = dl - lf * x
        out[bs_g, bp_g, 1] = -lf * y
        out[bs_g, bp_g, 2] = -rr_h * x
        out[bs_g, bp_g, 3] = dr - rr_h * y
        return out
    diagonal = packed[:, :length].reshape(batch, n + 1, w, w)
    forward, reverse = cp.split(packed[:, length:].reshape(batch, 2 * n, w), 2, axis=1)
    pivot = diagonal[:, 1:n:2]
    rhs = cp.zeros((batch, n // 2, w, 2 * w), dtype=dtype)
    i = cp.arange(w)
    rhs[:, :, i, i] = reverse[:, :n - 1:2]
    rhs[:, :, i, i + w] = forward[:, 1:n:2]
    solve = batched_solve if graph_blas is None else graph_blas.solve_blocks
    flag = bad_flag if retry is None else (retry, n // 2)
    solved = cp.ascontiguousarray(solve(pivot, rhs, bad_flag=flag))
    out = cp.empty((batch, pairs, 4, w, w), dtype=dtype)
    count = out.size // 4
    _diagonal_kernel(is_float)(((count + 255) // 256,), (256,),
                               (packed, solved, out, np.int32(w), np.int32(n), np.int64(count)))
    return out


_SCHUR_PAIR_SRC = r"""
#include <cupy/complex.cuh>
using R = REAL_T;
using Z = complex<R>;
constexpr R ZERO = R(0), HALF = R(0.5), ONE = R(1);
// Pivot gate: relative to the largest |entry| of the two summed diagonals.
constexpr double REL_TOL = (sizeof(R) == 4) ? 1e-5 : 1e-12;
constexpr int W = BLOCK_W;
constexpr int D = W * W;
constexpr int PSTR = W + 1;
constexpr int NTHR = BLOCK_THREADS;

__device__ __forceinline__ R blk_max(R val, R* red) {
    if (NTHR == 32) {
        for (int off = 16; off > 0; off >>= 1)
            val = fmax(val, __shfl_xor_sync(0xffffffffu, val, off));
        return val;
    }
    red[threadIdx.x] = val;
    __syncthreads();
    for (int off = NTHR / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) red[threadIdx.x] = fmax(red[threadIdx.x], red[threadIdx.x + off]);
        __syncthreads();
    }
    return red[0];
}

__device__ __forceinline__ void blk_sync() {
    if (NTHR == 32) __syncwarp();
    else __syncthreads();
}

extern "C" __global__ void schur_pair(
        const Z* __restrict__ edges,
        Z* __restrict__ out,
        int* __restrict__ ok_out,
        int* __restrict__ bad_flag,
        int n_edges,
        int herm, int per_sample) {
    const int pairs = (n_edges + 1) / 2;
    const int p_idx = blockIdx.x;
    const int sample = blockIdx.y;
    const int left = 2 * p_idx;
    const Z* a = edges + ((long long)sample * n_edges + left) * 4 * D;
    Z* c = out + ((long long)sample * pairs + p_idx) * 4 * D;
    const int tid = threadIdx.x;

    if (left + 1 == n_edges) {
        for (int j = tid; j < 4 * D; j += NTHR) c[j] = a[j];
        if (tid == 0) ok_out[(long long)sample * pairs + p_idx] = 1;
        return;
    }
    const Z* b = a + 4 * D;

    extern __shared__ R smem_r[];
    R* piv_r = smem_r;
    R* piv_i = piv_r + W * PSTR;
    R* rhs_r = piv_i + W * PSTR;
    R* rhs_i = rhs_r + W * 2 * W;
    __shared__ R red[NTHR];
    __shared__ int p_row;
    __shared__ int ok;

    R loc_sc = ZERO;
    for (int idx = tid; idx < D; idx += NTHR) {
        int r = idx / W, col = idx % W;
        Z ar = a[3 * D + idx], bl = b[idx];
        Z v = ar + bl;
        piv_r[r * PSTR + col] = v.real();
        piv_i[r * PSTR + col] = v.imag();
        Z rl = a[2 * D + idx], lr = b[D + idx];
        rhs_r[r * 2 * W + col] = rl.real();
        rhs_i[r * 2 * W + col] = rl.imag();
        rhs_r[r * 2 * W + W + col] = lr.real();
        rhs_i[r * 2 * W + W + col] = lr.imag();
        loc_sc = fmax(loc_sc, fmax(fmax(fabs(ar.real()), fabs(ar.imag())),
                                   fmax(fabs(bl.real()), fabs(bl.imag()))));
    }
    // In diagnostic mode no later stage replaces a rejected pair.
#if RAW_VALUES
    const R invalid = (sizeof(R) == 4) ? R(nanf("")) : R(nan(""));
#else
    const R invalid = ZERO;
#endif
    R max_scale = blk_max(loc_sc, red);
    if (!isfinite(max_scale) || max_scale == ZERO) {
        if (tid == 0) {
            ok_out[(long long)sample * pairs + p_idx] = 0;
            atomicExch(bad_flag + per_sample*sample, 1);
        }
        for (int j = tid; j < 4*D; j += NTHR) c[j] = Z(invalid, invalid);
        return;
    }
    // A solve can complete successfully and still lose accuracy when
    // subsequent Schur corrections nearly cancel. Use a stronger relative
    // gate for callers able to switch orders for individual devices.
    const R tolv = (per_sample && sizeof(R) == 8 ? R(1.e-7) : R(REL_TOL)) * max_scale;
    const R tol2 = tolv * tolv;
    blk_sync();

    if (herm) {
        for (int idx = tid; idx < D; idx += NTHR) {
            int r = idx / W, col = idx % W;
            if (r < col) {
                R vr = HALF * (piv_r[r * PSTR + col] + piv_r[col * PSTR + r]);
                R vi = HALF * (piv_i[r * PSTR + col] - piv_i[col * PSTR + r]);
                piv_r[r * PSTR + col] = vr; piv_i[r * PSTR + col] = vi;
                piv_r[col * PSTR + r] = vr; piv_i[col * PSTR + r] = -vi;
            } else if (r == col) {
                piv_i[r * PSTR + col] = ZERO;
            }
        }
        blk_sync();
    }

    for (int k = 0; k < W; ++k) {
        int pr;
        if (NTHR == 32) {
            R my_v = -ONE;
            int my_r = k;
            int r_cand = k + tid;
            if (r_cand < W) {
                R rr = piv_r[r_cand * PSTR + k], ii = piv_i[r_cand * PSTR + k];
                my_v = rr * rr + ii * ii;
                my_r = r_cand;
            }
#if RAW_VALUES
            // All lanes must agree when an earlier pair produced NaNs.
            if (__any_sync(0xffffffffu, !isfinite(my_v))) my_v = ZERO;
#endif
            for (int off = 16; off > 0; off >>= 1) {
                R ov = __shfl_xor_sync(0xffffffffu, my_v, off);
                int orow = __shfl_xor_sync(0xffffffffu, my_r, off);
                if (ov > my_v || (ov == my_v && orow < my_r)) { my_v = ov; my_r = orow; }
            }
#if RAW_VALUES
            if (isfinite(my_v) && my_v > ZERO && my_v <= tol2) {
                if (tid == 0) atomicExch(bad_flag + per_sample*sample, 1);
            } else
#endif
            if (!isfinite(my_v) || my_v <= tol2) {
                if (tid == 0) {
                    ok_out[(long long)sample * pairs + p_idx] = 0;
                    atomicExch(bad_flag + per_sample*sample, 1);
                }
                for (int j = tid; j < 4*D; j += NTHR) c[j] = Z(invalid, invalid);
                return;
            }
            pr = my_r;
        } else {
            if (tid == 0) {
                int best = k;
                R best_v = piv_r[k * PSTR + k] * piv_r[k * PSTR + k]
                         + piv_i[k * PSTR + k] * piv_i[k * PSTR + k];
                for (int r = k + 1; r < W; ++r) {
                    R rr = piv_r[r * PSTR + k], ii = piv_i[r * PSTR + k];
                    R v = rr * rr + ii * ii;
                    if (v > best_v) { best_v = v; best = r; }
                }
                ok = (isfinite(best_v) && best_v > tol2) ? 1 : 0;
#if RAW_VALUES
                if (!ok && isfinite(best_v) && best_v > ZERO) {
                    atomicExch(bad_flag + per_sample*sample, 1);
                    ok = 1;
                }
#endif
                p_row = best;
            }
            __syncthreads();
            if (!ok) {
                if (tid == 0) {
                    ok_out[(long long)sample * pairs + p_idx] = 0;
                    atomicExch(bad_flag + per_sample*sample, 1);
                }
                for (int j = tid; j < 4*D; j += NTHR) c[j] = Z(invalid, invalid);
                return;
            }
            pr = p_row;
        }
        if (pr != k) {
            for (int col = tid + k; col < W; col += NTHR) {
                R tr = piv_r[k * PSTR + col]; piv_r[k * PSTR + col] = piv_r[pr * PSTR + col]; piv_r[pr * PSTR + col] = tr;
                R ti = piv_i[k * PSTR + col]; piv_i[k * PSTR + col] = piv_i[pr * PSTR + col]; piv_i[pr * PSTR + col] = ti;
            }
            for (int col = tid; col < 2 * W; col += NTHR) {
                R tr = rhs_r[k * 2 * W + col]; rhs_r[k * 2 * W + col] = rhs_r[pr * 2 * W + col]; rhs_r[pr * 2 * W + col] = tr;
                R ti = rhs_i[k * 2 * W + col]; rhs_i[k * 2 * W + col] = rhs_i[pr * 2 * W + col]; rhs_i[pr * 2 * W + col] = ti;
            }
            blk_sync();
        }
        R dr = piv_r[k * PSTR + k], di = piv_i[k * PSTR + k];
        R inv_n = ONE / (dr * dr + di * di);
        R ir = dr * inv_n, ii = -di * inv_n;
        for (int col = tid + k + 1; col < W; col += NTHR) {
            R xr = piv_r[k * PSTR + col], xi = piv_i[k * PSTR + col];
            piv_r[k * PSTR + col] = fma(ir, xr, -ii * xi);
            piv_i[k * PSTR + col] = fma(ir, xi,  ii * xr);
        }
        for (int col = tid; col < 2 * W; col += NTHR) {
            R xr = rhs_r[k * 2 * W + col], xi = rhs_i[k * 2 * W + col];
            rhs_r[k * 2 * W + col] = fma(ir, xr, -ii * xi);
            rhs_i[k * 2 * W + col] = fma(ir, xi,  ii * xr);
        }
        blk_sync();
        const int nr = W - k - 1;
#if SPLIT_UPDATE
        // Constant strides avoid a division by the changing pivot tail length.
        for (int idx=tid; idx<nr*2*W; idx+=NTHR) {
            int r=k+1+idx/(2*W), col=idx%(2*W);
            R fr=piv_r[r*PSTR+k], fi=piv_i[r*PSTR+k];
            R kr=rhs_r[k*2*W+col], ki=rhs_i[k*2*W+col];
            rhs_r[r*2*W+col]-=fma(fr,kr,-fi*ki);
            rhs_i[r*2*W+col]-=fma(fr,ki, fi*kr);
        }
        for (int idx=tid; idx<nr*W; idx+=NTHR) {
            int r=k+1+idx/W, col=idx%W;
            if (col>k) {
                R fr=piv_r[r*PSTR+k], fi=piv_i[r*PSTR+k];
                R kr=piv_r[k*PSTR+col], ki=piv_i[k*PSTR+col];
                piv_r[r*PSTR+col]-=fma(fr,kr,-fi*ki);
                piv_i[r*PSTR+col]-=fma(fr,ki, fi*kr);
            }
        }
#else
        const int n_tot = nr + 2 * W;
        for (int idx = tid; idx < nr * n_tot; idx += NTHR) {
            int r = k + 1 + idx / n_tot;
            int jc = idx % n_tot;
            R fr = piv_r[r * PSTR + k], fi = piv_i[r * PSTR + k];
            if (jc < nr) {
                int col = k + 1 + jc;
                R kr = piv_r[k * PSTR + col], ki = piv_i[k * PSTR + col];
                piv_r[r * PSTR + col] -= fma(fr, kr, -fi * ki);
                piv_i[r * PSTR + col] -= fma(fr, ki,  fi * kr);
            } else {
                int col = jc - nr;
                R kr = rhs_r[k * 2 * W + col], ki = rhs_i[k * 2 * W + col];
                rhs_r[r * 2 * W + col] -= fma(fr, kr, -fi * ki);
                rhs_i[r * 2 * W + col] -= fma(fr, ki,  fi * kr);
            }
        }
#endif
        blk_sync();
    }
    for (int k = W - 1; k >= 1; --k) {
        for (int idx = tid; idx < k * 2 * W; idx += NTHR) {
            int r = idx / (2 * W), col = idx % (2 * W);
            R fr = piv_r[r * PSTR + k], fi = piv_i[r * PSTR + k];
            R kr = rhs_r[k * 2 * W + col], ki = rhs_i[k * 2 * W + col];
            rhs_r[r * 2 * W + col] -= fma(fr, kr, -fi * ki);
            rhs_i[r * 2 * W + col] -= fma(fr, ki,  fi * kr);
        }
        blk_sync();
    }
    if (tid == 0) ok_out[(long long)sample * pairs + p_idx] = 1;

    R* rhs_s = piv_r;
    for (int idx = tid; idx < W * 2 * W; idx += NTHR)
        rhs_s[idx] = rhs_r[idx] + rhs_i[idx];
    blk_sync();

    for (int idx = tid; idx < D; idx += NTHR) {
        int r = idx / W, j = idx % W;
        const Z* a1_row = a + D + r * W;
        const Z* b2_row = b + 2 * D + r * W;
        R ll1 = ZERO, ll2 = ZERO, ll3 = ZERO, ll4 = ZERO;
        R lr1 = ZERO, lr2 = ZERO, lr3 = ZERO, lr4 = ZERO;
        R rr1 = ZERO, rr2 = ZERO, rr3 = ZERO, rr4 = ZERO;
        R rl1 = ZERO, rl2 = ZERO, rl3 = ZERO, rl4 = ZERO;
        // FP64 uses the 3M (Gauss) complex product. In FP32 its cancellation
        // costs accuracy, so FP32 accumulates the four real products instead.
        constexpr bool M4 = (sizeof(R) == 4);
        for (int k = 0; k < W; ++k) {
            Z al = a1_row[k];
            R alr = al.real(), ali = al.imag(), als = alr + ali;
            Z brv = b2_row[k];
            R brr = brv.real(), bri = brv.imag(), brs = brr + bri;
            int kx = k * 2 * W + j;
            int ky = kx + W;
            R xr = rhs_r[kx], xi = rhs_i[kx], xs = rhs_s[kx];
            R yr = rhs_r[ky], yi = rhs_i[ky], ys = rhs_s[ky];
            ll1 = fma(alr, xr, ll1); ll2 = fma(ali, xi, ll2);
            lr1 = fma(alr, yr, lr1); lr2 = fma(ali, yi, lr2);
            rr1 = fma(brr, yr, rr1); rr2 = fma(bri, yi, rr2);
            if (M4) {
                ll3 = fma(alr, xi, ll3); ll4 = fma(ali, xr, ll4);
                lr3 = fma(alr, yi, lr3); lr4 = fma(ali, yr, lr4);
                rr3 = fma(brr, yi, rr3); rr4 = fma(bri, yr, rr4);
            } else {
                ll3 = fma(als, xs, ll3); lr3 = fma(als, ys, lr3); rr3 = fma(brs, ys, rr3);
            }
            if (!herm) {
                rl1 = fma(brr, xr, rl1); rl2 = fma(bri, xi, rl2);
                if (M4) { rl3 = fma(brr, xi, rl3); rl4 = fma(bri, xr, rl4); }
                else rl3 = fma(brs, xs, rl3);
            }
        }
        const R ill = M4 ? (ll3 + ll4) : (ll3 - ll1 - ll2);
        const R ilr = M4 ? (lr3 + lr4) : (lr3 - lr1 - lr2);
        const R irr = M4 ? (rr3 + rr4) : (rr3 - rr1 - rr2);
        const R irl = M4 ? (rl3 + rl4) : (rl3 - rl1 - rl2);
        Z a0 = a[idx], b3 = b[3 * D + idx];
        c[idx] = Z(a0.real() - (ll1 - ll2), a0.imag() - ill);
        c[D + idx] = Z(-(lr1 - lr2), -ilr);
        c[3 * D + idx] = Z(b3.real() - (rr1 - rr2), b3.imag() - irr);
        if (!herm) c[2 * D + idx] = Z(-(rl1 - rl2), -irl);
    }
    if (herm) {
        blk_sync();
        for (int idx = tid; idx < D; idx += NTHR) {
            int r = idx / W, j = idx % W;
            c[2 * D + idx] = conj(c[D + j * W + r]);
            if (r < j) {
                int t = j * W + r;
                Z v0 = HALF * (c[idx] + conj(c[t]));
                Z v3 = HALF * (c[3 * D + idx] + conj(c[3 * D + t]));
                c[idx] = v0; c[t] = conj(v0);
                c[3 * D + idx] = v3; c[3 * D + t] = conj(v3);
            } else if (r == j) {
                c[idx] = Z(c[idx].real(), ZERO);
                c[3 * D + idx] = Z(c[3 * D + idx].real(), ZERO);
            }
        }
    }
}
"""


@lru_cache(maxsize=64)
def _schur_pair_kernel(w, threads, is_float=False, raw=False, split=False):
    import cupy as cp
    real_t = "float" if is_float else "double"
    kern = cp.RawKernel(_SCHUR_PAIR_SRC, "schur_pair",
                        options=(f"-DBLOCK_W={w}", f"-DBLOCK_THREADS={threads}",
                                 f"-DSPLIT_UPDATE={int(split)}",
                                 f"-DREAL_T={real_t}", f"-DRAW_VALUES={int(raw)}"))
    shmem = (6 * w * w + 2 * w) * (4 if is_float else 8)
    if shmem > 49152:
        kern.max_dynamic_shared_size_bytes = shmem
    return kern, shmem


SCHUR_PAIR_FP32_MAX_W = 44  # fused complex64 pair kernel beats cuBLAS up to here (A6000)


def schur_pair_max_width(is_float):
    """Largest width whose fused-pair workspace fits in opt-in shared memory."""
    import cupy as cp
    optin = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["sharedMemPerBlockOptin"]
    itemsize = 4 if is_float else 8
    w = 1
    while (6 * (w + 1) ** 2 + 2 * (w + 1)) * itemsize + itemsize * 256 + 64 <= optin:
        w += 1
    return w


def schur_pair_fp64(edges, *, hermitian=False, bad_flag=None):
    """Fused shared-memory FP64 Schur pair reduction for (batch, n>=2, 4, w, w), 5 <= w <= 32."""
    import cupy as cp
    return schur_pair(cp.ascontiguousarray(edges, dtype=cp.complex128),
                      hermitian=hermitian, bad_flag=bad_flag)


def schur_pair(edges, *, hermitian=False, bad_flag=None, threads=None, defer=False, retry=None):
    """Fused shared-memory Schur pair reduction (complex128 or complex64 edges).

    Edges have shape (batch, n>=2, 4, w, w). Pairs flagged by the conservative
    pivot gate are recomputed with the exact cuBLAS path in the same dtype.
    With defer=True the caller checks bad_flag and retries the whole batch.
    """
    import cupy as cp
    is_float = (edges.dtype == cp.complex64)
    dtype = cp.complex64 if is_float else cp.complex128
    edges = cp.ascontiguousarray(edges, dtype=dtype)
    batch, n_edges, _, w, _ = edges.shape
    pairs = (n_edges + 1) // 2
    out = cp.empty((batch, pairs, 4, w, w), dtype=dtype)
    if batch == 0 or n_edges <= 1:
        return edges
    ok = cp.empty((batch, pairs), dtype=np.int32)
    if retry is not None:
        # Per-sample flags survive every level, including diagnostic calls
        # that continue eliminating after a small but nonzero pivot.
        bad_flag, defer = retry, True
    if defer and bad_flag is None:
        raise ValueError("Deferred pivot checks require a device flag")
    local_bad = bad_flag if defer else cp.zeros((1,), dtype=np.int32)
    if threads is None:
        if is_float:  # tuned on RTX A6000 (us/pair vs cuBLAS-staged path, w = 8..44)
            threads = 64 if w <= 8 else (128 if w <= 16 else (256 if w <= 32 else 384))
        else:
            threads = 32 if w <= 16 else 64
    raw = retry is not None and not routing.retry_enabled()
    split = (not is_float and w in (16, 20) and not mixed_active()
             and routing.enabled() and os.environ.get("KWANTGPU_MERGE") == "split")
    if split:
        threads = 64 if w == 16 else 128
        kern, shmem = _schur_pair_kernel(w, threads, is_float, raw, split=True)
    else:
        kern, shmem = _schur_pair_kernel(w, threads, is_float, raw)
    kern((pairs, batch), (threads,),
         (edges, out, ok, local_bad, np.int32(n_edges), np.int32(1 if hermitian else 0),
          np.int32(retry is not None)), shared_mem=shmem)
    if defer or int(local_bad[0]) == 0:
        return out
    # Exact cuBLAS fallback only for pairs flagged by the conservative pivot gate.
    bad_s, bad_p = np.nonzero(cp.asnumpy(ok == 0))
    bs_g = cp.asarray(bad_s)
    bp_g = cp.asarray(bad_p)
    e0 = 2 * bp_g
    a_all = edges[bs_g, e0]
    b_all = edges[bs_g, e0 + 1]
    pivot = a_all[:, 3] + b_all[:, 0]
    if hermitian:
        pivot = 0.5 * (pivot + pivot.swapaxes(-1, -2).conj())
    both = cp.concatenate((a_all[:, 2], b_all[:, 1]), axis=-1)
    solved = batched_solve(pivot, both, bad_flag=bad_flag)
    if hermitian:
        a1_sol = a_all[:, 1] @ solved
        d0 = a_all[:, 0] - a1_sol[..., :w]
        lr = -a1_sol[..., w:]
        d3 = b_all[:, 3] - b_all[:, 2] @ solved[..., w:]
        out[bs_g, bp_g, 0] = 0.5 * (d0 + d0.swapaxes(-1, -2).conj())
        out[bs_g, bp_g, 1] = lr
        out[bs_g, bp_g, 2] = lr.swapaxes(-1, -2).conj()
        out[bs_g, bp_g, 3] = 0.5 * (d3 + d3.swapaxes(-1, -2).conj())
    else:
        product = cp.concatenate((a_all[:, 1], b_all[:, 2]), axis=-2) @ solved
        out[bs_g, bp_g, 0] = a_all[:, 0] - product[..., :w, :w]
        out[bs_g, bp_g, 1] = -product[..., :w, w:]
        out[bs_g, bp_g, 2] = -product[..., w:, :w]
        out[bs_g, bp_g, 3] = b_all[:, 3] - product[..., w:, w:]
    return out


# Copy-free pair reduction for widths beyond the fused kernel. A single prep
# kernel gathers the strided pivot and right-hand sides straight into the
# column-major layout cuBLAS factors in place. The Schur products read the
# edge blocks where they are and one combine kernel writes the next level, so
# no concatenate / transpose / slice temporaries are materialized.
_PAIR_FAST_SRC = r"""
#include <cupy/complex.cuh>
using R = REAL_T;
using Z = complex<R>;

extern "C" __global__ void pair_prep(
        const Z* __restrict__ edges, Z* __restrict__ piv, Z* __restrict__ both,
        int w, int ne, int n, long long total, int herm) {
    const long long D = (long long)w * w;
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    long long f = t / D;
    int u = (int)(t - f * D);              // column-major position: col * w + row
    int c = u / w, r = u - c * w;
    long long b = f / n;
    int j = (int)(f - b * n);
    const Z* a = edges + ((b * ne + 2 * j) * 4) * D;
    const Z* bb = a + 4 * D;
    int rc = r * w + c;
    Z v = a[3 * D + rc] + bb[rc];
    if (herm) {
        int cr = c * w + r;
        Z v2 = a[3 * D + cr] + bb[cr];
        v = R(0.5) * (v + conj(v2));
    }
    piv[f * D + u] = v;
    both[f * 2 * D + u] = a[2 * D + rc];
    both[f * 2 * D + D + u] = bb[D + rc];
}

// P: (N, 2w, 2w) row-major = [a1; b2] @ [x | y]. Writes (B, n + odd, 4, w, w).
extern "C" __global__ void pair_combine(
        const Z* __restrict__ edges, const Z* __restrict__ P, Z* __restrict__ out,
        int w, int ne, int n, int odd, long long total, long long total_copy) {
    const long long D = (long long)w * w;
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const int np_out = n + odd;
    if (t < total) {
        long long f = t / (4 * D);
        long long rem = t - f * 4 * D;
        int blk = (int)(rem / D);
        int rc = (int)(rem - (long long)blk * D);
        int r = rc / w, c = rc - r * w;
        long long b = f / n;
        int j = (int)(f - b * n);
        const Z* a = edges + ((b * ne + 2 * j) * 4) * D;
        const Z* bb = a + 4 * D;
        const Z* p = P + f * 4 * D;
        long long ld = 2LL * w;
        Z v;
        if (blk == 0)      v = a[rc] - p[r * ld + c];
        else if (blk == 1) v = -p[r * ld + w + c];
        else if (blk == 2) v = -p[(w + r) * ld + c];
        else               v = bb[3 * D + rc] - p[(w + r) * ld + w + c];
        out[((b * np_out + j) * 4 + blk) * D + rc] = v;
    } else if (t < total + total_copy) {
        long long s = t - total;
        long long b = s / (4 * D);
        long long rem = s - b * 4 * D;
        out[((b * np_out + n) * 4) * D + rem] = edges[((b * ne + ne - 1) * 4) * D + rem];
    }
}

// Hermitian variant: G1 (N, w, 2w) = a1 @ [x | y], G2 (N, w, w) = b2 @ y.
extern "C" __global__ void pair_combine_herm(
        const Z* __restrict__ edges, const Z* __restrict__ G1, const Z* __restrict__ G2,
        Z* __restrict__ out, int w, int ne, int n, int odd, long long total,
        long long total_copy) {
    const long long D = (long long)w * w;
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const int np_out = n + odd;
    if (t < total) {
        long long f = t / (4 * D);
        long long rem = t - f * 4 * D;
        int blk = (int)(rem / D);
        int rc = (int)(rem - (long long)blk * D);
        int r = rc / w, c = rc - r * w;
        long long b = f / n;
        int j = (int)(f - b * n);
        const Z* a = edges + ((b * ne + 2 * j) * 4) * D;
        const Z* bb = a + 4 * D;
        const Z* g1 = G1 + f * 2 * D;
        const Z* g2 = G2 + f * D;
        long long ld = 2LL * w;
        const int cr = c * w + r;
        Z v;
        if (blk == 0) {
            Z d0 = a[rc] - g1[r * ld + c];
            Z d0t = a[cr] - g1[c * ld + r];
            v = R(0.5) * (d0 + conj(d0t));
        } else if (blk == 1) {
            v = -g1[r * ld + w + c];
        } else if (blk == 2) {
            v = -conj(g1[c * ld + w + r]);
        } else {
            Z d3 = bb[3 * D + rc] - g2[rc];
            Z d3t = bb[3 * D + cr] - g2[cr];
            v = R(0.5) * (d3 + conj(d3t));
        }
        out[((b * np_out + j) * 4 + blk) * D + rc] = v;
    } else if (t < total + total_copy) {
        long long s = t - total;
        long long b = s / (4 * D);
        long long rem = s - b * 4 * D;
        out[((b * np_out + n) * 4) * D + rem] = edges[((b * ne + ne - 1) * 4) * D + rem];
    }
}
"""


@lru_cache(maxsize=2)
def _pair_fast_kernels(is_float):
    import cupy as cp
    real_t = "float" if is_float else "double"
    mod = cp.RawModule(code=_PAIR_FAST_SRC, options=(f"-DREAL_T={real_t}",))
    return (mod.get_function("pair_prep"), mod.get_function("pair_combine"),
            mod.get_function("pair_combine_herm"))


def _gemm_fn(is_float, batched):
    from cupy.cuda import cublas
    prefix = "c" if is_float else "z"
    return getattr(cublas, prefix + ("gemmBatched" if batched else "gemmStridedBatched"))


def schur_pair_cm(edges, *, hermitian=False, bad_flag=None):
    """Copy-free cuBLAS Schur pair reduction of (batch, n>=2, 4, w, w) edges.

    Same math as the generic `_reduce` level (pivot LU, one multi-RHS solve,
    four Schur products) but with all staging copies fused into two kernels.
    """
    import cupy as cp
    from cupy.cuda import cublas, device

    is_float = (edges.dtype == cp.complex64)
    dtype = cp.complex64 if is_float else cp.complex128
    itemsize = 8 if is_float else 16
    edges = cp.ascontiguousarray(edges, dtype=dtype)
    batch, ne, _, w, _ = edges.shape
    n, odd = ne // 2, ne % 2
    N = batch * n
    D = w * w
    out = cp.empty((batch, n + odd, 4, w, w), dtype=dtype)
    if N == 0:
        return edges
    prep, comb, comb_h = _pair_fast_kernels(is_float)
    piv = cp.empty((N, w, w), dtype=dtype)
    both = cp.empty((N, 2 * w, w), dtype=dtype)
    threads = 256
    total = N * D
    prep(((total + threads - 1) // threads,), (threads,),
         (edges, piv, both, np.int32(w), np.int32(ne), np.int32(n), np.int64(total),
          np.int32(1 if hermitian else 0)))
    prefix = "c" if is_float else "z"
    _lu_solve_colmajor(piv, both, N, w, 2 * w, bad_flag,
                       getattr(cublas, prefix + "getrfBatched"),
                       getattr(cublas, prefix + "getrsBatched"))
    handle = device.get_cublas_handle()
    one = np.ones((1,), dtype=dtype)
    zero = np.zeros((1,), dtype=dtype)
    uniform = (odd == 0 or batch == 1)
    base = edges.data.ptr
    # Block (a1 | b2) addresses of every pair, as edges viewed column-major.
    if uniform:
        gemm = _gemm_fn(is_float, False)
        a1_ptr = base + 1 * D * itemsize
        b2_ptr = base + (4 + 2) * D * itemsize
        stride_e = 8 * D
    else:
        gemm = _gemm_fn(is_float, True)
        f = cp.arange(N, dtype=cp.int64)
        bi, ji = f // n, f % n
        edge0 = (bi * ne + 2 * ji) * 4 * D * itemsize + base
        a1_arr = (edge0 + 1 * D * itemsize).astype(cp.uintp)
        b2_arr = (edge0 + 6 * D * itemsize).astype(cp.uintp)
        s_arr = cp.arange(both.data.ptr, both.data.ptr + 2 * D * itemsize * N,
                          2 * D * itemsize, dtype=cp.uintp)
    if not hermitian:
        P = cp.empty((N, 2 * w, 2 * w), dtype=dtype)
        c_ptr = P.data.ptr
        if uniform:
            for b_ptr, c_off in ((a1_ptr, 0), (b2_ptr, 2 * w * w * itemsize)):
                gemm(handle, cublas.CUBLAS_OP_T, cublas.CUBLAS_OP_N, 2 * w, w, w,
                     one.ctypes.data, both.data.ptr, w, 2 * D,
                     b_ptr, w, stride_e,
                     zero.ctypes.data, c_ptr + c_off, 2 * w, 4 * D, N)
        else:
            c_arr0 = cp.arange(c_ptr, c_ptr + 4 * D * itemsize * N, 4 * D * itemsize,
                               dtype=cp.uintp)
            c_arr1 = c_arr0 + 2 * w * w * itemsize
            for b_arr, c_arr in ((a1_arr, c_arr0), (b2_arr, c_arr1)):
                gemm(handle, cublas.CUBLAS_OP_T, cublas.CUBLAS_OP_N, 2 * w, w, w,
                     one.ctypes.data, s_arr.data.ptr, w, b_arr.data.ptr, w,
                     zero.ctypes.data, c_arr.data.ptr, 2 * w, N)
        total_out = N * 4 * D
        total_copy = batch * 4 * D if odd else 0
        comb(((total_out + total_copy + threads - 1) // threads,), (threads,),
             (edges, P, out, np.int32(w), np.int32(ne), np.int32(n), np.int32(odd),
              np.int64(total_out), np.int64(total_copy)))
        return out
    G1 = cp.empty((N, w, 2 * w), dtype=dtype)
    G2 = cp.empty((N, w, w), dtype=dtype)
    y_ptr = both.data.ptr + D * itemsize
    if uniform:
        gemm(handle, cublas.CUBLAS_OP_T, cublas.CUBLAS_OP_N, 2 * w, w, w,
             one.ctypes.data, both.data.ptr, w, 2 * D, a1_ptr, w, stride_e,
             zero.ctypes.data, G1.data.ptr, 2 * w, 2 * D, N)
        gemm(handle, cublas.CUBLAS_OP_T, cublas.CUBLAS_OP_N, w, w, w,
             one.ctypes.data, y_ptr, w, 2 * D, b2_ptr, w, stride_e,
             zero.ctypes.data, G2.data.ptr, w, D, N)
    else:
        g1_arr = cp.arange(G1.data.ptr, G1.data.ptr + 2 * D * itemsize * N, 2 * D * itemsize,
                           dtype=cp.uintp)
        g2_arr = cp.arange(G2.data.ptr, G2.data.ptr + D * itemsize * N, D * itemsize,
                           dtype=cp.uintp)
        y_arr = s_arr + D * itemsize
        gemm(handle, cublas.CUBLAS_OP_T, cublas.CUBLAS_OP_N, 2 * w, w, w,
             one.ctypes.data, s_arr.data.ptr, w, a1_arr.data.ptr, w,
             zero.ctypes.data, g1_arr.data.ptr, 2 * w, N)
        gemm(handle, cublas.CUBLAS_OP_T, cublas.CUBLAS_OP_N, w, w, w,
             one.ctypes.data, y_arr.data.ptr, w, b2_arr.data.ptr, w,
             zero.ctypes.data, g2_arr.data.ptr, w, N)
    total_out = N * 4 * D
    total_copy = batch * 4 * D if odd else 0
    comb_h(((total_out + total_copy + threads - 1) // threads,), (threads,),
           (edges, G1, G2, out, np.int32(w), np.int32(ne), np.int32(n), np.int32(odd),
            np.int64(total_out), np.int64(total_copy)))
    return out


_ZGEMM_3M_SRC = r"""
#include <cupy/complex.cuh>
using Z = complex<double>;

extern "C" __global__ void split_complex_sum(
        const Z* __restrict__ src, double* __restrict__ re,
        double* __restrict__ im, double* __restrict__ sm, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double r = src[i].real(), g = src[i].imag();
    re[i] = r;
    im[i] = g;
    sm[i] = r + g;
}

extern "C" __global__ void combine_3m(
        const double* __restrict__ p1, const double* __restrict__ p2,
        const double* __restrict__ p3, Z* __restrict__ out, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double a = p1[i], b = p2[i], c = p3[i];
    out[i] = Z(a - b, c - a - b);
}
"""


@lru_cache(maxsize=1)
def _zgemm_3m_kernels():
    import cupy as cp
    mod = cp.RawModule(code=_ZGEMM_3M_SRC)
    return mod.get_function("split_complex_sum"), mod.get_function("combine_3m")


def zgemm_3m(a, b):
    """Exact-FP64 3M (Gauss) batched complex128 matmul for large matrices."""
    if _MIXED_STATE.on and a.shape[:-2] == b.shape[:-2] and a.shape[-1] >= OZAKI_GEMM_MIN_W:
        return zgemm_ozaki(a, b)
    import cupy as cp
    a = cp.ascontiguousarray(a, dtype=cp.complex128)
    b = cp.ascontiguousarray(b, dtype=cp.complex128)
    split_fn, comb_fn = _zgemm_3m_kernels()
    ar = cp.empty(a.shape, dtype=np.float64)
    ai = cp.empty(a.shape, dtype=np.float64)
    asm = cp.empty(a.shape, dtype=np.float64)
    br = cp.empty(b.shape, dtype=np.float64)
    bi = cp.empty(b.shape, dtype=np.float64)
    bsm = cp.empty(b.shape, dtype=np.float64)
    na, nb = a.size, b.size
    split_fn(((na + 255) // 256,), (256,), (a, ar, ai, asm, np.int64(na)))
    split_fn(((nb + 255) // 256,), (256,), (b, br, bi, bsm, np.int64(nb)))
    p1 = ar @ br
    p2 = ai @ bi
    p3 = asm @ bsm
    out = cp.empty(p1.shape, dtype=cp.complex128)
    no = out.size
    comb_fn(((no + 255) // 256,), (256,), (p1, p2, p3, out, np.int64(no)))
    return out


# Block-tridiagonal slice elimination for chains whose intra-slice blocks are
# block-tridiagonal (block size BS in 1..4) and inter-slice hoppings are
# block-diagonal (block size BS). Uses the output LL/LR blocks directly as
# coalesced scratch for the Thomas forward/backward sweep, so zero temporary
# solution buffers are allocated. One block handles one slice merge.
_BTRI_COMMON = r"""
#include <cupy/complex.cuh>
using R = REAL_T;
using Z = complex<R>;
constexpr int BS = BLOCK_SIZE;
constexpr int B2 = BS * BS;

__device__ __forceinline__ bool invert_small(const Z* in, Z* out, R scale) {
    Z a[BS][2 * BS];
    for (int r = 0; r < BS; ++r)
        for (int c = 0; c < BS; ++c) {
            a[r][c] = in[r * BS + c];
            a[r][BS + c] = (r == c) ? Z(R(1), R(0)) : Z(R(0), R(0));
        }
    for (int k = 0; k < BS; ++k) {
        int piv = k;
        R best = abs(a[k][k]);
        for (int r = k + 1; r < BS; ++r) {
            R v = abs(a[r][k]);
            if (v > best) { best = v; piv = r; }
        }
        if (!isfinite(best) || best <= R(1e-4) * scale) return false;
        if (piv != k)
            for (int c = k; c < 2 * BS; ++c) {
                Z tmp = a[k][c]; a[k][c] = a[piv][c]; a[piv][c] = tmp;
            }
        Z invp = Z(R(1), R(0)) / a[k][k];
        for (int c = k + 1; c < 2 * BS; ++c) a[k][c] *= invp;
        a[k][k] = Z(R(1), R(0));
        for (int r = 0; r < BS; ++r) {
            if (r == k) continue;
            Z f = a[r][k];
            for (int c = k + 1; c < 2 * BS; ++c)
                a[r][c] -= f * a[k][c];
        }
    }
    R max_inv = R(0);
    for (int r = 0; r < BS; ++r)
        for (int c = 0; c < BS; ++c) {
            Z v = a[r][BS + c];
            R mv = abs(v);
            if (!isfinite(mv)) return false;
            max_inv = fmax(max_inv, mv);
            out[r * BS + c] = v;
        }
    return max_inv * scale <= R(1e4);
}

__device__ __forceinline__ void mm_bs(const Z* A, const Z* B, Z* C) {
    for (int r = 0; r < BS; ++r)
        for (int c = 0; c < BS; ++c) {
            Z s(R(0), R(0));
            for (int k = 0; k < BS; ++k) s += A[r * BS + k] * B[k * BS + c];
            C[r * BS + c] = s;
        }
}

__device__ __forceinline__ void load_block(Z* out, const Z* mat, int w, int bi, int bj) {
    int r0 = bi * BS, c0 = bj * BS;
    for (int r = 0; r < BS; ++r)
        for (int c = 0; c < BS; ++c)
            out[r * BS + c] = mat[(r0 + r) * w + (c0 + c)];
}

__device__ __forceinline__ bool thomas_factor_dense(
        const Z* d_mat, int w, int nb, Z* inv_piv, Z* cp_u, Z* low) {
    R scale = R(0);
    for (int i = 0; i < nb; ++i) {
        Z tmp[B2];
        load_block(tmp, d_mat, w, i, i);
        for (int p = 0; p < B2; ++p) scale = fmax(scale, abs(tmp[p]));
        if (i + 1 < nb) {
            load_block(tmp, d_mat, w, i, i + 1);
            for (int p = 0; p < B2; ++p) scale = fmax(scale, abs(tmp[p]));
            load_block(low + i * B2, d_mat, w, i + 1, i);
            for (int p = 0; p < B2; ++p) scale = fmax(scale, abs(low[i * B2 + p]));
        }
    }
    if (!isfinite(scale) || scale == R(0)) return false;
    Z cur[B2], u[B2], lu[B2], prod[B2];
    load_block(cur, d_mat, w, 0, 0);
    for (int i = 0; i < nb; ++i) {
        if (!invert_small(cur, inv_piv + i * B2, scale)) return false;
        if (i + 1 < nb) {
            load_block(u, d_mat, w, i, i + 1);
            mm_bs(inv_piv + i * B2, u, cp_u + i * B2);
            load_block(cur, d_mat, w, i + 1, i + 1);
            mm_bs(low + i * B2, cp_u + i * B2, prod);
            for (int p = 0; p < B2; ++p) cur[p] -= prod[p];
        }
    }
    return true;
}

__device__ __forceinline__ bool thomas_factor_packed(
        const Z* diag, const Z* upper, const Z* lower, int nb,
        Z* inv_piv, Z* cp_u, Z* low) {
    R scale = R(0);
    for (int i = 0; i < nb * B2; ++i) scale = fmax(scale, abs(diag[i]));
    for (int i = 0; i < (nb - 1) * B2; ++i) {
        scale = fmax(scale, abs(upper[i]));
        low[i] = lower[i];
        scale = fmax(scale, abs(lower[i]));
    }
    if (!isfinite(scale) || scale == R(0)) return false;
    Z cur[B2], prod[B2];
    for (int p = 0; p < B2; ++p) cur[p] = diag[p];
    for (int i = 0; i < nb; ++i) {
        if (!invert_small(cur, inv_piv + i * B2, scale)) return false;
        if (i + 1 < nb) {
            mm_bs(inv_piv + i * B2, upper + i * B2, cp_u + i * B2);
            for (int p = 0; p < B2; ++p) {
                R m = abs(cp_u[i * B2 + p]);
                if (!isfinite(m) || m > R(1e4)) return false;
            }
            mm_bs(low + i * B2, cp_u + i * B2, prod);
            for (int p = 0; p < B2; ++p) {
                Z v = diag[(i + 1) * B2 + p] - prod[p];
                R m = abs(v);
                if (!isfinite(m) || m > R(1e4) * scale) return false;
                cur[p] = v;
            }
        }
    }
    return true;
}

__device__ __forceinline__ void thomas_solve_col(
        Z* x_buf, int w, int nb, int col, int j_block, int j_off,
        const Z* rhs_j, const Z* inv_piv, const Z* cp_u, const Z* low) {
    // Rows 0 .. j_block-1 are zero during forward sweep.
    for (int r = 0; r < j_block * BS; ++r) x_buf[r * w + col] = Z(R(0), R(0));
    Z v[BS], t[BS];
    const Z* ip = inv_piv + j_block * B2;
    for (int r = 0; r < BS; ++r) {
        Z s(R(0), R(0));
        for (int k = 0; k < BS; ++k) s += ip[r * BS + k] * rhs_j[k * BS + j_off];
        v[r] = s;
        x_buf[(j_block * BS + r) * w + col] = s;
    }
    for (int i = j_block + 1; i < nb; ++i) {
        const Z* lo = low + (i - 1) * B2;
        for (int r = 0; r < BS; ++r) {
            Z s(R(0), R(0));
            for (int k = 0; k < BS; ++k) s += lo[r * BS + k] * v[k];
            t[r] = -s;
        }
        const Z* ipi = inv_piv + i * B2;
        for (int r = 0; r < BS; ++r) {
            Z s(R(0), R(0));
            for (int k = 0; k < BS; ++k) s += ipi[r * BS + k] * t[k];
            v[r] = s;
            x_buf[(i * BS + r) * w + col] = s;
        }
    }
    for (int i = nb - 2; i >= 0; --i) {
        const Z* cu = cp_u + i * B2;
        for (int r = 0; r < BS; ++r) {
            Z s(R(0), R(0));
            for (int k = 0; k < BS; ++k) s += cu[r * BS + k] * v[k];
            t[r] = x_buf[(i * BS + r) * w + col] - s;
        }
        for (int r = 0; r < BS; ++r) {
            v[r] = t[r];
            x_buf[(i * BS + r) * w + col] = t[r];
        }
    }
}

extern "C" __global__ void btri_join(
        const Z* packed, Z* out, int* ok_out, int nb, int edges, int batch) {
    // Packed layout per sample:
    //   slices = edges + 1
    //   diag:  slices * nb * B2
    //   upper: slices * (nb - 1) * B2
    //   lower: slices * (nb - 1) * B2
    //   fwd:   edges  * nb * B2
    //   rev:   edges  * nb * B2
    const int w = nb * BS;
    const int d = w * w;
    const int pairs = (edges + 1) / 2;
    const int p_idx = blockIdx.x;
    const int sample = blockIdx.y;
    const int left = 2 * p_idx;
    const int slices = edges + 1;
    const int diag_blk = nb * B2;
    const int off_blk = (nb - 1) * B2;
    const long long sample_stride =
        (long long)slices * (diag_blk + 2 * off_blk) + (long long)edges * 2 * diag_blk;
    const Z* base = packed + (long long)sample * sample_stride;
    const Z* diag_all = base;
    const Z* up_all = diag_all + slices * diag_blk;
    const Z* lo_all = up_all + slices * off_blk;
    const Z* fwd_all = lo_all + slices * off_blk;
    const Z* rev_all = fwd_all + edges * diag_blk;

    Z* dest = out + ((long long)sample * pairs + p_idx) * 4 * d;
    Z* ll = dest;
    Z* lr = dest + d;
    Z* rl = dest + 2 * d;
    Z* rr = dest + 3 * d;

    // Unpaired trailing edge: copy sparse slice directly.
    if (left + 1 == edges) {
        const Z* dl = diag_all + left * diag_blk;
        const Z* ul = up_all + left * off_blk;
        const Z* ll_b = lo_all + left * off_blk;
        const Z* dr = diag_all + edges * diag_blk;
        const Z* ur = up_all + edges * off_blk;
        const Z* lr_b = lo_all + edges * off_blk;
        const Z* f = fwd_all + left * diag_blk;
        const Z* rv = rev_all + left * diag_blk;
        for (int idx = threadIdx.x; idx < d; idx += blockDim.x) {
            int r = idx / w, c = idx % w;
            int bi = r / BS, bj = c / BS, ri = r % BS, cj = c % BS;
            Z vll(R(0), R(0)), vrr(R(0), R(0)), vlr(R(0), R(0)), vrl(R(0), R(0));
            if (bi == bj) {
                vll = dl[bi * B2 + ri * BS + cj];
                vrr = dr[bi * B2 + ri * BS + cj];
                vlr = f[bi * B2 + ri * BS + cj];
                vrl = rv[bi * B2 + ri * BS + cj];
            } else if (bj == bi + 1) {
                vll = ul[bi * B2 + ri * BS + cj];
                vrr = ur[bi * B2 + ri * BS + cj];
            } else if (bi == bj + 1) {
                vll = ll_b[bj * B2 + ri * BS + cj];
                vrr = lr_b[bj * B2 + ri * BS + cj];
            }
            ll[idx] = vll; lr[idx] = vlr; rl[idx] = vrl; rr[idx] = vrr;
        }
        if (threadIdx.x == 0) ok_out[(long long)sample * pairs + p_idx] = 1;
        return;
    }

    extern __shared__ Z shmem[];
    Z* inv_piv = shmem;
    Z* cp_u = inv_piv + diag_blk;
    Z* low = cp_u + diag_blk;
    __shared__ int ok;
    const int mid = left + 1;
    if (threadIdx.x == 0) {
        ok = thomas_factor_packed(
            diag_all + mid * diag_blk,
            up_all + mid * off_blk,
            lo_all + mid * off_blk,
            nb, inv_piv, cp_u, low) ? 1 : 0;
        ok_out[(long long)sample * pairs + p_idx] = ok;
    }
    __syncthreads();
    if (!ok) return;

    const Z* fl = fwd_all + left * diag_blk;
    const Z* rl_h = rev_all + left * diag_blk;
    const Z* fr = fwd_all + mid * diag_blk;
    const Z* rr_h = rev_all + mid * diag_blk;

    for (int col_idx = threadIdx.x; col_idx < 2 * w; col_idx += blockDim.x) {
        int side = (col_idx < w) ? 0 : 1;
        int col = side ? (col_idx - w) : col_idx;
        int jb = col / BS, jo = col % BS;
        Z* x_buf = side ? lr : ll;
        const Z* rhs_j = (side ? fr : rl_h) + jb * B2;
        thomas_solve_col(x_buf, w, nb, col, jb, jo, rhs_j, inv_piv, cp_u, low);
    }
    __syncthreads();

    // Update LL, LR, RL, RR in-place using block-diagonal left/right couplings.
    const Z* dl = diag_all + left * diag_blk;
    const Z* ul = up_all + left * off_blk;
    const Z* ll_b = lo_all + left * off_blk;
    const bool has_rr = (left + 2 >= edges);
    const Z* dr = diag_all + edges * diag_blk;
    const Z* ur = up_all + edges * off_blk;
    const Z* lr_b = lo_all + edges * off_blk;

    for (int col_idx = threadIdx.x; col_idx < 2 * w; col_idx += blockDim.x) {
        int side = (col_idx < w) ? 0 : 1;
        int col = side ? (col_idx - w) : col_idx;
        int bj = col / BS, cj = col % BS;
        Z* x_buf = side ? lr : ll;
        Z* y_buf = side ? rr : rl;
        for (int bi = 0; bi < nb; ++bi) {
            Z x[BS];
            for (int k = 0; k < BS; ++k) x[k] = x_buf[(bi * BS + k) * w + col];
            const Z* fh = fl + bi * B2;
            const Z* rh = rr_h + bi * B2;
            for (int ri = 0; ri < BS; ++ri) {
                int r = bi * BS + ri;
                Z sx(R(0), R(0)), sy(R(0), R(0));
                for (int k = 0; k < BS; ++k) {
                    sx += fh[ri * BS + k] * x[k];
                    sy += rh[ri * BS + k] * x[k];
                }
                Z add_l(R(0), R(0)), add_r(R(0), R(0));
                if (!side) {
                    if (bi == bj) add_l = dl[bi * B2 + ri * BS + cj];
                    else if (bj == bi + 1) add_l = ul[bi * B2 + ri * BS + cj];
                    else if (bi == bj + 1) add_l = ll_b[bj * B2 + ri * BS + cj];
                } else if (has_rr) {
                    if (bi == bj) add_r = dr[bi * B2 + ri * BS + cj];
                    else if (bj == bi + 1) add_r = ur[bi * B2 + ri * BS + cj];
                    else if (bi == bj + 1) add_r = lr_b[bj * B2 + ri * BS + cj];
                }
                x_buf[r * w + col] = add_l - sx;
                y_buf[r * w + col] = add_r - sy;
            }
        }
    }
}

extern "C" __global__ void btri_lead0(
        const Z* h_all, const Z* b_all, Z* l_out, Z* r_out, Z* a_out, Z* d_out,
        int nb, int* ok_out) {
    // First real-axis doubling step for block-tridiagonal h and block-diagonal b.
    // d0 = -h, a0 = b^H, c0 = b.
    // plus = a0 d0^-1 c0, minus = c0 d0^-1 a0, a1 = a0 d0^-1 a0.
    // Store x = d0^-1 c0 in l_out, y = d0^-1 a0 in a_out as coalesced scratch.
    const int w = nb * BS;
    const int d = w * w;
    const int sample = blockIdx.x;
    const int diag_blk = nb * B2;
    const Z* h = h_all + (long long)sample * d;
    const Z* b = b_all + (long long)sample * d;
    Z* l1 = l_out + (long long)sample * d;
    Z* r1 = r_out + (long long)sample * d;
    Z* a1 = a_out + (long long)sample * d;
    Z* d1 = d_out + (long long)sample * d;

    extern __shared__ Z shmem[];
    Z* inv_piv = shmem;
    Z* cp_u = inv_piv + diag_blk;
    Z* low = cp_u + diag_blk;
    __shared__ int ok;
    if (threadIdx.x == 0) {
        R scale = R(0);
        for (int i = 0; i < nb; ++i) {
            Z tmp[B2];
            load_block(tmp, h, w, i, i);
            for (int p = 0; p < B2; ++p) scale = fmax(scale, abs(tmp[p]));
            if (i + 1 < nb) {
                load_block(tmp, h, w, i, i + 1);
                for (int p = 0; p < B2; ++p) scale = fmax(scale, abs(tmp[p]));
                load_block(low + i * B2, h, w, i + 1, i);
                for (int p = 0; p < B2; ++p) {
                    Z val = -low[i * B2 + p];
                    low[i * B2 + p] = val;
                    scale = fmax(scale, abs(val));
                }
            }
        }
        bool good = isfinite(scale) && scale > R(0);
        if (good) {
            Z cur[B2], u[B2], prod[B2];
            load_block(cur, h, w, 0, 0);
            for (int p = 0; p < B2; ++p) cur[p] = -cur[p];
            for (int i = 0; i < nb; ++i) {
                if (!invert_small(cur, inv_piv + i * B2, scale)) { good = false; break; }
                if (i + 1 < nb) {
                    load_block(u, h, w, i, i + 1);
                    for (int p = 0; p < B2; ++p) u[p] = -u[p];
                    mm_bs(inv_piv + i * B2, u, cp_u + i * B2);
                    for (int p = 0; p < B2; ++p) {
                        R m = abs(cp_u[i * B2 + p]);
                        if (!isfinite(m) || m > R(1e4)) { good = false; break; }
                    }
                    if (!good) break;
                    load_block(cur, h, w, i + 1, i + 1);
                    for (int p = 0; p < B2; ++p) cur[p] = -cur[p];
                    mm_bs(low + i * B2, cp_u + i * B2, prod);
                    for (int p = 0; p < B2; ++p) {
                        Z v = cur[p] - prod[p];
                        R m = abs(v);
                        if (!isfinite(m) || m > R(1e4) * scale) { good = false; break; }
                        cur[p] = v;
                    }
                    if (!good) break;
                }
            }
        }
        ok = good ? 1 : 0;
        ok_out[sample] = ok;
    }
    __syncthreads();
    if (!ok) return;

    for (int col_idx = threadIdx.x; col_idx < 2 * w; col_idx += blockDim.x) {
        int side = (col_idx < w) ? 0 : 1;
        int col = side ? (col_idx - w) : col_idx;
        int jb = col / BS, jo = col % BS;
        Z rhs_j[B2];
        if (!side) {
            load_block(rhs_j, b, w, jb, jb);
        } else {
            // a0 = b^H
            Z tmp[B2];
            load_block(tmp, b, w, jb, jb);
            for (int r = 0; r < BS; ++r)
                for (int c = 0; c < BS; ++c)
                    rhs_j[r * BS + c] = conj(tmp[c * BS + r]);
        }
        thomas_solve_col(side ? a1 : l1, w, nb, col, jb, jo, rhs_j, inv_piv, cp_u, low);
    }
    __syncthreads();

    for (int col_idx = threadIdx.x; col_idx < 2 * w; col_idx += blockDim.x) {
        int side = (col_idx < w) ? 0 : 1;
        int col = side ? (col_idx - w) : col_idx;
        for (int bi = 0; bi < nb; ++bi) {
            Z b_blk[B2], x[BS];
            load_block(b_blk, b, w, bi, bi);
            Z* src = side ? a1 : l1;
            for (int k = 0; k < BS; ++k) x[k] = src[(bi * BS + k) * w + col];
            if (!side) {
                // l1 = a0 @ x = b^H @ x
                for (int ri = 0; ri < BS; ++ri) {
                    Z s(R(0), R(0));
                    for (int k = 0; k < BS; ++k) s += conj(b_blk[k * BS + ri]) * x[k];
                    l1[(bi * BS + ri) * w + col] = s;
                }
            } else {
                // r1 = b @ y, a1 = b^H @ y
                for (int ri = 0; ri < BS; ++ri) {
                    Z sr(R(0), R(0)), sa(R(0), R(0));
                    for (int k = 0; k < BS; ++k) {
                        sr += b_blk[ri * BS + k] * x[k];
                        sa += conj(b_blk[k * BS + ri]) * x[k];
                    }
                    r1[(bi * BS + ri) * w + col] = sr;
                    a1[(bi * BS + ri) * w + col] = sa;
                }
            }
        }
    }
    __syncthreads();

    // Symmetrize L1 and R1 and form d1 = -h - L1 - R1.
    for (int idx = threadIdx.x; idx < d; idx += blockDim.x) {
        int r = idx / w, c = idx % w;
        if (r <= c) {
            int t = c * w + r;
            Z vl = R(0.5) * (l1[idx] + conj(l1[t]));
            Z vr = R(0.5) * (r1[idx] + conj(r1[t]));
            l1[idx] = vl; l1[t] = conj(vl);
            r1[idx] = vr; r1[t] = conj(vr);
            d1[idx] = -h[idx] - vl - vr;
            if (idx != t) d1[t] = -h[t] - conj(vl) - conj(vr);
        }
    }
}
"""

_MGS2_SOURCE = r"""
#include <cupy/complex.cuh>
using Z = complex<double>;

// Batched Modified Gram-Schmidt with reorthogonalization (MGS2) for (n, w, q).
// Dependent columns whose residual norm falls below tol * max_col_norm are
// zeroed cleanly, avoiding NaN or Cholesky failure for rank-deficient inputs.
extern "C" __global__ void mgs2_columns(Z* mat, int w, int q, double tol) {
    int sample = blockIdx.x;
    Z* x = mat + (long long)sample * w * q;
    extern __shared__ double buf[];
    double* rbuf = buf;
    double* ibuf = buf + blockDim.x;
    __shared__ double max_norm;
    int tid = threadIdx.x;

    // Find max initial column norm for relative rank cutoff.
    if (tid == 0) max_norm = 0.0;
    __syncthreads();
    double local_max = 0.0;
    for (int j = tid; j < q; j += blockDim.x) {
        double s = 0.0;
        for (int r = 0; r < w; ++r) {
            Z v = x[r * q + j];
            s += v.real() * v.real() + v.imag() * v.imag();
        }
        local_max = fmax(local_max, sqrt(s));
    }
    rbuf[tid] = local_max;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) rbuf[tid] = fmax(rbuf[tid], rbuf[tid + off]);
        __syncthreads();
    }
    if (tid == 0) max_norm = rbuf[0];
    __syncthreads();
    double cutoff = tol * max_norm;

    for (int j = 0; j < q; ++j) {
        for (int pass = 0; pass < 2; ++pass) {
            for (int i = 0; i < j; ++i) {
                double sr = 0.0, si = 0.0;
                for (int r = tid; r < w; r += blockDim.x) {
                    Z a = conj(x[r * q + i]);
                    Z b = x[r * q + j];
                    sr += a.real() * b.real() - a.imag() * b.imag();
                    si += a.real() * b.imag() + a.imag() * b.real();
                }
                rbuf[tid] = sr;
                ibuf[tid] = si;
                __syncthreads();
                for (int off = blockDim.x / 2; off > 0; off >>= 1) {
                    if (tid < off) {
                        rbuf[tid] += rbuf[tid + off];
                        ibuf[tid] += ibuf[tid + off];
                    }
                    __syncthreads();
                }
                Z dot(rbuf[0], ibuf[0]);
                for (int r = tid; r < w; r += blockDim.x)
                    x[r * q + j] -= dot * x[r * q + i];
                __syncthreads();
            }
        }
        double sn = 0.0;
        for (int r = tid; r < w; r += blockDim.x) {
            Z v = x[r * q + j];
            sn += v.real() * v.real() + v.imag() * v.imag();
        }
        rbuf[tid] = sn;
        __syncthreads();
        for (int off = blockDim.x / 2; off > 0; off >>= 1) {
            if (tid < off) rbuf[tid] += rbuf[tid + off];
            __syncthreads();
        }
        double nrm = sqrt(rbuf[0]);
        if (!isfinite(nrm) || nrm <= cutoff) {
            for (int r = tid; r < w; r += blockDim.x) x[r * q + j] = Z(0.0, 0.0);
        } else {
            double inv = 1.0 / nrm;
            for (int r = tid; r < w; r += blockDim.x) x[r * q + j] *= inv;
        }
        __syncthreads();
    }
}
"""


@lru_cache(maxsize=8)
def _btri_kernels(bs, is_float=False):
    import cupy as cp
    real_t = "float" if is_float else "double"
    mod = cp.RawModule(code=_BTRI_COMMON, options=(f"-DBLOCK_SIZE={bs}", f"-DREAL_T={real_t}"))
    return mod.get_function("btri_join"), mod.get_function("btri_lead0")


@lru_cache(maxsize=1)
def _mgs2_kernel():
    import cupy as cp
    return cp.RawKernel(_MGS2_SOURCE, "mgs2_columns")


_BTRI_SHMEM_LIMIT = 48 * 1024


def _check_btri_shmem(shmem, width):
    # Static 48 KiB limit; callers only select btri for w <= 160 (<= 30 KiB at bs=4).
    if shmem > _BTRI_SHMEM_LIMIT:
        raise ValueError(f"btri kernels need {shmem} B of shared memory at width {width}; "
                         f"limit is {_BTRI_SHMEM_LIMIT} B. Use the dense path instead.")


def block_tridiag_join(packed, edges, width, bs):
    """First level Schur reduction for block-tridiagonal slices and block-diagonal bonds."""
    import cupy as cp
    if width % bs != 0:
        raise ValueError(f"width {width} is not divisible by block size {bs}")
    is_float = (packed.dtype == cp.complex64)
    dtype = cp.complex64 if is_float else cp.complex128
    itemsize = 8 if is_float else 16
    packed = cp.ascontiguousarray(packed, dtype=dtype)
    nb = width // bs
    batch = len(packed)
    pairs = (edges + 1) // 2
    out = cp.empty((batch, pairs, 4, width, width), dtype=dtype)
    ok = cp.empty((batch, pairs), dtype=np.int32)
    shmem = 3 * nb * bs * bs * itemsize
    _check_btri_shmem(shmem, width)
    threads = 256 if 2 * width > 128 else (128 if 2 * width > 64 else 64)
    join_fn, _ = _btri_kernels(bs, is_float)
    join_fn((pairs, batch), (threads,),
            (packed, out, ok, np.int32(nb), np.int32(edges), np.int32(batch)),
            shared_mem=shmem)
    return out, ok


def block_tridiag_lead0(h, b, bs):
    """First real-axis doubling step for block-tridiagonal h and block-diagonal b."""
    import cupy as cp
    is_float = (h.dtype == cp.complex64)
    dtype = cp.complex64 if is_float else cp.complex128
    itemsize = 8 if is_float else 16
    h = cp.ascontiguousarray(h, dtype=dtype)
    b = cp.ascontiguousarray(b, dtype=dtype)
    batch, width, _ = h.shape
    nb = width // bs
    l1 = cp.empty_like(h)
    r1 = cp.empty_like(h)
    a1 = cp.empty_like(h)
    d1 = cp.empty_like(h)
    ok = cp.empty(batch, dtype=np.int32)
    shmem = 3 * nb * bs * bs * itemsize
    _check_btri_shmem(shmem, width)
    threads = 256 if 2 * width > 128 else (128 if 2 * width > 64 else 64)
    _, lead_fn = _btri_kernels(bs, is_float)
    lead_fn((batch,), (threads,),
            (h, b, l1, r1, a1, d1, np.int32(nb), ok),
            shared_mem=shmem)
    return l1, r1, a1, d1, ok


def mgs2_columns(mat, tol=1e-13):
    """Orthonormalize columns of contiguous (batch, w, q) complex128 array in-place."""
    import cupy as cp
    mat = cp.ascontiguousarray(mat, dtype=cp.complex128)
    batch, w, q = mat.shape
    threads = 64 if w <= 64 else 128
    _mgs2_kernel()((batch,), (threads,),
                   (mat, np.int32(w), np.int32(q), np.float64(tol)),
                   shared_mem=2 * threads * 8)
    return mat


_INJECT_SOURCE = r"""
#include <cupy/complex.cuh>
using R = REAL_T;
using Z = complex<R>;
using Z2 = Z2_T;

extern "C" __global__ void broadcast_base_grid(
        const Z2* __restrict__ base,
        Z2* __restrict__ out,
        int b_count, int m_count, long long stride) {
    long long col = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= stride) return;
    int total = b_count * m_count;
    for (int s = blockIdx.y; s < total; s += gridDim.y) {
        int m = s % m_count;
        out[(long long)s * stride + col] = base[(long long)m * stride + col];
    }
}

extern "C" __global__ void scatter_add_deltas_c(
        Z* __restrict__ out,
        const Z* __restrict__ deltas,
        const long long* __restrict__ dst_off,
        const int* __restrict__ src_idx,
        const Z* __restrict__ coef,
        int b_count, int m_count, long long stride, int k_dim, int n_entries) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_entries) return;
    long long off = dst_off[e];
    int si = src_idx[e];
    Z c = coef ? coef[e] : Z(R(1), R(0));
    int total = b_count * m_count;
    for (int s = blockIdx.y; s < total; s += gridDim.y) {
        int b = s / m_count;
        out[(long long)s * stride + off] += deltas[(long long)b * k_dim + si] * c;
    }
}

extern "C" __global__ void scatter_add_deltas_r(
        Z* __restrict__ out,
        const R* __restrict__ deltas,
        const long long* __restrict__ dst_off,
        const int* __restrict__ src_idx,
        const Z* __restrict__ coef,
        int b_count, int m_count, long long stride, int k_dim, int n_entries) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_entries) return;
    long long off = dst_off[e];
    int si = src_idx[e];
    Z c = coef ? coef[e] : Z(R(1), R(0));
    int total = b_count * m_count;
    for (int s = blockIdx.y; s < total; s += gridDim.y) {
        int b = s / m_count;
        out[(long long)s * stride + off] += deltas[(long long)b * k_dim + si] * c;
    }
}
"""


@lru_cache(maxsize=2)
def _inject_kernels(is_float=False):
    import cupy as cp
    real_t = "float" if is_float else "double"
    z2_t = "float2" if is_float else "double2"
    mod = cp.RawModule(code=_INJECT_SOURCE, options=(f"-DREAL_T={real_t}", f"-DZ2_T={z2_t}"))
    return (
        mod.get_function("broadcast_base_grid"),
        mod.get_function("scatter_add_deltas_c"),
        mod.get_function("scatter_add_deltas_r"),
    )


def inject_device_deltas(base, deltas, dst_off, src_idx, coef=None, *,
                         b_count=None, m_count=1, out=None):
    """Broadcast base (m_count, stride) across b_count devices and scatter-add deltas.

    Parameters
    ----------
    base : cupy.ndarray, shape (m_count, stride), complex128 or complex64
    deltas : cupy.ndarray, shape (b_count, k_dim), float64/complex128 or float32/complex64
    dst_off : cupy.ndarray, shape (n_entries,), int64
    src_idx : cupy.ndarray, shape (n_entries,), int32
    coef : cupy.ndarray or None, shape (n_entries,), matching complex dtype
    out : cupy.ndarray or None, shape (b_count * m_count, stride), matching complex dtype
    """
    import cupy as cp
    is_float = (base.dtype == cp.complex64)
    cdtype = cp.complex64 if is_float else cp.complex128
    rdtype = cp.float32 if is_float else cp.float64
    base = cp.ascontiguousarray(base, dtype=cdtype)
    m_actual, stride = base.shape
    if m_actual != m_count:
        raise ValueError(f"Expected base with {m_count} rows, got {m_actual}")
    if b_count is None:
        b_count = deltas.shape[0]
    deltas_2d = cp.ascontiguousarray(deltas.reshape(b_count, -1))
    k_dim = deltas_2d.shape[1]
    total = b_count * m_count
    if out is None:
        out = cp.empty((total, stride), dtype=cdtype)
    if total == 0 or stride == 0:
        return out
    bcast_fn, sc_c_fn, sc_r_fn = _inject_kernels(is_float)
    gy = min(total, 65535)
    gx_copy = (stride + 255) // 256
    bcast_fn((gx_copy, gy), (256,),
             (base, out, np.int32(b_count), np.int32(m_count), np.int64(stride)))
    n_entries = int(dst_off.shape[0])
    if n_entries == 0:
        return out
    if deltas_2d.dtype == rdtype:
        sc_fn = sc_r_fn
    elif deltas_2d.dtype == cdtype:
        sc_fn = sc_c_fn
    elif deltas_2d.dtype.kind in "fiu":
        deltas_2d = deltas_2d.astype(rdtype)
        sc_fn = sc_r_fn
    else:
        deltas_2d = deltas_2d.astype(cdtype)
        sc_fn = sc_c_fn
    if coef is None:
        coef_arg = cp.uint64(0)
    else:
        coef_arg = coef if coef.dtype == cdtype else coef.astype(cdtype, copy=False)
    gx_sc = (n_entries + 255) // 256
    sc_fn((gx_sc, gy), (256,),
          (out, deltas_2d, dst_off, src_idx, coef_arg,
           np.int32(b_count), np.int32(m_count), np.int64(stride),
           np.int32(k_dim), np.int32(n_entries)))
    return out


def inject_device_deltas_cpu(base, deltas, dst_off, src_idx, coef=None, *,
                             b_count=None, m_count=1, out=None):
    """Exact NumPy CPU counterpart of inject_device_deltas."""
    is_float = (base.dtype == np.complex64)
    cdtype = np.complex64 if is_float else np.complex128
    rdtype = np.float32 if is_float else np.float64
    base = np.ascontiguousarray(base, dtype=cdtype)
    m_actual, stride = base.shape
    if m_actual != m_count:
        raise ValueError(f"Expected base with {m_count} rows, got {m_actual}")
    if b_count is None:
        b_count = deltas.shape[0]
    deltas_2d = np.ascontiguousarray(deltas.reshape(b_count, -1))
    if deltas_2d.dtype.kind == "c":
        if deltas_2d.dtype != cdtype:
            deltas_2d = deltas_2d.astype(cdtype, copy=False)
    elif deltas_2d.dtype != rdtype:
        deltas_2d = deltas_2d.astype(rdtype, copy=False)
    total = b_count * m_count
    if out is None:
        out = np.empty((total, stride), dtype=cdtype)
    if total == 0 or stride == 0:
        return out
    out.reshape(b_count, m_count, stride)[:] = base[None, :, :]
    if len(dst_off):
        vals = deltas_2d[:, src_idx]
        if coef is not None:
            c = coef if coef.dtype == cdtype else coef.astype(cdtype, copy=False)
            vals = vals * c[None, :]
        out.reshape(b_count, m_count, stride)[:, :, dst_off] += vals[:, None, :]
    return out


_SPARSE_MUL_SRC = r"""
#include <cupy/complex.cuh>
using R = REAL_T;
using Z = complex<R>;
extern "C" __global__ void sparse_coeff_mul(
        const Z* __restrict__ coeff,
        const int* __restrict__ idx,
        const Z* __restrict__ vals,
        const long long* __restrict__ active,
        Z* __restrict__ out,
        int ncols, int kmax, long long n_active,
        long long stride, long long total) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    long long b = t / n_active;
    long long k = t - b * n_active;
    const Z* c = coeff + b * ncols;
    Z acc = Z(R(0), R(0));
    for (int r = 0; r < kmax; ++r) {
        long long q = (long long)r * n_active + k;
        acc += c[idx[q]] * vals[q];
    }
    out[b * stride + active[k]] = acc;
}
"""


@lru_cache(maxsize=2)
def _sparse_mul_kernel(is_float=False):
    import cupy as cp
    real_t = "float" if is_float else "double"
    return cp.RawKernel(_SPARSE_MUL_SRC, "sparse_coeff_mul",
                        options=(f"-DREAL_T={real_t}",))


def sparse_coeff_mul(coeff, idx, vals, active, out, kmax):
    """Multiply a small coefficient matrix by a sparse basis into a dense output."""
    import cupy as cp
    if out.shape[0] == 0 or active.size == 0:
        return out
    is_float = (out.dtype == cp.complex64)
    coeff = cp.ascontiguousarray(coeff, dtype=out.dtype)
    kernel = _sparse_mul_kernel(is_float)
    n_active = int(active.size)
    total = int(out.shape[0]) * n_active
    kernel(((total + 255) // 256,), (256,),
           (coeff, idx, vals, active, out, np.int32(coeff.shape[1]),
            np.int32(kmax), np.int64(n_active), np.int64(out.shape[1]),
            np.int64(total)))
    return out



# ---------------------------------------------------------------------------
# FP64-accurate linear algebra on GPUs with a 1:64 FP64:FP32 ratio ("mixed").
#
# zgemm_ozaki:  Ozaki-scheme matrix product. Each operand is split into S
#   balanced signed 7-bit digits (per-row / per-column power-of-two scale), the
#   digit products are exact INT8 tensor-core GEMMs with INT32 accumulation and
#   the result is recombined in FP64. Complex products are real 2K x 2N block
#   products (so Re and Im share one INT8 GEMM) and digit pairs with i + j = d
#   are fused along K, so there is one GEMM per diagonal level d, with pairs of
#   levels merged in the INT32 output through alpha / beta = 128.
# batched_solve_mixed:  complex64 batched LU + FP64 iterative refinement whose
#   residuals use the Ozaki product. Slices that fail the convergence test
#   (ill-conditioned, singular, non-finite) are re-solved natively in FP64.
# ---------------------------------------------------------------------------
_OZAKI_SLICES = 8           # 8 x 7 = 56 bits (7 bits cost chain-level error amplification, see README)
_OZAKI_BUDGET = 192 * 2**20
# Smallest widths where the Ozaki product / mixed solve beat native FP64 on an
# RTX A6000 (see results/mixed-fp64-a6000/README.md); native FP64 is used below.
MIXED_STATS = {"solves": 0, "slices": 0, "fallback_slices": 0, "retry_slices": 0,
               "cooldown_solves": 0}
MIXED_RETRY_LIMIT = 0.10   # tolerated fraction of slices needing native FP64 fallback
MIXED_COOLDOWN = 24        # native solves before re-probing after a poorly converging call
_MIXED_COOLDOWN = {}       # width -> remaining native solves

_OZAKI_SRC = r"""
#include <cupy/complex.cuh>
using Z = complex<double>;
#define BETA 7
#define FNAN __int_as_float(0x7fc00000)
#define DINF __longlong_as_double(0x7ff0000000000000LL)

__device__ __forceinline__ double scale_of(double mx, double* inv) {
    if (!isfinite(mx)) { *inv = 0.0; return mx != mx ? mx : DINF; }
    if (mx == 0.0) { *inv = 0.0; return 1.0; }
    int e;
    frexp(mx, &e);
    *inv = ldexp(1.0, -e);
    return ldexp(1.0, e);
}

// Balanced base-128 digits of m = rint(r * 2^(7S-1)); digit s has weight
// 128^(S-1-s). Calls store(s, digit) for s = S-1 .. 0.
#define DIGITS(m_, S_, STORE) { \
    long long mm = (m_); \
    for (int s = (S_) - 1; s > 0; --s) { \
        long long t = ((mm + 64) & 127) - 64; \
        STORE(s, (signed char)t); \
        mm = (mm - t) >> 7; \
    } \
    STORE(0, (signed char)mm); }

__device__ __forceinline__ long long to_int(double r, double top) {
    return (long long)rint(r * top);
}

// One warp per row of A (rows, K) complex -> int8 (rows, S, K2), K2 = 2 * Kp.
extern "C" __global__ void ozaki_split_a(
        const Z* __restrict__ A, signed char* __restrict__ out, double* __restrict__ scale,
        long long rows, int K, int Kp, int S) {
    long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long row = gid >> 5;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const Z* a = A + row * K;
    double mx = 0.0;
    for (int k = lane; k < K; k += 32) {
        Z v = a[k];
        mx = fmax(mx, fmax(fabs(v.real()), fabs(v.imag())));
        if (!isfinite(v.real()) || !isfinite(v.imag())) mx = DINF;
    }
    for (int off = 16; off > 0; off >>= 1)
        mx = fmax(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    double inv;
    double sc = scale_of(mx, &inv);
    if (lane == 0) scale[row] = sc;
    const int K2 = 2 * Kp;
    const double top = ldexp(1.0, BETA * S - 1);
    signed char* o = out + row * (long long)S * K2;
    for (int part = 0; part < 2; ++part) {
        for (int k = lane; k < Kp; k += 32) {
            double r = 0.0;
            if (k < K) r = (part ? a[k].imag() : a[k].real()) * inv;
            signed char* dst = o + part * Kp + k;
#define STORE_A(s, v) dst[(long long)(s) * K2] = (v)
            DIGITS(to_int(r, top), S, STORE_A)
        }
    }
}

extern "C" __global__ void ozaki_colmax(
        const Z* __restrict__ B, double* __restrict__ scale, double* __restrict__ invs,
        int batch, int K, int N, int Np) {
    long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int b = (int)(gid / Np), n = (int)(gid % Np);
    if (b >= batch) return;
    double mx = 0.0;
    if (n < N) {
        const Z* col = B + (long long)b * K * N + n;
        for (int k = 0; k < K; ++k) {
            Z v = col[(long long)k * N];
            mx = fmax(mx, fmax(fabs(v.real()), fabs(v.imag())));
            if (!isfinite(v.real()) || !isfinite(v.imag())) mx = DINF;
        }
    }
    double inv;
    scale[gid] = scale_of(mx, &inv);
    invs[gid] = inv;
}

// B (batch, K, N) complex -> int8 Bt (batch, N2, S * K2). Row n holds [Br; -Bi]
// and row Np + n holds [Bi; Br]; slice s sits at column block S-1-s so level d
// is a contiguous K range ending at S * K2.
extern "C" __global__ void ozaki_split_b(
        const Z* __restrict__ B, const double* __restrict__ invs, signed char* __restrict__ out,
        int batch, int K, int N, int Kp, int Np, int S) {
    long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int k = (int)(gid % Kp);
    long long rest = gid / Kp;
    int n = (int)(rest % Np);
    int b = (int)(rest / Np);
    if (b >= batch) return;
    const int K2 = 2 * Kp, N2 = 2 * Np;
    double vr = 0.0, vi = 0.0, inv = invs[(long long)b * Np + n];
    if (n < N && k < K) {
        Z v = B[((long long)b * K + k) * N + n];
        vr = v.real() * inv; vi = v.imag() * inv;
    }
    const double top = ldexp(1.0, BETA * S - 1);
    const long long row = (long long)S * K2;
    signed char* r0 = out + ((long long)b * N2 + n) * row;
    signed char* r1 = out + ((long long)b * N2 + Np + n) * row;
    long long mr = to_int(vr, top), mi = to_int(vi, top);
    long long m1 = mr, m2 = mi;
    // real digits
    {
#define STORE_R(s, v) { signed char q_ = (v); \
        r0[(long long)(S - 1 - (s)) * K2 + k] = q_; \
        r1[(long long)(S - 1 - (s)) * K2 + Kp + k] = q_; }
        DIGITS(m1, S, STORE_R)
#define STORE_I(s, v) { signed char q_ = (v); \
        r0[(long long)(S - 1 - (s)) * K2 + Kp + k] = (signed char)(-(int)q_); \
        r1[(long long)(S - 1 - (s)) * K2 + k] = q_; }
        DIGITS(m2, S, STORE_I)
    }
}

// P: (G, rows, N2) int32 merged level sums, G = (S + 1) / 2 slots; slot j holds
// 128 * P[2j] + P[2j+1] (or P[2j] alone for the last odd level).
__device__ __forceinline__ void combine(const int* __restrict__ P, const double* __restrict__ er,
        const double* __restrict__ ec, long long idx, int M, int N, int Np, int S,
        long long rows, double* cr, double* ci) {
    long long bm = idx / N;
    int n = (int)(idx - bm * N);
    int b = (int)(bm / M);
    const int N2 = 2 * Np, G = (S + 1) / 2;
    double ar = 0.0, ai = 0.0;
    for (int j = G - 1; j >= 0; --j) {
        const int* p = P + ((long long)j * rows + bm) * N2;
        int e = (2 * j + 1 < S) ? (-12 - 14 * j - 7) : (-12 - 14 * j);
        double sc = ldexp(1.0, e);
        ar += (double)p[n] * sc;
        ai += (double)p[Np + n] * sc;
    }
    double s = er[bm] * ec[(long long)b * Np + n];
    *cr = ar * s; *ci = ai * s;
}

extern "C" __global__ void ozaki_accum(
        const int* __restrict__ P, const double* __restrict__ er, const double* __restrict__ ec,
        Z* __restrict__ out, int M, int N, int Np, int S, long long rows) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * N) return;
    double cr, ci;
    combine(P, er, ec, idx, M, N, Np, S, rows, &cr, &ci);
    out[idx] = Z(cr, ci);
}

extern "C" __global__ void ozaki_residual(
        const int* __restrict__ P, const double* __restrict__ er, const double* __restrict__ ec,
        const Z* __restrict__ bsrc, complex<float>* __restrict__ out, int M, int N, int Np, int S,
        long long rows) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * N) return;
    double cr, ci;
    combine(P, er, ec, idx, M, N, Np, S, rows, &cr, &ci);
    Z bb = bsrc[idx];
    out[idx] = complex<float>((float)(bb.real() - cr), (float)(bb.imag() - ci));
}

// x += dx (complex64 correction); one block per slice records max|dx| and max|x|.
extern "C" __global__ void ozaki_update(
        Z* __restrict__ x, const complex<float>* __restrict__ dx, float* __restrict__ dxmax,
        float* __restrict__ xmax, long long per) {
    long long b = blockIdx.x;
    float md = 0.f, mv = 0.f;
    for (long long i = threadIdx.x; i < per; i += blockDim.x) {
        long long idx = b * per + i;
        complex<float> d = dx[idx];
        Z v = x[idx] + Z((double)d.real(), (double)d.imag());
        x[idx] = v;
        float a1 = fmaxf(fabsf(d.real()), fabsf(d.imag()));
        float a2 = (float)fmax(fabs(v.real()), fabs(v.imag()));
        md = (a1 != a1 || md != md) ? FNAN : fmaxf(md, a1);
        mv = (a2 != a2 || mv != mv) ? FNAN : fmaxf(mv, a2);
    }
    __shared__ float sd[32], sv[32];
    for (int off = 16; off > 0; off >>= 1) {
        float od = __shfl_xor_sync(0xffffffffu, md, off);
        float ov = __shfl_xor_sync(0xffffffffu, mv, off);
        md = (od != od || md != md) ? FNAN : fmaxf(md, od);
        mv = (ov != ov || mv != mv) ? FNAN : fmaxf(mv, ov);
    }
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) { sd[wid] = md; sv[wid] = mv; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float rd = 0.f, rv = 0.f;
        for (int i = 0; i < (blockDim.x >> 5); ++i) {
            rd = (sd[i] != sd[i] || rd != rd) ? FNAN : fmaxf(rd, sd[i]);
            rv = (sv[i] != sv[i] || rv != rv) ? FNAN : fmaxf(rv, sv[i]);
        }
        dxmax[b] = rd; xmax[b] = rv;
    }
}
"""


@lru_cache(maxsize=1)
def _ozaki_kernels():
    import cupy as cp
    mod = cp.RawModule(code=_OZAKI_SRC)
    return {name: mod.get_function(name) for name in (
        "ozaki_split_a", "ozaki_colmax", "ozaki_split_b", "ozaki_accum",
        "ozaki_residual", "ozaki_update")}


def _round_up(x, m):
    return (x + m - 1) // m * m


class _OzakiShape:
    """Padded shapes for (batch, M, K) @ (batch, K, N) in the INT8 layout."""

    def __init__(self, M, K, N, S):
        self.M, self.K, self.N, self.S = M, K, N, S
        self.Kp = _round_up(K, 8)  # K2 = 2*Kp is 16-byte aligned (required by Turing sm_75 INT8 Tensor Cores)
        self.Np = _round_up(N, 8)  # N2 = 2*Np is 16-byte aligned
        self.K2, self.N2 = 2 * self.Kp, 2 * self.Np
        self.G = (S + 1) // 2

    def item_bytes(self):
        a = self.M * self.S * self.K2
        b = self.S * self.K2 * self.N2
        p = self.G * self.M * self.N2 * 4
        return a + b + p + 16 * self.M * self.N


def _ozaki_split_a(a, shape, slices):
    """a: (rows, K) complex128 -> (int8 (rows, S*K2), scale (rows,))."""
    import cupy as cp
    rows = a.shape[0]
    out = cp.empty((rows, slices * shape.K2), dtype=cp.int8)
    scale = cp.empty((rows,), dtype=cp.float64)
    threads = 128
    blocks = (rows * 32 + threads - 1) // threads
    _ozaki_kernels()["ozaki_split_a"]((blocks,), (threads,), (
        a, out, scale, np.int64(rows), np.int32(shape.K), np.int32(shape.Kp), np.int32(slices)))
    return out, scale


def _ozaki_split_b(b, shape, slices):
    """b: (batch, K, N) complex128 -> (int8 (batch, N2, S*K2), scale (batch*Np,))."""
    import cupy as cp
    batch = b.shape[0]
    out = cp.empty((batch, shape.N2, slices * shape.K2), dtype=cp.int8)
    scale = cp.empty((batch * shape.Np,), dtype=cp.float64)
    invs = cp.empty_like(scale)
    kern = _ozaki_kernels()
    threads = 128
    total = batch * shape.Np
    kern["ozaki_colmax"](((total + threads - 1) // threads,), (threads,), (
        b, scale, invs, np.int32(batch), np.int32(shape.K), np.int32(shape.N), np.int32(shape.Np)))
    total = batch * shape.Np * shape.Kp
    kern["ozaki_split_b"](((total + 255) // 256,), (256,), (
        b, invs, out, np.int32(batch), np.int32(shape.K), np.int32(shape.N),
        np.int32(shape.Kp), np.int32(shape.Np), np.int32(slices)))
    return out, scale


def _ozaki_levels(a_i8, bt_i8, batch, shape, sa, sb=None):
    """INT8 tensor-core GEMM per diagonal level d: sum_{i+j=d} A_i B_j -> int32.

    ``a_i8`` carries ``sa`` digit blocks per row and ``bt_i8`` ``sb >= sa``
    blocks per column; only digit pairs with i + j < sa contribute.
    """
    import cupy as cp
    from cupy.cuda import cublas, device
    sb = sa if sb is None else sb
    handle = device.get_cublas_handle()
    M, K2, N2 = shape.M, shape.K2, shape.N2
    G = (sa + 1) // 2
    p = cp.empty((G, batch * M, N2), dtype=cp.int32)
    one = np.ones((1,), dtype=np.int32)
    zero = np.zeros((1,), dtype=np.int32)
    merge = np.full((1,), 128, dtype=np.int32)
    CUDA_R_8I, CUDA_R_32I, COMPUTE_32I = 3, 10, 72
    lda, ldb = sa * K2, sb * K2
    for d in range(sa):
        j = d // 2
        cublas.gemmStridedBatchedEx(
            handle, cublas.CUBLAS_OP_T, cublas.CUBLAS_OP_N, N2, M, (d + 1) * K2,
            one.ctypes.data,
            bt_i8.data.ptr + (sb - 1 - d) * K2, CUDA_R_8I, ldb, N2 * ldb,
            a_i8.data.ptr, CUDA_R_8I, lda, M * lda,
            (merge if d % 2 else zero).ctypes.data,
            p.data.ptr + j * batch * M * N2 * 4, CUDA_R_32I, N2, M * N2, batch,
            COMPUTE_32I, cublas.CUBLAS_GEMM_DEFAULT_TENSOR_OP)
    return p


def _ozaki_chunk(shape, batch):
    return max(1, min(batch, _OZAKI_BUDGET // max(shape.item_bytes(), 1)))


def zgemm_ozaki(a, b, slices=None):
    """FP64-accurate complex matrix product through INT8 tensor-core slices.

    ``a`` is (..., M, K) and ``b`` is (..., K, N) complex128 with equal leading
    dimensions. Accuracy is ~2**-(7 * slices) relative to the row/column
    maxima, i.e. ~1e-16 for the default 8 slices (7 slices: ~5e-14).
    """
    import cupy as cp
    slices = _OZAKI_SLICES if slices is None else slices
    a = cp.asarray(a, dtype=cp.complex128)
    b = cp.asarray(b, dtype=cp.complex128)
    lead = a.shape[:-2]
    M, K = a.shape[-2:]
    N = b.shape[-1]
    batch = int(np.prod(lead, dtype=np.int64)) if lead else 1
    a = cp.ascontiguousarray(a.reshape(batch, M, K))
    b = cp.ascontiguousarray(b.reshape(batch, K, N))
    out = cp.empty((batch, M, N), dtype=cp.complex128)
    shape = _OzakiShape(M, K, N, slices)
    chunk = _ozaki_chunk(shape, batch)
    acc = _ozaki_kernels()["ozaki_accum"]
    for lo in range(0, batch, chunk):
        hi = min(batch, lo + chunk)
        n = hi - lo
        a_i8, er = _ozaki_split_a(a[lo:hi].reshape(n * M, K), shape, slices)
        b_i8, ec = _ozaki_split_b(b[lo:hi], shape, slices)
        p = _ozaki_levels(a_i8, b_i8, n, shape, slices)
        rows = n * M
        total = rows * N
        acc(((total + 255) // 256,), (256,), (
            p, er, ec, out[lo:hi], np.int32(M), np.int32(N), np.int32(shape.Np),
            np.int32(slices), np.int64(rows)))
    return out.reshape(*lead, M, N)


def _cgetrs_colmajor(lu_ptrs, piv, rhs_col, n, nrhs, bs):
    import cupy as cp
    from cupy.cuda import cublas, device
    handle = device.get_cublas_handle()
    step = n * nrhs * rhs_col.itemsize
    b_ptrs = cp.arange(rhs_col.data.ptr, rhs_col.data.ptr + step * bs, step, dtype=cp.uintp)
    info = np.empty((1,), dtype=np.int32)
    cublas.cgetrsBatched(handle, cublas.CUBLAS_OP_N, n, nrhs, lu_ptrs.data.ptr, n,
                         piv.data.ptr, b_ptrs.data.ptr, n, info.ctypes.data, bs)
    if info[0] != 0:
        raise np.linalg.LinAlgError(f"Error reported by cgetrsBatched in cuBLAS. info={info[0]}")


def _refine_steps(lu_ptrs, piv, a_split, ec, b_col, x, schedule, shape):
    """Run len(schedule) refinement steps in place; return per-step max|dx| and max|x|."""
    import cupy as cp
    bs, nrhs, n = x.shape
    sb = max(schedule)
    kern = _ozaki_kernels()
    dxmax = [cp.empty((bs,), dtype=cp.float32) for _ in schedule]
    xmax = cp.empty((bs,), dtype=cp.float32)
    res = cp.empty((bs, nrhs, n), dtype=cp.complex64)
    rows = bs * nrhs
    total = rows * n
    for it, sa in enumerate(schedule):
        a_i8, er = _ozaki_split_a(x.reshape(rows, n), shape, sa)
        p = _ozaki_levels(a_i8, a_split, bs, shape, sa, sb)
        kern["ozaki_residual"](((total + 255) // 256,), (256,), (
            p, er, ec, b_col, res, np.int32(nrhs), np.int32(n), np.int32(shape.Np),
            np.int32(sa), np.int64(rows)))
        _cgetrs_colmajor(lu_ptrs, piv, res, n, nrhs, bs)
        kern["ozaki_update"]((bs,), (256,), (x, res, dxmax[it], xmax, np.int64(nrhs * n)))
    return [m.astype(cp.float64) for m in dxmax], xmax.astype(cp.float64)


def _solve_mixed_chunk(a_col, b_col, schedule, rho_max, tol, extra_steps, flags=None):
    """a_col (bs, n, n) = column-major A as row-major A^T; b_col (bs, nrhs, n).

    Refinement step k computes its residual from ``schedule[k]`` digits of x
    (early steps need little accuracy; the last one sets the attainable error).
    Slices whose error estimate misses ``tol`` get ``extra_steps`` more
    full-accuracy steps from the same factorization before native fallback.
    """
    import cupy as cp
    from cupy.cuda import cublas, device
    bs, n, _ = a_col.shape
    nrhs = b_col.shape[1]
    lu = a_col.astype(cp.complex64)
    rhs32 = b_col.astype(cp.complex64)
    handle = device.get_cublas_handle()
    step = n * n * 8
    lu_ptrs = cp.arange(lu.data.ptr, lu.data.ptr + step * bs, step, dtype=cp.uintp)
    piv = cp.empty((bs, n), dtype=np.int32)
    dinfo = cp.empty((bs,), dtype=np.int32)
    cublas.cgetrfBatched(handle, n, lu_ptrs.data.ptr, n, piv.data.ptr, dinfo.data.ptr, bs)
    if flags is not None:
        # Converged refinement does not certify a well-conditioned pivot.
        _pivot_guard(True, mixed=True)(((bs + 127) // 128,), (128,),
                           (lu, dinfo, flags, np.int32(bs), np.int32(n), np.int32(1)))
    _cgetrs_colmajor(lu_ptrs, piv, rhs32, n, nrhs, bs)
    x = rhs32.astype(cp.complex128)                       # (bs, nrhs, n)
    sb = max(schedule)
    # Residual R_c = B_c - X_c A^T = B_c - X_c @ a_col: split a_col once.
    shape = _OzakiShape(nrhs, n, n, sb)
    b_i8, ec = _ozaki_split_b(a_col, shape, sb)
    d, xm = _refine_steps(lu_ptrs, piv, b_i8, ec, b_col, x, schedule, shape)
    # Convergence: rho = ||first correction|| / ||x|| bounds the contraction of
    # the FP32-LU refinement; the error left is ~ rho * ||last correction||.
    rho = d[0] / cp.maximum(xm, 1e-300)
    est = rho * d[-1]
    good = (dinfo == 0) & cp.isfinite(est) & cp.isfinite(xm) & (rho <= rho_max) & (est <= tol * xm)
    retried = 0
    if extra_steps:
        retry = cp.nonzero(~good & (dinfo == 0) & cp.isfinite(est) & (rho <= rho_max))[0]
        if int(retry.size):                               # host sync only when needed
            k = retried = int(retry.size)
            sub_shape = _OzakiShape(nrhs, n, n, sb)
            lu_s = lu[retry]
            sub_ptrs = cp.arange(lu_s.data.ptr, lu_s.data.ptr + step * k, step, dtype=cp.uintp)
            x_s = x[retry]
            d2, xm2 = _refine_steps(sub_ptrs, piv[retry], b_i8[retry],
                                    ec.reshape(bs, -1)[retry].reshape(-1), b_col[retry], x_s,
                                    (sb,) * extra_steps, sub_shape)
            est2 = rho[retry] * d2[-1]
            ok2 = cp.isfinite(est2) & cp.isfinite(xm2) & (est2 <= tol * xm2)
            x[retry] = x_s
            good[retry] = ok2
    return x, good, retried


def batched_solve_mixed(a, b, bad_flag=None, *, schedule=(6, 8), rho_max=1e-3, tol=1e-13,
                        extra_steps=1):
    """FP64-accurate batched complex solve A x = b via FP32 LU + Ozaki refinement.

    Same contract as :func:`batched_solve`. Falls back to native FP64 cuBLAS for
    any slice whose refinement did not provably converge (ill-conditioned,
    singular or non-finite input), so results never degrade silently.
    """
    import cupy as cp
    a = cp.asarray(a, dtype=cp.complex128)
    b = cp.asarray(b, dtype=cp.complex128)
    if a.ndim < 3 or a.ndim != b.ndim or a.shape[:-2] != b.shape[:-2] or a.size == 0:
        return batched_solve_native(a, b, bad_flag=bad_flag)
    out_shape = b.shape
    n = a.shape[-1]
    a = a.reshape(-1, n, n)
    b = b.reshape(-1, n, b.shape[-1])
    bs = a.shape[0]
    nrhs = b.shape[-1]
    a_col = cp.ascontiguousarray(a.transpose(0, 2, 1))
    b_col = cp.ascontiguousarray(b.transpose(0, 2, 1))   # (bs, nrhs, n)
    x_col = cp.empty_like(b_col)
    good = cp.empty((bs,), dtype=bool)
    shape = _OzakiShape(nrhs, n, n, max(schedule))
    chunk = _ozaki_chunk(shape, bs)
    flags = cp.zeros(bs, cp.int32) if isinstance(bad_flag, tuple) else None
    retried = 0
    for lo in range(0, bs, chunk):
        hi = min(bs, lo + chunk)
        xs, gs, nr = _solve_mixed_chunk(a_col[lo:hi], b_col[lo:hi], schedule, rho_max, tol,
                                        extra_steps, None if flags is None else flags[lo:hi])
        x_col[lo:hi] = xs
        good[lo:hi] = gs
        retried += nr
    bad_idx = cp.nonzero(~good)[0]                       # the single host sync
    nbad = int(bad_idx.size)
    MIXED_STATS["solves"] += 1
    MIXED_STATS["slices"] += bs
    MIXED_STATS["fallback_slices"] += nbad
    MIXED_STATS["retry_slices"] += retried
    if nbad > MIXED_RETRY_LIMIT * bs:
        # Poorly conditioned family of matrices: native fallback is firing too
        # often at this width, so run the next MIXED_COOLDOWN solves natively.
        _MIXED_COOLDOWN[n] = MIXED_COOLDOWN
    if nbad:
        flag = bad_flag
        if flags is not None:
            # The native fallback operates on compact indices, which need
            # not coincide with either the original pairs or the samples.
            native = cp.zeros(nbad, cp.int32)
            flag = (native, 1)
        sub = batched_solve_native(a[bad_idx], b[bad_idx], bad_flag=flag)
        x_col[bad_idx] = sub.transpose(0, 2, 1)
        if flags is not None:
            flags[bad_idx] = native
    if flags is not None:
        retry, pairs = bad_flag
        retry |= flags.reshape(len(retry), pairs).max(axis=1)
    return x_col.transpose(0, 2, 1).reshape(out_shape)
