"""Native batched cuDSS solves over a shared sparse pattern.

The cuDSS ``UBATCH_SIZE`` interface factors a whole batch of sparse matrices
that share one CSR structure in a single call.  This module wraps that
interface with:

* one shared symbolic ``ANALYSIS`` phase per (pattern, batch size, RHS width);
* batched ``FACTORIZATION`` followed by ``REFACTORIZATION`` + ``SOLVE`` on
  repeated calls;
* automatic batch chunking when GPU memory is tight, with OOM retry;
* both complex128 and complex64 value types;
* deterministic cleanup of all cuDSS/CUDA descriptors.

It also contains the small uniform-pattern assembly helpers used by
``Scan`` for Kwant scattering systems on the general path.  Those helpers
reuse Kwant's own ``_make_linear_sys`` equations (including its propagating
mode RHS convention) and pad varying mode counts into a common RHS shape so a
sweep over energies or parameters still shares one CSR pattern.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import ExitStack
import os

import numpy as np

from . import cudss_residual, routing
from .expressions import point_key

# CUDA data type values used by the cuDSS C API.
CUDA_R_32I = 10
CUDA_C_64F = 5
CUDA_C_32F = 4

# Mixed-precision iterative refinement parameters (FP32 cuDSS factor + FP64
# residual/update outside cuDSS).
_MIXED_IR_MAX_STEPS = 4
# Refine to <=1e-11 relative residual with a small margin; summing several
# unit-transmission channels can amplify a 1e-11 residual into ~1e-10 in T.
_MIXED_IR_TOL = 5e-12
_MIXED_FALLBACK_RESIDUAL_TOL = 1e-9
_MIXED_FALLBACK_UNITARITY_TOL = 1e-8

_CSR_RESIDUAL_SOURCE = r"""
#include <cupy/complex.cuh>
using Z = complex<double>;

extern "C" __global__ void csr_residual_complex128(
        const Z* __restrict__ data,
        const int* __restrict__ indptr,
        const int* __restrict__ indices,
        const Z* __restrict__ x,
        const Z* __restrict__ b,
        Z* __restrict__ r,
        int n, int nrhs) {
    const int bc = blockIdx.x;
    const int batch = bc / nrhs;
    const int col = bc - batch * nrhs;
    const int row = blockIdx.y * blockDim.x + threadIdx.x;
    if (row >= n) return;
    const long long nnz = (long long)indptr[n];
    const long long aoff = (long long)batch * nnz;
    const long long xoff = ((long long)batch * nrhs + col) * n;
    const int start = indptr[row];
    const int stop = indptr[row + 1];
    Z acc = Z(0.0, 0.0);
    for (int p = start; p < stop; ++p) {
        acc += data[aoff + p] * x[xoff + indices[p]];
    }
    r[xoff + row] = b[xoff + row] - acc;
}
"""

_CSR_RESIDUAL_KERNELS = {}


def _csr_residual_kernel(cp):
    dev = cp.cuda.Device().id
    kernel = _CSR_RESIDUAL_KERNELS.get(dev)
    if kernel is None:
        kernel = cp.RawKernel(_CSR_RESIDUAL_SOURCE,
                              "csr_residual_complex128")
        _CSR_RESIDUAL_KERNELS[dev] = kernel
    return kernel


def _csr_residual(cp, data, indptr, indices, x, b, r, n, nrhs):
    """Overwrite ``r`` with ``b - A @ x`` for a complex128 CSR batch.

    All arrays are contiguous with shapes ``data (B, nnz)``,
    ``x/b/r (B, nrhs, n)`` and ``indptr/indices`` the shared CSR pattern.
    """
    kernel = _csr_residual_kernel(cp)
    row_tiles = (int(n) + 255) // 256
    grid = (int(x.shape[0]) * int(nrhs), row_tiles)
    kernel(grid, (256,), (data, indptr, indices, x, b, r,
                          np.int32(n), np.int32(nrhs)))


def _cudss():
    """Import the low-level cuDSS bindings, or return None when unavailable."""
    try:
        import cupy as cp  # noqa: F401
        # Load CUDA datatype bindings before cuDSS descriptors are created.
        from nvmath.bindings import cudss
        try:
            from nvmath.bindings import cycublas as _  # noqa: F401
        except Exception:
            pass
        try:
            from .cuda_lane import prepare_status
            prepare_status()
        except Exception:
            pass
        return cudss
    except Exception:
        return None


def cudss_available():
    """Return True if CuPy and the low-level cuDSS bindings are importable."""
    if _cudss() is None:
        return False
    try:
        import cupy as cp
        cp.cuda.runtime.getDeviceCount()
        return True
    except Exception:
        return False


available = cudss_available


def _is_cupy(arr):
    return type(arr).__module__.startswith("cupy")


def _is_oom(exc):
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return (isinstance(exc, MemoryError) or "outofmemory" in name
            or "out of memory" in msg or "memory allocation" in msg
            or "cuda_error_out_of_memory" in msg or "alloc failed" in msg)


class _Session:
    """One cuDSS handle bound to a fixed CSR pattern and UBATCH_SIZE."""

    def __init__(self, cudss, cp, indptr_g, indices_g, n, nnz, nrhs,
                 dtype, chunk, *, matching=False, ir_steps=0, ir_tol=0.0,
                 pivot_epsilon=0.0):
        self.cudss = cudss
        self.cp = cp
        self.n = int(n)
        self.nnz = int(nnz)
        self.nrhs = int(nrhs)
        self.dtype = np.dtype(dtype)
        self.chunk = int(chunk)
        self.handle = None
        self.config = None
        self.data = None
        self.mat_a = None
        self.mat_b = None
        self.mat_x = None
        self.vals = None
        self.rhs = None
        self.x = None
        self.factored = False
        self.analyzed = False
        try:
            self.vals = cp.zeros((self.chunk, self.nnz), dtype=self.dtype)
            self.rhs = cp.zeros((self.chunk, self.nrhs, self.n), dtype=self.dtype)
            self.x = cp.zeros((self.chunk, self.nrhs, self.n), dtype=self.dtype)
            self.handle = cudss.create()
            self.config = cudss.config_create()
            self.data = cudss.data_create(self.handle)
            ub = np.array([self.chunk], dtype=np.int32)
            cudss.config_set(self.config, cudss.ConfigParam.UBATCH_SIZE,
                             ub.ctypes.data, ub.nbytes)
            # Matching is not supported together with UBATCH_SIZE > 1 on
            # cuDSS 0.7 / nvmath 1.1.  Single-matrix fallback sessions can use
            # maximum minimum-diagonal matching; batched sessions rely on
            # cuDSS iterative refinement instead.
            if matching and hasattr(cudss, "MatchingAlg"):
                match = np.array([cudss.MatchingAlg.MAX_MIN_DIAG],
                                 dtype=np.int32)
                cudss.config_set(self.config, cudss.ConfigParam.MATCHING_ALG,
                                 match.ctypes.data, match.nbytes)
            if pivot_epsilon:
                pe = np.array([float(pivot_epsilon)], dtype=np.float64)
                cudss.config_set(self.config, cudss.ConfigParam.PIVOT_EPSILON,
                                 pe.ctypes.data, pe.nbytes)
            if ir_steps is not None:
                ir = np.array([int(ir_steps)], dtype=np.int32)
                cudss.config_set(self.config, cudss.ConfigParam.IR_N_STEPS,
                                 ir.ctypes.data, ir.nbytes)
            if ir_tol:
                tol = np.array([float(ir_tol)], dtype=np.float64)
                cudss.config_set(self.config, cudss.ConfigParam.IR_TOL,
                                 tol.ctypes.data, tol.nbytes)
            vtype = CUDA_C_64F if self.dtype == np.complex128 else CUDA_C_32F
            if self.dtype not in (np.dtype(np.complex128), np.dtype(np.complex64)):
                raise ValueError(f"Unsupported batched cuDSS dtype {self.dtype}")
            self.mat_a = cudss.matrix_create_csr(
                self.n, self.n, self.nnz,
                indptr_g.data.ptr, 0, indices_g.data.ptr,
                self.vals.data.ptr, CUDA_R_32I, CUDA_R_32I, vtype,
                cudss.MatrixType.GENERAL, cudss.MatrixViewType.FULL,
                cudss.IndexBase.ZERO,
            )
            self.mat_b = cudss.matrix_create_dn(
                self.n, self.nrhs, self.n, self.rhs.data.ptr, vtype,
                cudss.Layout.COL_MAJOR,
            )
            self.mat_x = cudss.matrix_create_dn(
                self.n, self.nrhs, self.n, self.x.data.ptr, vtype,
                cudss.Layout.COL_MAJOR,
            )
        except BaseException:
            self.close()
            raise

    def factor(self, count):
        """Run ANALYSIS (once) followed by FACTORIZATION/REFACTORIZATION."""
        cudss = self.cudss
        if count < self.chunk:
            self.vals[count:].fill(0)
            self.rhs[count:].fill(0)
        if not self.analyzed:
            # With UBATCH_SIZE=1 cuDSS peeks at the numeric values during
            # ANALYSIS, so run symbolic analysis only after the first valid
            # batch has been uploaded.
            cudss.execute(self.handle, cudss.Phase.ANALYSIS, self.config,
                          self.data, self.mat_a, self.mat_x, self.mat_b)
            self.analyzed = True
        if not self.factored:
            cudss.execute(self.handle, cudss.Phase.FACTORIZATION,
                          self.config, self.data, self.mat_a, self.mat_x,
                          self.mat_b)
            self.factored = True
        else:
            cudss.execute(self.handle, cudss.Phase.REFACTORIZATION,
                          self.config, self.data, self.mat_a, self.mat_x,
                          self.mat_b)

    def solve_only(self, count):
        """Run SOLVE against the cached factorization and synchronize."""
        self.cudss.execute(self.handle, self.cudss.Phase.SOLVE, self.config,
                           self.data, self.mat_a, self.mat_x, self.mat_b)
        self.cp.cuda.Stream.null.synchronize()

    def run(self, count):
        self.factor(count)
        self.solve_only(count)

    def close(self):
        cudss = self.cudss
        if cudss is not None:
            for attr in ("mat_a", "mat_b", "mat_x"):
                ptr = getattr(self, attr, None)
                if ptr is not None:
                    try:
                        cudss.matrix_destroy(ptr)
                    except Exception:
                        pass
                    setattr(self, attr, None)
            data, handle = self.data, self.handle
            if data is not None and handle is not None:
                try:
                    cudss.data_destroy(handle, data)
                except Exception:
                    pass
            self.data = None
            config = self.config
            if config is not None:
                try:
                    cudss.config_destroy(config)
                except Exception:
                    pass
            self.config = None
            if handle is not None:
                try:
                    cudss.destroy(handle)
                except Exception:
                    pass
            self.handle = None
        self.vals = self.rhs = self.x = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class BatchedCUDSS:
    """Reusable uniform-pattern batched cuDSS solver.

    Parameters
    ----------
    indptr, indices : array-like
        Shared CSR row starts (length n + 1) and column indices (length nnz).
        Both are stored on the GPU as ``int32``.
    n : int, optional
        Matrix dimension (inferred from ``indptr``).
    dtype : numpy dtype
        ``complex128`` or ``complex64``.
    device : int, optional
        CUDA device index; current device is used when omitted.
    max_chunk : int, optional
        Optional hard cap on the cuDSS batch size.
    """

    def __init__(self, indptr, indices, n=None, *, dtype=np.complex128,
                 device=None, max_chunk=None, ir_steps=None):
        cudss = _cudss()
        if cudss is None:
            raise ImportError("cuDSS bindings are unavailable")
        import cupy as cp
        self.cp = cp
        self.cudss = cudss
        self.device = cp.cuda.Device(device).id if device is not None else cp.cuda.Device().id
        indptr = np.ascontiguousarray(indptr, dtype=np.int32)
        indices = np.ascontiguousarray(indices, dtype=np.int32)
        if indptr.ndim != 1 or int(indptr[0]) != 0:
            raise ValueError("indptr must be a 1D CSR array starting at zero")
        if n is None:
            n = len(indptr) - 1
        if len(indptr) != int(n) + 1:
            raise ValueError("indptr length must equal n + 1")
        self.n = int(n)
        self.indptr = indptr
        self.indices = indices
        self.nnz = int(len(indices))
        self.dtype = np.dtype(dtype)
        if self.dtype not in (np.dtype(np.complex128), np.dtype(np.complex64)):
            raise ValueError(f"Expected complex128 or complex64, got {dtype}")
        if int(indptr[-1]) != self.nnz:
            raise ValueError("indptr[-1] must equal the number of stored entries")
        self.max_chunk = None if max_chunk is None else max(1, int(max_chunk))
        # The scattering API promotes FP64 from 0 to 1 steps on a unitarity
        # failure and FP32 from 0 to 1 to 2. Even with an explicit step count,
        # always check FP64 residuals before extracting the contact rows.
        env_ir = os.environ.get("KWANTGPU_CUDSS_IR_STEPS")
        if ir_steps is not None:
            self.ir_steps = int(ir_steps)
            self.ir_adaptive = False
        elif env_ir is not None and env_ir.strip() != "":
            self.ir_steps = int(env_ir)
            self.ir_adaptive = False
        else:
            self.ir_steps = 0
            self.ir_adaptive = True
        self._indptr_g = cp.asarray(indptr)
        self._indices_g = cp.asarray(indices)
        self._sessions = OrderedDict()

    def _choose_chunk(self, batch, nrhs, chunk_bytes, max_chunk=None,
                      mixed=False):
        itemsize = self.dtype.itemsize
        if mixed:
            # FP32 cuDSS factor workspace plus complex128 A/B/X/R buffers
            # used by the external iterative refinement loop.
            per_batch = max(
                1,
                (17 * self.nnz + 2 * int(nrhs) * self.n) * itemsize
                + (self.nnz + 4 * int(nrhs) * self.n) * 16,
            )
        else:
            # Matrix values plus factor workspace plus RHS/X buffers.  The
            # factor multiplier is intentionally conservative; an OOM still
            # shrinks it.
            per_batch = max(1, (17 * self.nnz + 2 * int(nrhs) * self.n) * itemsize)
        if chunk_bytes is not None:
            limit = max(1, int(chunk_bytes) // per_batch)
        else:
            free = int(self.cp.cuda.runtime.memGetInfo()[0])
            usable = max(1, int(max(0, free - (512 * 2**20)) * 0.45))
            limit = max(1, usable // per_batch)
        if max_chunk is not None:
            limit = min(int(limit), max(1, int(max_chunk)))
        if self.max_chunk is not None:
            limit = min(limit, self.max_chunk)
        limit = max(1, min(int(batch), limit, 4096))
        n_chunks = (int(batch) + limit - 1) // max(1, limit)
        return max(1, (int(batch) + n_chunks - 1) // n_chunks)

    def _session(self, chunk, nrhs, *, steps=None):
        steps = self.ir_steps if steps is None else steps
        key = (int(chunk), int(nrhs), int(steps))
        session = self._sessions.get(key)
        if session is not None:
            self._sessions.move_to_end(key)
            return session
        # Keep only a few live analyses so changing batch widths cannot pin
        # unbounded GPU memory.
        while len(self._sessions) >= 4:
            _, old = self._sessions.popitem(last=False)
            old.close()
        # Batched cuDSS does not support matching on this stack.  Callers
        # validate S-matrix unitarity and promote adaptive refinement when
        # needed.  cuDSS documents a single-precision pivot-epsilon default of
        # 1e-5; use that for complex64 unless overridden explicitly.
        pe_default = _pivot_epsilon_default(self.dtype)
        session = _Session(self.cudss, self.cp, self._indptr_g, self._indices_g,
                           self.n, self.nnz, nrhs, self.dtype, chunk,
                           matching=False, ir_steps=int(steps),
                           ir_tol=0.0, pivot_epsilon=pe_default)
        self._sessions[key] = session
        return session

    def set_ir_steps(self, ir_steps, *, adaptive=None):
        """Switch the refinement step count and drop incompatible sessions."""
        ir_steps = int(ir_steps)
        if ir_steps != self.ir_steps:
            for s in list(self._sessions.values()):
                s.close()
            self._sessions.clear()
            self.ir_steps = ir_steps
        self.ir_adaptive = (False if adaptive is None else bool(adaptive))

    def _check_fp64(self, session, count, steps):
        """Test full solutions before selecting contact rows. Refine only rejects."""
        if self.dtype != np.complex128:
            return
        a, b, x = session.vals[:count], session.rhs[:count], session.x[:count]
        ia, ja = self._indptr_g, self._indices_g
        scores = cudss_residual.relative(a, ia, ja, x, b).get()
        bad = np.flatnonzero(~(scores <= cudss_residual.LIMIT))
        if not len(bad):
            return
        if not routing.retry_enabled():
            return bad
        if not steps:
            # Matching is unavailable for a uniform batch. Use a separate
            # session so a single outlier does not change future solves.
            self.refined += len(bad)
            retry = self._session(len(bad), session.nrhs, steps=1)
            ids = self.cp.asarray(bad)
            retry.vals[:] = a[ids]
            retry.rhs[:] = b[ids]
            try:
                retry.run(len(bad))
                self._check_fp64(retry, len(bad), 1)
            except Exception as exc:
                if not cudss_residual.ir_failed(exc):
                    raise
                # A failed refinement should never move the other members
                # of the original chunk onto the single-system path.
                self.stock_retries += len(bad)
                for i in bad:
                    x[i].set(cudss_residual.stock(a[i], ia, ja, b[i]))
            else:
                x[ids] = retry.x
        else:
            # Reuse the current factors for another correction on a compact
            # failed group. Keep the original equations and all prior limits.
            if self.ir_adaptive and session.chunk == count:
                # Keep accepted rows bitwise intact if only part of the
                # compact group needs another correction.
                previous = x.copy()
                original = b.copy()
                try:
                    _csr_residual(self.cp, a, ia, ja, previous, original, b,
                                  self.n, session.nrhs)
                    session.solve_only(count)
                    if len(bad) == count:
                        x += previous
                    else:
                        ids = self.cp.asarray(bad)
                        previous[ids] += x[ids]
                        x[:] = previous
                finally:
                    b[:] = original
                scores = cudss_residual.relative(a, ia, ja, x, b).get()
                bad = np.flatnonzero(~(scores <= cudss_residual.LIMIT))
            self.stock_retries += len(bad)
            for i in bad:
                x[i].set(cudss_residual.stock(a[i], ia, ja, b[i]))
        return bad

    def _refine_rows(self, values, rhs, rows, *, ids=None, chunk_bytes=None, stock=False):
        """Solve only rejected rows, keeping the full-batch analysis intact."""
        cp = self.cp

        class Subset:
            nrhs = rhs.nrhs

            def __call__(self, buf, start, stop):
                for j, i in enumerate(ids[start:stop]):
                    rhs(buf[j:j+1], int(i), int(i)+1)

        if stock:
            assert ids is not None
            selected = []
            b = cp.empty((1, rhs.nrhs, self.n), dtype=self.dtype)
            for i in ids:
                b.fill(0)
                rhs(b, int(i), int(i)+1)
                x = cudss_residual.stock(cp.asarray(values[i]), self._indptr_g,
                                         self._indices_g, b[0])
                selected.append(x[:, rows])
            return np.stack(selected)
        previous = self.ir_steps
        try:
            self.ir_steps = 1
            if ids is not None:
                values, rhs_selected = values[ids], Subset()
            else:
                rhs_selected = rhs
            return self.solve(values, rhs_selected, rows=rows, chunk_bytes=chunk_bytes)
        finally:
            self.ir_steps = previous

    def _solve_chunked(self, values, rhs, batch, nrhs, rows_g, chunk):
        cp = self.cp
        out_parts = []
        for start in range(0, batch, chunk):
            stop = min(batch, start + chunk)
            count = stop - start
            session = self._session(chunk, nrhs)
            vb = session.vals[:count]
            if callable(values):
                vb.fill(0)
                values(vb, start, stop)
            else:
                v = values[start:stop]
                if _is_cupy(v):
                    cp.copyto(vb, cp.ascontiguousarray(v, dtype=self.dtype))
                else:
                    vb.set(np.ascontiguousarray(v, dtype=self.dtype))
            rb = session.rhs[:count]
            if callable(rhs):
                rb.fill(0)
                rhs(rb, start, stop)
            else:
                b = rhs[start:stop]
                if _is_cupy(b):
                    cp.copyto(rb, cp.ascontiguousarray(b, dtype=self.dtype))
                else:
                    rb.set(np.ascontiguousarray(b, dtype=self.dtype))
            session.run(count)
            bad = self._check_fp64(session, count, self.ir_steps)
            if bad is not None:
                self._residual_ids.extend((start + bad).tolist())
            if rows_g is None:
                x = session.x[:count]
            else:
                x = cp.take(session.x[:count], rows_g, axis=2)
            out_parts.append(x.get())
        if len(out_parts) == 1:
            return out_parts[0]
        return np.concatenate(out_parts, axis=0)

    def _solve_single_fallback(self, values, rhs, batch, nrhs, rows_g):
        """Refactor one matrix at a time with iterative refinement."""
        cp = self.cp
        ir_steps = max(1, int(self.ir_steps))
        pe_default = _pivot_epsilon_default(self.dtype)
        session = _Session(self.cudss, self.cp, self._indptr_g,
                           self._indices_g, self.n, self.nnz, nrhs,
                           self.dtype, 1, matching=False,
                           ir_steps=ir_steps, ir_tol=0.0,
                           pivot_epsilon=pe_default)
        parts = []
        try:
            for b in range(batch):
                vb = session.vals[:1]
                if callable(values):
                    vb.fill(0)
                    values(vb, b, b + 1)
                else:
                    v = values[b:b + 1]
                    if _is_cupy(v):
                        cp.copyto(vb, cp.ascontiguousarray(v, dtype=self.dtype))
                    else:
                        vb.set(np.ascontiguousarray(v, dtype=self.dtype))
                rb = session.rhs[:1]
                if callable(rhs):
                    rb.fill(0)
                    rhs(rb, b, b + 1)
                else:
                    r = rhs[b:b + 1]
                    if _is_cupy(r):
                        cp.copyto(rb, cp.ascontiguousarray(r, dtype=self.dtype))
                    else:
                        rb.set(np.ascontiguousarray(r, dtype=self.dtype))
                try:
                    session.run(1)
                except Exception as exc:
                    if self.dtype != np.complex128 or not cudss_residual.ir_failed(exc):
                        raise
                    self.stock_retries += 1
                    session.x[0].set(cudss_residual.stock(
                        vb[0], self._indptr_g, self._indices_g, rb[0]))
                else:
                    self._check_fp64(session, 1, ir_steps)
                if rows_g is None:
                    x = session.x[:1]
                else:
                    x = cp.take(session.x[:1], rows_g, axis=2)
                parts.append(x.get())
        finally:
            session.close()
        if len(parts) == 1:
            return parts[0]
        return np.concatenate(parts, axis=0)

    def solve(self, values, rhs, *, rows=None, chunk_bytes=None):
        """Factor and solve a batch of systems with a shared CSR pattern.

        ``values`` has shape ``(B, nnz)``; ``rhs`` has shape
        ``(B, nrhs, n)`` and is C-contiguous (so each batch slice is a
        column-major ``(n, nrhs)`` matrix as cuDSS expects).  Either input may
        also be a callable ``fill(buffer, start, stop)`` that fills a device
        buffer slice in place.  Returns a host NumPy array of shape
        ``(B, nrhs, n)`` or ``(B, nrhs, len(rows))`` when ``rows`` is given.
        """
        cp = self.cp
        self.refined = self.stock_retries = 0
        self._residual_ids = []
        if not callable(values):
            if not hasattr(values, "shape") or values.ndim != 2:
                raise ValueError("values must have shape (B, nnz)")
            batch = int(values.shape[0])
            if int(values.shape[1]) != self.nnz:
                raise ValueError("values second dimension must equal nnz")
        else:
            batch = getattr(values, "batch", None)
            if batch is None:
                raise ValueError("values callable must provide a batch attribute")
            batch = int(batch)
        if not callable(rhs):
            if not hasattr(rhs, "shape") or rhs.ndim != 3:
                raise ValueError("rhs must have shape (B, nrhs, n)")
            if batch is None:
                batch = int(rhs.shape[0])
            if int(rhs.shape[0]) != batch:
                raise ValueError("values and rhs batch dimensions differ")
            if int(rhs.shape[2]) != self.n:
                raise ValueError("rhs last dimension must equal n")
            nrhs = int(rhs.shape[1])
        else:
            nrhs = getattr(rhs, "nrhs", None)
            if nrhs is None:
                raise ValueError("rhs callable must provide an nrhs attribute")
            nrhs = int(nrhs)
        if batch <= 0:
            return np.empty((0, nrhs, 0 if rows is None else len(rows)), self.dtype)
        if nrhs <= 0:
            if rows is None:
                return np.empty((batch, 0, self.n), self.dtype)
            return np.empty((batch, 0, len(rows)), self.dtype)

        rows_arr = None if rows is None else np.asarray(rows, dtype=np.intp)
        rows_g = None if rows_arr is None else cp.asarray(rows_arr)
        forced = None
        while True:
            chunk = self._choose_chunk(batch, nrhs, chunk_bytes,
                                       max_chunk=forced)
            try:
                return self._solve_chunked(values, rhs, batch, nrhs, rows_g,
                                           chunk)
            except BaseException as exc:
                if _is_oom(exc):
                    if chunk <= 1:
                        raise
                    forced = max(1, chunk // 2)
                    for s in list(self._sessions.values()):
                        s.close()
                    self._sessions.clear()
                    try:
                        cp.get_default_memory_pool().free_all_blocks()
                    except Exception:
                        pass
                    continue
                if routing.retry_enabled() and cudss_residual.ir_failed(exc):
                    # Retry one matrix at a time with refinement.
                    for s in list(self._sessions.values()):
                        s.close()
                    self._sessions.clear()
                    self.last_fallback = True
                    return self._solve_single_fallback(
                        values, rhs, batch, nrhs, rows_g)
                raise

    @staticmethod
    def _empty_mixed_info():
        return {
            "residual": np.empty(0, dtype=np.float64),
            "ok_residual": np.empty(0, dtype=bool),
            "steps": 0,
            "steps_per_sample": np.empty(0, dtype=np.intp),
        }

    def _solve_mixed_chunked(self, values, rhs, batch, nrhs, rows_g, chunk, *,
                             max_steps, ir_tol, stall_tol):
        cp = self.cp
        out_parts = []
        residual_parts = []
        step_parts = []
        for start in range(0, batch, chunk):
            stop = min(batch, start + chunk)
            count = stop - start
            # Keep exact complex128 matrix values for the FP64 residual.
            if callable(values):
                a64 = cp.zeros((count, self.nnz), dtype=cp.complex128)
                values(a64, start, stop)
            else:
                v = values[start:stop]
                if _is_cupy(v):
                    a64 = cp.ascontiguousarray(v, dtype=cp.complex128)
                else:
                    a64 = cp.asarray(np.ascontiguousarray(v, dtype=np.complex128))
            session = self._session(chunk, nrhs)
            vb = session.vals[:count]
            cp.copyto(vb, cp.ascontiguousarray(a64, dtype=session.dtype))
            session.factor(count)

            if callable(rhs):
                b64 = cp.zeros((count, nrhs, self.n), dtype=cp.complex128)
                rhs(b64, start, stop)
            else:
                r_in = rhs[start:stop]
                if _is_cupy(r_in):
                    b64 = cp.ascontiguousarray(r_in, dtype=cp.complex128)
                else:
                    b64 = cp.asarray(
                        np.ascontiguousarray(r_in, dtype=np.complex128))

            # Initial solve in the FP32 working precision, then cast to FP64.
            cp.copyto(session.rhs[:count],
                      cp.ascontiguousarray(b64, dtype=session.dtype))
            session.solve_only(count)
            x64 = cp.ascontiguousarray(session.x[:count], dtype=cp.complex128)
            res64 = cp.empty_like(b64)
            steps = np.zeros(count, dtype=np.intp)
            step = 0
            while True:
                _csr_residual(cp, a64, self._indptr_g, self._indices_g,
                              x64, b64, res64, self.n, nrhs)
                rnorm = cp.sqrt(cp.sum(
                    cp.abs(res64).reshape(count, -1) ** 2, axis=1))
                bnorm = cp.sqrt(cp.sum(
                    cp.abs(b64).reshape(count, -1) ** 2, axis=1))
                safe_b = cp.where(bnorm > 0, bnorm, 1.0)
                rel = cp.where(
                    bnorm > 0,
                    rnorm / safe_b,
                    cp.where(rnorm == 0, 0.0, cp.inf),
                )
                rel_host = np.asarray(cp.asnumpy(rel), dtype=np.float64)
                if step >= max_steps:
                    break
                active = np.isfinite(rel_host) & (rel_host > ir_tol)
                if not np.any(active):
                    break
                inactive_g = None
                if not np.all(active):
                    inactive_g = cp.asarray(~active)
                    res64[inactive_g] = 0
                cp.copyto(session.rhs[:count],
                          cp.ascontiguousarray(res64, dtype=session.dtype))
                session.solve_only(count)
                delta = cp.ascontiguousarray(session.x[:count],
                                             dtype=cp.complex128)
                if inactive_g is not None:
                    delta[inactive_g] = 0
                x64 += delta
                steps[active] += 1
                step += 1

            if rows_g is None:
                out = x64.get()
            else:
                out = cp.take(x64, rows_g, axis=2).get()
            out_parts.append(out)
            residual_parts.append(rel_host)
            step_parts.append(steps)

        sol = (out_parts[0] if len(out_parts) == 1
               else np.concatenate(out_parts, axis=0))
        residual = (residual_parts[0] if len(residual_parts) == 1
                    else np.concatenate(residual_parts))
        steps_per_sample = (step_parts[0] if len(step_parts) == 1
                            else np.concatenate(step_parts))
        residual = np.asarray(residual, dtype=np.float64)
        info = {
            "residual": residual,
            "ok_residual": np.isfinite(residual) & (residual <= stall_tol),
            "steps": int(steps_per_sample.max()) if steps_per_sample.size else 0,
            "steps_per_sample": steps_per_sample,
        }
        return sol, info

    def solve_mixed(self, values, rhs, *, rows=None, chunk_bytes=None,
                    max_steps=_MIXED_IR_MAX_STEPS, ir_tol=_MIXED_IR_TOL,
                    stall_tol=_MIXED_FALLBACK_RESIDUAL_TOL):
        """Solve ``A x = b`` with an FP32 cuDSS factor and FP64 IR outside cuDSS.

        ``values`` and ``rhs`` are exact (normally complex128) inputs; the
        session factors ``A`` in its working precision (complex64 for mixed
        mode), then refines the solution using an FP64 sparse residual
        ``R = B - A X`` and correction solves that reuse the cached factors.
        Returns ``(solution, info)`` where ``info`` reports the final relative
        residuals, per-sample refinement step counts, and an ``ok_residual``
        mask for caller-driven native FP64 fallback.
        """
        cp = self.cp
        if not callable(values):
            if not hasattr(values, "shape") or values.ndim != 2:
                raise ValueError("values must have shape (B, nnz)")
            batch = int(values.shape[0])
            if int(values.shape[1]) != self.nnz:
                raise ValueError("values second dimension must equal nnz")
        else:
            batch = getattr(values, "batch", None)
            if batch is None:
                raise ValueError("values callable must provide a batch attribute")
            batch = int(batch)
        if not callable(rhs):
            if not hasattr(rhs, "shape") or rhs.ndim != 3:
                raise ValueError("rhs must have shape (B, nrhs, n)")
            if int(rhs.shape[0]) != batch:
                raise ValueError("values and rhs batch dimensions differ")
            if int(rhs.shape[2]) != self.n:
                raise ValueError("rhs last dimension must equal n")
            nrhs = int(rhs.shape[1])
        else:
            nrhs = getattr(rhs, "nrhs", None)
            if nrhs is None:
                raise ValueError("rhs callable must provide an nrhs attribute")
            nrhs = int(nrhs)
        nrows = 0 if rows is None else len(rows)
        if batch <= 0:
            return np.empty((0, nrhs, nrows), np.complex128), \
                self._empty_mixed_info()
        if nrhs <= 0:
            return np.empty((batch, 0, self.n if rows is None else nrows),
                            np.complex128), self._empty_mixed_info()

        rows_arr = None if rows is None else np.asarray(rows, dtype=np.intp)
        rows_g = None if rows_arr is None else cp.asarray(rows_arr)
        forced = None
        while True:
            chunk = self._choose_chunk(batch, nrhs, chunk_bytes,
                                       max_chunk=forced, mixed=True)
            try:
                return self._solve_mixed_chunked(
                    values, rhs, batch, nrhs, rows_g, chunk,
                    max_steps=int(max_steps), ir_tol=float(ir_tol),
                    stall_tol=float(stall_tol))
            except BaseException as exc:
                if _is_oom(exc):
                    if chunk <= 1:
                        raise
                    forced = max(1, chunk // 2)
                    for s in list(self._sessions.values()):
                        s.close()
                    self._sessions.clear()
                    try:
                        cp.get_default_memory_pool().free_all_blocks()
                    except Exception:
                        pass
                    continue
                raise

    def close(self):
        for s in list(self._sessions.values()):
            s.close()
        self._sessions.clear()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def solve_batched_csr(indptr, indices, values, rhs, *, dtype=None,
                      chunk_bytes=None, rows=None):
    """Convenience one-shot batched CSR solve (no cross-call reuse)."""
    if dtype is None:
        dtype = np.complex128 if np.asarray(values).dtype == np.complex128 else np.complex64
    solver = BatchedCUDSS(indptr, indices, dtype=dtype)
    try:
        return solver.solve(values, rhs, rows=rows, chunk_bytes=chunk_bytes)
    finally:
        solver.close()


# ---------------------------------------------------------------------------
# Kwant scattering-system assembly (Schur-reduced system, mode RHS)
# ---------------------------------------------------------------------------

def _linear_sys_builder():
    from kwant.solvers.common import SparseSolver

    class _Builder(SparseSolver):
        lhsformat = "csr"
        rhsformat = "csc"

        def _factorized(self, a):
            return a

        def _solve_linear_sys(self, factorized_a, b, kept_vars):
            raise NotImplementedError

    return _Builder()


_BUILDER = None


def _get_builder():
    global _BUILDER
    if _BUILDER is None:
        _BUILDER = _linear_sys_builder()
    return _BUILDER


def _as_csr_matrix(a):
    from scipy import sparse
    if sparse.issparse(a):
        m = a.tocsr()
    else:
        m = sparse.csr_matrix(np.asarray(a))
    m.sum_duplicates()
    m.sort_indices()
    return m


class _Geometry:
    """Static orbital layout and lead interface blocks of a finalized system."""

    def __init__(self, system, params):
        _, norb_raw, _ = system.hamiltonian_submatrix(
            params=params, sparse=True, return_norb=True)
        norb = np.asarray(norb_raw, dtype=np.intp)
        if norb.ndim != 1:
            raise ValueError("Expected one orbital count per site")
        self.norb = norb
        self.n_sites = int(len(norb))
        offsets = np.r_[np.int64(0), np.cumsum(norb, dtype=np.int64)]
        self.offsets = offsets
        self.N = int(offsets[-1])
        self.n_leads = len(system.leads)
        ifaces = []
        for iface_sites in system.lead_interfaces:
            parts = [np.arange(offsets[s], offsets[s + 1], dtype=np.intp)
                     for s in iface_sites]
            ifaces.append(np.concatenate(parts) if parts
                          else np.empty(0, dtype=np.intp))
        self.iface = ifaces
        self.bs = [int(len(x)) for x in ifaces]
        self.starts = (self.N + np.r_[0, np.cumsum(self.bs[:-1])]
                       if self.n_leads else np.empty(0, dtype=np.intp))
        self._sort_order = []
        self._sorted_iface = []
        for arr in ifaces:
            order = np.argsort(arr)
            self._sort_order.append(order)
            self._sorted_iface.append(arr[order])
        self.static_keys = None
        if self.bs:
            parts = []
            for iface in ifaces:
                if len(iface):
                    parts.append((iface[:, None] * np.int64(self.N)
                                  + iface[None, :]).ravel())
            if parts:
                self.static_keys = np.unique(np.concatenate(parts))

    def map_iface_rows(self, lead, rows):
        rows = np.asarray(rows, dtype=np.intp)
        if not len(rows):
            return np.empty(0, dtype=np.intp)
        sorted_i = self._sorted_iface[lead]
        order = self._sort_order[lead]
        idx = np.searchsorted(sorted_i, rows)
        if np.any(idx >= len(sorted_i)) or np.any(sorted_i[idx] != rows):
            raise ValueError("RHS row is not on the lead interface")
        return order[idx]


_GEOM_CACHE = None
try:
    import weakref as _weakref
    _GEOM_CACHE = _weakref.WeakKeyDictionary()
except Exception:
    _GEOM_CACHE = None


def _get_geometry(system, params):
    global _GEOM_CACHE
    geo = None
    if _GEOM_CACHE is not None:
        try:
            geo = _GEOM_CACHE.get(system)
        except TypeError:
            _GEOM_CACHE = None
    if geo is not None:
        return geo
    geo = _Geometry(system, params)
    if _GEOM_CACHE is not None:
        try:
            _GEOM_CACHE[system] = geo
        except TypeError:
            _GEOM_CACHE = None
    return geo


def _csr_combined_keys(indptr, indices, n):
    rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr).astype(np.int64))
    return rows * np.int64(n) + indices.astype(np.int64)


def _normalize_leads(leads, n_leads):
    if leads is None:
        return list(range(n_leads))
    out = list(leads)
    for x in out:
        if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)):
            raise ValueError("Lead lists must contain integers")
    return [int(x) for x in out]


def _pattern_equal(a, b):
    return (a.shape == b.shape
            and np.array_equal(a.indptr, b.indptr)
            and np.array_equal(a.indices, b.indices))


def _sparse_rows_dense(mat, rows):
    if hasattr(mat, "toarray"):
        return np.asarray(mat[rows, :].toarray(), dtype=np.complex128)
    return np.asarray(mat[rows, :], dtype=np.complex128)


def _reduced_point(system, energy, params, *, check_hermiticity,
                   in_leads, out_leads, geometry):
    """Build Kwant's scattering equations condensed onto the system orbitals.

    Kwant's augmented system is [[A, B], [C, D]] where D is the dense lead
    boundary block.  Eliminating the lead amplitudes gives
    ``A_red = A - sum B D^-1 C`` on the N system orbitals, with propagating
    mode RHS columns and exact recovery of the lead-mode amplitudes.
    """
    builder = _get_builder()
    info, lead_info = builder._make_linear_sys(
        system, list(in_leads), float(energy),
        check_hermiticity=bool(check_hermiticity), params=params,
    )
    lhs = _as_csr_matrix(info.lhs)
    N = geometry.N
    if int(info.num_orb) != N or lhs.shape[0] != N + sum(geometry.bs):
        raise ValueError("Unexpected scattering-system layout")
    A = lhs[:N, :N].tocsr()
    A.sum_duplicates()
    A.sort_indices()
    A_keys = _csr_combined_keys(A.indptr, A.indices, N)
    A_data = np.asarray(A.data, dtype=np.complex128)
    n_leads = len(system.leads)
    in_set = set(in_leads)
    out_set = set(out_leads)
    nprop = [len(getattr(lead_info[i], "momenta", [])) // 2
             for i in range(n_leads)]

    sigma_parts = []
    rhs_parts = []
    recovery = []
    for i in range(n_leads):
        iface = geometry.iface[i]
        bs = geometry.bs[i]
        b = int(geometry.starts[i])
        e = b + bs
        if bs == 0:
            continue
        B = lhs[iface, b:e].toarray().astype(np.complex128)
        C = lhs[b:e, iface].toarray().astype(np.complex128)
        D = lhs[b:e, b:e].toarray().astype(np.complex128)
        try:
            DC = np.linalg.solve(D, C)
        except np.linalg.LinAlgError as exc:
            raise ArithmeticError("Singular lead boundary block") from exc
        Sigma = B @ DC
        keys_i = (iface[:, None] * np.int64(N) + iface[None, :]).ravel()
        sigma_parts.append((keys_i, Sigma.ravel()))
        nprop_i = nprop[i]
        H = None
        rred = None
        if i in in_set and nprop_i > 0:
            part = info.rhs[i]
            if part is None:
                top = np.zeros((bs, nprop_i), dtype=np.complex128)
                bot = np.zeros((bs, nprop_i), dtype=np.complex128)
            else:
                top = _sparse_rows_dense(part, iface)
                bot = _sparse_rows_dense(part, slice(b, e))
                if top.shape[1] != nprop_i:
                    raise ValueError("Unexpected RHS column count")
            Drb = np.linalg.solve(D, bot)
            rred = top - B @ Drb
            H = Drb[:nprop_i, :]
            rhs_parts.append((i, iface, rred, nprop_i))
        if i in out_set:
            G = (DC[:nprop_i, :] if nprop_i > 0
                 else np.empty((0, bs), dtype=np.complex128))
            recovery.append((i, iface, G, H, nprop_i))
    # Keep out_leads ordering even though recovery was collected in lead order.
    rec_by_lead = {entry[0]: entry for entry in recovery}
    recovery = [rec_by_lead[i] for i in out_leads if i in rec_by_lead]
    return {
        "A_keys": A_keys,
        "A_data": A_data,
        "sigma_parts": sigma_parts,
        "rhs_parts": rhs_parts,
        "recovery": recovery,
        "lead_info": list(lead_info),
        "nprop": nprop,
        "num_orb": N,
    }


def _union_reduced_pattern(points_red, geometry, extra_keys=()):
    N = geometry.N
    if len(points_red) > 1 and any(
            not np.array_equal(points_red[0]["A_keys"], r["A_keys"])
            for r in points_red[1:]):
        base_keys = np.unique(np.concatenate([r["A_keys"] for r in points_red]))
    else:
        base_keys = points_red[0]["A_keys"]
    parts = []
    if len(base_keys):
        parts.append(base_keys)
    if geometry.static_keys is not None and len(geometry.static_keys):
        parts.append(geometry.static_keys)
    if len(extra_keys):
        parts.append(np.asarray(extra_keys, dtype=np.int64))
    union_keys = np.unique(np.concatenate(parts)) if parts else np.empty(0, dtype=np.int64)
    if len(union_keys):
        rows = (union_keys // np.int64(N)).astype(np.intp)
        counts = np.bincount(rows, minlength=N)
        indptr = np.r_[0, np.cumsum(counts)].astype(np.int32)
        indices = (union_keys % np.int64(N)).astype(np.int32)
    else:
        indptr = np.zeros(N + 1, dtype=np.int32)
        indices = np.empty(0, dtype=np.int32)
    return union_keys, indptr, indices


class _ReducedAssembly:
    """Scatter one shared CSR pattern, keeping only one index map per block."""

    def __init__(self, example, union_keys, geometry):
        self.keys = union_keys
        self.base = example["A_keys"]
        self.base_pos = np.searchsorted(union_keys, self.base)
        # The interface order belongs to the geometry and is independent of
        # energy. Overlaps between different leads are handled sequentially.
        self.blocks = []
        for iface, (keys, _) in zip((a for a in geometry._sorted_iface if len(a)),
                                    example["sigma_parts"], strict=True):
            pos = np.searchsorted(union_keys, keys)
            repeated = np.any(iface[1:] == iface[:-1])
            # Consecutive interface orbitals often occupy a small number of
            # contiguous runs. For a single run use an ordinary strided view.
            if len(pos) and pos[-1] - pos[0] == len(pos)-1 and np.all(np.diff(pos) == 1):
                pos = slice(pos[0], pos[-1]+1)
            self.blocks.append((pos, repeated))

    def fill(self, row, point, *, shared=False):
        row.fill(0)
        pos = self.base_pos
        if not shared and not np.array_equal(self.base, point["A_keys"]):
            # A parameter-dependent hopping may vanish from one CSR row.
            pos = np.searchsorted(self.keys, point["A_keys"])
        row[pos] = point["A_data"]
        for (dst, repeated), (_, values) in zip(self.blocks, point["sigma_parts"], strict=True):
            values = values.astype(row.dtype, copy=False)
            if repeated:
                np.subtract.at(row, dst, values)
            else:
                row[dst] -= values


def _cached_reduced_point(system, energy, params, *, check_hermiticity,
                          in_leads, out_leads, geometry, point_cache):
    key = point_key(params or {}) if point_cache is not None else None
    if key is not None:
        key = float(energy), bool(check_hermiticity), key
        if key in point_cache:
            point_cache.move_to_end(key)
            return point_cache[key]
    value = _reduced_point(
        system, energy, params, check_hermiticity=check_hermiticity,
        in_leads=in_leads, out_leads=out_leads, geometry=geometry)
    if key is not None:
        point_cache[key] = value
        while len(point_cache) > 256:
            point_cache.popitem(last=False)
    return value


def _get_cached_solver(cache, key, indptr, indices, n, dtype, *,
                       ir_steps=None):
    if cache is None:
        solver = BatchedCUDSS(indptr, indices, n, dtype=dtype,
                              ir_steps=ir_steps)
        return solver, True
    solver = cache.get(key)
    if solver is not None:
        cache.move_to_end(key)
        return solver, False
    import cupy as cp
    dev = cp.cuda.Device().id
    solver = BatchedCUDSS(indptr, indices, n, dtype=dtype, device=dev,
                          ir_steps=ir_steps)
    cache[key] = solver
    while len(cache) > 8:
        _, old = cache.popitem(last=False)
        old.close()
    return solver, False


def _lead_info_sector_count(lead_info):
    """Number of transmission-matrix sectors produced by ``SMatrix``."""
    block_sizes = [getattr(info, "block_nmodes", None) for info in lead_info]
    if block_sizes and all(b is not None for b in block_sizes):
        try:
            return int(sum(len(b) for b in block_sizes))
        except TypeError:
            pass
    return int(len(lead_info))


def _two_lead_unitarity_eligible(n_leads, in_l, out_l, check_hermiticity,
                                 lead_infos):
    """Whether the exact 2-terminal unitarity relation may be used.

    Requires a Hermitian two-lead system with the complete 2x2 block
    S-matrix (one sector per lead).  Conservation-law systems with more than
    two sectors (e.g. BdG with separate electron/hole blocks) are excluded
    because their *per-sector* transmissions do not obey the 2x2 relation.
    """
    if not check_hermiticity or int(n_leads) != 2:
        return False
    if len(in_l) != 2 or len(out_l) != 2:
        return False
    if list(in_l) != [0, 1] or list(out_l) != [0, 1]:
        return False
    return all(_lead_info_sector_count(li) == 2 for li in lead_infos)


_FP64_UNITARITY_TOL = 1e-9
_FP32_UNITARITY_TOL = 1e-3


def _pivot_epsilon_default(dtype):
    """Default cuDSS pivot epsilon for a solver dtype.

    cuDSS documents 1e-5 for single precision and 1e-13 for double precision.
    We keep the established 1e-6 for complex128 and use the library's 1e-5
    single-precision default for complex64.  An explicit environment variable
    overrides either choice.
    """
    env = os.environ.get("KWANTGPU_CUDSS_PIVOT_EPSILON")
    if env is not None and env.strip() != "":
        return float(env)
    if np.dtype(dtype) == np.dtype(np.complex64):
        return 1e-5
    return 1e-6


def _unitarity_error(mat):
    """Return ``max|mat^H mat - I|`` (``inf`` for non-finite input)."""
    m = np.asarray(mat)
    if m.ndim != 2:
        return float("inf")
    if m.size == 0:
        return 0.0
    if not np.isfinite(m).all():
        return float("inf")
    gram = m.conj().T @ m
    gram -= np.eye(m.shape[1], dtype=gram.dtype)
    err = float(np.max(np.abs(gram))) if gram.size else 0.0
    return err if np.isfinite(err) else float("inf")


def _mode_currents(system, point, params):
    """Flux of actual Kwant Bloch modes across one cell boundary.

    V is H(0, -1), so the outward-current operator between cells 0 and
    1 is i (V† e^{ik} - h.c.). Keep the off-diagonal overlaps of nearly
    degenerate modes. A large error in the lead basis is not repairable
    by this test. Reject it and let the normal fallback handle the row.
    """
    currents = []
    for lead, modes in zip(system.leads, point["lead_info"]):
        f = modes.wave_functions
        n = f.shape[1] // 2
        if n == 0:
            currents.append(np.zeros((0, 0), complex))
            continue
        v = lead.inter_cell_hopping(params=params, sparse=True)
        if (v.shape != (f.shape[0],)*2 or len(modes.momenta) != 2*n
                or not np.all(modes.velocities[:n] < 0)
                or not np.all(modes.velocities[n:] > 0)):
            return None
        term = (f.conj().T @ (v.conj().T @ f)) * np.exp(1j * modes.momenta)
        current = 1j * (term - term.conj().T)
        ideal = np.diag(np.sign(modes.velocities))
        # In addition to checking the flux, insist on a well-normalized,
        # near-orthogonal channel basis, including opposite directions.
        if not (np.max(abs(current - ideal)) <= np.sqrt(np.finfo(float).eps)
                and np.max(abs(current[:n, n:])) <= _FP64_UNITARITY_TOL):
            return None
        currents.append(current)
    return currents


def _flux_error(data, currents, active_lead=None):
    """Check both the incoming/outgoing metrics and any cross-current."""
    if currents is None:
        return np.inf
    gram = np.zeros((data.shape[1], data.shape[1]), complex)
    cross = np.zeros_like(gram)
    row = col = 0
    for lead, j in enumerate(currents):
        n = len(j)//2
        out = data[row:row+n]
        row += n
        gram += out.conj().T @ (j[n:, n:] @ out)
        if active_lead is None or lead == active_lead:
            sl = slice(col, col+n)
            gram[sl, sl] += j[:n, :n]
            cross[sl] = j[:n, n:] @ out
            col += n
    if (row, col) != data.shape:
        return np.inf
    return max(np.max(abs(gram), initial=0.),
               np.max(abs(gram + cross + cross.conj().T), initial=0.))


def _conservation_bad(data, tol, system, point, params, active_lead, counters):
    error = _unitarity_error(data)
    if error <= tol:
        return False
    # Only inspect small discrepancies which a near-identity change of
    # metric could explain. A large or nonfinite defect always retries.
    if (data.dtype != np.complex128 or tol != _FP64_UNITARITY_TOL
            or not error <= 4 * np.sqrt(np.finfo(float).eps)):
        return True
    # Re-evaluate only rejected rows. No fitting or orthogonalization of S.
    # The full-equation residual is checked separately before mode recovery.
    if "_mode_currents" not in point:
        try:
            point["_mode_currents"] = _mode_currents(system, point, params)
        except (AttributeError, ValueError, TypeError, NotImplementedError, MemoryError):
            point["_mode_currents"] = None
    counters["flux_checks"] += 1
    if _flux_error(data, point["_mode_currents"], active_lead) <= tol:
        counters["flux_passes"] += 1
        return False
    return True


def _warn_stock_flux():
    import warnings
    warnings.warn("Stock Kwant also failed FP64 flux conservation after refinement. "
                  "Check the lead modes and proximity to a channel threshold.",
                  RuntimeWarning, stacklevel=3)


def _unitarity_tolerance(solver):
    return (_FP32_UNITARITY_TOL
            if getattr(solver, "dtype", None) == np.dtype(np.complex64)
            else _FP64_UNITARITY_TOL)


def _needs_ir_validation(solver):
    """Always recheck FP64, even after an explicit refinement step."""
    dtype = getattr(solver, "dtype", None)
    if dtype == np.dtype(np.complex128):
        return True
    if not getattr(solver, "ir_adaptive", False):
        return False
    steps = int(getattr(solver, "ir_steps", 0))
    if dtype == np.dtype(np.complex64):
        return steps <= 2
    return False


def scatter_batch_systems(system, energies, points, *,
                          check_hermiticity=True, in_leads=None,
                          out_leads=None, dtype=None,
                          precision="float64", rows_per_point=False,
                          cache=None, point_cache=None,
                          transmission_only=False, stats=None, retry=True):
    """Solve a batch of Kwant scattering systems with batched cuDSS.

    Returns ``(smatrices, data_by_point)`` where ``smatrices`` is a list of
    ``kwant.solvers.common.SMatrix`` objects.  ``data_by_point`` is exposed for
    callers that only need the raw blocks.  Passing an ``OrderedDict`` as
    ``cache`` reuses symbolic analyses and factorizations across calls.
    With ``transmission_only=True`` the first return value is instead a list
    of sector transmission matrices; on eligible Hermitian two-lead systems
    only one lead's RHS columns are solved and exact unitarity fills in the
    remaining 2x2 entries. With retry=False keep flagged results and report
    (0, point) pairs in stats["flagged_indices"] when stats is supplied.
    """
    if not retry:
        # Enter the same diagnostic scope as Scan before touching any
        # solver or lead cache. The normal entry below does all the work.
        with routing.no_retry() as flags:
            try:
                return scatter_batch_systems(
                    system, energies, points, check_hermiticity=check_hermiticity,
                    in_leads=in_leads, out_leads=out_leads, dtype=dtype,
                    precision=precision, rows_per_point=rows_per_point, cache=cache,
                    point_cache=point_cache, transmission_only=transmission_only, stats=stats)
            finally:
                routing.report_flags(flags, stats)
    from kwant.solvers.common import SMatrix
    import cupy as cp

    n_leads = len(system.leads)
    in_l = _normalize_leads(in_leads, n_leads)
    out_l = _normalize_leads(out_leads, n_leads)
    if not in_l or not out_l:
        raise ValueError("No output is requested.")
    if (np.any(np.diff(in_l) <= 0) or np.any(np.diff(out_l) <= 0)):
        raise ValueError("Lead lists must be sorted and with unique entries.")
    from kwant import system as kwant_system
    if any(lead in in_l or lead in out_l for lead in range(n_leads)
           if kwant_system.is_selfenergy_lead(system.leads[lead])):
        raise ValueError("Self-energy leads cannot appear in scattering matrices")

    mixed = (precision == "mixed")
    cdtype = np.dtype(np.complex64 if precision == "float32" else np.complex128)
    if dtype is not None:
        cdtype = np.dtype(dtype)
    if mixed and cdtype != np.dtype(np.complex128):
        raise ValueError("precision='mixed' requires complex128 results")
    n_pts = len(points)
    geometry = _get_geometry(system, points[0])
    systems = [_cached_reduced_point(
        system, energy, point, check_hermiticity=check_hermiticity,
        in_leads=in_l, out_leads=out_l, geometry=geometry,
        point_cache=point_cache)
        for energy, point in zip(energies, points)]

    groups = OrderedDict()
    if n_pts == 1:
        groups[0] = [0]
    else:
        same_H = all(np.array_equal(systems[0]["A_keys"], s["A_keys"])
                     for s in systems[1:])
        if same_H:
            groups[0] = list(range(n_pts))
        else:
            for i, s in enumerate(systems):
                key = s["A_keys"].tobytes()
                groups.setdefault(key, []).append(i)

    two_lead_shortcut = bool(
        transmission_only and _two_lead_unitarity_eligible(
            n_leads, in_l, out_l, check_hermiticity,
            [s["lead_info"] for s in systems]))
    full_square = bool(
        len(in_l) == n_leads and len(out_l) == n_leads and in_l == out_l)

    out_data = [None] * n_pts
    matrices = [None] * n_pts
    ir_steps_used = None
    mixed_ir_steps_used = None
    fp32_retry_ids = []
    refined = stock_retries = 0
    # Keep only a numerical strategy hint with each exact cached set of
    # equations. Unseen inputs pay no unconditional full-batch IR surcharge.
    adaptive = (routing.retry_enabled() and not mixed and cdtype == np.dtype(np.complex128)
                and not os.environ.get("KWANTGPU_CUDSS_IR_STEPS", "").strip())
    flux = dict(flux_checks=0, flux_passes=0, stock_unitarity_failures=0)
    preemptive = unit_retries = 0
    work = []
    for ids in groups.values():
        known = [i for i in ids if adaptive and systems[i].get("_refine_first")]
        if known:
            skip = set(known)
            work.append((known, True))
            ids = [i for i in ids if i not in skip]
        if ids:
            work.append((ids, False))
    for ids, refine_first in work:
        # Column widths per in-lead across this pattern group.
        col_widths = {}
        for lead in in_l:
            col_widths[lead] = max(
                len(systems[i]["lead_info"][lead].momenta) // 2
                for i in ids)
        if two_lead_shortcut:
            lead_a, lead_b = in_l
            active_lead = (lead_b if col_widths[lead_b] < col_widths[lead_a]
                           else lead_a)
            in_used = [active_lead]
        else:
            active_lead = None
            in_used = list(in_l)
        col_slices = {}
        start = 0
        for lead in in_used:
            col_slices[lead] = (start, col_widths[lead])
            start += col_widths[lead]
        nrhs = start

        union_keys, indptr, indices = _union_reduced_pattern(
            [systems[i] for i in ids], geometry)
        N = geometry.N
        m_pts = len(ids)
        vals = np.empty((m_pts, len(union_keys)), dtype=cdtype)
        assembly = _ReducedAssembly(systems[ids[0]], union_keys, geometry)
        for row, i in zip(vals, ids):
            assembly.fill(row, systems[i], shared=True)

        # Build sparse reduced-RHS scatter arrays (local point index).
        if nrhs > 0:
            pt_parts, row_parts, col_parts, val_parts = [], [], [], []
            for j, i in enumerate(ids):
                for lead, iface, rred, nprop_i in systems[i]["rhs_parts"]:
                    if lead not in col_slices:
                        continue
                    if nprop_i == 0 or not len(iface):
                        continue
                    base_col = col_slices[lead][0]
                    rows_i = np.repeat(iface, nprop_i)
                    cols_i = np.tile(
                        np.arange(base_col, base_col + nprop_i,
                                  dtype=np.intp), len(iface))
                    pt_parts.append(np.full(len(rows_i), j, dtype=np.intp))
                    row_parts.append(rows_i)
                    col_parts.append(cols_i)
                    val_parts.append(rred.ravel())
            if pt_parts:
                pt_idx = np.concatenate(pt_parts)
                row_idx = np.concatenate(row_parts)
                col_idx = np.concatenate(col_parts)
                val_idx = np.concatenate(val_parts).astype(cdtype, copy=False)
                # The outer loop already appends points in increasing j order.
                boundaries = np.searchsorted(pt_idx, np.arange(m_pts + 1))
            else:
                pt_idx = row_idx = col_idx = np.empty(0, dtype=np.intp)
                val_idx = np.empty(0, dtype=cdtype)
                boundaries = np.zeros(m_pts + 1, dtype=np.intp)
        else:
            pt_idx = row_idx = col_idx = np.empty(0, dtype=np.intp)
            val_idx = np.empty(0, dtype=cdtype)
            boundaries = np.zeros(m_pts + 1, dtype=np.intp)

        rows_needed = (np.unique(np.concatenate(
            [geometry.iface[lead] for lead in out_l]))
            if out_l else np.empty(0, dtype=np.intp))
        pos_out = {lead: np.searchsorted(rows_needed, geometry.iface[lead])
                   for lead in out_l}

        if nrhs == 0 or rows_needed.size == 0:
            for j, i in enumerate(ids):
                s = systems[i]
                lead_info_i = s["lead_info"]
                total_out = sum(
                    len(lead_info_i[lead].momenta) // 2 for lead in out_l)
                total_in = sum(
                    len(lead_info_i[lead].momenta) // 2 for lead in in_l)
                data = np.zeros((total_out, total_in), dtype=cdtype)
                out_data[i] = data
                if transmission_only:
                    if two_lead_shortcut:
                        matrices[i] = np.zeros((2, 2), dtype=np.float64)
                    else:
                        sm = SMatrix(
                            data, list(lead_info_i), out_l, in_l,
                            bool(check_hermiticity))
                        matrices[i] = transmissions_from_smatrix(sm)
                else:
                    matrices[i] = SMatrix(
                        data, list(lead_info_i), out_l, in_l,
                        bool(check_hermiticity))
            continue

        class _Rhs:
            def __init__(self, width):
                self.nrhs = int(width)

            def __call__(self, buf, start, stop):
                lo = boundaries[start]
                hi = boundaries[stop]
                if hi <= lo:
                    return
                p = pt_idx[lo:hi] - start
                r = row_idx[lo:hi]
                c = col_idx[lo:hi]
                d = val_idx[lo:hi]
                buf[cp.asarray(p), cp.asarray(c), cp.asarray(r)] = cp.asarray(d)

        rhs_cb = _Rhs(nrhs)
        work_dtype = (np.dtype(np.complex64) if mixed else cdtype)
        if cache is not None:
            import cupy as cp_dev
            key = ("scatter_reduced", N, indptr.tobytes(), indices.tobytes(),
                   nrhs, work_dtype.str, bool(mixed),
                   cp_dev.cuda.Device().id)
            solver, owned = _get_cached_solver(
                cache, key, indptr, indices, N, work_dtype,
                ir_steps=0 if mixed else None)
        else:
            solver, owned = BatchedCUDSS(
                indptr, indices, N, dtype=work_dtype,
                **({"ir_steps": 0} if mixed else {})), True
        try:
            retry_ids = None
            stock_pass = False
            local_out = {}
            local_mat = {}
            while True:
                mixed_info = None
                if retry_ids is not None or refine_first:
                    sol = solver._refine_rows(vals, rhs_cb, rows_needed,
                                              ids=retry_ids, stock=stock_pass)
                    if retry_ids is None:
                        preemptive += len(ids)
                    if stock_pass:
                        stock_retries += len(retry_ids)
                    else:
                        refined += solver.refined
                        stock_retries += solver.stock_retries
                    validate_ir = True
                    collect_bad = True
                    tol = _FP64_UNITARITY_TOL
                    cur_steps = 1
                elif mixed:
                    sol, mixed_info = solver.solve_mixed(
                        vals, rhs_cb, rows=rows_needed)
                    validate_ir = False
                    tol = _MIXED_FALLBACK_UNITARITY_TOL
                    cur_steps = 0
                    collect_bad = False
                    mixed_ok = np.asarray(
                        mixed_info["ok_residual"], dtype=bool)
                else:
                    validate_ir = _needs_ir_validation(solver)
                    tol = _unitarity_tolerance(solver)
                    cur_steps = int(getattr(solver, "ir_steps", 0))
                    collect_bad = not routing.retry_enabled() or bool(
                        validate_ir
                        and solver.dtype == np.dtype(np.complex64)
                        and cur_steps >= 2)
                    mixed_ok = None
                    sol = solver.solve(vals, rhs_cb, rows=rows_needed)
                    refined += solver.refined
                    stock_retries += solver.stock_retries
                    if validate_ir and solver.dtype == np.dtype(np.complex128):
                        collect_bad = True
                        if adaptive:
                            for j in solver._residual_ids:
                                systems[ids[j]]["_refine_first"] = True
                bad_flags = {}
                bad_ir = False
                active = ids if retry_ids is None else [ids[j] for j in retry_ids]
                for j, i in enumerate(active):
                    s = systems[i]
                    lead_info_i = s["lead_info"]
                    if two_lead_shortcut:
                        nprop_active = len(
                            lead_info_i[active_lead].momenta) // 2
                        actual_cols = np.arange(
                            0, nprop_active, dtype=np.intp)
                    else:
                        actual_cols = []
                        for lead in in_used:
                            base_col = col_slices[lead][0]
                            nprop_in = len(lead_info_i[lead].momenta) // 2
                            actual_cols.append(
                                np.arange(base_col, base_col + nprop_in,
                                          dtype=np.intp))
                        actual_cols = (np.concatenate(actual_cols)
                                       if actual_cols
                                       else np.empty(0, dtype=np.intp))
                    sol_j = sol[j]
                    data_blocks = []
                    recovery_leads = []
                    for lead, iface, G, H, nprop_o in s["recovery"]:
                        recovery_leads.append(lead)
                        if nprop_o == 0:
                            data_blocks.append(
                                np.empty((0, len(actual_cols)), dtype=cdtype))
                            continue
                        psi = sol_j[:, pos_out[lead]]          # (nrhs, bs)
                        block = -(G @ psi.T)                   # (nprop_o, nrhs)
                        if H is not None and (
                                not two_lead_shortcut or lead == active_lead):
                            start = col_slices[lead][0]
                            block[:, start:start + nprop_o] += H
                        data_blocks.append(block[:, actual_cols])
                    data = (np.vstack(data_blocks) if data_blocks
                            else np.zeros((0, len(actual_cols)), dtype=cdtype))
                    data = np.ascontiguousarray(data, dtype=cdtype)
                    if two_lead_shortcut:
                        is_bad = False
                        if mixed:
                            if (not bool(mixed_ok[j])
                                    or not np.isfinite(data).all()
                                    or (check_hermiticity
                                        and _unitarity_error(data) > tol)):
                                is_bad = True
                                bad_flags[i] = True
                        elif validate_ir:
                            if (not np.isfinite(data).all()
                                    or _conservation_bad(data, tol, system, s, points[i],
                                                         active_lead, flux)):
                                is_bad = True
                                bad_ir = True
                                if collect_bad:
                                    bad_flags[i] = True
                        other_lead = (lead_b if active_lead == lead_a
                                      else lead_a)
                        try:
                            other_pos = recovery_leads.index(other_lead)
                        except ValueError:
                            other_pos = None
                        if other_pos is not None:
                            other_block = data_blocks[other_pos]
                            T = float(np.sum(np.abs(other_block) ** 2))
                        else:
                            T = 0.0
                        local_out[i] = data
                        local_mat[i] = np.full((2, 2), T, dtype=np.float64)
                    else:
                        if mixed:
                            if (not bool(mixed_ok[j])
                                    or not np.isfinite(data).all()
                                    or (check_hermiticity and full_square
                                        and data.shape[0] == data.shape[1]
                                        and _unitarity_error(data) > tol)):
                                bad_flags[i] = True
                        elif validate_ir:
                            if not np.isfinite(data).all():
                                bad_ir = True
                                if collect_bad:
                                    bad_flags[i] = True
                            elif (check_hermiticity and full_square
                                  and data.shape[0] == data.shape[1]
                                  and _conservation_bad(data, tol, system, s,
                                                        points[i], None, flux)):
                                bad_ir = True
                                if collect_bad:
                                    bad_flags[i] = True
                        local_out[i] = data
                        if transmission_only:
                            sm = SMatrix(
                                data, list(lead_info_i), out_l, in_l,
                                bool(check_hermiticity))
                            local_mat[i] = transmissions_from_smatrix(sm)
                        else:
                            local_mat[i] = SMatrix(
                                data, list(lead_info_i), out_l, in_l,
                                bool(check_hermiticity))
                if not routing.retry_enabled():
                    rejected = np.zeros(n_pts, dtype=bool)
                    for i in bad_flags:
                        rejected[i] = True
                    if not mixed:
                        for j in solver._residual_ids:
                            rejected[ids[j]] = True
                    for i in ids:
                        if not np.isfinite(local_out[i]).all():
                            rejected[i] = True
                    routing.record_flags(rejected)
                    if mixed:
                        mixed_ir_steps_used = int(mixed_info["steps"])
                elif mixed:
                    steps_now = int(mixed_info["steps"])
                    if (mixed_ir_steps_used is None
                            or steps_now > mixed_ir_steps_used):
                        mixed_ir_steps_used = steps_now
                    fp32_retry_ids.extend(
                        i for i in ids if bad_flags.get(i))
                elif stock_pass:
                    flux["stock_unitarity_failures"] += len(bad_flags)
                elif validate_ir and bad_ir:
                    if (solver.dtype == np.dtype(np.complex64)
                            and cur_steps < 2):
                        solver.set_ir_steps(cur_steps + 1, adaptive=True)
                        continue
                    if solver.dtype == np.dtype(np.complex128):
                        retry_ids = np.array([j for j, i in enumerate(ids) if i in bad_flags])
                        if adaptive:
                            for i in bad_flags:
                                systems[i]["_refine_first"] = True
                        stock_pass = cur_steps > 0
                        if not stock_pass:
                            unit_retries += len(retry_ids)
                        continue
                    if collect_bad:
                        fp32_retry_ids.extend(
                            i for i in ids if bad_flags.get(i))
                steps_now = cur_steps
                if ir_steps_used is None or steps_now > ir_steps_used:
                    ir_steps_used = steps_now
                for i in ids:
                    out_data[i] = local_out[i]
                    matrices[i] = local_mat[i]
                break
        finally:
            if owned:
                solver.close()
    fp32_retries = 0
    fp64_retry_ir_steps = None
    if fp32_retry_ids:
        fp32_retry_ids = sorted(set(int(i) for i in fp32_retry_ids))
        sub_stats = {}
        sub_mats, sub_data = scatter_batch_systems(
            system,
            [energies[i] for i in fp32_retry_ids],
            [points[i] for i in fp32_retry_ids],
            check_hermiticity=check_hermiticity, in_leads=in_leads,
            out_leads=out_leads, dtype=np.complex128, precision="float64",
            rows_per_point=rows_per_point, cache=cache,
            point_cache=point_cache, transmission_only=transmission_only,
            stats=sub_stats)
        for k, i in enumerate(fp32_retry_ids):
            out_data[i] = sub_data[k]
            matrices[i] = sub_mats[k]
        fp32_retries = len(fp32_retry_ids)
        fp64_retry_ir_steps = sub_stats.get("ir_steps")
        refined += sub_stats["residual_retries"]
        stock_retries += sub_stats["stock_retries"]
    if flux["stock_unitarity_failures"]:
        _warn_stock_flux()
    if stats is not None:
        stats["unitarity_shortcut"] = bool(two_lead_shortcut)
        stats["ir_steps"] = ir_steps_used
        stats.update(flux)
        stats["unitarity_retries"] = unit_retries
        stats["preemptive_refinements"] = preemptive
        stats["residual_retries"] = refined
        stats["stock_retries"] = stock_retries
        stats["fp32_fp64_retries"] = int(fp32_retries)
        stats["mixed_ir_steps"] = int(mixed_ir_steps_used or 0) if mixed else 0
        stats["mixed_fp64_fallbacks"] = (
            int(fp32_retries) if mixed else 0)
        if fp64_retry_ir_steps is not None:
            stats["fp64_retry_ir_steps"] = fp64_retry_ir_steps
    return matrices, out_data


def transmissions_from_smatrix(s):
    """Return Scan's sector transmission matrix from a Kwant SMatrix."""
    block_sizes = getattr(s, "leads_block_sizes", None)
    if block_sizes is not None and all(b is not None for b in block_sizes):
        sectors = [(i, j) for i, sizes in enumerate(block_sizes)
                   for j in range(len(sizes))]
        counts = np.concatenate(block_sizes).astype(float)
    else:
        sectors = list(range(len(s.lead_info)))
        counts = np.array([s.num_propagating(i) for i in sectors], dtype=float)
    t = np.array([[s.transmission(a, b) for b in sectors] for a in sectors],
                 dtype=float)
    idx = np.diag_indices(len(sectors))
    t[idx] = counts - t[idx]
    return t


def _read_array_host(arr):
    """Convert NumPy / CuPy / DLPack input to a NumPy array on the host."""
    if isinstance(arr, np.ndarray):
        return arr
    if _is_cupy(arr):
        return arr.get()
    if hasattr(arr, "__dlpack__"):
        try:
            return np.from_dlpack(arr).copy()
        except Exception:
            import cupy as cp
            return cp.asnumpy(cp.from_dlpack(arr))
    return np.asarray(arr)


def _prepare_delta_entries(delta_mode, sel_sites, offsets, norb, n_orbitals,
                           mat_term_np, norb_site):
    """Return (orb_rows, orb_cols, delta_source_index, coefficient)."""
    if delta_mode == "diag_orb":
        idx = np.arange(n_orbitals, dtype=np.intp)
        return idx, idx, idx, np.ones(n_orbitals, dtype=np.complex128)
    if delta_mode == "scalar_site":
        n_sel = len(sel_sites)
        if mat_term_np is None:
            counts = norb[sel_sites]
            site_idx = np.repeat(np.arange(n_sel, dtype=np.intp), counts)
            orbs = (np.concatenate([np.arange(offsets[s], offsets[s + 1], dtype=np.intp)
                                    for s in sel_sites])
                    if n_sel else np.empty(0, dtype=np.intp))
            return orbs, orbs.copy(), site_idx, np.ones(len(orbs), dtype=np.complex128)
        rr, cc = np.nonzero(mat_term_np)
        vv = mat_term_np[rr, cc]
        if not len(rr):
            z = np.empty(0, dtype=np.intp)
            return z, z, z, np.empty(0, dtype=np.complex128)
        base = offsets[sel_sites]
        rows = (base[:, None] + rr[None, :]).reshape(-1).astype(np.intp)
        cols = (base[:, None] + cc[None, :]).reshape(-1).astype(np.intp)
        src = np.repeat(np.arange(n_sel, dtype=np.intp), len(rr))
        coef = np.tile(vv.astype(np.complex128), n_sel)
        return rows, cols, src, coef
    if delta_mode == "matrix_site":
        n_sel = len(sel_sites)
        k = int(norb_site)
        rr, cc = np.divmod(np.arange(k * k, dtype=np.intp), k)
        base = offsets[sel_sites]
        rows = (base[:, None] + rr[None, :]).reshape(-1).astype(np.intp)
        cols = (base[:, None] + cc[None, :]).reshape(-1).astype(np.intp)
        src = np.arange(n_sel * k * k, dtype=np.intp)
        coef = np.ones(n_sel * k * k, dtype=np.complex128)
        return rows, cols, src, coef
    raise ValueError(f"Unknown delta mode {delta_mode!r}")


def batch_devices_cudss(system, energies, points, *,
                        onsite_deltas=None, sites=None, matrix_term=None,
                        check_hermiticity=True, check_finite=True,
                        precision="float64", cache=None, chunk_bytes=None,
                        point_cache=None):
    """General-path ``Scan.batch_devices`` using batched cuDSS.

    Returns ``(result, stats)`` where result has shape
    ``(B, M, n_sec, n_sec)`` and real dtype matching ``precision``.
    """
    import cupy as cp
    from kwant.solvers.common import SMatrix

    mixed = (precision == "mixed")
    flux = dict(flux_checks=0, flux_passes=0, stock_unitarity_failures=0)
    refined = stock_retries = unit_retries = 0
    cdtype = np.dtype(np.complex64 if precision == "float32" else np.complex128)
    rdtype = np.dtype(np.float32 if precision == "float32" else np.float64)

    geometry = _get_geometry(system, points[0])
    norb = geometry.norb
    offsets = geometry.offsets
    n_sites = geometry.n_sites
    n_orbitals = geometry.N
    # Validate the first-point orbital layout matches Kwant's own count.
    sel_sites = None
    if sites is not None:
        sel_sites = np.asarray(sites, dtype=np.intp)
        if (sel_sites.ndim != 1 or np.any(sel_sites < 0)
                or np.any(sel_sites >= n_sites)):
            raise ValueError(
                f"sites must be a 1D array of indices in [0, {n_sites})")
        if len(np.unique(sel_sites)) != len(sel_sites):
            raise ValueError("sites must not contain duplicate indices")
    n_sel = n_sites if sel_sites is None else len(sel_sites)
    actual_sites = (np.arange(n_sites, dtype=np.intp)
                    if sel_sites is None else sel_sites)

    mat_term_np = None
    if matrix_term is not None:
        mat_term_np = np.asarray(matrix_term, dtype=np.complex128)
        if mat_term_np.ndim != 2 or mat_term_np.shape[0] != mat_term_np.shape[1]:
            raise ValueError(
                "matrix_term must be a square 2D (norb, norb) matrix")
        if not np.isfinite(mat_term_np).all():
            raise ValueError("Nonfinite matrix_term")
        sel_norb_check = norb if sel_sites is None else norb[sel_sites]
        if len(sel_norb_check) and np.any(
                sel_norb_check != mat_term_np.shape[0]):
            raise ValueError(
                f"matrix_term shape {mat_term_np.shape} does not match site orbital count")

    deltas = None
    deltas_hi = None
    delta_mode = None
    norb_site = None
    deltas_herm = True
    entries = getattr(system, "_entry_map", None)
    if entries is not None:
        b_count = len(onsite_deltas)
        delta_mode = "entries"
    elif onsite_deltas is not None:
        arr = _read_array_host(onsite_deltas)
        deltas = np.asarray(arr)
        deltas_hi = deltas
        if deltas.ndim not in (2, 4):
            raise ValueError(
                f"onsite_deltas must have shape (B, N_sites), (B, N_orbitals), "
                f"or (B, N_sites, norb, norb); got {deltas.shape}")
        if deltas.dtype.kind not in "fiuc":
            raise ValueError(f"Unsupported onsite_deltas dtype: {deltas.dtype}")
        if deltas.shape[0] < 1:
            raise ValueError("onsite_deltas batch dimension B must be >= 1")
        b_count = int(deltas.shape[0])
        if deltas.ndim == 2:
            k_dim = int(deltas.shape[1])
            if sel_sites is not None:
                if k_dim != n_sel:
                    raise ValueError(
                        f"Expected onsite_deltas.shape[1] == len(sites) ({n_sel}), got {k_dim}")
                delta_mode = "scalar_site"
            elif k_dim == n_sites:
                delta_mode = "scalar_site"
            elif k_dim == n_orbitals:
                if mat_term_np is not None:
                    raise ValueError(
                        "matrix_term cannot be used with per-orbital onsite_deltas")
                delta_mode = "diag_orb"
            else:
                raise ValueError(
                    f"Expected onsite_deltas.shape[1] to be n_sites ({n_sites}) "
                    f"or n_orbitals ({n_orbitals}), got {k_dim}")
        else:
            if mat_term_np is not None:
                raise ValueError(
                    "matrix_term cannot be used with matrix (B, N_sites, norb, norb) onsite_deltas")
            sel_norb = norb if sel_sites is None else norb[sel_sites]
            if not len(sel_norb) or np.any(sel_norb != sel_norb[0]):
                raise ValueError(
                    "Matrix onsite_deltas requires uniform norb across selected sites")
            norb_site = int(sel_norb[0])
            if (deltas.shape[1] != n_sel
                    or deltas.shape[2:] != (norb_site, norb_site)):
                raise ValueError(
                    f"Expected onsite_deltas shape ({b_count}, {n_sel}, {norb_site}, {norb_site}), "
                    f"got {deltas.shape}")
            delta_mode = "matrix_site"
        if check_finite and not np.isfinite(deltas).all():
            raise ValueError("Nonfinite onsite_deltas")
        if deltas.dtype.kind == "c":
            deltas = deltas.astype(cdtype, copy=False)
        else:
            deltas = deltas.astype(np.float32 if precision == "float32" else np.float64,
                                   copy=False)
        herm_tol = 1e-5 if precision == "float32" else 1e-13
        if check_hermiticity:
            if delta_mode in ("scalar_site", "diag_orb"):
                if mat_term_np is not None:
                    diff = np.max(np.abs(mat_term_np - mat_term_np.conj().T))
                    scale = np.max(np.abs(mat_term_np))
                    if diff > herm_tol * scale + 1e-300:
                        raise ValueError("matrix_term is not Hermitian")
                if deltas.dtype.kind == "c":
                    max_im = float(np.max(np.abs(deltas.imag)))
                    max_v = float(np.max(np.abs(deltas)))
                    if not max_im <= herm_tol * max_v + 1e-300:
                        raise ValueError("onsite_deltas is not Hermitian")
            else:
                diff = np.max(np.abs(deltas - deltas.conj().swapaxes(-1, -2)))
                scale = np.max(np.abs(deltas))
                if diff > herm_tol * scale + 1e-300:
                    raise ValueError("onsite_deltas is not Hermitian")
        else:
            deltas_herm = False
    else:
        b_count = 1
    M = len(points)

    n_leads = len(system.leads)
    all_leads = list(range(n_leads))
    from kwant import system as kwant_system
    if any(kwant_system.is_selfenergy_lead(lead) for lead in system.leads):
        raise ValueError("Self-energy leads are not supported by batched cuDSS")
    systems = [_cached_reduced_point(
        system, energy, point, check_hermiticity=check_hermiticity,
        in_leads=all_leads, out_leads=all_leads, geometry=geometry,
        point_cache=point_cache)
        for energy, point in zip(energies, points)]

    # Delta entries and union pattern.
    if entries is not None:
        d_rows, d_cols = entries.nonzero()
        d_coef = None
        extra_keys = d_rows.astype(np.int64)*geometry.N + d_cols
    elif deltas is not None:
        d_rows, d_cols, d_src, d_coef = _prepare_delta_entries(
            delta_mode, actual_sites, offsets, norb, n_orbitals,
            mat_term_np, norb_site)
        extra_keys = np.unique(d_rows.astype(np.int64) * np.int64(geometry.N)
                               + d_cols.astype(np.int64))
    else:
        d_rows = d_cols = d_src = None
        d_coef = None
        extra_keys = np.empty(0, dtype=np.int64)
    union_keys, union_indptr, union_indices = _union_reduced_pattern(
        systems, geometry, extra_keys=extra_keys)
    nnz = len(union_keys)
    if d_rows is not None and len(d_rows):
        contrib_keys = (d_rows.astype(np.int64) * np.int64(geometry.N)
                        + d_cols.astype(np.int64))
        delta_dst = np.searchsorted(union_keys, contrib_keys)
    else:
        delta_dst = np.empty(0, dtype=np.intp)

    n_total = M * b_count
    vals = np.empty((M if entries is not None else n_total, nnz), dtype=cdtype)
    deltas_flat = (deltas.reshape(b_count, -1)
                   if deltas is not None else None)
    coef_cd = (d_coef.astype(cdtype, copy=False)
               if d_coef is not None else None)
    assembly = _ReducedAssembly(systems[0], union_keys, geometry)
    for m, s in enumerate(systems):
        if entries is not None:
            assembly.fill(vals[m], s)
            continue
        block = vals[m * b_count:(m + 1) * b_count]
        assembly.fill(block[0], s)
        block[1:] = block[0]
        if deltas is not None and len(delta_dst):
            for b0 in range(0, b_count, 64):
                b1 = min(b_count, b0 + 64)
                bb = slice(b0, b1)
                contrib = deltas_flat[bb][:, d_src] * coef_cd[None, :]
                sub = block[bb]
                sub[:, delta_dst] += contrib

    if entries is not None:
        dst = cp.asarray(delta_dst)
        src = cp.asarray(entries.data - 1)
        vals = cp.repeat(cp.asarray(vals), b_count, axis=0)
        vals.reshape(M, b_count, nnz)[:, :, dst] += onsite_deltas[:, src]

    # Padded RHS metadata across M points.
    max_cols = {}
    nprop_by_m = []
    for m, s in enumerate(systems):
        counts_m = []
        for lead in all_leads:
            nprop = len(s["lead_info"][lead].momenta) // 2
            counts_m.append(nprop)
            max_cols[lead] = max(max_cols.get(lead, 0), nprop)
        nprop_by_m.append(counts_m)
    two_lead_shortcut = bool(_two_lead_unitarity_eligible(
        n_leads, all_leads, all_leads, check_hermiticity,
        [s["lead_info"] for s in systems]))
    if two_lead_shortcut:
        lead_a, lead_b = all_leads
        active_lead = (lead_b if max_cols.get(lead_b, 0) < max_cols.get(lead_a, 0)
                       else lead_a)
        in_used = [active_lead]
    else:
        active_lead = None
        in_used = list(all_leads)
    col_slices = {}
    start_col = 0
    for lead in in_used:
        width = max_cols.get(lead, 0)
        col_slices[lead] = (start_col, width)
        start_col += width
    nrhs = start_col
    rhs_parts = []
    for m, s in enumerate(systems):
        pr, pc, pd = [], [], []
        for lead, iface, rred, nprop_i in s["rhs_parts"]:
            if lead not in col_slices:
                continue
            if nprop_i == 0 or not len(iface):
                continue
            base_col = col_slices[lead][0]
            rows_i = np.repeat(iface, nprop_i)
            cols_i = np.tile(
                np.arange(base_col, base_col + nprop_i, dtype=np.intp),
                len(iface))
            pr.append(rows_i)
            pc.append(cols_i)
            pd.append(rred.ravel())
        if pr:
            rhs_parts.append((
                np.concatenate(pr).astype(np.intp),
                np.concatenate(pc).astype(np.intp),
                np.concatenate(pd).astype(np.complex128, copy=False)))
        else:
            rhs_parts.append((np.empty(0, dtype=np.intp),
                              np.empty(0, dtype=np.intp),
                              np.empty(0, dtype=np.complex128)))

    rows_needed = np.unique(np.concatenate(
        [geometry.iface[lead] for lead in all_leads]))
    pos_out = {lead: np.searchsorted(rows_needed, geometry.iface[lead])
               for lead in all_leads}

    def _recover_batch(sol, validate_ir, *, ctype=cdtype,
                       collect_mask=False, tol=_FP64_UNITARITY_TOL,
                       pre_bad_mask=None):
        result_local = None
        bad_ir = False
        bad_mask = (np.zeros((b_count, M), dtype=bool)
                    if collect_mask else None)
        if bad_mask is not None and pre_bad_mask is not None:
            np.logical_or(bad_mask, pre_bad_mask, out=bad_mask)
        for m, s in enumerate(systems):
            lead_info_m = list(s["lead_info"])
            if two_lead_shortcut:
                nprop_active = nprop_by_m[m][active_lead]
                actual_cols = np.arange(0, nprop_active, dtype=np.intp)
            else:
                actual_cols = []
                for lead in in_used:
                    base_col = col_slices[lead][0]
                    nprop_in = nprop_by_m[m][lead]
                    actual_cols.append(
                        np.arange(base_col, base_col + nprop_in, dtype=np.intp))
                actual_cols = (np.concatenate(actual_cols) if actual_cols
                               else np.empty(0, dtype=np.intp))
            sol_m = sol[m * b_count:(m + 1) * b_count]  # (B, nrhs, nrows)
            data_blocks = []
            recovery_leads = []
            for lead, iface, G, H, nprop_o in s["recovery"]:
                recovery_leads.append(lead)
                if nprop_o == 0:
                    data_blocks.append(
                        np.empty((b_count, 0, len(actual_cols)), dtype=ctype))
                    continue
                psi = sol_m[:, :, pos_out[lead]]          # (B, nrhs, bs)
                block = -np.swapaxes(psi @ G.T, 1, 2)     # (B, nprop_o, nrhs)
                if H is not None and (
                        not two_lead_shortcut or lead == active_lead):
                    start = col_slices[lead][0]
                    block[:, :, start:start + nprop_o] += H[None, :, :]
                data_blocks.append(block[:, :, actual_cols])
            data_all = (np.concatenate(data_blocks, axis=1) if data_blocks
                        else np.zeros((b_count, 0, len(actual_cols)),
                                      dtype=ctype))
            data_all = np.ascontiguousarray(data_all, dtype=ctype)
            if validate_ir:
                if collect_mask:
                    finite_b = np.isfinite(data_all).reshape(
                        b_count, -1).all(axis=1)
                    for b in range(b_count):
                        if not finite_b[b]:
                            bad_mask[b, m] = True
                        elif (check_hermiticity
                              and _conservation_bad(data_all[b], tol, system, s,
                                                    points[m], active_lead if two_lead_shortcut
                                                    else None, flux)):
                            bad_mask[b, m] = True
                else:
                    if not np.isfinite(data_all).all():
                        bad_ir = True
                    elif check_hermiticity:
                        for b in range(b_count):
                            if _unitarity_error(data_all[b]) > tol:
                                bad_ir = True
                                break
            if two_lead_shortcut:
                other_lead = (all_leads[1] if active_lead == all_leads[0]
                              else all_leads[0])
                try:
                    other_pos = recovery_leads.index(other_lead)
                except ValueError:
                    other_pos = None
                if result_local is None:
                    result_local = np.empty(
                        (b_count, M, 2, 2), dtype=rdtype)
                if other_pos is not None:
                    other_block = data_blocks[other_pos]
                    tvals = np.sum(np.abs(other_block) ** 2, axis=(1, 2))
                else:
                    tvals = np.zeros(b_count, dtype=np.float64)
                tvals = np.asarray(tvals, dtype=rdtype)
                result_local[:, m] = tvals[:, None, None]
            else:
                for b in range(b_count):
                    sm = SMatrix(data_all[b], lead_info_m, all_leads, all_leads,
                                 bool(check_hermiticity))
                    tmat = transmissions_from_smatrix(sm).astype(rdtype, copy=False)
                    if result_local is None:
                        n_sec = tmat.shape[0]
                        result_local = np.empty(
                            (b_count, M, n_sec, n_sec), dtype=rdtype)
                    result_local[b, m] = tmat
        if result_local is None:
            result_local = np.zeros((b_count, M, 0, 0), dtype=rdtype)
        return result_local, (bad_mask if collect_mask else bad_ir)

    def _build_values64(flat_ids):
        out = np.empty((len(flat_ids), nnz), dtype=np.complex128)
        row_cache = {}
        if deltas_hi is not None and len(delta_dst):
            dflat_hi = np.asarray(
                deltas_hi.reshape(b_count, -1), dtype=np.complex128)
            coef_hi = np.asarray(d_coef, dtype=np.complex128)
        else:
            dflat_hi = None
            coef_hi = None
        for k, f in enumerate(flat_ids):
            f = int(f)
            m = f // b_count
            b = f % b_count
            row = row_cache.get(m)
            if row is None:
                row = np.empty(nnz, dtype=np.complex128)
                assembly.fill(row, systems[m])
                row_cache[m] = row
            out[k] = row
            if entries is not None:
                out[k, delta_dst] += cp.asnumpy(onsite_deltas[b, src])
            if dflat_hi is not None:
                out[k, delta_dst] += (
                    dflat_hi[b][d_src] * coef_hi)
        return out

    if nrhs > 0 and rows_needed.size > 0:
        class _Rhs:
            def __init__(self, width, dtype=cdtype):
                self.nrhs = int(width)
                self.dtype = np.dtype(dtype)

            def __call__(self, buf, start, stop):
                m0 = start // b_count
                m1 = (stop - 1) // b_count
                for m in range(m0, m1 + 1):
                    lo_idx = max(start, m * b_count)
                    hi_idx = min(stop, (m + 1) * b_count)
                    if hi_idx <= lo_idx:
                        continue
                    rows_m, cols_m, data_m = rhs_parts[m]
                    if not len(rows_m):
                        continue
                    ndev = hi_idx - lo_idx
                    base_dev = np.arange(lo_idx - start, hi_idx - start,
                                         dtype=np.intp)
                    for d0 in range(0, ndev, 16):
                        d1 = min(ndev, d0 + 16)
                        k = d1 - d0
                        pidx = np.repeat(base_dev[d0:d1], len(rows_m))
                        rg = np.tile(rows_m, k)
                        cg = np.tile(cols_m, k)
                        dg = np.tile(data_m, k)
                        buf[cp.asarray(pidx), cp.asarray(cg),
                            cp.asarray(rg)] = cp.asarray(dg, dtype=self.dtype)

        class _SubRhs:
            def __init__(self, width, flat_ids, dtype=cdtype):
                self.nrhs = int(width)
                self.flat_ids = np.asarray(flat_ids, dtype=np.int64)
                self.dtype = np.dtype(dtype)

            def __call__(self, buf, start, stop):
                groups = {}
                for li in range(start, stop):
                    f = int(self.flat_ids[li])
                    groups.setdefault(f // b_count, []).append(li)
                for m, lis in groups.items():
                    rows_m, cols_m, data_m = rhs_parts[m]
                    if not len(rows_m):
                        continue
                    li_arr = np.asarray(lis, dtype=np.intp)
                    k = len(li_arr)
                    pidx = np.repeat(li_arr - start, len(rows_m))
                    rg = np.tile(rows_m, k)
                    cg = np.tile(cols_m, k)
                    dg = np.tile(data_m, k)
                    buf[cp.asarray(pidx), cp.asarray(cg),
                        cp.asarray(rg)] = cp.asarray(dg, dtype=self.dtype)

        rhs_cb = _Rhs(nrhs, cdtype)
        fp32_retry_pairs = None
        retries = 0
        fp64_retry_ir_steps = None
        mixed_ir_steps = 0
        work_dtype = (np.dtype(np.complex64) if mixed else cdtype)
        if cache is not None:
            import cupy as cp_dev
            key = ("batch_reduced", geometry.N, union_indptr.tobytes(),
                   union_indices.tobytes(), nrhs, work_dtype.str, bool(mixed),
                   cp_dev.cuda.Device().id)
            solver, owned = _get_cached_solver(
                cache, key, union_indptr, union_indices, geometry.N,
                work_dtype, ir_steps=0 if mixed else None)
        else:
            solver, owned = BatchedCUDSS(
                union_indptr, union_indices, geometry.N, dtype=work_dtype,
                **({"ir_steps": 0} if mixed else {})), True
        try:
            if mixed:
                sol, mixed_info = solver.solve_mixed(
                    vals, rhs_cb, rows=rows_needed,
                    chunk_bytes=chunk_bytes)
                ok_res = np.asarray(mixed_info["ok_residual"], dtype=bool)
                pre_bad = None
                if not np.all(ok_res):
                    pre_bad = (~ok_res).reshape(M, b_count).T.copy()
                result, bad_out = _recover_batch(
                    sol, True, ctype=cdtype, collect_mask=True,
                    tol=_MIXED_FALLBACK_UNITARITY_TOL,
                    pre_bad_mask=pre_bad)
                if not routing.retry_enabled():
                    routing.record_flags(bad_out)
                elif np.any(bad_out):
                    fp32_retry_pairs = np.argwhere(bad_out)
                mixed_ir_steps = int(mixed_info["steps"])
                solver_ir_steps = 0
            else:
                while True:
                    validate_ir = _needs_ir_validation(solver)
                    tol = _unitarity_tolerance(solver)
                    cur_steps = int(getattr(solver, "ir_steps", 0))
                    collect_bad = not routing.retry_enabled() or bool(validate_ir and (
                        solver.dtype == np.dtype(np.complex128) or cur_steps >= 2))
                    sol = solver.solve(vals, rhs_cb, rows=rows_needed,
                                       chunk_bytes=chunk_bytes)
                    refined += solver.refined
                    stock_retries += solver.stock_retries
                    result, bad_out = _recover_batch(
                        sol, validate_ir, ctype=cdtype,
                        collect_mask=collect_bad, tol=tol)
                    if not routing.retry_enabled():
                        for j in solver._residual_ids:
                            bad_out[j % b_count, j // b_count] = True
                        routing.record_flags(bad_out)
                        break
                    if validate_ir:
                        if collect_bad:
                            if np.any(bad_out) and solver.dtype == np.dtype(np.complex128):
                                ids = np.flatnonzero(bad_out.T)
                                if cur_steps == 0:
                                    unit_retries = len(ids)
                                    sol[ids] = solver._refine_rows(
                                        vals, rhs_cb, rows_needed, ids=ids,
                                        chunk_bytes=chunk_bytes)
                                    refined += solver.refined
                                    stock_retries += solver.stock_retries
                                    result, bad_out = _recover_batch(
                                        sol, True, ctype=cdtype, collect_mask=True, tol=tol)
                                if np.any(bad_out):
                                    ids = np.flatnonzero(bad_out.T)
                                    sol[ids] = solver._refine_rows(
                                        vals, rhs_cb, rows_needed, ids=ids, stock=True)
                                    stock_retries += len(ids)
                                    result, still_bad = _recover_batch(
                                        sol, True, ctype=cdtype, collect_mask=True, tol=tol)
                                    flux["stock_unitarity_failures"] += int(still_bad.sum())
                            elif np.any(bad_out):
                                fp32_retry_pairs = np.argwhere(bad_out)
                            break
                        if bad_out:
                            if (solver.dtype == np.dtype(np.complex64)
                                    and cur_steps < 2):
                                solver.set_ir_steps(cur_steps + 1, adaptive=True)
                                continue
                    break
                solver_ir_steps = 1 if unit_retries else int(solver.ir_steps)
        finally:
            if owned:
                solver.close()
        if fp32_retry_pairs is not None and len(fp32_retry_pairs):
            retry_b = np.asarray(fp32_retry_pairs[:, 0], dtype=np.intp)
            retry_m = np.asarray(fp32_retry_pairs[:, 1], dtype=np.intp)
            flat_ids = retry_m * b_count + retry_b
            vals64 = _build_values64(flat_ids)
            rhs_sub = _SubRhs(nrhs, flat_ids, np.complex128)
            fp64_solver = BatchedCUDSS(
                union_indptr, union_indices, geometry.N,
                dtype=np.complex128)
            try:
                while True:
                    validate64 = _needs_ir_validation(fp64_solver)
                    sol_sub = fp64_solver.solve(
                        vals64, rhs_sub, rows=rows_needed,
                        chunk_bytes=chunk_bytes)
                    refined += fp64_solver.refined
                    stock_retries += fp64_solver.stock_retries
                    sol_full = np.zeros(
                        (n_total, nrhs, len(rows_needed)),
                        dtype=np.complex128)
                    sol_full[flat_ids] = sol_sub
                    res64, mask64 = _recover_batch(
                        sol_full, validate64, ctype=np.complex128,
                        collect_mask=True, tol=_FP64_UNITARITY_TOL)
                    if validate64 and np.any(mask64[retry_b, retry_m]):
                        if int(fp64_solver.ir_steps) == 0:
                            fp64_solver.set_ir_steps(1)
                            continue
                        selected = np.flatnonzero(mask64[retry_b, retry_m])
                        stock_retries += len(selected)
                        sol_full[flat_ids[selected]] = fp64_solver._refine_rows(
                            vals64, rhs_sub, rows_needed, ids=selected, stock=True)
                        res64, mask64 = _recover_batch(
                            sol_full, True, ctype=np.complex128,
                            collect_mask=True, tol=_FP64_UNITARITY_TOL)
                        flux["stock_unitarity_failures"] += int(mask64[retry_b, retry_m].sum())
                    break
                fp64_retry_ir_steps = int(
                    getattr(fp64_solver, "ir_steps", 0))
            finally:
                fp64_solver.close()
            result[retry_b, retry_m] = np.asarray(
                res64[retry_b, retry_m], dtype=rdtype)
            retries = int(len(flat_ids))
    else:
        sol = np.zeros((n_total, nrhs, len(rows_needed)), dtype=cdtype)
        result, _ = _recover_batch(sol, False)
        solver_ir_steps = None
        retries = 0
        fp64_retry_ir_steps = None
        mixed_ir_steps = 0

    if not routing.retry_enabled() and not np.isfinite(result).all():
        invalid = ~np.isfinite(result).all(axis=(-2, -1))
        routing.record_flags(invalid)
        result[invalid] = np.nan
    elif check_finite and not np.isfinite(result).all():
        raise ArithmeticError("Nonfinite batched cuDSS transmissions")
    if flux["stock_unitarity_failures"]:
        _warn_stock_flux()
    stats = dict(
        method="general", reduction="general", backend="cuda",
        precision=precision, delta_mode=delta_mode,
        devices=int(b_count), param_points=int(M), points=int(n_total),
        lead_groups=int(M), batched=True, batched_solver="cudss",
        solver="cudss_batch", fallbacks=0,
        unitarity_shortcut=bool(two_lead_shortcut),
        ir_steps=solver_ir_steps,
        residual_retries=refined, stock_retries=stock_retries,
        unitarity_retries=unit_retries, **flux,
        fp32_fp64_retries=int(retries),
        mixed_ir_steps=int(mixed_ir_steps if mixed else 0),
        mixed_fp64_fallbacks=int(retries if mixed else 0),
    )
    if fp64_retry_ir_steps is not None:
        stats["fp64_retry_ir_steps"] = int(fp64_retry_ir_steps)
    return result, stats
