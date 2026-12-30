"""Complex FP64 cuBLAS calls for use inside a captured CUDA stream.

CuPy 13.6 does not allow its cuBLAS wrappers during capture. Use the project's
nvmath bindings with a private handle bound to the capture stream instead.
"""
import weakref

import cupy as cp
import numpy as np
from nvmath.bindings import cublas

from .block_cuda import _mark_bad_kernel


class GraphBlas:
    def __init__(self, stream):
        self.handle = cublas.create()
        self.close = weakref.finalize(self, cublas.destroy, self.handle)
        cublas.set_stream(self.handle, stream.ptr)
        self.one = np.array(1, complex)
        self.zero = np.array(0, complex)

    def gemm(self, a, b):
        # A row-major product A B is the transpose of B.T A.T in column order.
        count, m, k = a.shape
        n = b.shape[-1]
        if b.shape != (count, k, n) or a.dtype != complex or b.dtype != complex:
            raise ValueError("Expected compatible batches of complex128 matrices")
        a, b = cp.ascontiguousarray(a), cp.ascontiguousarray(b)
        y = cp.empty((count, m, n), complex)
        cublas.zgemm_strided_batched(
            self.handle, 0, 0, n, m, k, self.one.ctypes.data,
            b.data.ptr, n, n*k, a.data.ptr, k, m*k,
            self.zero.ctypes.data, y.data.ptr, n, n*m, count)
        return y

    def solve(self, a, b, flag, piv_out=None):
        count, n, _ = a.shape
        m = b.shape[-1]
        if (a.shape != (count, n, n) or b.shape != (count, n, m)
                or a.dtype != complex or b.dtype != complex):
            raise ValueError("Expected compatible complex128 systems")
        ac = a.transpose(0, 2, 1).copy(order='C')
        bc = b.transpose(0, 2, 1).copy(order='C')
        seq = cp.arange(count, dtype=cp.uint64)
        pa = seq * np.uint64(ac.strides[0]) + np.uint64(ac.data.ptr)
        pb = seq * np.uint64(bc.strides[0]) + np.uint64(bc.data.ptr)
        piv = cp.empty((count, n), np.int32)
        info = cp.empty(count, np.int32)
        cublas.zgetrf_batched(self.handle, n, pa.data.ptr, n, piv.data.ptr,
                              info.data.ptr, count)
        if flag.size == 1:
            _mark_bad_kernel()(((count+255)//256,), (256,), (info, flag, np.int32(count)))
        else:
            flag |= (info.reshape(len(flag), -1) != 0).any(axis=1).astype(cp.int32)
        if piv_out is not None:
            d = cp.abs(cp.diagonal(ac, axis1=1, axis2=2))
            piv_out[:] = d.min(axis=1) / cp.maximum(d.max(axis=1), np.finfo(float).tiny)
        # getrs reports argument errors on the host. LU failures stay in flag.
        error = np.zeros(1, np.int32)
        cublas.zgetrs_batched(self.handle, 0, n, m, pa.data.ptr, n,
                              piv.data.ptr, pb.data.ptr, n, error.ctypes.data, count)
        if error[0]:
            raise ValueError(f"Invalid cuBLAS solve argument {error[0]}")
        return bc.transpose(0, 2, 1)

    def solve_blocks(self, a, b, *, bad_flag):
        w, k = b.shape[-2:]
        x = self.solve(a.reshape(-1, w, w), b.reshape(-1, w, k), bad_flag)
        return x.reshape(b.shape)

    def multiply_blocks(self, a, b):
        m, w = a.shape[-2:]
        k = b.shape[-1]
        y = self.gemm(a.reshape(-1, m, w), b.reshape(-1, w, k))
        return y.reshape(*a.shape[:-2], m, k)

    def eliminate(self, xp, matrix, s, b, hermitian, flag, piv_out=None):
        if xp is not cp or not hermitian:
            raise ValueError("Graph replay requires a Hermitian GPU plan")
        batch, nodes, d, _ = matrix.shape
        if s == 0 or b == 0:
            return cp.ascontiguousarray(matrix[:, :, :b, :b])
        blocks = matrix.reshape(-1, d, d)
        sol = self.solve(blocks[:, :s, :s], blocks[:, :s, s:], flag, piv_out)
        vals = blocks[:, s:, s:] - self.gemm(blocks[:, s:, :s], sol)
        vals = (vals + vals.conj().transpose(0, 2, 1)) * 0.5
        return vals.reshape(batch, nodes, b, b)
