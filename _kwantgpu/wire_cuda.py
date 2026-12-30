"""cuDSS Schur factors with a single owner thread and pinned transfer buffers."""
import ctypes
from time import perf_counter

import numpy as np


def _cuda(result):
    status, *out = result
    if status:
        raise RuntimeError(f"CUDA runtime error {status}")
    return out[0] if out else None


class WireLane:
    """One in-flight point per independent stream. The caller owns the ExitStack."""

    def __init__(self, grid, stack, order=None, split=False):
        from cuda.bindings import runtime as rt
        from nvmath.bindings import cudss as cu

        self.split = split
        if split and grid.length < 6:
            raise ValueError("Split mode needs two three-column halves")
        self.grid, self.rt, self.cu = grid, rt, cu
        a = grid.base
        if a.indices.dtype != np.int32 or a.indptr.dtype != np.int32 or grid.length < 3:
            raise ValueError("cuDSS wire needs int32 CSR and at least three columns")
        n, w = a.shape[0], grid.width
        stream = self.stream = _cuda(rt.cudaStreamCreateWithFlags(1))
        stack.callback(lambda: _cuda(rt.cudaStreamDestroy(stream)))
        handle = self.handle = cu.create()
        stack.callback(cu.destroy, handle)
        cu.set_stream(handle, int(stream))
        config = self.config = cu.config_create()
        stack.callback(cu.config_destroy, config)

        def allocate(size):
            ptr = _cuda(rt.cudaMalloc(size))
            stack.callback(lambda: _cuda(rt.cudaFree(ptr)))
            return ptr

        def upload(array):
            ptr = allocate(array.nbytes)
            _cuda(rt.cudaMemcpy(ptr, array.ctypes.data, array.nbytes,
                                rt.cudaMemcpyKind.cudaMemcpyHostToDevice))
            return ptr

        def pinned(shape, dtype):
            size = int(np.prod(shape)) * np.dtype(dtype).itemsize
            ptr = _cuda(rt.cudaMallocHost(size))
            stack.callback(lambda: _cuda(rt.cudaFreeHost(ptr)))
            return np.ndarray(shape, dtype, buffer=(ctypes.c_byte * size).from_address(ptr),
                              order="F")

        i32 = rt.cudaDataType.CUDA_R_32I
        value_type = rt.cudaDataType.CUDA_R_64F if split else rt.cudaDataType.CUDA_C_64F
        dtype = np.dtype(np.float64 if split else np.complex128)
        self.values = pinned(a.data.shape, dtype)
        self.values[:] = a.data.real if split else a.data
        if split:
            self.values[grid.forward] = self.values[grid.reverse] = 0.0
        self.diag = a.data.real[grid.diagonal]
        self.device_values = upload(self.values)
        self.matrix = cu.matrix_create_csr(
            n, n, a.nnz, upload(a.indptr), 0, upload(a.indices), self.device_values,
            i32, i32, value_type, cu.MatrixType.GENERAL, cu.MatrixViewType.FULL,
            cu.IndexBase.ZERO)
        stack.callback(cu.matrix_destroy, self.matrix)

        def dense(rows, cols):
            ptr = allocate(rows * cols * dtype.itemsize)
            desc = cu.matrix_create_dn(rows, cols, rows, ptr, value_type, cu.Layout.COL_MAJOR)
            stack.callback(cu.matrix_destroy, desc)
            return desc, ptr

        # The API expects a RHS and solution descriptor even for factor-only use.
        self.x, _ = dense(n, 1)
        self.b, _ = dense(n, 1)
        size = (4 if split else 2) * w
        desc, self.device_schur = dense(size, size)
        self.schur = pinned((size, size), dtype)
        self.descriptor = np.array([desc], dtype=np.uintp)
        self.written = np.empty(1, dtype=np.uintp)
        self.info = np.empty(1, dtype=np.int32)
        data = self.data = cu.data_create(handle)
        stack.callback(cu.data_destroy, handle, data)
        stack.callback(self.sync)
        for param, value in [(cu.ConfigParam.SCHUR_MODE, 1),
                             (cu.ConfigParam.MATCHING_ALG, cu.MatchingAlg.NONE)]:
            v = np.array([value], dtype=np.int32)
            cu.config_set(config, param, v.ctypes.data, v.nbytes)
        mask = np.zeros(n, dtype=np.int32)
        mask[:w] = mask[-w:] = 1
        if split:
            mid = (grid.length // 2) * w
            mask[mid-w:mid+w] = 1
        cu.data_set(handle, data, cu.DataParam.USER_SCHUR_INDICES, mask.ctypes.data, mask.nbytes)
        if order is not None:
            perm, tree = order
            levels = np.array([len(tree).bit_length()], np.int32)
            cu.config_set(config, cu.ConfigParam.ND_NLEVELS, levels.ctypes.data, levels.nbytes)
            for param, arg in ((cu.DataParam.USER_PERM, perm),
                               (cu.DataParam.USER_ND_PARTITION_TREE, tree)):
                cu.data_set(handle, data, param, arg.ctypes.data, arg.nbytes)
        start = perf_counter()
        self._execute(cu.Phase.ANALYSIS)
        self.sync()
        self.analysis_s = perf_counter() - start

    def _execute(self, phase):
        self.cu.execute(self.handle, phase, self.config, self.data, self.matrix, self.x, self.b)

    def sync(self):
        _cuda(self.rt.cudaStreamSynchronize(self.stream))

    def _get(self, key, buffer):
        self.cu.data_get(self.handle, self.data, key, buffer.ctypes.data,
                         buffer.nbytes, self.written.ctypes.data)

    def submit(self, gate, bond):
        """Update only changed CSR slots. Call read before reusing this lane."""
        g, rt, cu = self.grid, self.rt, self.cu
        self.values.real[g.diagonal] = self.diag + gate * g.envelope
        if not self.split:
            hopping = -1.0 + bond * g.profile
            self.values[g.forward] = hopping
            self.values[g.reverse] = hopping.conj()
        _cuda(rt.cudaMemcpyAsync(self.device_values, self.values.ctypes.data, self.values.nbytes,
                                 rt.cudaMemcpyKind.cudaMemcpyHostToDevice, self.stream))
        self._execute(cu.Phase.FACTORIZATION)
        self._get(cu.DataParam.SCHUR_MATRIX, self.descriptor)
        _cuda(rt.cudaMemcpyAsync(self.schur.ctypes.data, self.device_schur, self.schur.nbytes,
                                 rt.cudaMemcpyKind.cudaMemcpyDeviceToHost, self.stream))

    def read(self):
        self.sync()
        self._get(self.cu.DataParam.INFO, self.info)
        if self.info[0]:
            raise ArithmeticError(f"cuDSS interior factorization info = {self.info[0]}")
        # The worker may still be solving when this lane's host buffer is reused.
        return self.schur.copy(order="F")
