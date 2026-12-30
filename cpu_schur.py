"""Sequential ZMUMPS contact reduction. Build with bash build_cpu_schur.sh."""
import ctypes as ct
from operator import index
from pathlib import Path

import numpy as np


def _library():
    lib = ct.CDLL(str(Path(__file__).with_name("libcpu_schur.so")))
    ptr, integer, detail = ct.c_void_p, ct.c_int, ct.POINTER(ct.c_int)
    lib.cpu_schur_context_size.argtypes = []
    lib.cpu_schur_analyze.argtypes = [
        ptr, integer, ct.c_int64, ptr, ptr, integer, ptr, detail]
    lib.cpu_schur_factor.argtypes = [ptr, ptr, ptr, detail]
    lib.cpu_schur_close.argtypes = [ptr, detail]
    return lib  # All routines return C int.


def _check(phase, status, detail):
    if status < 0:
        raise ArithmeticError(
            f"ZMUMPS {phase} failed, INFOG(1)={status}, INFOG(2)={detail.value}")


class CpuSchur:
    """Use one serial context per process for a fixed-pattern CSR wire.

    Device sites run along each column first. Analysis is lazy so the first
    requested point supplies the pattern without an extra matrix assembly.
    """

    def __init__(self, grid):
        self.grid = grid
        self.width = index(grid.width)
        if self.width <= 0:
            raise ValueError("width must be positive")
        self._lib = _library()
        self._ctx = None
        self._closed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._closed = True
        if self._ctx is not None:
            detail = ct.c_int()
            status = self._lib.cpu_schur_close(self._ctx, ct.byref(detail))
            self._ctx = self._pattern = self._coordinates = None
            _check("cleanup", status, detail)

    def _analyze(self, a):
        n, w = a.shape[0], self.width
        if n % w or n < 2 * w or n > np.iinfo(np.int32).max:
            raise ValueError("expected at least two wire columns and 32-bit site indices")
        a.check_format(full_check=True)
        self._pattern = (a.shape, a.indptr.copy(), a.indices.copy())
        row = np.repeat(np.arange(1, n + 1, dtype=np.int32), np.diff(a.indptr))
        col = np.add(a.indices, 1, dtype=np.int32)
        contacts = np.arange(1, 2 * w + 1, dtype=np.int32)
        contacts[w:] += n - 2 * w
        self._coordinates = (row, col, contacts)
        ctx = ct.create_string_buffer(self._lib.cpu_schur_context_size())
        detail = ct.c_int()
        status = self._lib.cpu_schur_analyze(
            ctx, n, a.nnz, row.ctypes.data, col.ctypes.data,
            2 * w, contacts.ctypes.data, ct.byref(detail))
        _check("analysis", status, detail)
        self._ctx = ctx

    def schur(self, gate, bond):
        """Return a new complex128 Schur matrix, first column then last."""
        if self._closed:
            raise RuntimeError("CpuSchur is closed")
        a = self.grid.matrix(gate, bond)
        if a.format != "csr" or a.shape[0] != a.shape[1] or a.dtype != np.complex128:
            raise ValueError("expected a square complex128 CSR matrix")
        if self._ctx is None:
            if a.shape[0] == 2 * self.width:
                # No interior to eliminate. MUMPS requires SIZE_SCHUR < N.
                if not np.isfinite(a.data).all():
                    raise ValueError("non-finite wire values")
                return a.toarray(order="F")
            self._analyze(a)
        else:
            shape, indptr, indices = self._pattern
            if (a.shape != shape or not np.array_equal(a.indptr, indptr)
                    or not np.array_equal(a.indices, indices)):
                raise ValueError("wire CSR pattern changed")
        values = np.require(a.data, requirements=["C", "A"])
        if values.size < self._coordinates[0].size or not np.isfinite(values).all():
            raise ValueError("missing or non-finite wire values")
        out = np.empty((2 * self.width, 2 * self.width), dtype=np.complex128, order="F")
        detail = ct.c_int()
        status = self._lib.cpu_schur_factor(
            self._ctx, values.ctypes.data, out.ctypes.data, ct.byref(detail))
        _check("factorization", status, detail)
        if status == 1:
            raise ArithmeticError(f"ZMUMPS modified interior pivots, INFOG(25)={detail.value}")
        if not np.isfinite(out).all():
            raise ArithmeticError("non-finite ZMUMPS Schur complement")
        return out
