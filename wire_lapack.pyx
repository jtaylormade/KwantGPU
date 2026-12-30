# cython: language_level=3
"""Thread-parallel double-complex contact solves with a condition estimate."""
import cython
import numpy as np
from scipy.linalg.cython_lapack cimport zgecon, zgesv, zlange


@cython.boundscheck(False)
@cython.wraparound(False)
def solve(double complex[::1, :] a, const double complex[::1, :] rhs):
    """Overwrite the private Fortran-order matrix a. Leave rhs unchanged."""
    cdef int n = a.shape[0]
    cdef int k = rhs.shape[1]
    if n <= 0 or k <= 0 or a.shape[1] != n or rhs.shape[0] != n:
        raise ValueError("Incompatible dense solve shapes")
    cdef int info
    cdef double norm, rcond = 0.0
    cdef char mode = 49  # LAPACK '1' norm
    result = np.array(rhs, dtype=np.complex128, order="F", copy=True)
    cdef double complex[::1, :] x = result
    cdef double complex[::1] work = np.empty(2*a.shape[0], dtype=np.complex128)
    cdef double[::1] rwork = np.empty(2*a.shape[0], dtype=np.float64)
    cdef int[::1] pivots = np.empty(n, dtype=np.intc)
    with nogil:
        norm = zlange(&mode, &n, &n, &a[0, 0], &n, &rwork[0])
        zgesv(&n, &k, &a[0, 0], &n, &pivots[0], &x[0, 0], &n, &info)
        if info == 0:
            zgecon(&mode, &n, &a[0, 0], &n, &norm, &rcond, &work[0], &rwork[0], &info)
    return result, rcond, info
