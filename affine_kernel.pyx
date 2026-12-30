# cython: language_level=3
"""Optional CPU kernel for affine.AffinePlan."""
import cython


@cython.boundscheck(False)
@cython.wraparound(False)
def assemble(const double complex[::1] base, const double complex[:, ::1] coeffs,
             const double[::1] delta, double complex[::1] out):
    cdef Py_ssize_t i, j
    cdef double complex value
    if (base.shape[0] != out.shape[0] or coeffs.shape[1] != out.shape[0]
            or coeffs.shape[0] != delta.shape[0]):
        raise ValueError("Incompatible affine kernel array shapes")
    with nogil:
        for i in range(out.shape[0]):
            value = 0
            for j in range(delta.shape[0]):
                value += delta[j] * coeffs[j, i]
            out[i] = base[i] + value
