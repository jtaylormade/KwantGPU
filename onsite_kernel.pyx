# cython: language_level=3, binding=True
"""CPU kernels for the uniform-gate experiment."""


def make_onsite(const double[:, ::1] base):
    def onsite(site, double gate):
        cdef Py_ssize_t x = site.tag[0], y = site.tag[1]
        return base[x, y] + gate
    return onsite


def shift(double complex[::1] values, const Py_ssize_t[::1] slots,
          const double complex[::1] original, double gate):
    cdef Py_ssize_t i
    if slots.shape[0] != original.shape[0]:
        raise ValueError("Expected one baseline value per diagonal entry")
    for i in range(slots.shape[0]):
        values[slots[i]] = original[i] + gate
