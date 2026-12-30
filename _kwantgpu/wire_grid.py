"""Vectorized CSR device Hamiltonian construction for rectangular square-lattice wires."""
from math import isfinite
from numbers import Real

import numpy as np
from scipy import sparse


def _real(name, value):
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, Real)
            or not isfinite(value)):
        raise ValueError(f"Expected a finite real value for {name!r}")
    return float(value)


def _real_grid(name, value, *, copy=False):
    arr = np.asarray(value)
    if arr.ndim != 2 or arr.dtype.kind not in "iuf":
        raise ValueError(f"Expected a 2D real numeric array for {name!r}")
    if copy:
        out = np.array(arr, dtype=np.float64, order="C", copy=True)
    else:
        out = np.ascontiguousarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"Expected finite values for {name!r}")
    return out


class WireGrid:
    """Two-parameter rectangular square-lattice device Hamiltonian in canonical CSR.

    Sites are ordered x-major, y-fast: site (x, y) maps to ``x * width + y`` for
    ``0 <= x < length`` and ``0 <= y < width`` (open boundaries, no leads).
    Onsite entries are ``base + gate * envelope - energy``. All nearest-neighbor
    hoppings are ``-1``, except the central x-slice
    ``H[(length // 2 - 1, y), (length // 2, y)] = -1 + bond * bond_profile[y]``
    and its conjugate in the reverse direction.

    The specialized wire solver uses cuDSS only for factorization, so
    it has no full-solution residual test. Compare important results
    with an ordinary smatrix call on the equivalent finalized system.
    """

    def __init__(self, base, envelope, bond_profile, energy=0.37):
        base_arr = _real_grid("base", base, copy=False)
        env_arr = _real_grid("envelope", envelope, copy=True)
        if env_arr.shape != base_arr.shape:
            raise ValueError("base and envelope must have the same shape")
        length, width = base_arr.shape
        if length < 2 or width < 1:
            raise ValueError("Expected length >= 2 and width >= 1")

        prof_raw = np.asarray(bond_profile)
        if (prof_raw.ndim != 1
                or prof_raw.shape != (width,)
                or prof_raw.dtype.kind not in "iufc"):
            raise ValueError("bond_profile must be a 1D numeric array of length width")
        profile = np.array(prof_raw, dtype=np.complex128, order="C", copy=True)
        if not np.all(np.isfinite(profile)):
            raise ValueError("Expected finite values for 'bond_profile'")

        energy = _real("energy", energy)

        self.onsite = base_arr.copy(order="C")
        self.onsite.flags.writeable = False
        self.length = int(length)
        self.width = int(width)
        self.energy = energy

        n_sites = length * width
        nnz = 5 * n_sites - 2 * length - 2 * width
        idx_dtype = np.int32 if nnz <= np.iinfo(np.int32).max else np.int64

        deg = np.full((length, width), 5, dtype=np.int8)
        deg[0, :] -= 1
        deg[-1, :] -= 1
        deg[:, 0] -= 1
        deg[:, -1] -= 1

        indptr = np.empty(n_sites + 1, dtype=idx_dtype)
        indptr[0] = 0
        np.cumsum(deg.ravel(), dtype=idx_dtype, out=indptr[1:])

        row_start = indptr[:-1].reshape(length, width)
        row_end = indptr[1:].reshape(length, width)

        diag_2d = row_start.astype(np.intp, copy=True)
        diag_2d[1:, :] += 1
        if width > 1:
            diag_2d[:, 1:] += 1
        diagonal = diag_2d.ravel()

        sites = np.arange(n_sites, dtype=idx_dtype).reshape(length, width)
        indices = np.empty(nnz, dtype=idx_dtype)
        indices[diagonal] = sites.ravel()
        indices[row_start[1:, :]] = sites[:-1, :]
        indices[row_end[:-1, :] - 1] = sites[1:, :]
        if width > 1:
            indices[diag_2d[:, 1:] - 1] = sites[:, :-1]
            indices[diag_2d[:, :-1] + 1] = sites[:, 1:]

        base_diagonal = np.ascontiguousarray(base_arr.ravel() - energy, dtype=np.float64)
        data = np.full(nnz, -1.0, dtype=np.complex128)
        data.real[diagonal] = base_diagonal

        mid = length // 2
        forward = (row_end[mid - 1, :] - 1).astype(np.intp, copy=True)
        reverse = row_start[mid, :].astype(np.intp, copy=True)

        mat = sparse.csr_matrix((data, indices, indptr), shape=(n_sites, n_sites), copy=False)
        mat.has_canonical_format = True

        self.base = mat
        self.diagonal = diagonal
        self.forward = forward
        self.reverse = reverse
        self.profile = profile
        self.envelope = env_arr.ravel()
        self._base_diagonal = base_diagonal
        self._reverse_profile = np.ascontiguousarray(profile.conj())

        for array in (
            self.base.data,
            self.base.indices,
            self.base.indptr,
            self.diagonal,
            self.forward,
            self.reverse,
            self.profile,
            self.envelope,
            self._base_diagonal,
            self._reverse_profile,
        ):
            array.flags.writeable = False

    def matrix(self, gate=0.0, bond=0.0):
        """Return an independent canonical CSR matrix at ``(gate, bond)``."""
        gate = _real("gate", gate)
        bond = _real("bond", bond)
        data = self.base.data.copy()
        if gate != 0.0:
            data.real[self.diagonal] = self._base_diagonal + gate * self.envelope
        if bond != 0.0:
            data[self.forward] = -1.0 + bond * self.profile
            data[self.reverse] = -1.0 + bond * self._reverse_profile
        mat = sparse.csr_matrix(
            (data, self.base.indices, self.base.indptr),
            shape=self.base.shape,
            copy=False,
        )
        mat.has_canonical_format = True
        return mat


def benchmark_grid(width, energy=0.37):
    """Construct the ``WireGrid`` matching ``benchmark_pipeline.device(width)``."""
    if isinstance(width, (bool, np.bool_)) or not isinstance(width, (int, np.integer)):
        raise ValueError("width must be an integer")
    width = int(width)
    if width < 1:
        raise ValueError("width must be at least 1")
    shape = (2 * width, width)
    base = 4 + 0.4 * (np.random.default_rng(42).random(shape) - 0.5)
    x, y = np.ogrid[-1:1:complex(2 * width), -1:1:complex(width)]
    envelope = np.exp(-6 * x**2 - 2 * y**2)
    bond_profile = 1 + 0.5j * (2 * np.arange(width, dtype=np.float64) / width - 1)
    return WireGrid(base, envelope, bond_profile, energy=energy)
