"""CPU contact reduction for fixed Kwant mode-matching auxiliary modes.

Inputs must describe fixed leads/energy and a canonical CSR ``lhs`` plus CSC
``rhs``.  Device orbitals occupy indices below ``num_orb``; only that device
block may vary.  Requested ``keep`` rows must be auxiliary rows.  The reduction
is valid when the auxiliary block ``lhs[num_orb:, num_orb:]`` is nonsingular
and contact to it is nonempty but does not cover all device orbitals.
"""
import warnings

import numpy as np
from scipy import sparse
from scipy.linalg import LinAlgWarning, solve


class ContactReduction:
    """Pre-eliminate the fixed auxiliary output modes of a linear system."""

    def __init__(self, lhs, rhs, keep, num_orb):
        if (not sparse.isspmatrix_csr(lhs) or not lhs.has_canonical_format
                or lhs.dtype != np.dtype(np.complex128) or lhs.ndim != 2
                or lhs.shape[0] != lhs.shape[1]):
            raise ValueError("lhs must be a canonical complex128 CSR square matrix")
        if (not sparse.isspmatrix_csc(rhs) or not rhs.has_canonical_format
                or rhs.dtype != np.dtype(np.complex128) or rhs.ndim != 2
                or rhs.shape[0] != lhs.shape[0]):
            raise ValueError("rhs must be a canonical complex128 CSC matrix matching lhs")
        if (not isinstance(keep, np.ndarray) or keep.ndim != 1
                or keep.dtype.kind not in "iu"):
            raise ValueError("keep must be a one-dimensional integer numpy array")
        if not isinstance(num_orb, (int, np.integer)) or isinstance(num_orb, bool):
            raise ValueError("num_orb must be an integer")
        num_orb = int(num_orb)
        size = lhs.shape[0]
        if not 0 < num_orb < size:
            raise ValueError("num_orb must leave nonempty device and auxiliary blocks")
        if np.any(keep < num_orb) or np.any(keep >= size):
            raise ValueError("keep entries must be auxiliary row indices")
        if (not np.all(np.isfinite(lhs.data)) or not np.all(np.isfinite(rhs.data))):
            raise ValueError("lhs and rhs data must be finite")

        # Restrict each block before densifying.  Explicitly stored zeros do
        # not establish contact: they need no reduced equation.
        c = lhs[:num_orb, num_orb:]
        d = lhs[num_orb:, :num_orb]
        f = rhs[:num_orb, :]
        c.eliminate_zeros()
        d.eliminate_zeros()
        f.eliminate_zeros()
        contacted_rows = np.unique(c.nonzero()[0])
        contacted_cols = np.unique(d.nonzero()[1])
        source_rows = np.unique(f.nonzero()[0])
        self.indices = np.union1d(np.union1d(contacted_rows, contacted_cols),
                                  source_rows).astype(np.intp, copy=False)
        if not 0 < self.indices.size < num_orb:
            raise ValueError("no useful partial device/auxiliary contact reduction")

        c = c[self.indices, :].toarray(order="C")
        d = d[:, self.indices].toarray(order="C")
        f = f[self.indices, :].toarray(order="C")
        e = lhs[num_orb:, num_orb:].toarray(order="C")
        g = rhs[num_orb:, :].toarray(order="C")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", LinAlgWarning)
                solutions = solve(e, np.hstack((g, d)), assume_a="gen", check_finite=False)
        except (np.linalg.LinAlgError, LinAlgWarning) as exc:
            raise ValueError("singular auxiliary block or ill-conditioned lead elimination, "
                             "retry with schur=False") from exc
        if not np.all(np.isfinite(solutions)):
            raise ValueError("auxiliary solve produced nonfinite data")

        width = g.shape[1]
        u, v = solutions[:, :width], solutions[:, width:]
        selected = keep - num_orb
        self.correction = np.asarray(c @ v, dtype=np.complex128)
        self.rhs = np.asarray(f - c @ u, dtype=np.complex128)
        self.offset = np.asarray(u[selected], dtype=np.complex128)
        self.projection = np.asarray(v[selected], dtype=np.complex128)
