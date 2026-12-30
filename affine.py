"""Prepared CPU assembly of affine Kwant 1.5 mode-matching equations."""
from collections.abc import Mapping
from math import isfinite
from numbers import Real

import numpy as np
from kwant.solvers.common import SMatrix
from kwant.system import is_selfenergy_lead
from scipy import sparse

from reuse import ReusingSolver, _equations


def _numpy(base, coeffs, delta, out):
    np.einsum("i,ij->j", delta, coeffs, out=out)
    out += base


def _real(name, value):
    if not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"Expected a finite real value for {name!r}")
    return float(value)


def _keys(coo):
    """Row-major slot numbers, including explicitly stored zeros."""
    return np.ravel_multi_index((coo.row, coo.col), coo.shape)


class AffinePlan:
    """Prepare all-lead scattering equations at one energy.

    The caller guarantees a fixed geometry and leads, and a Hermitian device
    Hamiltonian affine in the real parameters in `names`. For example, a
    hopping may be t + 1j * alpha, but exp(1j * alpha) is nonlinear. The
    reference `params` includes any fixed parameters. Unit shifts extract
    coefficients and check the lead equations at those points only. They
    cannot establish affinity or lead independence for arbitrary callbacks.

    A callable kernel(base, coeffs, delta, out) fills out[:] with
    base + delta @ coeffs. All arrays are C contiguous. base and out are
    complex128[nnz], coeffs is complex128[len(names), nnz], and delta is
    float64[len(names)] in names order. Only out may be modified.
    """

    def __init__(self, system, energy, *, params, names, kernel="numpy"):
        if callable(kernel):
            self._kernel = kernel
        elif kernel == "numpy":
            self._kernel = _numpy
        elif kernel == "cython":
            from affine_kernel import assemble
            self._kernel = assemble
        elif kernel == "rust":
            from affine_rust import assemble
            self._kernel = assemble
        else:
            raise ValueError("Expected 'numpy', 'cython', 'rust' or a callable kernel")

        self.names = tuple(names)
        if (isinstance(names, str) or len(set(self.names)) != len(self.names)
                or any(not isinstance(n, str) or n not in params for n in self.names)):
            raise ValueError("Expected distinct parameter names present in params")
        params = dict(params)
        self._reference = {n: _real(n, params[n]) for n in self.names}
        params.update(self._reference)
        if any(is_selfenergy_lead(lead) for lead in system.leads):
            raise ValueError("All leads must support scattering modes")

        solver = ReusingSolver()
        self._leads = list(range(len(system.leads)))
        lhs, self._rhs, self._keep, norb, self._info = _equations(
            solver, system, self._leads, energy, params)
        self.num_orb = norb
        base = lhs.tocoo()
        keys = _keys(base)
        differences = []
        for name, value in self._reference.items():
            if value + 1 == value:
                raise ValueError(f"Cannot apply a unit shift to {name!r}")
            shifted, rhs, keep, n, _ = _equations(
                solver, system, self._leads, energy, {**params, name: value + 1})
            if (n != norb or shifted.shape != lhs.shape or rhs.shape != self._rhs.shape
                    or not np.array_equal(keep, self._keep) or (rhs != self._rhs).nnz):
                raise ValueError(f"Expected fixed leads and geometry for {name!r}")
            diff = (shifted - lhs).tocoo()
            if np.any(diff.row >= norb) or np.any(diff.col >= norb):
                raise ValueError(f"Expected fixed leads for {name!r}")
            differences.append(diff)
            keys = np.union1d(keys, _keys(shifted.tocoo()))

        # Sorted unique coordinates give exactly the data order in canonical CSR.
        values = np.zeros(len(keys), dtype=np.complex128)
        values[np.searchsorted(keys, _keys(base))] = base.data
        self._base = sparse.csr_matrix(
            (values, np.unravel_index(keys, lhs.shape)), shape=lhs.shape)
        self._coeffs = np.zeros((len(self.names), len(keys)), dtype=np.complex128)
        for row, diff in zip(self._coeffs, differences):
            row[np.searchsorted(keys, _keys(diff))] = diff.data

        for matrix in (self._base, self._rhs):
            for array in (matrix.data, matrix.indices, matrix.indptr):
                array.flags.writeable = False
        self._coeffs.flags.writeable = self._keep.flags.writeable = False

    def assemble(self, params):
        """Return (lhs, rhs, keep, smatrix) for absolute varied values.

        Missing names take their reference values. Only lhs.data and the
        uninitialized smatrix.data are per-call writable buffers. Fill the
        latter with the solution rows selected by keep before using it.
        """
        if not isinstance(params, Mapping):
            raise TypeError("Expected a mapping of varied parameter values")
        unknown = params.keys() - self._reference.keys()
        if unknown:
            raise ValueError(f"Unknown varied parameters: {unknown}")
        delta = np.array([_real(n, params.get(n, v)) - v
                          for n, v in self._reference.items()], dtype=np.float64)
        base = self._base
        out = np.empty_like(base.data)
        self._kernel(base.data, self._coeffs, delta, out)
        lhs = sparse.csr_matrix((out, base.indices, base.indptr), shape=base.shape)
        lhs.has_canonical_format = True
        data = np.empty((len(self._keep), self._rhs.shape[1]), dtype=np.complex128)
        smatrix = SMatrix(data, self._info.copy(), self._leads.copy(),
                          self._leads.copy(), True)
        return lhs, self._rhs, self._keep, smatrix
