"""Rejoin two real wire halves at the complex central bond."""
import warnings

import numpy as np
from scipy.linalg.lapack import zgecon, zgesv, zlange


try:
    from .wire_lapack import solve as _native_solve
except ModuleNotFoundError:
    try:
        from wire_lapack import solve as _native_solve  # in-place development build
    except ModuleNotFoundError:
        _native_solve = None


class WireConditionWarning(RuntimeWarning):
    """Dense elimination can magnify roundoff, even with unitary output."""


def solve_contact(a, b, *, overwrite=False):
    """Solve in double precision and estimate sensitivity from the same LU."""
    if not b.shape[1]:
        return np.empty_like(b)
    a = np.asfortranarray(a, dtype=np.complex128)
    if _native_solve is None:
        norm = zlange("1", a)
        lu, _, x, info = zgesv(a, b, overwrite_a=overwrite)
        if not info:
            rcond, info = zgecon(lu, norm)
    else:
        private = a if overwrite else a.copy(order="F")
        x, rcond, info = _native_solve(private, np.asfortranarray(b, dtype=np.complex128))
    if info:
        raise np.linalg.LinAlgError(f"Contact solve failed with LAPACK status {info}")
    if not np.isfinite(rcond):
        raise ArithmeticError("Invalid reciprocal condition estimate")
    # This is a diagnostic for the retained block only. It cannot bound
    # the effect of eliminating an ill-conditioned wire interior.
    if rcond < np.finfo(float).eps / 1e-8:
        warnings.warn(f"Sensitive contact solve (rcond={rcond:.2e}). "
                      "Check against full Kwant near narrow resonances.",
                      WireConditionWarning, stacklevel=2)
    return x


class SplitJoin:
    """Eliminate the outer contacts once for all bonds at one gate value.

    The four columns retained by cuDSS run from left to right. There is
    no coupling between halves until the central diagonal link is restored.
    """

    def __init__(self, contacts, schur):
        self.contacts = contacts
        w = contacts.width
        if schur.shape != (4*w, 4*w) or not np.isfinite(schur).all():
            raise ArithmeticError("Invalid split Schur complement")
        self.center = np.array(schur[w:3*w, w:3*w], dtype=complex, order="F")
        self.rhs = np.empty_like(contacts.rhs)
        self.edges = []
        for k, end, inside in [(0, 0, 1), (1, 3, 2)]:
            i = slice(k*w, (k+1)*w)
            j = slice(end*w, (end+1)*w)
            t = slice(inside*w, (inside+1)*w)
            a = schur[j, j] - contacts.correction[i, i]
            b = np.column_stack((schur[j, t], contacts.rhs[i]))
            solution = solve_contact(a, b, overwrite=True)
            update = schur[t, j] @ solution
            self.center[i, i] -= update[:, :w]
            self.rhs[i] = -update[:, w:]
            self.edges.append((i, solution))

    def solve(self, hopping):
        """Each call owns its complex workspace, including both link directions."""
        c = self.contacts
        w = c.width
        center = self.center.copy(order="F")
        d = np.arange(w)
        center[d, d+w] = hopping
        center[d+w, d] = hopping.conj()
        internal = solve_contact(center, self.rhs, overwrite=True)
        external = np.empty_like(self.rhs)
        for i, values in self.edges:
            external[i] = values[:, w:] - values[:, :w] @ internal[i]
        return c.offset - c.projection @ external
