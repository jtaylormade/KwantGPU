"""Delay resonant modes of a separable strip until the open contact solve."""
import numpy as np

from . import cudss_residual
from .surface_scattering import _couplings


def _cos(n):
    return np.cos(np.pi * np.arange(1, n + 1) / (n + 1))


def strip(plan, tree):
    """Certify a fixed real Kronecker sum with complete end contacts.

    Coordinates and site counts alone do not establish separability. Check
    every diagonal, every hopping, the absence of other entries and the
    contact order. No assumptions about lead dispersions are needed.
    """
    if (not plan.check or len(plan.interfaces) != 2 or plan.system.parameters
            or len(plan.interfaces[0]) != len(plan.interfaces[1])):
        return None
    w = len(plan.interfaces[0])
    if w < 2:
        return None
    if plan.n_basis != 1 or not plan.real_basis:
        return None
    h = plan.basis_csr[0]
    order = plan.contact_order
    n = h.shape[0]
    length, rem = divmod(n, w)
    if (length < 3 or rem or not np.array_equal(order, np.r_[0:w, n-w:n])
            or np.any(h.data.imag)):
        return None
    a, tx, ty = (float(h[0, k].real) for k in (0, w, 1))
    if (not tx or not ty or not np.isfinite([a, tx, ty]).all()
            or h.nnz != n * (a != 0) + 2 * (n - w + n - length)):
        return None
    if not np.all(h.diagonal() == a):
        return None
    across = np.full(n-1, ty)
    across[w-1::w] = 0
    for sign in (-1, 1):
        if (not np.all(h.diagonal(sign*w) == tx)
                or not np.array_equal(h.diagonal(sign), across)):
            return None
    return Strip(length, w, a, tx, ty, tree)


class Strip:
    def __init__(self, length, width, onsite, tx, ty, tree):
        self.w, self.tx = width, tx
        self.levels = onsite + 2 * ty * _cos(width)
        self.interior = self.levels[:, None] + 2 * tx * _cos(length-2)
        j = np.arange(1, length-1)
        self.v = tx * np.sqrt(2 / (length-1)) * np.sin(np.pi*j/(length-1))
        self.sign = np.where(j % 2, 1, -1)
        k = np.arange(1, width+1)
        self.u = np.sqrt(2/(width+1)) * np.sin(np.pi/(width+1)*np.outer(k, k))
        self.scale = max(abs(tx), abs(ty))
        self.poles = None
        if tree is not None:
            # The bounds are only a predictor. A different site embedding
            # may change the cuts but never the independently checked solve.
            shapes = set()
            for level in tree.levels:
                for node in level:
                    if not len(node.sep):
                        continue
                    x0, y0 = divmod(int(node.sites.min()), width)
                    x1, y1 = divmod(int(node.sites.max()), width)
                    m = x1 - x0 - 1
                    n = y1 - y0 + 1 - (y0 > 0) - (y1 < width-1)
                    if m > 0 and n > 0:
                        shapes.add((m, n))
            levels = [onsite + 2*tx*_cos(m)[:, None] + 2*ty*_cos(n)
                      for m, n in shapes]
            self.poles = np.unique(np.concatenate([q.ravel() for q in levels] + [[]]))

    def candidates(self, es):
        if self.poles is None or not len(self.poles):
            return []
        tol = 1.e-10 * self.scale
        lo = np.searchsorted(self.poles, es-tol)
        hi = np.searchsorted(self.poles, es+tol)
        return np.flatnonzero(hi > lo)

    def solve(self, energy, sigma, xp):
        """Schur complement in the sine basis, with near-pole modes retained.

        The two end slices couple to each longitudinal sine mode by v and
        (+/-)v. Delay small denominators, including exact zeros. This is
        an exact reordering and does not shift the energy or add absorption.
        """
        w = self.w
        d = self.interior - energy
        safe = abs(d) >= 1.e-4 * self.scale
        i, j = np.nonzero(~safe)
        if len(i) > w:
            return None
        inv = np.divide(self.v**2, d, where=safe, out=np.zeros_like(d))
        diag = self.levels - energy - inv.sum(axis=1)
        cross = -(inv * self.sign).sum(axis=1)
        n = 2*w + len(i)
        a = np.zeros((n, n), complex)
        k = np.arange(w)
        a[k,k] = a[w+k,w+k] = diag
        a[k,w+k] = a[w+k,k] = cross
        b = np.arange(2*w, n)
        a[b,b] = d[i,j]
        a[i,b] = a[b,i] = self.v[j]
        a[w+i,b] = a[b,w+i] = self.v[j] * self.sign[j]
        try:
            u = xp.asarray(self.u, dtype=complex)
            a = xp.asarray(a)
            sig = xp.zeros_like(sigma)
            for start in (0, w):
                s = slice(start, start+w)
                sig[:, s, s] = u.T @ sigma[:, s, s] @ u
            a[:2*w, :2*w] += sig[0]
            modes, counts = _couplings(sig, [w, w], n, xp)
            m = modes[0]
            if not m.shape[1]:
                return None
            # At a threshold a tiny positive eigenvalue of Gamma can have
            # a large relative error. Re-factor in the open subspace.
            v = m / xp.linalg.norm(m, axis=0)
            gamma = 1j * (a - a.conj().T)
            m = v @ xp.linalg.cholesky(v.conj().T @ gamma @ v)
            if not bool(xp.max(abs(gamma - m @ m.conj().T)) <= 1.e-10*self.scale):
                return None
            x = xp.linalg.solve(-a, m)
            residual = xp.linalg.norm(a @ x + m) / xp.linalg.norm(m)
            if not bool(residual <= cudss_residual.LIMIT):
                return None
            eye = xp.eye(m.shape[1])
            sm = eye - 1j * m.conj().T @ x
            if not bool(xp.max(abs(sm.conj().T @ sm - eye)) <= 1.e-9):
                return None
            split = int(counts[0, 0])
            cols = (slice(None, split), slice(split, None))
            t = xp.stack([xp.sum(abs(sm[r, c])**2) for r in cols for c in cols])
            result = (t.reshape(2, 2) * xp.asarray([[-1., 1.], [1., -1.]])
                      + xp.diag(xp.asarray(counts[0])))
            from .surface import _sector_unitarity_bad
            if not bool(_sector_unitarity_bad(result[None], xp, 1.e-9).any()):
                return result
        except (ArithmeticError, MemoryError, np.linalg.LinAlgError):
            pass
        return None
