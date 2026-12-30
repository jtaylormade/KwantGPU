"""Fisher–Lee scattering in the eigenbasis of each contact broadening."""
import numpy as np

from .compiled import _errors


class SurfaceSMatrix:
    """Full scattering amplitudes in the lead broadening eigenbases.

    Both axes use the same channel ordering. Lead and sector queries follow
    Kwant's conventions, but there are no Bloch momenta or lead wave functions.
    """

    def __init__(self, data, counts, blocks):
        self.data = data
        self.leads_block_sizes = []
        self._slices = {}
        offset = 0
        for (lead, _), count in zip(blocks, counts):
            if lead == len(self.leads_block_sizes):
                self.leads_block_sizes.append([])
                start = offset
            sizes = self.leads_block_sizes[lead]
            self._slices[lead, len(sizes)] = slice(offset, offset + count)
            sizes.append(count)
            offset += count
            self._slices[lead] = slice(start, offset)

    def num_propagating(self, lead):
        """Number of open channels in a lead."""
        return sum(self.leads_block_sizes[lead])

    def submatrix(self, lead_out, lead_in):
        """Address a full lead by number or one sector by (lead, sector)."""
        return self.data[self._slices[lead_out], self._slices[lead_in]]

    def transmission(self, lead_out, lead_in):
        """Total probability, including ordinary reflection for identical labels."""
        return float(np.linalg.norm(self.submatrix(lead_out, lead_in)) ** 2)


def _couplings(sigma, sizes, w, xp):
    """Factor each sector broadening and pack open channels into W."""
    # A purely relative cutoff on Gamma would promote roundoff in an
    # evanescent sector to an open channel. Allow for surface solver residuals
    # and, if sigma was already rounded to single precision, input noise.
    tol = 32 * np.finfo(np.float32).eps if sigma.dtype == np.complex64 else 1.e-10
    counts = xp.zeros((len(sigma), len(sizes)), dtype=np.intp)
    factors = []
    start = 0
    for i, size in enumerate(sizes):
        if not size:
            continue
        c = slice(start, start + size)
        start += size
        block = xp.asarray(sigma[:, c, c], dtype=complex)
        gamma = 1j * (block - block.conj().swapaxes(1, 2))
        with _errors(xp):
            values, vectors = xp.linalg.eigh(gamma)
        scale = xp.maximum(1., xp.max(abs(block), axis=(1, 2)))
        cutoff = tol * xp.maximum(scale, values[:, -1])
        valid = xp.isfinite(cutoff) & (values[:, 0] >= -cutoff)
        counts[:, i] = xp.where(valid, (values > cutoff[:, None]).sum(axis=1), -1)
        factors.append((i, c, values[:, ::-1], vectors[:, :, ::-1]))

    # Pack W in sector order, padding only up to the largest total rank.
    counts = counts if xp is np else xp.asnumpy(counts)
    if (counts < 0).any():
        raise ArithmeticError("Nonfinite or nonretarded surface self-energy")
    offsets = counts.cumsum(axis=1) - counts
    ranks = counts.sum(axis=1)
    k = int(ranks.max())
    W = xp.zeros((len(sigma), w, k), dtype=complex)
    for i, c, values, vectors in factors:
        row, j = np.nonzero(np.arange(counts[:, i].max()) < counts[:, i, None])
        if not len(row):
            continue
        col = offsets[row, i] + j
        row, j, col = xp.asarray(np.stack((row, j, col)))
        u = vectors[row, :, j]
        pivot = xp.take_along_axis(u, abs(u).argmax(axis=1)[:, None], axis=1)
        W[row, c, col] = u * (pivot.conj() / abs(pivot)) * xp.sqrt(values[row, j, None])

    return W, counts


def scattering_blocks(ends, sigma, sizes, xp=np, *, weak=None):
    """Return one (NumPy S, tuple of sector ranks) per reduced device.

    As in surface.transmissions, the contact sectors come first in ends,
    followed by any other retained orbitals. A single sigma may be shared.
    Channels follow decreasing eigenvalue of Gamma within each sector, with
    the largest eigenvector entry made real and positive. Degenerate subspaces
    have arbitrary bases. These channels are not Kwant propagating modes.
    Resolve eigenvalues above 1e-10 * max(1, max|Sigma|, max eig(Gamma))
    per sector (32 float32 epsilons in place of 1e-10 for complex64 sigma).
    """
    n, w, v = ends.shape
    m = sum(sizes)
    if (w != v or m > w or any(s < 0 for s in sizes)
            or sigma.shape not in ((n, m, m), (1, m, m))):
        raise ValueError("Invalid contact or reduced matrix dimensions")
    if not n:
        return []

    W, counts = _couplings(sigma, sizes, w, xp)
    if weak is not None:
        # A propagating mode can be below FP32 resolution at a step.
        eig = xp.sum(abs(W)**2, axis=1)
        weak[:] = xp.any((eig > 0) & (eig <= 32*np.finfo(np.float32).eps), axis=1)
    k = W.shape[-1]
    ranks = counts.sum(axis=1)
    counts = np.broadcast_to(counts, (n, len(sizes)))
    ranks = np.broadcast_to(ranks, (n,))
    result = [(np.empty((0, 0), complex), tuple(row)) for row in counts.tolist()]
    if not k:
        return result

    # Closed samples need no solve, even if the isolated device is singular.
    active = np.flatnonzero(ranks)
    take = slice(None) if len(active) == n else xp.asarray(active)
    a = -xp.asarray(ends[take], dtype=complex)
    a[:, :m, :m] -= sigma if len(sigma) == 1 else sigma[take]
    rhs = xp.broadcast_to(W, (n, w, k))[take]
    if xp is np:
        gw = np.linalg.solve(a, rhs)
    else:
        from .block_cuda import batched_solve
        gw = batched_solve(a, rhs)
    s = xp.eye(k) - 1j * (rhs[:, :m].conj().swapaxes(1, 2) @ gw[:, :m])
    s = s if xp is np else xp.asnumpy(s)
    if not np.isfinite(s).all():
        raise ArithmeticError("Nonfinite surface scattering matrix")
    for i, matrix in zip(active, s):
        r = ranks[i]
        result[i] = (matrix[:r, :r].copy(), result[i][1])
    return result


def full_scattering(tb, energy, point, sigma):
    """Recover a flagged row in the original broadening eigenbasis.

    Attach the leads before eliminating any interior orbital. This remains
    defined at a pole of an isolated piece, including side-contact chains.
    """
    from scipy import sparse
    from scipy.sparse.linalg import splu
    from . import lead_blocks
    from .cudss_residual import LIMIT

    plan, xp = tb.plan, tb.xp
    # Keep eigenvectors and rank selection on the caller's original backend.
    w, counts = _couplings(sigma, tb.sizes, tb.contacts, xp)
    counts = tuple(counts[0])
    if not w.shape[-1]:
        return SurfaceSMatrix(np.empty((0, 0), complex), counts, tb.blocks)
    w = w[0] if xp is np else xp.asnumpy(w[0])
    sig = sigma[0] if xp is np else xp.asnumpy(sigma[0])
    system = plan.system
    offsets = plan._offsets
    orbitals = [np.concatenate([np.arange(offsets[j], offsets[j+1])
                                for j in iface]) for iface in system.lead_interfaces]
    order = np.concatenate([orbitals[i][lead_blocks.indices(block)]
                            for i, block in tb.blocks])
    h = system.hamiltonian_submatrix(params=point, sparse=True)
    n = h.shape[0]
    row, col = np.nonzero(sig)
    leads = sparse.csc_matrix((sig[row, col], (order[row], order[col])), shape=(n, n))
    a = energy * sparse.eye(n, format="csc") - h.tocsc() - leads
    try:
        lu = splu(a)
    except RuntimeError as exc:
        raise np.linalg.LinAlgError("Singular open system") from exc
    data = np.eye(w.shape[1], dtype=complex)
    step = max(1, (16 * 2**20) // (16 * n))
    for j in range(0, w.shape[1], step):
        block = w[:, j:j+step]
        rhs = np.zeros((n, block.shape[1]), complex, order="F")
        rhs[order] = block
        x = lu.solve(rhs)
        if not np.linalg.norm(a @ x - rhs) <= LIMIT * np.linalg.norm(rhs):
            raise ArithmeticError("Open-system residual failed")
        data[:, j:j+step] -= 1j * (w.conj().T @ x[order])
    if not np.isfinite(data).all():
        raise ArithmeticError("Nonfinite open-system surface scattering matrix")
    return SurfaceSMatrix(data, counts, tb.blocks)
