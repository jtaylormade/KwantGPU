"""Opt-in augmented partial factorization for fixed-energy CUDA replay.

With B = H + delta - E + Sigma, eliminate the physical rows of
[[B, W], [W†, 0]]. The remaining Schur complement is -W† B^-1 W =
W† G^r W, already in the channel order expected by Fisher–Lee.
"""
import numpy as np
from scipy import sparse

from .cuda_graph import _shift_columns, _shift_width
from .fronts import _FrontBase, _cover, _pack
from .graph_plan import _site_graph, _spatial
from .surface_scattering import _couplings


def _levels(plan, energy, sigma, w, leaf_max=32):
    """Keep each dense lead patch together until a spatial cut crosses it."""
    if plan.n_basis != 1 or not plan.hermitian:
        raise NotImplementedError("APF needs a fixed Hermitian device")
    n, k = plan.n_orbitals, w.shape[1]
    if not k:
        raise NotImplementedError("No propagating channels")
    # Scatter from lead/sector order to the device's orbital numbering.
    order = plan.contact_order
    lift = sparse.csr_matrix((np.ones(len(order)), (order, np.arange(len(order)))),
                             shape=(n, len(order)))
    h = plan.basis_csr[0] + lift @ sparse.csr_matrix(sigma) @ lift.T
    coupling = lift @ sparse.csr_matrix(w)
    aug = sparse.bmat([[h, coupling], [coupling.getH(), None]], format="csr")
    # A one-sided nonzero in a retarded block also requires a graph edge.
    pattern = aug.astype(bool)
    entries = None
    if plan.entries is not None:
        entries = plan.entries.copy()
        entries.resize(aug.shape)
        pattern = pattern.maximum(entries.astype(bool))
    pattern = pattern.maximum(pattern.T).tocsr()
    graph = _site_graph(pattern[:n, :n], plan.norb)
    xyz = np.asarray([site.pos for site in plan.system.sites])
    site_of = np.repeat(np.arange(plan.n_sites), plan.norb)
    patches = [np.unique(site_of[idx]) for idx in plan.interfaces]
    depth = ((n - 1) // leaf_max).bit_length()
    tree = [[] for _ in range(depth + 1)]

    def orbitals(ids):
        if n == plan.n_sites:
            return ids
        return np.flatnonzero(np.isin(site_of, ids))

    def visit(ids, level):
        inside = orbitals(ids)
        boundary = (np.setdiff1d(pattern[inside].indices, inside)
                    if level else np.arange(n, n + k))
        if level == depth:
            elim = inside
        else:
            left, right = _spatial(ids, xyz) if len(ids) > 1 else (ids, ids[:0])
            # A cut through a dense self-energy would carry much of that
            # contact down both subtrees. Pivot the patch at this separator.
            crossing = [p for p in patches if np.isin(p, left).any()
                        and np.isin(p, right).any()]
            patch = np.intersect1d(ids, np.concatenate(crossing)) if crossing else ids[:0]
            left = left[~np.isin(left, patch)]
            right = right[~np.isin(right, patch)]
            lm, rm = _cover(graph[left][:, right])
            elim = orbitals(np.r_[patch, left[lm], right[rm]])
            visit(left[~lm], level + 1)
            visit(right[~rm], level + 1)
        tree[level].append((elim, boundary))

    visit(np.arange(plan.n_sites), 0)
    levels, previous, width = [], None, 0
    shift_columns = _shift_columns(plan)
    for nodes in reversed(tree):
        # Even at the root, retained channels have no energy or onsite shift.
        level = _pack(aug, energy, shift_columns, nodes, previous, width, root=False)
        if entries is not None:
            labels = _pack(entries, 0, shift_columns, nodes, None, 0, root=False)
            level.shifts[:] = labels.base.real.astype(np.int32)-1
            for row, (elim, _) in enumerate(nodes):
                level.shifts[row, len(elim):level.s] = -1
        levels.append(level)
        previous, width = nodes, level.b
    return levels


class _APF(_FrontBase):

    def __init__(self, plan, energy, batch, budget, *, capture=True):
        self.budget = budget
        super().__init__(plan, energy, batch, budget, capture=capture)

    def _prepare(self, plan, energy, batch, cp):
        eng = plan._transport(cuda=True, precision="float64")
        sigma, _ = eng.leads([plan.reference], np.array([energy]))
        w, counts = _couplings(sigma, eng.sizes, plan.n_contacts, cp)
        self.levels = _levels(plan, energy, sigma[0].get(), w[0].get())
        if 3 * batch * max(x.base.nbytes for x in self.levels) > self.budget:
            raise MemoryError("APF fronts exceed the GPU workspace budget")
        self._prepare_maps(cp)
        return sigma, w, counts, eng.sizes, _shift_width(plan)

    def _reduce(self, cp):
        batch, sites = self.delta.shape
        prev, width = self.zero, 0
        bad = cp.zeros(len(self.flag), bool)
        for s, b, base, shifts, children in self.maps:
            count = batch * len(base)
            a = self.assemble(base, shifts, children, prev, self.delta,
                              base.size, width, sites, size=batch * base.size)
            a = a.reshape(count, s+b, s+b)
            prev = a[:, s:, s:]
            if s and b:
                # GraphBlas.eliminate symmetrizes. Retarded fronts require
                # independent off-diagonal blocks and the full complex update.
                piv = cp.empty(count, dtype=cp.float32)
                x = self.blas.solve(a[:, :s, :s], a[:, :s, s:], self.flag, piv)
                # Out-of-place subtraction packs the strided trailing block
                # directly into the contiguous buffer used by the next gather.
                prev = prev - self.blas.gemm(a[:, s:, :s], x)
                del x
                bad |= (~(piv >= self.pivot_limit)).reshape(len(bad), -1).any(axis=1)
            del a
            width = prev.size // batch
            if width:
                bad |= (~(cp.abs(prev) <= self.growth_limit)).reshape(len(bad), -1).any(axis=1)
        return prev, bad

    def _finish(self, cp, a, bad):
        return self._sector_probabilities(cp, a, bad)


def make(plan, energy, batch, budget):
    """Capture an FP64 APF replay with the same run/close contract as _Replay."""
    return _APF(plan, energy, batch, budget)
