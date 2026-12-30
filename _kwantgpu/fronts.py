"""Experimental vertex-separator multifrontal elimination at fixed energy.

The children share the separator. Each returns only a correction on its
outside neighbors. The parent adds both corrections to its own Hamiltonian
entries before eliminating the separator. The root keeps all lead contacts.
"""
from dataclasses import dataclass

import numpy as np
from scipy.sparse.csgraph import dijkstra, maximum_bipartite_matching

from .cuda_graph import _Replay, _shift_columns, _shift_width
from .graph_plan import _metis_splitter, _site_graph, _spatial
from .quadtree import _ILL_GROWTH_LIMIT, _ILL_PIV_LIMIT_FP64


def _cover(cross):
    """Minimum vertex cover of crossing bonds by alternating paths (König)."""
    match = maximum_bipartite_matching(cross, perm_type="column")
    inverse = np.full(cross.shape[1], -1, int)
    used = np.flatnonzero(match >= 0)
    inverse[match[used]] = used
    left = match < 0
    right = np.zeros(cross.shape[1], bool)
    queue = list(np.flatnonzero(left))
    for i in queue:
        for j in cross.indices[cross.indptr[i]:cross.indptr[i+1]]:
            if not right[j]:
                right[j] = True
                k = inverse[j]
                if k >= 0 and not left[k]:
                    left[k] = True
                    queue.append(k)
    return ~left, right


def _splitter(plan, graph, method):
    xyz = np.asarray([site.pos for site in plan.system.sites])
    if method == 'metis':
        split = _metis_splitter(graph, np.ones(plan.n_sites, int))
        if split is None:
            raise ImportError('METIS cuts require pymetis>=2025.2')
        return split
    if method == 'distance':
        # Bisect in hopping distance between the two most separated contacts.
        leads = plan.system.lead_interfaces
        dist = np.stack([dijkstra(graph, indices=idx, min_only=True,
                                  unweighted=True, directed=False) for idx in leads])
        gaps = np.stack([dist[:, idx].min(axis=1) for idx in leads])
        if not np.isfinite(dist).all():
            raise ValueError('Contact-distance ordering needs a connected graph')
        i, j = np.unravel_index(gaps.argmax(), gaps.shape)
        layer = (dist[i] - dist[j])[:, None]

        def split(ids):
            return _spatial(ids, layer if np.ptp(layer[ids]) else xyz)
        return split
    if method == 'spatial':
        return lambda ids: _spatial(ids, xyz)
    raise ValueError(f'Unknown partition {method}')


@dataclass
class Level:
    # Rows within each front are [eliminate now, retain for parent].
    s: int
    b: int
    base: np.ndarray
    shifts: np.ndarray
    children: np.ndarray


def _pack(h, energy, site_of, nodes, previous, width, root):
    s = max(len(x) for x, _ in nodes)
    b = max(len(y) for _, y in nodes)
    d = s + b
    base = np.zeros((len(nodes), d, d), complex)
    shifts = np.full(base.shape, -1, np.int32)
    gather = np.full((*base.shape, 2), -1, np.int32)
    for k, (elim, ext) in enumerate(nodes):
        ids = np.r_[elim, ext]
        slots = np.r_[np.arange(len(elim)), s + np.arange(len(ext))]
        # Own all entries touching the pivot. Only the root owns H_contact.
        block = h[ids][:, ids].toarray()
        if not root:
            block[len(elim):, len(elim):] = 0
        base[k][np.ix_(slots, slots)] = block
        pad = np.arange(len(elim), s)
        base[k, pad, pad] = 1
        n = len(ids) if root else len(elim)
        diag = slots[:n]
        base[k, diag, diag] -= energy
        shifts[k, diag, diag] = site_of[ids[:n]]
        if previous is None:
            continue
        index = dict(zip(ids, slots))
        for side in (0, 1):
            child = 2*k + side
            boundary = previous[child][1]
            dest = [index[i] for i in boundary]
            ix = np.arange(len(dest))
            gather[k, :, :, side][np.ix_(dest, dest)] = (child*width + ix[:, None])*width + ix
    return Level(s, b, base, shifts, gather)


def fronts(plan, energy, method='spatial', leaf_max=32):
    """Split only non-contact sites. Build bottom-up maps for a batch of devices."""
    if plan.n_basis != 1 or not plan.hermitian or leaf_max < 1:
        raise ValueError('Expected a fixed Hermitian Hamiltonian and positive leaf size')
    h = plan.basis_csr[0]
    graph = _site_graph(h.astype(bool), plan.norb).copy()
    graph.setdiag(False)
    graph.eliminate_zeros()
    site_of = np.repeat(np.arange(plan.n_sites), plan.norb)
    contact_sites = np.unique(site_of[plan.contact_order])
    if callable(method):
        contact = np.zeros(plan.n_sites, bool)
        contact[contact_sites] = True
        xyz = np.asarray([site.pos for site in plan.system.sites])
        split = method(graph.copy(), xyz, plan.norb.copy(), contact, leaf_max)
    else:
        split = _splitter(plan, graph, method)
    interior = np.setdiff1d(np.arange(plan.n_sites), contact_sites)
    if plan.norb[contact_sites].sum() != plan.n_contacts or not len(interior):
        raise ValueError('Expected full contact sites and a nonempty interior')
    # Use the same depth for all subdomains so every level can run as a batch.
    count = int(plan.norb[interior].sum())
    depth = max(0, ((count - 1) // leaf_max).bit_length())
    levels = [[] for _ in range(depth + 1)]

    def orbitals(sites):
        if np.all(plan.norb == 1):
            return sites
        return np.flatnonzero(np.isin(site_of, sites))

    def visit(ids, level):
        if level:
            neighbors = np.unique(graph[ids].indices)
            boundary = orbitals(np.setdiff1d(neighbors, ids))
        else:
            boundary = plan.contact_order
        if level == depth:
            elim = ids
        else:
            if len(ids) < 2:
                left, elim, right = ids, ids[:0], ids[:0]
            elif callable(method):
                left, elim, right = split(ids.copy(), level)
                merged = np.concatenate((left, elim, right))
                if (not np.array_equal(np.sort(merged), np.sort(ids))
                        or graph[left][:, right].nnz):
                    raise ValueError("Invalid vertex separator")
            else:
                left, right = split(ids)
                lmask, rmask = _cover(graph[left][:, right])
                elim = np.r_[left[lmask], right[rmask]]
                left, right = left[~lmask], right[~rmask]
            visit(left, level+1)
            visit(right, level+1)
        levels[level].append((orbitals(elim), boundary))

    visit(interior, 0)
    out, previous, width = [], None, 0
    shift_columns = _shift_columns(plan)
    for level, nodes in reversed(list(enumerate(levels))):
        packed = _pack(h, energy, shift_columns, nodes, previous, width, level == 0)
        out.append(packed)
        previous, width = nodes, packed.b
    return out


class _FrontBase(_Replay):
    def _prepare_maps(self, cp):
        self.maps = [(x.s, x.b, cp.asarray(x.base), cp.asarray(x.shifts),
                      cp.asarray(x.children)) for x in self.levels]
        self.zero = cp.zeros(1, complex)
        self.assemble = cp.ElementwiseKernel(
            'raw complex128 base, raw int32 site, raw int32 child, raw complex128 prev, '
            'raw T delta, int64 stride, int64 width, int64 sites',
            'complex128 value', '''
            long long k = i % stride, sample = i / stride;
            value = base[k];
            if (site[k] >= 0) value += delta[sample*sites + site[k]];
            for (int j=0; j<2; ++j) {
                int p = child[2*k+j];
                if (p >= 0) value += prev[sample*width+p];
            }''', 'assemble_front')


class FrontReplay(_FrontBase):
    """Research path. Reuse the same lead solve, final checks and GPU launch as the tree."""

    def __init__(self, plan, energy, batch, budget, method, leaf_max):
        self.levels = fronts(plan, energy, method, leaf_max)
        peak = max(x.base.nbytes for x in self.levels)
        if 3*batch*peak > budget:
            raise NotImplementedError('Fronts exceed the GPU workspace budget')
        super().__init__(plan, energy, batch, budget)

    def _prepare(self, plan, energy, batch, cp):
        from .surface_scattering import _couplings
        eng = plan._transport(cuda=True, precision="float64")
        sigma, _ = eng.leads([plan.reference], np.array([energy]))
        w, counts = _couplings(sigma, eng.sizes, plan.n_contacts, cp)
        self._prepare_maps(cp)
        return sigma, w, counts, eng.sizes, _shift_width(plan)

    def _reduce(self, cp):
        batch, sites = self.delta.shape
        prev, width = self.zero, 0
        bad = cp.zeros(1, bool)
        for s, b, base, shifts, children in self.maps:
            a = self.assemble(base, shifts, children, prev, self.delta,
                              base.size, width, sites, size=batch*base.size)
            a = a.reshape(batch, *base.shape)
            piv = cp.ones(batch*len(base), dtype=cp.float32)
            prev = self.blas.eliminate(cp, a, s, b, True, self.flag, piv)
            width = prev.size // batch
            if width:
                bad |= (~(cp.abs(prev) <= _ILL_GROWTH_LIMIT)).any()
                bad |= (~(piv >= _ILL_PIV_LIMIT_FP64)).any()
        return prev[:, 0], bad[0]
