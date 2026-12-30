"""Reuse fixed conservation sectors while retaining Kwant's mode gauge.

A sector is either a ``slice`` (contiguous, canonical block of orbitals) or an
integer index array (a permuted sector, e.g. site-by-site ``sigma_z`` orbitals).
Both describe the same thing: orbital ``idx[k]`` of the lead is column ``k`` of
the sector projector.
"""
import kwant
import numpy as np
from kwant.physics import leads
from scipy.linalg import block_diag


def sectors(lead, reference):
    """Recognize ordinary leads with fixed, canonical conservation-law bases."""
    if (type(lead) is not kwant.builder.InfiniteSystem
            or any(x is not None for x in lead._symmetries)
            or lead._cons_law is None
            or any(x._onsite_param_names for x in lead._cons_law)
            or "modes" in vars(lead)):
        return None
    p = lead.discrete_symmetry(params=reference).projectors
    if not p or p[0].shape[0] > 256:
        return None
    n = p[0].shape[0]
    full = np.hstack([x.toarray() for x in p])
    ends = np.cumsum([0] + [x.shape[1] for x in p])
    if np.array_equal(full, np.eye(n)):
        return [slice(i, j) for i, j in zip(ends, ends[1:])]
    # Orbitals ordered site by site make the stacked projectors a permutation
    # matrix. Each sector then selects a disjoint set of orbitals.
    if full.shape != (n, n):
        return None
    order = full.argmax(axis=0)
    if (not np.array_equal(np.sort(order), np.arange(n))
            or not np.array_equal(full, np.eye(n)[:, order])):
        return None
    return [order[i:j].astype(np.intp) for i, j in zip(ends, ends[1:])]


def size(sector):
    """Number of orbitals in a slice or index-array sector."""
    return sector.stop - sector.start if isinstance(sector, slice) else len(sector)


def indices(sector):
    """Sector as an index array into the lead orbitals."""
    if isinstance(sector, slice):
        return np.arange(sector.start, sector.stop)
    return sector


def take(matrix, sector):
    """Diagonal block of `matrix` for a slice or index-array sector."""
    if isinstance(sector, slice):
        return matrix[sector, sector]
    return matrix[np.ix_(sector, sector)]


def mixes(matrix, sector):
    """Whether `matrix` couples the sector to the other orbitals."""
    if isinstance(sector, slice):
        return bool(np.any(matrix[sector, :sector.start]) or np.any(matrix[sector, sector.stop:]))
    rest = np.setdiff1d(np.arange(len(matrix)), sector)
    return bool(np.any(matrix[np.ix_(sector, rest)]))


def order(sectors):
    """Lead orbitals listed sector by sector."""
    return np.concatenate([indices(x) for x in sectors])


def modes(lead, blocks, energy, point):
    """Use Kwant's block solver directly only for independent, distinct sectors."""
    if blocks is None:
        return lead.modes(energy, params=point)
    h = lead.cell_hamiltonian(params=point)
    t = lead.inter_cell_hopping(params=point)
    if t.shape != h.shape or not np.any(t):
        return lead.modes(energy, params=point)
    h.flat[::len(h)+1] -= energy
    perm = any(not isinstance(a, slice) for a in blocks)
    # ix_ is exact for slices too, so a single code path serves both layouts.
    ix = [np.ix_(indices(a), indices(a)) for a in blocks]
    cross = lambda m, a, b: m[np.ix_(indices(a), indices(b))]
    for i, a in enumerate(blocks):
        if not np.any(t[ix[i]]):
            return lead.modes(energy, params=point)
        for j, b in enumerate(blocks[:i]):
            if (np.any(cross(h, a, b)) or np.any(cross(h, b, a))
                    or np.any(cross(t, a, b)) or np.any(cross(t, b, a))
                    or (h[ix[i]].shape == h[ix[j]].shape and np.allclose(h[ix[j]], h[ix[i]])
                        and np.allclose(t[ix[j]], t[ix[i]]))):
                return lead.modes(energy, params=point)
    # Preserve Kwant's projection arithmetic, including signed zeros.
    parts = [leads.compute_block_modes(h[x] + 0j, t[x] + 0j, 1e6,
                                       None, None, None, None) for x in ix]
    wf, k, v, vectors, inverse, roots = zip(*parts)
    nm = [len(speed)//2 for speed in v]

    def combine(matrices):
        groups = [(m[:, :n], m[:, n:2*n], m[:, 2*n:]) for m, n in zip(matrices, nm)]
        return np.hstack([block_diag(*group) for group in zip(*groups)])

    waves, sqrt_hop = combine(wf), block_diag(*roots)
    if perm:
        # Kwant maps block coordinates back with the stacked projectors
        # (P @ wf, P @ sqrt_hop), where P[order[c], c] = 1.
        p = np.empty(len(h), np.intp)
        p[order(blocks)] = np.arange(len(h))
        waves, sqrt_hop = waves[p], sqrt_hop[p]
    prop = leads.PropagatingModes(waves, leads.group_halves(v), leads.group_halves(k))
    prop.block_nmodes = nm
    stab = leads.StabilizedModes(combine(vectors), combine(inverse), sum(nm), sqrt_hop)
    return prop, stab
