"""Orbital-weighted vertex cuts near a geometric bisection."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow

from _kwantgpu.fronts import _cover


def _cut(band, source_neighbors, sink_neighbors, weights, distance):
    """Return masks for the source side and separator in the movable band."""
    n = len(weights)
    # Break equal-cost cuts toward the median. An extra orbital costs more
    # than the sum of all tie breakers. SciPy stores arc flows in int32.
    penalty = np.ceil(16 * distance / max(distance.max(), 1e-15)).astype(np.int64)
    capacity = weights * (1 + penalty.sum()) + penalty
    if capacity.sum() >= np.iinfo(np.int32).max:
        capacity = weights
    inf = int(capacity.sum()) + 1

    # Each site has one finite in -> out arc. Hops go from out to in.
    # The two exterior slabs have already been contracted to terminals.
    src, dst = 2*n, 2*n + 1
    i, j = band.nonzero()
    sites = np.arange(n)
    rows = np.r_[sites, n + i, np.full(len(source_neighbors), src), n + sink_neighbors]
    cols = np.r_[n + sites, j, source_neighbors, np.full(len(sink_neighbors), dst)]
    data = np.full(len(rows), inf, dtype=np.int64)
    data[:n] = capacity
    network = csr_matrix((data, (rows, cols)), shape=(dst + 1, dst + 1))
    residual = network - maximum_flow(network, src, dst).flow
    residual.eliminate_zeros()
    seen = np.zeros(dst + 1, bool)
    seen[breadth_first_order(residual, src, return_predecessors=False)] = True
    left = seen[n:2*n]
    return left, seen[:n] & ~left


def splitter(graph, xyz, norb, contact, leaf):
    """Build a splitter for the non-contact sites supplied by the caller."""
    norb = np.asarray(norb, dtype=np.int64)

    def split(ids, depth):
        n = len(ids)
        if n < 2:
            return ids, ids[:0], ids[:0]
        pos = xyz[ids]
        axis = np.ptp(pos, axis=0).argmax()
        ids = ids[np.argsort(pos[:, axis], kind='stable')]
        x = xyz[ids, axis].astype(float)
        weights = norb[ids]
        cumulative = weights.cumsum()
        total = cumulative[-1]
        breaks = np.flatnonzero(np.diff(x)) + 1
        if not len(breaks):
            breaks = np.arange(1, n)
        mid = breaks[np.argmin(abs(2 * cumulative[breaks - 1] - total))]

        # Anchor about 40% of the orbitals at each end. Long hops can
        # bypass the entire band, in which case a fixed bisection with
        # a minimum vertex cover still separates every crossing bond.
        lo = min(mid - 1, cumulative.searchsorted(0.4 * total, side='right'))
        hi = max(mid + 1, cumulative.searchsorted(0.6 * total) + 1)
        local = graph[ids][:, ids]
        cross = local[:mid, mid:]
        if not cross.nnz:
            return ids[:mid], ids[:0], ids[mid:]
        if not lo or hi == n or local[:lo, hi:].nnz:
            a, b = ids[:mid], ids[mid:]
            ma, mb = _cover(cross)
            return a[~ma], np.r_[a[ma], b[mb]], b[~mb]

        band = local[lo:hi]
        src = np.flatnonzero(np.diff(band[:, :lo].indptr))
        dst = np.flatnonzero(np.diff(band[:, hi:].indptr))
        distance = abs(x[lo:hi] - x[cumulative.searchsorted(total / 2)])
        left, sep = _cut(band[:, lo:hi], src, dst, weights[lo:hi], distance)
        movable = ids[lo:hi]
        return (np.r_[ids[:lo], movable[left]], movable[sep],
                np.r_[movable[~(left | sep)], ids[hi:]])

    return split
