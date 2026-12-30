"""Level-synchronous slab dissection for rectangular lattices and wires."""

from functools import lru_cache
from itertools import product
from math import prod

import numpy as np


def _middle(n, low, high):
    # Put the extra layer against the free face. The shorter child then
    # inherits both boundaries, reducing the maximum exposed surface.
    return (n - 1) // 2 if low and not high else n // 2


def _schedule(shape, low, high, levels):
    """Minimize estimated padded elimination work over axis sequences."""
    # One interval type per (length, occupied lower face, occupied upper
    # face). Equal cuts along each axis make their Cartesian product exact
    # for a nearest-neighbor box, without enumerating every node.
    initial = tuple(((int(n), bool(a), bool(b)),)
                    for n, a, b in zip(shape, low, high))

    @lru_cache(None)
    def solve(box, remaining):
        surface = 0
        for intervals in product(*box):
            volume = prod(n for n, _, _ in intervals)
            surface = max(surface, sum((a + b) * (volume // n)
                                       for n, a, b in intervals))
        lengths = [max(n for n, _, _ in types) for types in box]
        size = prod(lengths)

        def work(s):
            # LU, triangular solves and Schur update with independent
            # maxima for the pivot and external dimensions.
            return s * (s*s + 3 * surface * (s + surface))

        choices = []
        if remaining:
            for axis, types in enumerate(box):
                if lengths[axis] < 3:
                    continue
                children = set()
                for n, a, b in types:
                    k = _middle(n, a, b)
                    if k:
                        children.add((k, a, True))
                    if n - k - 1:
                        children.add((n - k - 1, True, b))
                next_box = box[:axis] + (tuple(sorted(children)),) + box[axis+1:]
                cost, tail = solve(next_box, remaining - 1)
                choices.append((work(size // lengths[axis]) + 2 * cost, (axis,) + tail))
        return min(choices, default=(work(size), ()))

    return solve(initial, levels)[1]


def splitter(graph, xyz, norb, contact, leaf):
    """Return a fixed-depth splitter on global, non-contact site IDs."""
    interior = np.flatnonzero(~contact)
    if not len(interior):
        return lambda ids, depth: (ids, ids[:0], ids[:0])

    coords = np.stack([np.unique(x, return_inverse=True)[1] for x in xyz.T])
    lo = coords[:, interior].min(axis=1)
    hi = coords[:, interior].max(axis=1)
    shape = hi - lo + 1
    low = (coords[:, contact] < lo[:, None]).any(axis=1)
    high = (coords[:, contact] > hi[:, None]).any(axis=1)
    src, dst = graph.nonzero()
    local = np.all(np.abs(coords[:, src] - coords[:, dst]) <= 1)
    axes = ()
    if local and prod(map(int, shape)) == len(interior):
        levels = ((int(norb[interior].sum()) - 1) // int(leaf)).bit_length()
        axes = _schedule(shape, low, high, levels)

    def split(ids, depth):
        if len(ids) < 2:
            return ids, ids[:0], ids[:0]
        if depth < len(axes):
            axis = axes[depth]
            x = coords[axis, ids]
            a, b = x.min(), x.max()
            if b - a >= 2:
                k = a + _middle(b - a + 1, a > lo[axis] or low[axis],
                                b < hi[axis] or high[axis])
                return ids[x < k], ids[x == k], ids[x > k]

        # Holes, long hops or very thin remnants. Cut at the weighted
        # median on the longest axis, retaining every left endpoint of a
        # crossing edge. This also works for coincident site positions.
        pos = xyz[ids]
        x = pos[:, np.ptp(pos, axis=0).argmax()]
        order = np.argsort(x, kind='stable')
        sites = ids[order]
        mass = norb[sites].cumsum()
        gaps = np.flatnonzero(np.diff(x[order])) + 1
        if not len(gaps):
            gaps = np.arange(1, len(ids))
        # Count the layer just before the gap as the prospective separator.
        ends = mass[gaps - 1]
        starts = np.r_[0, ends[:-1]]
        k = gaps[np.argmin(abs(starts + ends - mass[-1]))]
        left, right = sites[:k], sites[k:]
        crossing = np.diff(graph[left][:, right].indptr) > 0
        if crossing.all() and len(ids) > 2:
            # A two-layer box can lose an entire child. Isolate a corner
            # instead, retaining only its immediate neighbors.
            part = graph[ids][:, ids]
            i = np.diff(part.indptr).argmin()
            neighbors = np.zeros(len(ids), bool)
            neighbors[part.indices[part.indptr[i]:part.indptr[i+1]]] = True
            neighbors[i] = False
            return ids[[i]], ids[neighbors], ids[~neighbors & (np.arange(len(ids)) != i)]
        return left[~crossing], left[crossing], right

    return split
