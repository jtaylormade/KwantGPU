"""Sweep geometric cuts, predicting fill on the two child boundaries."""

import numpy as np


def splitter(graph, xyz, norb, contact, leaf):
    """Choose a separator by estimating the dense updates after elimination."""
    axes = list(np.asarray(xyz, float).T)
    if len(axes) == 2:
        x, y = axes
        axes.extend((x + y, x - y))
    axes = np.round(axes, 11)
    weights = np.asarray(norb, dtype=float)
    index = np.full(len(contact), -1, dtype=np.intp)

    def split(ids, depth):
        n = len(ids)
        if n < 2:
            return ids, ids[:0], ids[:0]

        # Local indices [0,n) are movable. All other neighbors (contacts
        # and ancestor separators) remain outside both children.
        rows = graph[ids]
        src = np.repeat(np.arange(n), np.diff(rows.indptr))
        index[ids] = np.arange(n)
        dst = index[rows.indices]
        index[ids] = -1
        outside = dst < 0
        external, inverse = np.unique(rows.indices[outside], return_inverse=True)
        dst[outside] = n + inverse
        w = np.concatenate((weights[ids], weights[external]))
        total = w[:n].sum()
        boundary = w[n:].sum()
        best = np.inf

        def prefix(events):
            # Orbital weight of vertices whose event has occurred by cut k.
            return np.bincount(events, weights=w, minlength=n + 2).cumsum()[:n]

        def sweep(order, cuts):
            nonlocal best, result
            # At cut k, ranks 1..k are on the low side. A low site moves
            # from the separator to the left child when its last internal
            # neighbor also enters the low side.
            rank = np.zeros(len(w), dtype=np.intp)
            rank[order] = np.arange(1, n + 1)
            last = rank.copy()
            np.maximum.at(last, dst, rank[src])
            right = w.sum() - prefix(rank)[cuts]
            # Every low site still touching the high side, including any
            # external neighbor, belongs to the right update.
            br = w.sum() - prefix(last)[cuts] - right
            last[n:] = n + 1
            left = prefix(last)[cuts]
            sep = total - left - right

            # The left update starts touching a vertex when its first
            # neighbor joins the left child. Subtract the child itself.
            first = last.copy()
            np.minimum.at(first, dst, last[src])
            bl = prefix(first)[cuts] - left

            # Each child produces a dense clique on its outside neighbors.
            # Favor the larger update since siblings share padded storage.
            # Penalize imbalance more strongly near the fixed-depth leaves.
            fill = bl**2 + br**2 + np.maximum(bl, br)**2
            cost = (fill + sep * (sep + 2 * boundary)
                    + (left - right)**2 * min(4., 6 * leaf / total))
            k = cost.argmin()
            if cost[k] < best:
                best = cost[k]
                cut = cuts[k]
                low = rank[:n] <= cut
                inside = last[:n] <= cut
                result = ids[inside], ids[low & ~inside], ids[~low]

        result = None
        for axis in axes:
            pos = axis[ids]
            order = np.argsort(pos, kind="stable")
            cuts = np.flatnonzero(np.diff(pos[order])) + 1
            if len(cuts):
                sweep(order, cuts)
                sweep(order[::-1], n - cuts)
        if result is None:  # Coincident coordinates.
            sweep(np.arange(n), np.arange(1, n))
        return result

    return split
