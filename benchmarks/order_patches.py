"""Nested dissection with explicit lead-patch and child boundary costs."""

import numpy as np
from scipy.sparse.csgraph import connected_components


def splitter(graph, xyz, norb, contact, leaf):
    """Sweep geometric cuts, removing the low endpoints of crossing hops."""
    norb = np.asarray(norb, dtype=np.int64)
    axes = list(np.asarray(xyz, dtype=float).T)
    if len(axes) == 2:
        x, y = axes
        axes.extend((x + y, x - y))

    # The mask has no lead IDs. Treat connected contact sites as a patch.
    terminals = np.flatnonzero(contact)
    patch = np.full(len(contact), -1, dtype=int)
    terminal_graph = graph[terminals][:, terminals]
    _, patch[terminals] = connected_components(terminal_graph, directed=False)
    local = np.full(len(contact), -1, dtype=int)

    def split(ids, depth):
        ids = np.asarray(ids)
        n = len(ids)
        if n < 2:
            return ids, ids[:0], ids[:0]

        rows = graph[ids]
        src = np.repeat(np.arange(n), np.diff(rows.indptr))
        local[ids] = np.arange(n)
        dst = local[rows.indices]
        local[ids] = -1
        outside = dst < 0
        ext, inverse = np.unique(rows.indices[outside], return_inverse=True)
        dst[outside] = n + inverse
        weights = norb[ids]
        total = weights.sum()
        all_weights = np.r_[weights, norb[ext]]
        leads = np.flatnonzero(patch[ext] >= 0)
        if len(leads):
            _, groups = np.unique(patch[ext[leads]], return_inverse=True)
            mass = np.bincount(groups, weights=norb[ext[leads]])

        def prefix(events, values):
            return np.bincount(events, weights=values, minlength=n).cumsum()[:-1]

        balance = .6 if total <= 2 * leaf else 1.5 / np.sqrt(n)
        best = None
        for axis in axes:
            order = np.argsort(axis[ids], kind='stable')
            rank = np.empty(n, dtype=int)
            rank[order] = np.arange(n)
            # At threshold k, rank > k is right. A remaining vertex enters
            # left only once every interior neighbor also has rank <= k.
            last = np.zeros(len(all_weights), dtype=int)
            last[:n] = rank
            np.maximum.at(last, dst, rank[src])
            enter = last[:n]
            left = prefix(enter, weights)
            right = total - prefix(rank, weights)
            sep = total - left - right

            # Closed neighborhoods give exact child front sizes: each site
            # first touches left at 'first' and leaves right at 'last'.
            first = np.full(len(all_weights), n, dtype=int)
            first[:n] = enter
            np.minimum.at(first, dst, enter[src])
            bl = prefix(first, all_weights) - left
            br = all_weights.sum() - prefix(last, all_weights) - right
            cost = sep + .65 * np.maximum(bl, br)
            if len(leads):
                # Charge only the portion still visible in this subdomain.
                # A patch disappears from both children if only the pivot
                # touches it, so count overlap only for nonempty intervals.
                start = np.full(len(mass), n, dtype=int)
                stop = np.zeros(len(mass), dtype=int)
                np.minimum.at(start, groups, first[n:][leads])
                np.maximum.at(stop, groups, last[n:][leads])
                start = np.minimum(start, stop)
                cost += .15 * (prefix(start, mass) - prefix(stop, mass))

            # Uniform-depth batches pad to the largest child on a level.
            cost += balance * np.abs(left - right)
            cost += 2 * np.maximum(0, np.maximum(left, right) - .57 * total)
            # A clique may require one empty side whatever the cut.
            if left[-1] > 0:
                cost[left == 0] = np.inf
            k = cost.argmin()
            score = (left[k] == 0, cost[k])
            if best is None or score < best[0]:
                pivot = (rank <= k) & (enter > k)
                best = score, ids[enter <= k], ids[pivot], ids[rank > k]

        return best[1:]

    return split
