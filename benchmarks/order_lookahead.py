"""Two-level nested dissection using padded multifrontal work estimates."""

from itertools import product

import numpy as np


def _work(s, b):
    """Factor s orbitals and update the b retained orbitals."""
    return (2 / 3) * s**3 + 2 * s * b * (s + b)


def splitter(graph, xyz, norb, contact, leaf):
    """Choose a cut and both child cuts jointly, then reuse the child cuts."""
    weights = np.asarray(norb, dtype=np.int64)
    contact = np.asarray(contact, dtype=bool)
    axes = list(np.asarray(xyz, dtype=float).T)
    dimension = max(1, sum(np.ptp(axis) > 0 for axis in axes if axis.size))
    if len(axes) == 2:
        x, y = axes
        axes.extend((x + y, x - y))
    projections = np.round(axes, 11)
    local = np.full(len(weights), -1, dtype=np.intp)
    planned = {}
    count = int(weights[~contact].sum())
    levels = max(0, ((count - 1) // leaf).bit_length())
    mean_weight = count / max(1, np.count_nonzero(~contact))

    def candidates(ids):
        # Map all hops to local indices, assigning one extra column per
        # distinct outside neighbor (contact or ancestor separator).
        n = len(ids)
        if n < 2:
            cut = ids, ids[:0], ids[:0]
            return [(cut, 0, int(weights[ids].sum()), boundary(ids))]
        rows = graph[ids]
        src = np.repeat(np.arange(n), np.diff(rows.indptr))
        local[ids] = np.arange(n)
        dst = local[rows.indices]
        local[ids] = -1
        outside = dst < 0
        ext, inverse = np.unique(rows.indices[outside], return_inverse=True)
        dst[outside] = n + inverse
        w = weights[ids]
        width = np.concatenate((w, weights[ext]))

        # For each median layer try removing the crossing endpoints on
        # either orientation of the layer. Include longer hops explicitly.
        pos = projections[:, ids]
        order = pos.argsort(axis=1, kind='stable')
        half = (w.sum() + 1) // 2
        index = (w[order].cumsum(axis=1) >= half).argmax(axis=1)
        axis = np.arange(len(pos))
        mid = pos[axis, order[axis, index], None]
        low = np.vstack((pos <= mid, pos >= mid))
        low = low[~low.all(axis=1)]
        if not len(low):
            low = (np.arange(n) < n // 2)[None, :]
        a, b = src[~outside], dst[~outside]
        sep = np.zeros_like(low)
        cuts, hops = np.nonzero(low[:, a] & ~low[:, b])
        sep[cuts, a[hops]] = True
        left, right = low & ~sep, ~low

        def boundaries(sides):
            # Count each neighboring site only once, even for multiple hops.
            members = np.zeros((len(sides), len(width)), bool)
            members[:, :n] = sides
            i, j = np.nonzero(sides[:, src] & ~members[:, dst])
            touched = np.zeros_like(members)
            touched[i, dst[j]] = True
            return touched @ width

        s = sep @ w
        size = np.maximum(left @ w, right @ w)
        boundary_max = np.maximum(boundaries(left), boundaries(right))
        # Avoid empty interiors if a genuine bisection is available.
        valid = np.flatnonzero(left.any(axis=1))
        if not len(valid):
            valid = range(len(low))
        # Identical cuts up to reflection have identical descendants.
        unique = {}
        for i in valid:
            key = sep[i].tobytes(), min(left[i].tobytes(), right[i].tobytes())
            if key not in unique:
                cut = ids[left[i]], ids[sep[i]], ids[right[i]]
                unique[key] = cut, int(s[i]), int(size[i]), int(boundary_max[i])
        return list(unique.values())

    def boundary(ids):
        local[ids] = 0
        neighbors = graph[ids].indices
        ext = np.unique(neighbors[local[neighbors] < 0])
        local[ids] = -1
        return int(weights[ext].sum())

    def split(ids, depth):
        ids = np.asarray(ids)
        key = ids.tobytes()
        if key in planned:
            return planned.pop(key)
        b = int(weights[contact].sum()) if depth == 0 else boundary(ids)
        remaining = levels - depth
        best = float('inf')
        for cut, s, size, child_b in candidates(ids):
            cost = _work(s, b)
            if remaining <= 1:
                score = cost + 2 * _work(size, child_b)
                if score < best:
                    best, winner = score, cut
                continue

            left, _, right = cut
            # The widest pivot and boundary can occur in different siblings.
            for l, r in product(candidates(left), candidates(right)):
                child_s = max(l[1], r[1])
                grand_size = max(l[2], r[2])
                grand_b = max(l[3], r[3])
                # At the bottom the entire domain is the pivot. Higher up,
                # estimate a cross section from the volume in sites.
                pivot = grand_size
                if remaining > 2 and grand_size:
                    pivot *= (mean_weight / grand_size) ** (1 / dimension)
                score = cost + 2 * _work(child_s, child_b) + 4 * _work(pivot, grand_b)
                if score < best:
                    best, winner, children = score, cut, (l[0], r[0])
        if remaining > 1:
            for child, choice in zip(winner[::2], children):
                if len(child) > 1:
                    planned[child.tobytes()] = choice
        return winner

    return split
