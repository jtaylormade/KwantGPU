"""Geometric separator sweeps followed by local vertex refinement."""

import numpy as np


def splitter(graph, xyz, norb, contact, leaf):
    """Return a sequential splitter. Sites outside ids include all contacts."""
    weights = np.asarray(norb, dtype=np.int64)
    axes = list(np.asarray(xyz, dtype=float).T)
    if len(axes) == 2:
        x, y = axes
        axes.extend((x + y, x - y))
    axes = np.round(axes, 11)
    # Closed neighborhoods let us count a child's outside boundary as
    # the weight of its neighborhood minus its own weight.
    closed = graph.copy()
    closed.setdiag(True)
    closed.eliminate_zeros()
    closed.sum_duplicates()
    ptr, col = closed.indptr, closed.indices
    neighbors = [col[a:b].tolist() for a, b in zip(ptr[:-1], ptr[1:])]
    weight = weights.tolist()
    rank = np.empty(len(contact), dtype=int)
    first = np.empty_like(rank)
    last = np.empty_like(rank)

    def width(sites):
        return sum(weight[v] for v in sites)

    def split(ids, depth):
        ids = np.asarray(ids)
        n = len(ids)
        if n < 2:
            return ids, ids[:0], ids[:0]
        rows = closed[ids]
        src = np.repeat(ids, np.diff(rows.indptr))
        dst = rows.indices
        domain = np.unique(dst)
        w = weights[domain]
        total = int(weights[ids].sum())
        balance = max(1 / np.sqrt(n), .5 if total <= 2 * leaf else 0)

        def cost(left, right, boundary, maximum=max):
            # Large imbalances compound down an equal-depth tree.
            gap = abs(left - right)
            return (total - left - right + .65 * boundary + balance * gap
                    + maximum(0, gap - .08 * total))

        def prefix(times):
            return np.bincount(times, weights=w, minlength=n + 1).cumsum()[:n-1]

        best = np.inf
        indices = np.arange(n)
        for axis in axes:
            order = ids[np.argsort(axis[ids], kind='stable')]
            for ordered in (order, order[::-1]):
                # For every prefix length k, left is the prefix and right
                # consists of sites whose closed neighborhood misses it.
                rank[domain] = n
                rank[ordered] = indices
                first[domain] = n
                np.minimum.at(first, dst, rank[src])
                # A site leaves the closed neighborhood of right when its
                # final neighboring right site leaves right.
                last[domain] = -1
                np.maximum.at(last, dst, first[src])
                left = weights[ordered].cumsum()[:-1]
                right = total - prefix(np.where(rank[domain] < n, first[domain], n))
                bl = prefix(first[domain]) - left
                br = w.sum() - prefix(last[domain]) - right
                scores = cost(left, right, np.maximum(bl, br), np.maximum)
                scores[right == 0] = np.inf
                i = int(scores.argmin())
                if scores[i] < best:
                    best = scores[i]
                    parts = ordered[:i+1], ids[first[ids] > i]

        if not np.isfinite(best):
            # Both extremes can be universal vertices. Start instead
            # with a minimum-degree site, leaving right empty only on a clique.
            degree = np.diff(rows[:, ids].indptr)
            v = ids[degree.argmin()]
            rest = ids[ids != v]
            adjacent = np.isin(rest, neighbors[v])
            return ids[ids == v], rest[adjacent], rest[~adjacent]

        left, right = parts
        sides = [set(left.tolist()), set(right.tolist())]
        sep = set(ids.tolist()).difference(*sides)
        # Each pass locks newly promoted separator sites. Moving a pivot
        # into one child forces all its opposite neighbors into the separator.
        # Track the best prefix so a temporary loss can slide a whole layer.
        for target in (0, 1):
            if not sep:
                break
            grow, shrink = sides[target], sides[1-target]
            counts = [{}, {}]
            for side, count in zip((grow, shrink), counts):
                for v in side:
                    for u in neighbors[v]:
                        count[u] = count.get(u, 0) + 1
            a, b = counts
            ga, gb = width(grow), width(shrink)
            na, nb = width(a), width(b)
            pending = set(sep)
            moves = []
            keep = 0
            while pending:
                choice = None
                for v in pending:
                    forced = shrink.intersection(neighbors[v])
                    if len(forced) == len(shrink):
                        continue
                    removed = {}
                    for u in forced:
                        for j in neighbors[u]:
                            removed[j] = removed.get(j, 0) + 1
                    x = ga + weight[v]
                    y = gb - width(forced)
                    nx = na + sum(weight[j] for j in neighbors[v] if j not in a)
                    ny = nb - sum(weight[j] for j, d in removed.items() if b[j] == d)
                    score = cost(x, y, max(nx - x, ny - y))
                    if choice is None or (score, v) < choice[:2]:
                        choice = score, v, forced, removed, x, y, nx, ny
                if choice is None:
                    break
                score, v, forced, removed, ga, gb, na, nb = choice
                pending.remove(v)
                grow.add(v)
                shrink.difference_update(forced)
                moves.append((v, forced))
                for j in neighbors[v]:
                    a[j] = a.get(j, 0) + 1
                for j, d in removed.items():
                    b[j] -= d
                if score < best:
                    best, keep = score, len(moves)
                elif len(moves) - keep >= 8:
                    break
            for v, forced in moves[keep:]:
                grow.remove(v)
                shrink.update(forced)
            for v, forced in moves[:keep]:
                sep.remove(v)
                sep.update(forced)

        return tuple(np.asarray(sorted(group), dtype=ids.dtype)
                     for group in (sides[0], sep, sides[1]))

    return split
