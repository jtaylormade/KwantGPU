"""Nested dissection by local, unweighted hopping-distance layers."""
import numpy as np
from scipy.sparse.csgraph import connected_components, dijkstra


def splitter(graph, xyz, norb, contact, leaf):
    """Return a split function for the parent's uniform-depth recursion."""
    xyz = np.asarray(xyz, float)
    degree = np.diff(graph.indptr)

    def split(ids, depth):
        ids = np.asarray(ids)
        if len(ids) < 2:
            return ids, ids[:0], ids[:0]

        part = graph[ids][:, ids]
        extra = ids[:0]
        count, labels = connected_components(part, directed=False)
        if count > 1:
            mass = np.bincount(labels, weights=norb[ids])
            order = np.argsort(-mass)
            keep = labels == order[0]
            if keep.sum() == 1 or mass[order[0]] <= .6 * mass.sum():
                # Pack whole components when this already gives a balanced cut.
                loads = [0, 0]
                side = np.empty(count, bool)
                for c in order:
                    k = int(loads[0] > loads[1])
                    side[c] = k
                    loads[k] += mass[c]
                right = side[labels]
                return ids[~right], extra, ids[right]
            # Split the dominant component and put the rest on its lighter side.
            extra, ids = ids[~keep], ids[keep]
            part = part[keep][:, keep]

        pos = xyz[ids]
        weights = norb[ids]
        spare = norb[extra].sum()
        total = weights.sum() + spare
        balance = max(1 / np.sqrt(len(ids)), .5 if total <= 2 * leaf else 0)
        # External bonds approximate how much of the parent boundary each
        # child inherits, including the contacts omitted from the root ids.
        outer = (degree[ids] - np.diff(part.indptr)) * weights
        src = np.repeat(np.arange(len(ids)), np.diff(part.indptr))
        dst = part.indices

        def layers(seeds):
            # Multi-source BFS distances on this induced graph only.
            return dijkstra(part, indices=seeds, min_only=True,
                            unweighted=True).astype(np.intp)

        def candidates():
            # A double sweep gives two peripheral point seeds. Face seeds
            # also allow flat wavefronts across wide wires and slabs.
            dist = layers([np.argmin(np.diff(part.indptr))])
            for _ in range(2):
                dist = layers([dist.argmax()])
                yield dist
            for axis in pos.T:
                if axis.max() > axis.min():
                    face = np.flatnonzero(axis == axis.min())
                    if len(face) > 1:
                        yield layers(face)

        best = None
        for dist in candidates():
            # A hopping edge spans at most one layer. Only sites reaching
            # the next layer must be removed from the lower half.
            forward = np.zeros(len(ids), bool)
            forward[src[dist[src] < dist[dst]]] = True
            prefix = np.bincount(dist, weights=weights).cumsum()[:-1]
            sep = np.bincount(dist, weights=weights * forward)[:-1]
            left = prefix - sep
            right = weights.sum() - prefix
            imbalance = np.abs(np.abs(left - right) - spare)
            inherited = np.bincount(dist, weights=outer).cumsum()[:-1]
            removed = np.bincount(dist, weights=outer * forward)[:-1]
            skew = np.abs(2 * inherited - removed - outer.sum())
            cost = sep + balance * imbalance + .2 * skew
            cost[(left == 0) & (spare == 0)] += total
            cut = cost.argmin()
            if best is None or cost[cut] < best[0]:
                best = cost[cut], dist, forward, cut

        _, dist, forward, cut = best
        separator = (dist == cut) & forward
        left = ids[(dist <= cut) & ~separator]
        right = ids[dist > cut]
        if len(extra):
            if norb[left].sum() > norb[right].sum():
                left, right = right, left
            left = np.concatenate((left, extra))
        return left, ids[separator], right

    return split
