"""Equal-depth nested dissection with diamond and axis-aligned cuts."""
import numpy as np

from _kwantgpu.fronts import _cover


def splitter(graph, xyz, norb, contact, leaf):
    """Choose median layers using the actual orbital widths of both children."""
    axes = list(np.asarray(xyz, float).T)
    if len(axes) == 2:
        x, y = axes
        axes = [x + y, x - y, x, y]
    projections = np.round(axes, 11)
    side = np.zeros(len(contact), np.int8)

    def split(ids, depth):
        rows = graph[ids]
        src = np.repeat(ids, np.diff(rows.indptr))
        dst = rows.indices
        weights = norb[ids]
        total = weights.sum()
        # Close to the leaves, an oversized child pads the entire batch.
        balance = .5 if total <= 2 * leaf else 1 / np.sqrt(len(ids))
        best = None
        for axis in projections:
            x = axis[ids]
            order = np.argsort(x, kind='stable')
            cumulative = weights[order].cumsum()
            mid = x[order[np.searchsorted(cumulative, total / 2)]]
            # Try both adjacent gaps when holes interrupt the median layer.
            for low in (x <= mid, x >= mid):
                if low.all():
                    continue
                side[ids] = np.where(low, 1, -1)
                crossing = (side[src] == 1) & (side[dst] == -1)
                sep = np.unique(src[crossing])
                # A nearest-neighbor square lattice needs just one layer.
                # Longer hops can cross several layers on either side.
                single = np.all(axis[sep] == mid)
                if not single:
                    other = np.unique(dst[crossing])
                    a, b = _cover(graph[sep][:, other])
                    sep = np.concatenate((sep[a], other[b]))
                side[sep] = 0
                left, right = ids[side[ids] == 1], ids[side[ids] == -1]
                if not len(left) or not len(right):
                    continue

                # Contacts and ancestor separators have side zero too.
                outside = side[dst] == 0
                owners = side[src[outside]]
                neighbors = dst[outside]
                boundary = max(norb[np.unique(neighbors[owners == k])].sum()
                               for k in (1, -1))
                imbalance = abs(norb[left].sum() - norb[right].sum())
                cost = norb[sep].sum() + .65 * boundary + balance * imbalance
                if best is None or cost < best[0]:
                    best = cost, (left, sep, right)
                if single and len(sep) == np.count_nonzero(x == mid):
                    break
        side[ids] = 0
        if best is not None:
            return best[1]
        # Coincident positions or a domain too small to leave two interiors.
        left, right = np.array_split(ids, 2)
        a, b = _cover(graph[left][:, right])
        return left[~a], np.concatenate((left[a], right[b])), right[~b]

    return split
