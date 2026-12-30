"""Level-wise nested dissection for batched, independently padded fronts."""
import numpy as np


def _choose(group, sep, boundary, mass, total, leaf):
    """Trade a common pivot cap against the worst attainable child width."""
    # Charge excess child volume in units of the next separator. Near the
    # leaves it contributes directly to the padded pivot width.
    scale = 2 / np.sqrt(max(total.max(), 1))
    if total.max() <= 2 * leaf:
        scale = 1.
    excess = mass - (total[group] - sep) / 2
    width = boundary + 2 * scale * excess
    # Avoid trading a very uneven split for a short separator.
    width += np.maximum(0, excess - .1 * total[group])
    minimum = np.full(len(total), np.inf)
    np.minimum.at(minimum, group, sep)
    low = minimum.max()
    # A small set of trial caps avoids a quadratic scan of irregular graphs.
    caps = np.unique(sep[sep >= low])
    if len(caps) > 24:
        caps = caps[np.linspace(0, len(caps) - 1, 24, dtype=int)]
    best = np.inf
    for cap in caps:
        if cap >= best:
            break
        minimum.fill(np.inf)
        np.minimum.at(minimum, group, np.where(sep <= cap, width, np.inf))
        cost = cap + .7 * minimum.max()
        if cost < best:
            best = cost
            limits = cap, minimum.max()
    # Within the optimal padded envelope prefer small, balanced local cuts.
    s, b = limits
    local = np.where((sep <= s) & (width <= b),
                     sep + .7 * boundary + scale * 2 * excess, np.inf)
    minimum.fill(np.inf)
    np.minimum.at(minimum, group, local)
    winners = np.flatnonzero(local == minimum[group])
    choice = np.full(len(total), len(group))
    np.minimum.at(choice, group[winners], winners)
    return choice


def splitter(graph, xyz, norb, contact, leaf):
    """Plan one breadth-first level at a time and replay it in DFS order."""
    axes = list(np.asarray(xyz, float).T)
    if len(axes) == 2:
        x, y = axes
        axes.extend((x + y, x - y))
    if not axes:
        axes.append(np.arange(len(contact)))
    n = len(contact)
    pending = []
    plans = {}

    def plan(nodes):
        sizes = np.array(list(map(len, nodes)))
        ids = np.concatenate(nodes)
        g = np.repeat(np.arange(len(nodes)), sizes)
        start = sizes.cumsum() - sizes
        m = len(ids)
        weight = norb[ids]
        total = np.add.reduceat(weight, start)

        # Give shared contacts and ancestor separators a distinct copy per
        # node, since they count once in *each* adjacent child's boundary.
        rows = graph[ids]
        src = np.repeat(np.arange(m), np.diff(rows.indptr))
        index = np.full(n, -1, int)
        index[ids] = np.arange(m)
        dst = index[rows.indices]
        outside = dst < 0
        key = g[src[outside]] * n + rows.indices[outside]
        ext, copies = np.unique(key, return_inverse=True)
        dst[outside] = m + copies
        weights = np.concatenate((weight, norb[ext % n]))
        parent_b = np.bincount(ext // n, weights=weights[m:], minlength=len(nodes))

        # A cut at rank k keeps ranks < k on the left. Their remaining
        # neighbors form the separator. Sweep all k with prefix sums.
        k = np.flatnonzero(np.diff(g) == 0) + 1
        owner = g[k]
        candidates = []
        ranks = []
        for axis in axes:
            order = np.lexsort((axis[ids], g))
            rank = np.empty(m, int)
            rank[order] = np.arange(m)
            first = np.full(len(weights), m, int)
            first[:m] = rank
            np.minimum.at(first, dst, rank[src])
            # An interior vertex remains on the right iff first >= k.
            # A vertex touches that closed neighborhood iff last >= k.
            last = np.zeros(len(weights), int)
            last[:m] = first[:m]
            np.maximum.at(last, dst, first[src])

            def prefix(values, w):
                counts = np.bincount(values, weights=w, minlength=m)
                scan = np.r_[0., counts.cumsum()]
                return scan[k] - scan[start[owner]]

            left = prefix(rank, weight)
            removed = prefix(first[:m], weight)
            right = total[owner] - removed
            bl = prefix(first, weights) - left
            br = total[owner] + parent_b[owner] - prefix(last, weights) - right
            candidates.append((removed - left, np.maximum(bl, br), np.maximum(left, right)))
            ranks.append((rank, first[:m]))

        pick = _choose(np.tile(owner, len(axes)), *np.hstack(candidates), total, leaf)
        direction, offset = divmod(pick, len(k))
        rank, first = np.asarray(ranks)[direction[g], :, np.arange(m)].T
        cut = k[offset[g]]
        side = np.where(rank < cut, -1, np.where(first < cut, 0, 1))
        for node, mask in zip(nodes, np.split(side, start[1:])):
            yield node[mask < 0], node[mask == 0], node[mask > 0]

    def split(ids, depth):
        nonlocal pending
        if len(ids) < 2:
            return ids, ids[:0], ids[:0]
        if depth not in plans:
            nodes = pending or [ids]
            plans[depth] = {}
            children = []
            for node, parts in zip(nodes, plan(nodes)):
                plans[depth][node.min()] = parts
                children.extend(child for child in parts[::2] if len(child) > 1)
            pending = children
        return plans[depth][ids.min()]

    return split
