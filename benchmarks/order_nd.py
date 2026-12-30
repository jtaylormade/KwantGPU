"""Recover balanced vertex separators from METIS nested dissection orders."""

from inspect import signature

import numpy as np


def splitter(graph, xyz, norb, contact, leaf):
    """Return a splitter for the parent's fixed-depth non-contact recursion."""
    from pymetis import CSRAdjacency, Options, nested_dissection

    graph = graph.copy()
    graph.setdiag(False)
    graph.eliminate_zeros()
    graph.sum_duplicates()
    norb = np.asarray(norb, dtype=np.int64)
    options = Options(seed=17, nseps=3, compress=0, ufactor=60)
    # PyMetis added weighted nested dissection in 2025.2.2. Earlier
    # releases still get orbital weighting in the prefix sweep below.
    weighted = 'vweights' in signature(nested_dissection).parameters

    def split(ids, depth):
        ids = np.asarray(ids)
        n = len(ids)
        if n < 2:
            return ids, ids[:0], ids[:0]
        sub = graph[ids][:, ids]
        weights = norb[ids]
        if sub.nnz:
            sub.sort_indices()
            adj = CSRAdjacency(sub.indptr, sub.indices)
            kwargs = dict(vweights=weights) if weighted else {}
            order = nested_dissection(adjacency=adj, options=options, **kwargs)
            perm, rank = map(np.asarray, order)
        else:
            perm = rank = np.arange(n)

        # METIS orders both subtrees before their separator, but PyMetis
        # exposes only the permutation. For a prefix of length k, each site
        # belongs to the separator iff first[site] < k <= rank[site], where
        # first is the earliest rank in its closed neighborhood.
        first = rank.copy()
        np.minimum.at(first, sub.indices, np.repeat(rank, np.diff(sub.indptr)))
        left = weights[perm].cumsum()[:-1]
        reached = np.bincount(first, weights=weights, minlength=n).cumsum()[:-1]
        sep = reached - left
        right = weights.sum() - reached

        # Prefer narrow fronts and penalize imbalance more near the leaves,
        # where the largest child determines the padded batch dimensions.
        imbalance = abs(left - right)
        penalty = .5 if weights.sum() <= 2 * leaf else 1 / np.sqrt(n)
        cost = sep + penalty * imbalance
        if np.any(right > 0):
            cost[right == 0] = np.inf
        k = cost.argmin() + 1
        return ids[rank < k], ids[(first < k) & (rank >= k)], ids[first >= k]

    return split
