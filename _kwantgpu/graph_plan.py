"""Symbolic ordering candidates for repeated dense contact reductions."""
import numpy as np
from scipy import sparse

from .quadtree import QuadTreePlan, _build_tree


def _spatial(ids, xyz):
    x = xyz[ids]
    axis = np.ptp(x, axis=0).argmax()
    order = np.argsort(x[:, axis], kind="stable")
    cuts = np.flatnonzero(np.diff(x[order, axis])) + 1
    k = cuts[np.argmin(abs(cuts * 2 - len(ids)))] if len(cuts) else len(ids) // 2
    return ids[order[:k]], ids[order[k:]]


def _site_graph(pattern, norb):
    if np.all(norb == 1):
        return pattern
    # Several orbitals on one site must always stay in the same leaf.
    sites = np.repeat(np.arange(len(norb)), norb)
    i, j = pattern.nonzero()
    a, b = sites[i], sites[j]
    keep = a != b
    return sparse.csr_matrix((np.ones(keep.sum(), bool), (a[keep], b[keep])),
                             shape=(len(norb), len(norb)))


def _metis_splitter(pattern, norb):
    try:
        from pymetis import CSRAdjacency, Options, part_graph
    except ImportError:
        return None
    graph = _site_graph(pattern, norb)
    options = Options(seed=17)

    def split(ids):
        part = graph[ids][:, ids].tocsr()
        part.sort_indices()
        if not part.nnz:
            return np.array_split(ids, 2)
        adj = CSRAdjacency(part.indptr, part.indices)
        result = part_graph(2, adjacency=adj, recursive=True, options=options)
        right = np.asarray(result.vertex_part, dtype=bool)
        if not right.any() or right.all():
            return np.array_split(ids, 2)
        return ids[~right], ids[right]

    return split


def _score(tree, batch):
    # The GPU pads all siblings to the largest factor and retained dimensions.
    work = peak = 0
    for level in tree.levels:
        s = max(len(node.sep) for node in level)
        b = max(len(node.ext) for node in level)
        if b:
            work += len(level) * (2/3 * s**3 + 2*s*s*b + 2*s*b*b)
        peak = max(peak, len(level) * (s + b)**2)
    return round(work), 3 * batch * peak * np.dtype(complex).itemsize


def plan_tree(system, reference, batch, budget):
    """Choose on the CPU, building dense maps only for the selected tree."""
    xyz = np.asarray([site.pos for site in system.sites], dtype=float)
    scores = {}

    def build(pos, norb, offsets, pattern, contact, order, leaf_max):
        axes = None if xyz.shape[1] == 2 else lambda ids: _spatial(ids, xyz)
        graph = _metis_splitter(pattern, norb)
        best = None
        for name, split in [('spatial', axes), ('graph', graph)]:
            if name == 'graph' and split is None:
                continue
            for limit in (leaf_max // 2, leaf_max):
                tree = _build_tree(pos, norb, offsets, pattern, contact, order, limit,
                                   partition=split)
                work, size = _score(tree, batch)
                key = f'{name}-{limit}'
                scores[key] = dict(work=work, estimated_bytes=size)
                if size <= budget and (best is None or work < best[0]):
                    best = work, key, limit, tree
        if best is None:
            raise MemoryError("No contraction tree fits the replay budget")
        _, build.selected, build.limit, tree = best
        return tree

    plan = QuadTreePlan.from_system(system, reference, affine=False, _tree_builder=build)
    plan.leaf_max = build.limit
    return plan, build.selected, scores
