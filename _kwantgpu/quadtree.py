"""Batched 2D nested-dissection Schur reduction for dense GPU transport.

The tree recursively bisects sites along the longer spatial axis (alternating
axes on ties) until each leaf contains at most ``leaf_max`` orbitals.  Static
gather/scatter maps let every level merge all sibling pairs of a batch in one
batched dense operation.  At each node the retained boundary is split into
orbitals eliminated at this node (``sep``) and orbitals kept for ancestors
(``ext``); the reduced system is obtained with batched dense solves and GEMMs
on whole dense blocks, never with sparse factorisations.

The root Schur complement lives on the lead interface orbitals, in the same
contact ordering used by :class:`_kwantgpu.surface.TransmissionBatch`, and is
passed to :func:`_kwantgpu.surface.transmissions`.
"""
from __future__ import annotations

from collections import OrderedDict
from functools import wraps
from time import perf_counter

import kwant

from . import routing
from .expressions import real_input, same_value
import numpy as np
from scipy import sparse

from .block_cuda import (
    MIXED_SOLVE_MIN_W,
    MIXED_STATS,
    _MIXED_COOLDOWN,
    _cublas_dtype_prefix,
    _lu_solve_colmajor,
    batched_solve_mixed,
    batched_solve_native,
    check_bad_flag,
    fp64_matmul,
    mixed_active,
    mixed_fp64,
    zgemm_3m,
)
from .cudss_batch import _prepare_delta_entries, transmissions_from_smatrix
from .precision import normalize_precision


def _precision_scope(method):
    """Run a QuadtreePlan transport method under the requested precision scope."""
    @wraps(method)
    def wrapper(self, *args, **kwargs):
        prec = normalize_precision(kwargs.get("precision", "float64"))
        kwargs["precision"] = prec
        with mixed_fp64(prec == "mixed"):
            return method(self, *args, **kwargs)
    return wrapper


class _Node:
    __slots__ = ("sites", "depth", "left", "right", "sep", "ext")

    def __init__(self, sites, depth):
        self.sites = np.asarray(sites, dtype=np.int32)
        self.depth = int(depth)
        self.left = None
        self.right = None
        self.sep = None
        self.ext = None


def _get_xp(xp=None):
    if xp is not None:
        return xp
    try:
        import cupy as cp
        cp.cuda.runtime.getDeviceCount()
        return cp
    except Exception:
        return np


def _as_csr(mat, n=None):
    if sparse.issparse(mat):
        m = mat.astype(np.complex128, copy=False).tocsr()
    else:
        m = sparse.csr_matrix(np.asarray(mat, dtype=np.complex128))
    m.sum_duplicates()
    m.eliminate_zeros()
    m.sort_indices()
    if n is not None and m.shape != (n, n):
        raise ValueError(f"Expected a square ({n}, {n}) Hamiltonian")
    return m


def _is_hermitian_csr(mat, tol=1e-12):
    diff = mat - mat.getH()
    diff = diff.tocsr()
    diff.eliminate_zeros()
    if diff.nnz == 0:
        return True
    scale = float(np.max(np.abs(mat.data), initial=0.0))
    err = float(np.max(np.abs(diff.data), initial=0.0))
    return err <= tol * max(1.0, scale)


def _site_orbitals(sites, offsets, uniform_one):
    if uniform_one:
        return np.asarray(sites, dtype=np.int32)
    if not len(sites):
        return np.empty(0, dtype=np.int32)
    parts = [np.arange(int(offsets[s]), int(offsets[s + 1]), dtype=np.int32)
             for s in sites]
    return np.concatenate(parts)


class _TreeData:
    pass


def _build_tree(positions, norb, offsets, pattern, is_contact_orb, contact_order,
                leaf_max, *, partition=None):
    n_sites = int(len(positions))
    n_orb = int(offsets[-1])
    if n_sites == 0 or n_orb == 0:
        raise ValueError("Expected a nonempty 2D system")
    positions = np.asarray(positions, dtype=np.float64)
    norb = np.asarray(norb, dtype=np.int64)
    offsets = np.asarray(offsets, dtype=np.int64)
    uniform_one = bool(np.all(norb == 1))
    site_of_orb = np.repeat(np.arange(n_sites, dtype=np.int32), norb.astype(np.int32))

    indptr = np.asarray(pattern.indptr, dtype=np.int64)
    indices = np.asarray(pattern.indices, dtype=np.int32)
    stamp = np.zeros(n_sites, dtype=np.int32)
    mark = 0

    def split(site_ids, depth):
        if len(site_ids) == 0:
            return _Node(np.empty(0, dtype=np.int32), depth)
        total = int(norb[site_ids].sum())
        if total <= leaf_max or len(site_ids) <= 1:
            return _Node(site_ids, depth)
        if partition is not None:
            left, right = partition(site_ids)
            node = _Node(site_ids, depth)
            node.left = split(left, depth + 1)
            node.right = split(right, depth + 1)
            return node
        xy = positions[site_ids]
        sx = float(xy[:, 0].max() - xy[:, 0].min())
        sy = float(xy[:, 1].max() - xy[:, 1].min())
        if sx > sy:
            axis = 0
        elif sy > sx:
            axis = 1
        else:
            axis = depth & 1
        order = np.argsort(xy[:, axis], kind="stable")
        ss = site_ids[order]
        coords = positions[ss, axis]
        cum = np.cumsum(norb[ss])
        total_ss = int(cum[-1])
        cand = np.flatnonzero(coords[1:] != coords[:-1]) + 1
        if len(cand):
            score = np.abs(cum[cand - 1] * 2 - total_ss)
            best = cand[score == score.min()]
            if len(best) > 1:
                mid = 0.5 * len(ss)
                k = int(best[np.argmin(np.abs(best - mid))])
            else:
                k = int(best[0])
        else:
            k = len(ss) // 2
        if k <= 0 or k >= len(ss):
            k = len(ss) // 2
        node = _Node(site_ids, depth)
        node.left = split(ss[:k], depth + 1)
        node.right = split(ss[k:], depth + 1)
        return node

    root = split(np.arange(n_sites, dtype=np.int32), 0)

    max_depth = 0

    def find_depth(node, depth):
        nonlocal max_depth
        if depth > max_depth:
            max_depth = depth
        if node.left is None:
            return
        find_depth(node.left, depth + 1)
        find_depth(node.right, depth + 1)

    find_depth(root, 0)

    empty = lambda: np.empty(0, dtype=np.int32)

    def extend(node, depth):
        node.depth = depth
        if depth == max_depth:
            return
        if node.left is None:
            if len(node.sites):
                node.left = _Node(node.sites, depth + 1)
                node.right = _Node(empty(), depth + 1)
            else:
                node.left = _Node(empty(), depth + 1)
                node.right = _Node(empty(), depth + 1)
        extend(node.left, depth + 1)
        extend(node.right, depth + 1)

    extend(root, 0)
    levels = [[] for _ in range(max_depth + 1)]

    def collect(node, depth):
        node.depth = depth
        levels[depth].append(node)
        if depth < max_depth:
            collect(node.left, depth + 1)
            collect(node.right, depth + 1)

    collect(root, 0)
    for d, row in enumerate(levels):
        if len(row) != (1 << d):
            raise RuntimeError("Incomplete nested-dissection tree")

    def has_outside_neighbors(active, site_ids):
        nonlocal mark
        if len(active) == 0:
            return np.zeros(0, dtype=bool)
        if len(site_ids) == 0:
            return np.ones(len(active), dtype=bool)
        mark += 1
        if mark >= 2**31 - 1:
            stamp.fill(0)
            mark = 1
        stamp[site_ids] = mark
        starts = indptr[active]
        counts = indptr[active + 1] - starts
        nz = counts > 0
        out = np.zeros(len(active), dtype=bool)
        if not np.any(nz):
            return out
        a_idx = np.flatnonzero(nz)
        c = counts[nz]
        s = starts[nz]
        out_starts = np.empty(len(c), dtype=np.int64)
        out_starts[0] = 0
        if len(c) > 1:
            np.cumsum(c[:-1], out=out_starts[1:])
        total = int(c.sum())
        off = np.repeat(s - out_starts, c)
        nbrs = indices[off + np.arange(total, dtype=np.int64)]
        outside = stamp[site_of_orb[nbrs]] != mark
        red = np.logical_or.reduceat(outside, out_starts)
        out[a_idx] = red
        return out

    # Leaf classification.
    for node in levels[max_depth]:
        sites = node.sites
        if len(sites) == 0:
            node.sep = np.empty(0, dtype=np.int32)
            node.ext = np.empty(0, dtype=np.int32)
            continue
        orbs = _site_orbitals(sites, offsets, uniform_one)
        out = has_outside_neighbors(orbs, sites)
        ext_mask = is_contact_orb[orbs] | out
        node.sep = orbs[~ext_mask].astype(np.int32, copy=False)
        node.ext = orbs[ext_mask].astype(np.int32, copy=False)

    # Internal node classification, bottom-up.
    for depth in range(max_depth - 1, -1, -1):
        for node in levels[depth]:
            active = np.concatenate((node.left.ext, node.right.ext))
            if len(active) == 0:
                node.sep = np.empty(0, dtype=np.int32)
                node.ext = np.empty(0, dtype=np.int32)
                continue
            out = has_outside_neighbors(active, node.sites)
            ext_mask = is_contact_orb[active] | out
            node.sep = active[~ext_mask].astype(np.int32, copy=False)
            node.ext = active[ext_mask].astype(np.int32, copy=False)

    root = levels[0][0]
    contact_order = np.asarray(contact_order, dtype=np.int32)
    if len(root.ext) != len(contact_order) or not np.array_equal(
            np.sort(root.ext), np.sort(contact_order)):
        raise ValueError("Root retained orbitals do not match the lead interfaces")
    root.ext = contact_order.copy()

    data = _TreeData()
    data.max_depth = max_depth
    data.levels = levels
    data.root = root
    return data


def _build_static_maps(levels, max_depth, n_sites, n_orb, norb, offsets,
                       contact_order, basis_csr, *, sparse_slopes=False):
    """Precompute gather/scatter index maps and leaf/cross dense bases."""
    n_basis = len(basis_csr)
    n_levels = max_depth + 1
    s_levels = [0] * n_levels
    e_levels = [0] * n_levels
    d_levels = [0] * n_levels
    n_nodes = [0] * n_levels
    pre_globals = [None] * n_levels
    ext_globals = [None] * n_levels

    coos = []
    for mat in basis_csr:
        coo = mat.tocoo()
        coos.append((np.asarray(coo.row, dtype=np.int64),
                     np.asarray(coo.col, dtype=np.int64),
                     np.asarray(coo.data, dtype=np.complex128)))

    for d in range(n_levels):
        nodes = levels[d]
        n_par = len(nodes)
        S = int(max((len(nd.sep) for nd in nodes), default=0))
        E = int(max((len(nd.ext) for nd in nodes), default=0))
        D = S + E
        s_levels[d] = S
        e_levels[d] = E
        d_levels[d] = D
        n_nodes[d] = n_par
        pg = np.full((n_par, D), -1, dtype=np.int32)
        for p, nd in enumerate(nodes):
            ns = len(nd.sep)
            ne = len(nd.ext)
            if ns:
                pg[p, :ns] = nd.sep
            if ne:
                pg[p, S:S + ne] = nd.ext
        pre_globals[d] = pg
        ext_globals[d] = pg[:, S:].copy()

    gather_idx = [None] * n_levels
    cross_idx = [[None] * n_basis for _ in range(n_levels)]
    cross_val = [[None] * n_basis for _ in range(n_levels)]

    # ---- leaf level maps ------------------------------------------------
    Dmax = max_depth
    pg_leaf = pre_globals[Dmax]
    n_leaves = n_nodes[Dmax]
    D_leaf = d_levels[Dmax]
    flat_g = pg_leaf.reshape(-1)
    real_pos = np.flatnonzero(flat_g >= 0)
    gg = flat_g[real_pos]
    orb_leaf_node = np.full(n_orb, -1, dtype=np.int32)
    orb_leaf_slot = np.full(n_orb, -1, dtype=np.int32)
    rnode = (real_pos // D_leaf).astype(np.int32)
    rslot = (real_pos % D_leaf).astype(np.int32)
    orb_leaf_node[gg] = rnode
    orb_leaf_slot[gg] = rslot
    if np.any(orb_leaf_node < 0) or len(np.unique(gg)) != n_orb:
        raise RuntimeError("Leaf partition did not cover every orbital exactly once")
    # A trace can yield 128 functions even for one input. Store its variable
    # leaf entries by index, just like the couplings at internal levels.
    n_dense = 1 if sparse_slopes else n_basis
    leaf_base = np.zeros((n_dense, n_leaves, D_leaf, D_leaf),
                         dtype=np.complex128)
    for k, (rows, cols, vals) in enumerate(coos):
        ln_r = orb_leaf_node[rows]
        ln_c = orb_leaf_node[cols]
        mask = (ln_r == ln_c)
        if not np.any(mask):
            continue
        slots = ln_r[mask], orb_leaf_slot[rows[mask]], orb_leaf_slot[cols[mask]]
        if k < n_dense:
            leaf_base[k][slots] = vals[mask]
        else:
            cross_idx[Dmax][k] = np.ravel_multi_index(slots, leaf_base.shape[1:])
            cross_val[Dmax][k] = vals[mask]
    pad_pos = np.flatnonzero(flat_g < 0)
    pnode = (pad_pos // D_leaf).astype(np.int64)
    pslot = (pad_pos % D_leaf).astype(np.int64)
    leaf_pad_idx = pnode * int(D_leaf) * int(D_leaf) + pslot * int(D_leaf) + pslot
    leaf_diag_idx = ((real_pos // D_leaf).astype(np.int64) * int(D_leaf) * int(D_leaf)
                     + (real_pos % D_leaf).astype(np.int64) * int(D_leaf)
                     + (real_pos % D_leaf).astype(np.int64))

    # ---- internal parent maps -------------------------------------------
    for d in range(max_depth):
        n_par = n_nodes[d]
        D = d_levels[d]
        pg = pre_globals[d]
        n_children = n_nodes[d + 1]
        E_child = e_levels[d + 1]
        child_ext = ext_globals[d + 1]

        child_node = np.full(n_orb, -1, dtype=np.int32)
        child_side = np.full(n_orb, -1, dtype=np.int8)
        child_slot = np.full(n_orb, -1, dtype=np.int32)
        for c in range(n_children):
            g = child_ext[c]
            valid_c = g >= 0
            if not np.any(valid_c):
                continue
            ggc = g[valid_c]
            slots = np.flatnonzero(valid_c).astype(np.int32)
            child_node[ggc] = c >> 1
            child_side[ggc] = c & 1
            child_slot[ggc] = slots

        valid = pg >= 0
        gsafe = np.where(valid, pg, 0)
        if np.any(valid):
            p_expect = np.broadcast_to(
                np.arange(n_par, dtype=np.int32)[:, None], valid.shape)
            if np.any(child_node[gsafe[valid]] != p_expect[valid]):
                raise RuntimeError("Nested-dissection tree assembly mismatch")
        side = np.where(valid, child_side[gsafe].astype(np.int32), -1)
        slot = np.where(valid, child_slot[gsafe].astype(np.int32), -1)

        idx_zero = int(n_children) * int(E_child) * int(E_child)
        idx_one = idx_zero + 1
        same = (valid[:, :, None] & valid[:, None, :]
                & (side[:, :, None] == side[:, None, :]))
        pgrid = np.arange(n_par, dtype=np.int64)[:, None, None]
        gidx = np.full((n_par, D, D), idx_zero, dtype=np.int64)
        if np.any(same):
            base_idx = ((2 * pgrid + side[:, :, None].astype(np.int64))
                        * (int(E_child) * int(E_child))
                        + slot[:, :, None].astype(np.int64) * int(E_child)
                        + slot[:, None, :].astype(np.int64))
            gidx[same] = base_idx[same]
        pad_diag = np.eye(D, dtype=bool)[None, :, :] & (~valid)[:, :, None]
        gidx[pad_diag] = idx_one
        gather_idx[d] = gidx.reshape(-1).astype(np.int32)

        parent_of = np.full(n_orb, -1, dtype=np.int32)
        slot_of = np.full(n_orb, -1, dtype=np.int32)
        vflat = valid.reshape(-1)
        pos = np.flatnonzero(vflat)
        ggp = pg.reshape(-1)[pos]
        parent_of[ggp] = (pos // D).astype(np.int32)
        slot_of[ggp] = (pos % D).astype(np.int32)
        for k, (rows, cols, vals) in enumerate(coos):
            pr = parent_of[rows]
            pc = parent_of[cols]
            mask = (pr >= 0) & (pc >= 0) & (pr == pc) & (
                child_side[rows] != child_side[cols])
            if not np.any(mask):
                cross_idx[d][k] = np.empty(0, dtype=np.int64)
                cross_val[d][k] = np.empty(0, dtype=np.complex128)
                continue
            p_arr = pr[mask].astype(np.int64)
            kr = slot_of[rows[mask]].astype(np.int64)
            kc = slot_of[cols[mask]].astype(np.int64)
            cross_idx[d][k] = (p_arr * int(D) * int(D)
                               + kr * int(D) + kc)
            cross_val[d][k] = vals[mask].astype(np.complex128, copy=False)

    data = _TreeData()
    data.s_levels = s_levels
    data.e_levels = e_levels
    data.d_levels = d_levels
    data.n_nodes = n_nodes
    data.pre_globals = pre_globals
    data.ext_globals = ext_globals
    data.gather_idx = gather_idx
    data.cross_idx = cross_idx
    data.cross_val = cross_val
    data.leaf_base = leaf_base
    data.leaf_pad_idx = leaf_pad_idx.astype(np.int64, copy=False)
    data.leaf_diag_idx = leaf_diag_idx.astype(np.int64, copy=False)
    data.orb_leaf_node = orb_leaf_node
    data.orb_leaf_slot = orb_leaf_slot
    data.leaf_D = D_leaf
    return data


def _direct_cublas_solve(a, b, bad_flag, piv_out=None):
    """Try cuBLAS batched getrf/getrs directly for n above CuPy's limit.

    Some CuPy releases route ``get_batched_gesv_limit()`` conservatively to a
    per-matrix cuSOLVER loop even though cuBLAS accepts larger batches.  This
    wrapper preserves the exact cuBLAS path when it works; callers fall back to
    ``batched_solve_native`` on any error.
    """
    import cupy as cp
    from cupy.cuda import cublas, device

    dtype = cp.result_type(a, b)
    if dtype.kind not in "fc":
        dtype = cp.result_type(dtype, np.float64)
    prefix = _cublas_dtype_prefix(dtype)
    getrf = getattr(cublas, prefix + "getrfBatched")
    getrs = getattr(cublas, prefix + "getrsBatched")
    bs = int(np.prod(a.shape[:-2]))
    n = int(a.shape[-1])
    nrhs = int(b.shape[-1]) if a.ndim == b.ndim else 1
    b_shape = b.shape
    if b.size == 0 or bs == 0:
        return cp.empty(b_shape, dtype=dtype)
    a_ptr0 = a.data.ptr
    b_ptr0 = b.data.ptr
    a_col = cp.ascontiguousarray(a.reshape(bs, n, n).transpose(0, 2, 1), dtype=dtype)
    b_col = cp.ascontiguousarray(b.reshape(bs, n, nrhs).transpose(0, 2, 1), dtype=dtype)
    if a_col.data.ptr == a_ptr0:
        a_col = a_col.copy()
    if b_col.data.ptr == b_ptr0:
        b_col = b_col.copy()
    _lu_solve_colmajor(a_col, b_col, bs, n, nrhs, bad_flag, getrf, getrs,
                       piv_out=piv_out)
    return b_col.transpose(0, 2, 1).reshape(b_shape)


def _batched_solve(xp, a, b, bad_flag, piv_out=None):
    n = int(a.shape[-1])
    if n == 0 or a.size == 0:
        return xp.empty(b.shape, dtype=xp.result_type(a, b))
    if xp is np:
        if piv_out is not None:
            piv_out.fill(1.0)
        return np.linalg.solve(a, b)
    if (mixed_active() and a.ndim >= 3 and a.ndim == b.ndim
            and a.dtype == np.complex128 and b.dtype == np.complex128
            and a.shape[:-2] == b.shape[:-2] and n >= MIXED_SOLVE_MIN_W):
        left = _MIXED_COOLDOWN.get(n, 0)
        if left <= 0:
            # batched_solve_mixed does not report pivot ratios; it already
            # falls back per slice to native FP64 when refinement fails.
            if piv_out is not None:
                piv_out.fill(1.0)
            return batched_solve_mixed(a, b, bad_flag=bad_flag)
        _MIXED_COOLDOWN[n] = left - 1
        MIXED_STATS["cooldown_solves"] += 1
    from cupy.cublas import get_batched_gesv_limit
    if n <= int(get_batched_gesv_limit()):
        return batched_solve_native(a, b, bad_flag=bad_flag, piv_out=piv_out)
    # CuPy's own batched_solve_native would now fall back to a per-matrix
    # cuSOLVER loop.  cuBLAS still supports larger batched LU on current CUDA;
    # try it first and keep the standard fallback for older libraries.
    try:
        out = _direct_cublas_solve(a, b, bad_flag, piv_out=piv_out)
        return out
    except Exception:
        if piv_out is not None:
            piv_out.fill(1.0)
        return batched_solve_native(a, b, bad_flag=bad_flag)


_ILL_GROWTH_LIMIT = 1e12
_ILL_PIV_LIMIT_FP64 = 1e-12
_ILL_PIV_LIMIT_FP32 = 1e-5
_FP32_UNITARITY_TOL = 1e-3
_FP32_SCORE_LIMIT = 900.0


def _sample_abs_max(xp, arr):
    """Cheap per-matrix max over a few rows/columns of the last two axes."""
    lead_shape = tuple(arr.shape[:-2])
    if arr.ndim < 2 or arr.shape[-2] == 0 or arr.shape[-1] == 0:
        return xp.zeros(lead_shape, dtype=xp.float64)
    nrows, ncols = int(arr.shape[-2]), int(arr.shape[-1])
    rows = sorted({0, nrows // 2, nrows - 1})
    cols = sorted({0, ncols // 2, ncols - 1})
    out = None
    for i in rows:
        val = xp.max(xp.abs(arr[..., i, :]), axis=-1).astype(xp.float64)
        out = val if out is None else xp.maximum(out, val)
    for j in cols:
        val = xp.max(xp.abs(arr[..., :, j]), axis=-1).astype(xp.float64)
        out = val if out is None else xp.maximum(out, val)
    return out


def _conservation_errors(result):
    """Relative column-conservation error of sector transmission matrices.

    For Hermitian scattering, the diagonal convention ``N_i - R_ii`` makes
    each diagonal entry equal to the sum of the off-diagonal entries in its
    column.  This is the exact unitarity relation on the transmitted 2x2/
    sector matrix and costs O(n_sectors^2) per sample.
    """
    r = np.asarray(result)
    if r.ndim < 2 or r.shape[-1] == 0 or r.shape[-2] == 0:
        return np.zeros(r.shape[:-2], dtype=np.float64)
    finite = np.isfinite(r).all(axis=(-2, -1))
    if not np.any(finite):
        return np.full(r.shape[:-2], np.inf, dtype=np.float64)
    rr = np.where(np.isfinite(r), r, 0.0)
    diag = np.diagonal(rr, axis1=-2, axis2=-1)
    col = rr.sum(axis=-2) - diag
    err = np.max(np.abs(col - diag), axis=-1)
    scale = np.maximum(1.0, np.max(np.abs(rr), axis=(-2, -1)))
    out = err / scale
    return np.where(finite, out, np.inf).astype(np.float64, copy=False)


def _to_numpy(arr):
    if hasattr(arr, "get"):
        return arr.get()
    return np.asarray(arr)


def _sigma_for_samples(xp, sigma, index, sample_ids=None):
    """Expand grouped lead self-energies to (n_samples, m, m) contiguous."""
    if sample_ids is None:
        n = int(index.size)
        ids = np.asarray(index)
    else:
        ids = np.asarray(sample_ids)
        n = int(len(ids))
    rows = int(sigma.shape[0])
    if rows == 1:
        return xp.tile(sigma, (n, 1, 1))
    if rows == n and np.array_equal(ids, np.arange(n)) and len(ids) == len(index):
        return sigma
    if rows == n and sample_ids is None and len(np.unique(ids)) == n and np.array_equal(
            ids, np.arange(n)):
        return sigma
    return sigma[xp.asarray(ids)]


def _eliminate(xp, M, S, E, use_hermitian, bad_flag, piv_out=None, *, retain=None):
    """Eliminate the first S rows/cols of dense batch M[..., S+E, S+E]."""
    batch, n_nodes, D, _ = M.shape
    M2 = M.reshape(batch * n_nodes, D, D)
    if E == 0:
        return xp.empty((batch, n_nodes, 0, 0), dtype=M.dtype)
    if S == 0:
        out = M2[:, :, :E].reshape(batch, n_nodes, E, E)
        return xp.ascontiguousarray(out)
    A = M2[:, :S, :S]
    B = M2[:, :S, S:S + E]
    sol = _batched_solve(xp, A, B, bad_flag, piv_out=piv_out)
    if retain is not None:
        retain.append(sol.reshape(batch, n_nodes, S, E))
    if (xp is not np and bad_flag is not None
            and (piv_out is None or mixed_active() or A.dtype == np.complex64 or not routing.enabled())):
        check_bad_flag(bad_flag)
    def _gemm(a, b):
        if (xp is not np and a.dtype == np.complex128
                and b.dtype == np.complex128):
            if mixed_active():
                return fp64_matmul(a, b)
            if min(E, S) >= 80 and a.shape[0] >= 16 and routing.use_three_products():
                return zgemm_3m(a, b)
        return a @ b

    if use_hermitian:
        # The Hermitian shortcut reconstructs the lower-left block from the
        # upper-right block.  Enforce Hermiticity of the reduced boundary block
        # after each level too; unlike plain single-precision rounding, an
        # unenforced asymmetry would be amplified by cond(A)^2 across repeated
        # nested-dissection levels.
        C = B.conj().swapaxes(-1, -2)
        out = M2[:, S:S + E, S:S + E] - _gemm(C, sol)
        tmp = out.conj().swapaxes(-1, -2)
        # Real conjugation can alias the original buffer.
        if M.dtype.kind == "f":
            out = out + tmp
        else:
            out += tmp
        out *= 0.5
    else:
        C = M2[:, S:S + E, :S]
        out = M2[:, S:S + E, S:S + E] - _gemm(C, sol)
    return out.reshape(batch, n_nodes, E, E)


class _LeadAdapter:
    """Minimal plan view consumed by ``surface.TransmissionBatch._begin_leads``."""

    method = "quadtree"

    def __init__(self, plan):
        self.system = plan.system
        self._offsets = plan.offsets
        self.interfaces = plan.interfaces
        self._sectors = plan.sectors
        self.reference = plan.reference
        self.lead_names = plan.lead_names
        self.program = None
        self.size = plan.n_orbitals
        self.check = plan.check


class QuadTreePlan:
    """Exact 2D nested-dissection dense Schur plan.

    Typically built with :meth:`from_system` (high-level Kwant transport) or
    :meth:`from_hamiltonian` (arbitrary sparse H with 2D site positions).
    """

    def __init__(self, basis_csr, positions, norb, interfaces, *, leaf_max=48,
                 check_hermiticity=True, contact_order=None, system=None,
                 reference=None, sectors=None, lead_names=None, device_names=None,
                 hermitian=None, program=None, _tree_builder=None):
        if isinstance(leaf_max, (bool, np.bool_)) or int(leaf_max) < 1:
            raise ValueError("leaf_max must be a positive integer")
        self.leaf_max = int(leaf_max)
        self.check = bool(check_hermiticity)
        n_orb = int(basis_csr[0].shape[0])
        if any(m.shape != (n_orb, n_orb) for m in basis_csr):
            raise ValueError("All basis matrices must have the same square shape")
        positions = np.asarray(positions, dtype=np.float64)
        if positions.ndim != 2 or positions.shape[1] < 2:
            raise ValueError("Expected 2D site positions with shape (n_sites, 2)")
        if not np.all(np.isfinite(positions[:, :2])):
            raise ValueError("Nonfinite site positions")
        positions = positions[:, :2]
        n_sites = len(positions)
        norb = np.asarray(norb, dtype=np.int64)
        if norb.ndim != 1 or len(norb) != n_sites or np.any(norb < 1):
            raise ValueError("norb must be a positive integer per site")
        offsets = np.r_[np.int64(0), np.cumsum(norb, dtype=np.int64)]
        if int(offsets[-1]) != n_orb:
            raise ValueError("Orbital count does not match Hamiltonian dimension")
        self.positions = positions
        self.norb = norb
        self.offsets = offsets
        self.n_sites = n_sites
        self.n_orbitals = n_orb
        self.system = system
        self.reference = {} if reference is None else dict(reference)
        self.sectors = sectors
        self.interfaces = [np.asarray(x, dtype=np.int64) for x in interfaces]
        self.lead_names = [] if lead_names is None else list(lead_names)
        self.device_names = [] if device_names is None else list(device_names)
        self.program = program
        self.basis_csr = list(basis_csr)
        self.n_basis = len(self.basis_csr)

        if contact_order is None:
            parts = [np.asarray(x, dtype=np.int32) for x in self.interfaces]
            contact_order = (np.concatenate(parts) if parts
                             else np.empty(0, dtype=np.int32))
        contact_order = np.asarray(contact_order, dtype=np.int32)
        if len(np.unique(contact_order)) != len(contact_order):
            raise ValueError("Lead interfaces must be disjoint for quadtree transport")
        self.contact_order = contact_order
        self.n_contacts = int(len(contact_order))

        if hermitian is None:
            hermitian = True
            for mat in self.basis_csr:
                if not _is_hermitian_csr(mat):
                    hermitian = False
                    break
        self.hermitian = bool(hermitian)
        self.real_basis = all(not np.any(m.data.imag) for m in self.basis_csr)

        # Union sparsity pattern (undirected, off-diagonal).
        pattern = None
        rr, cc = [], []
        self.entries = getattr(system, "_entry_map", None)
        matrices = list(self.basis_csr)
        if self.entries is not None:
            matrices.append(self.entries)
            self.hermitian &= self.check
        for mat in matrices:
            coo = mat.tocoo()
            mask = (coo.row != coo.col) & (coo.data != 0)
            if np.any(mask):
                rr.append(coo.row[mask])
                cc.append(coo.col[mask])
        if rr:
            r = np.concatenate(rr)
            c = np.concatenate(cc)
            r2 = np.concatenate((r, c))
            c2 = np.concatenate((c, r))
            pattern = sparse.coo_matrix(
                (np.ones(len(r2), dtype=np.int8), (r2, c2)),
                shape=(n_orb, n_orb)).tocsr()
            pattern.sum_duplicates()
            pattern.data[:] = 1
            pattern.sort_indices()
        else:
            pattern = sparse.csr_matrix((n_orb, n_orb), dtype=np.int8)

        is_contact_orb = np.zeros(n_orb, dtype=bool)
        is_contact_orb[contact_order] = True
        t0 = perf_counter()
        builder = _build_tree if _tree_builder is None else _tree_builder
        tree = builder(positions, norb, offsets, pattern, is_contact_orb,
                       contact_order, self.leaf_max)
        maps = _build_static_maps(tree.levels, tree.max_depth, n_sites, n_orb,
                                  norb, offsets, contact_order, matrices,
                                  sparse_slopes=program is not None or self.entries is not None)
        self.max_depth = tree.max_depth
        self.s_levels = maps.s_levels
        self.e_levels = maps.e_levels
        self.d_levels = maps.d_levels
        self.n_nodes = maps.n_nodes
        self.pre_globals = maps.pre_globals
        self.ext_globals = maps.ext_globals
        self.gather_idx = maps.gather_idx
        self.cross_idx = maps.cross_idx
        self.cross_val = maps.cross_val
        self.entry_maps = []
        if self.entries is not None:
            for idx, val in zip(self.cross_idx, self.cross_val):
                dst, ids = idx.pop(), val.pop()
                if dst is None:
                    dst = ids = np.empty(0, int)
                self.entry_maps.append((dst, ids.real.astype(np.int32)-1))
        self.leaf_base = maps.leaf_base
        self.leaf_pad_idx = maps.leaf_pad_idx
        self.leaf_diag_idx = maps.leaf_diag_idx
        self.orb_leaf_node = maps.orb_leaf_node
        self.orb_leaf_slot = maps.orb_leaf_slot
        self.leaf_D = maps.leaf_D
        self.build_s = perf_counter() - t0
        self._arr_cache = {}
        self._delta_cpu_cache = OrderedDict()
        self._delta_gpu_cache = {}
        self._lead_engine = None
        self._lead_key = None
        self._lead_engines = {}
        self._last_score = None
        self._retry_plan = None
        self._retry_solvers = OrderedDict()
        self._retry_points = OrderedDict()
        self._strip = None
        if system is not None and _tree_builder is None and self.hermitian:
            from .delayed import strip
            try:
                self._strip = strip(self, tree)
            except MemoryError:
                pass
        self._sigma_cache = None
        self.stats = {}

    @classmethod
    def from_hamiltonian(cls, H, positions, *, norb=None, interfaces=(), leaf_max=48,
                         basis=None, contact_order=None, check_hermiticity=True,
                         hermitian=None):
        """Build a low-level quadtree plan from sparse dense-able H and positions.

        ``H`` may be a sparse/dense matrix or a list of coefficient matrices via
        ``basis``.  ``interfaces`` is a sequence of orbital-index arrays (one per
        lead).  If ``norb`` is omitted, each position row is one orbital.
        """
        if basis is not None:
            mats = [_as_csr(mat) for mat in basis]
        else:
            mats = [_as_csr(H)]
        n_orb = mats[0].shape[0]
        positions = np.asarray(positions, dtype=np.float64)
        if positions.ndim != 2 or positions.shape[1] < 2:
            raise ValueError("Expected 2D positions with shape (n_sites, 2)")
        positions = positions[:, :2]
        if norb is None:
            if len(positions) != n_orb:
                raise ValueError("Provide norb when len(positions) != n_orbitals")
            norb = np.ones(len(positions), dtype=np.int64)
        else:
            norb = np.asarray(norb, dtype=np.int64)
        interfaces = [np.asarray(x, dtype=np.int64) for x in interfaces]
        return cls(mats, positions, norb, interfaces, leaf_max=leaf_max,
                   check_hermiticity=check_hermiticity,
                   contact_order=contact_order, hermitian=hermitian)

    @classmethod
    def from_system(cls, system, reference=None, *, leaf_max=48,
                    check_hermiticity=True, affine=None, hermitian=None,
                    _tree_builder=None, _traced_basis=None):
        """Trace the device by default. True declares affinity, False fixes H
        at the reference while still allowing lead-only parameters to vary.
        """
        if not isinstance(system, kwant.builder.FiniteSystem):
            raise TypeError("Expected a finalized Kwant Builder (FiniteSystem)")
        from .wire_grid import _real
        reference = {} if reference is None else dict(reference)
        for k, v in reference.items():
            if real_input(v):
                _real(k, v)
        if not system.leads:
            raise ValueError("Expected a finalized system with leads")
        try:
            pos_all = np.asarray([np.asarray(site.pos, dtype=np.float64).ravel()[:2]
                                  for site in system.sites], dtype=np.float64)
        except Exception as exc:
            raise ValueError("Expected finite 2D site positions") from exc
        if _tree_builder is not None and pos_all.ndim == 2 and pos_all.shape[1] == 1:
            pos_all = np.column_stack((pos_all, np.zeros(len(pos_all))))
        if pos_all.ndim != 2 or pos_all.shape[1] != 2:
            raise ValueError("Expected 2D site positions")
        if not np.all(np.isfinite(pos_all)):
            raise ValueError("Nonfinite site positions")
        device_names = sorted(system.parameters)
        h, norb_raw, _ = system.hamiltonian_submatrix(
            params=reference, sparse=True, return_norb=True)
        norb = np.asarray(norb_raw, dtype=np.int64)
        if norb.ndim != 1 or len(norb) != len(system.sites):
            raise ValueError("Unexpected orbital counts")
        offsets = np.r_[np.int64(0), np.cumsum(norb, dtype=np.int64)]
        if not np.all(np.isfinite(h.data)):
            raise ValueError("Nonfinite device Hamiltonian")
        if check_hermiticity:
            scale = float(np.max(np.abs(h.data), initial=0.0))
            diff = (h - h.getH()).tocsr()
            diff.eliminate_zeros()
            err = float(np.max(np.abs(diff.data), initial=0.0))
            if err > 1e-13 * scale + 1e-300:
                raise ValueError("System Hamiltonian is not Hermitian")

        basis = [_as_csr(h)]
        program = None
        if affine is None and device_names:
            # Finite probes cannot establish affinity across a sweep.
            if _traced_basis is None:
                from .expressions import trace
                _traced_basis = trace(system, basis[0], offsets, reference,
                                      check_hermiticity)
            program, base, slopes = _traced_basis
            basis = [_as_csr(base)] + [_as_csr(s) for s in slopes]
        elif affine and device_names and all(real_input(reference[k]) for k in device_names):
            # Affine device slope matrices: same contract as CompiledSweep.
            from .compiled import _probes
            h_aff, slopes, _ = _probes(system, reference, device_names,
                                       check_hermiticity)
            basis = [_as_csr(h_aff)] + [_as_csr(s) for s in slopes]

        interfaces = []
        ifaces_sites = system.lead_interfaces
        for iface in ifaces_sites:
            parts = [np.arange(int(offsets[s]), int(offsets[s + 1]), dtype=np.int64)
                     for s in iface]
            interfaces.append(np.concatenate(parts) if parts else np.empty(0, dtype=np.int64))
        from . import lead_blocks
        lead_names = sorted(set().union(*(x.parameters for x in system.leads)))
        sectors = [lead_blocks.sectors(x, reference) for x in system.leads]

        # Contact ordering identical to surface.TransmissionBatch.
        contact_order = []
        for lead, idx, sec in zip(system.leads, interfaces, sectors):
            if sec is None:
                if getattr(lead, "_cons_law", None) is not None:
                    raise ValueError("Noncanonical conservation sectors require Kwant modes")
                sec = [slice(0, len(idx))]
            for block in sec:
                contact_order.append(idx[lead_blocks.indices(block)])
        contact_order = (np.concatenate(contact_order) if contact_order
                         else np.empty(0, dtype=np.int64))

        plan = cls(basis, pos_all, norb, interfaces, leaf_max=leaf_max,
                   check_hermiticity=check_hermiticity,
                   contact_order=contact_order, system=system,
                   reference=reference, sectors=sectors, lead_names=lead_names,
                   device_names=device_names, hermitian=hermitian, program=program,
                   _tree_builder=_tree_builder)
        return plan

    # ------------------------------------------------------------------
    # GPU/CPU static array cache
    # ------------------------------------------------------------------
    def _arrays(self, xp, dtype):
        dt = np.dtype(dtype)
        if xp is np:
            key = ("cpu", dt.str)
        else:
            key = (int(xp.cuda.Device().id), dt.str)
        got = self._arr_cache.get(key)
        if got is not None:
            return got

        def conv(arr, out_dtype=None):
            a = np.asarray(arr)
            if out_dtype == np.dtype(np.float64):
                a = a.real
            if out_dtype is None:
                return a.copy() if xp is np else xp.asarray(a)
            return (a.astype(out_dtype, copy=False) if xp is np
                    else xp.asarray(a, dtype=out_dtype))

        cache = {}
        # Leaf base: for one basis keep a 4-D array so indexing [0] broadcasts.
        cache["leaf_base"] = conv(self.leaf_base, dt)
        cache["leaf_pad_idx"] = conv(self.leaf_pad_idx)
        cache["leaf_diag_idx"] = conv(self.leaf_diag_idx)
        cache["gather_idx"] = [None if g is None else conv(g)
                               for g in self.gather_idx]
        cache["entries"] = [(conv(dst), conv(src)) for dst, src in self.entry_maps]
        cache["cross_idx"] = []
        cache["cross_val"] = []
        for d in range(self.max_depth + 1):
            if self.cross_idx[d] is None or len(self.cross_idx[d]) == 0:
                cache["cross_idx"].append([])
                cache["cross_val"].append([])
                continue
            cache["cross_idx"].append([conv(idx) if idx is not None else None
                                       for idx in self.cross_idx[d]])
            cache["cross_val"].append([conv(val, dt) if val is not None else None
                                       for val in self.cross_val[d]])
        self._arr_cache[key] = cache
        return cache

    def _per_sample_bytes(self, dtype):
        dt = np.dtype(dtype)
        max_entries = max(
            int(self.n_nodes[d]) * int(self.d_levels[d]) ** 2
            for d in range(self.max_depth + 1))
        # Live dense matrix + solve column-major copies + update temporaries.
        return int(max_entries * dt.itemsize * 3)

    # ------------------------------------------------------------------
    # Core reduction
    # ------------------------------------------------------------------
    def reduce_hamiltonians(self, energies, *, deltas=None, coeffs=None,
                            delta_map=None, dtype=np.complex128, xp=None,
                            hermitian=None, chunk_bytes=None, out=None,
                            return_health=False, _real=False):
        """Return reduced root matrices (B, n_contacts, n_contacts).

        Computes the exact Schur complement of
        ``sum_k coeffs[b,k] H_k - energies[b] I + diag(deltas[b])`` onto the
        lead-interface orbitals, ordered by ``self.contact_order``.
        """
        xp = _get_xp(xp)
        dt = np.dtype(dtype)
        if dt not in (np.complex128, np.complex64):
            raise ValueError("quadtree supports complex128 and complex64 only")
        es_np = np.asarray(energies, dtype=np.float64)
        if es_np.ndim == 0:
            es_np = es_np.reshape(1)
        elif es_np.ndim != 1:
            raise ValueError("energies must be scalar or 1D")
        if not np.all(np.isfinite(es_np)):
            raise ValueError("Nonfinite energies")
        if deltas is not None:
            bdel = int(deltas.shape[0])
            if es_np.size == 1:
                es_np = np.full(bdel, float(es_np[0]), dtype=np.float64)
            elif es_np.size != bdel:
                raise ValueError("energies and deltas batch dimensions differ")
        B = int(es_np.size)
        if B == 0:
            raise ValueError("Expected a nonempty batch")
        if coeffs is None:
            if self.n_basis == 1:
                coeff_np = np.ones((B, 1), dtype=np.complex128)
            else:
                raise ValueError("Provide coeffs for a multi-matrix basis")
        else:
            coeff_np = np.asarray(coeffs, dtype=np.complex128)
            if coeff_np.ndim == 1 and coeff_np.size == self.n_basis:
                coeff_np = np.broadcast_to(coeff_np, (B, self.n_basis))
            if coeff_np.shape != (B, self.n_basis):
                raise ValueError(f"Expected coeffs shape ({B}, {self.n_basis})")
        use_herm = self.hermitian if hermitian is None else bool(hermitian)
        if use_herm and np.any(coeff_np.imag != 0):
            use_herm = False

        if (_real and use_herm and self.real_basis
                and dt == np.dtype(np.complex128)):
            dt = np.dtype(np.float64)
            coeff_np = coeff_np.real

        # Optional diagonal delta_map fallback for direct H calls.
        if deltas is not None and delta_map is None:
            if deltas.ndim == 2:
                if int(deltas.shape[1]) != self.n_orbitals:
                    raise ValueError("deltas must have shape (B, n_orbitals)")
                # The packed diagonal is in leaf order. The public deltas
                # are in global orbital order, including multiorbital sites.
                ids = self.pre_globals[-1].ravel()
                delta_map = (self.leaf_diag_idx, ids[ids >= 0], None)
            else:
                raise ValueError("Provide delta_map for structured onsite deltas")

        cache = self._arrays(xp, dt)
        # Batch chunking is only needed when a single full-tree batch would use
        # excessive VRAM; typical sweeps/devices run in one batched call.
        if xp is np:
            chunk = B
        else:
            if chunk_bytes is not None:
                budget = max(1, int(chunk_bytes))
            else:
                free = xp.cuda.runtime.memGetInfo()[0]
                budget = min(20 * 2**30, max(1, free // 2))
            per_sample = max(1, self._per_sample_bytes(dt))
            chunk = max(1, min(B, budget // per_sample))
        # Convert delta arrays once to the target backend.
        if deltas is not None:
            if not isinstance(deltas, xp.ndarray):
                deltas = xp.asarray(deltas)
            if delta_map is not None:
                d_flat_idx, d_src, d_coef = delta_map
            else:
                d_coef = None
        else:
            d_flat_idx = d_src = d_coef = None

        if out is None:
            out = xp.empty((B, self.n_contacts, self.n_contacts), dtype=dtype)
        bad_flag = xp.zeros((1,), dtype=np.int32) if xp is not np else None
        health_all = (xp.zeros((B,), dtype=xp.float64)
                      if return_health else None)
        piv_all = (xp.ones((B,), dtype=xp.float32)
                   if return_health else None)
        score_all = (xp.zeros((B,), dtype=xp.float64)
                     if return_health else None)
        t0 = perf_counter()
        # Precompute per-basis unit-coefficient flags on host.
        unit_coeff = []
        for k in range(self.n_basis):
            unit_coeff.append(bool(np.all(coeff_np[:, k] == 1)))
        for b0 in range(0, B, chunk):
            b1 = min(B, b0 + chunk)
            C = b1 - b0
            res = self._reduce_chunk(
                xp, dt, cache, es_np[b0:b1], coeff_np[b0:b1], unit_coeff,
                None if deltas is None else deltas[b0:b1],
                d_flat_idx, d_src, d_coef, C, use_herm, bad_flag,
                track_health=return_health)
            if return_health:
                ends, h_chunk, p_chunk, s_chunk = res
                health_all[b0:b1] = h_chunk
                piv_all[b0:b1] = p_chunk
                score_all[b0:b1] = s_chunk
            else:
                ends = res
            out[b0:b1] = ends
        self.stats["reduce_s"] = perf_counter() - t0
        if return_health:
            self._last_score = score_all
            return out, health_all, piv_all
        return out

    def _reduce_chunk(self, xp, dt, cache, es_np, coeff_np, unit_coeff,
                      deltas_chunk, d_flat_idx, d_src, d_coef, C,
                      use_herm, bad_flag, track_health=False, *, eliminate=None):
        full_growth = (track_health and eliminate is None and xp is not np
                       and dt != np.dtype(np.complex64) and not mixed_active()
                       and routing.enabled())
        if eliminate is None:
            eliminate = _eliminate
        Dmax = self.max_depth
        health = (xp.zeros((C,), dtype=xp.float64) if track_health else None)
        piv_health = (xp.ones((C,), dtype=xp.float32) if track_health else None)
        score_health = (xp.zeros((C,), dtype=xp.float64) if track_health else None)
        track_score = bool(track_health and dt == np.dtype(np.complex64))

        def _track(prev, nxt, piv=None, S=0, E=0):
            nonlocal piv_health, health, score_health
            if not track_health:
                return
            if nxt is not None and nxt.size and nxt.shape[-2] and nxt.shape[-1]:
                if full_growth:
                    mx = xp.max(xp.abs(nxt).reshape(C, -1), axis=1)
                else:
                    mx = _sample_abs_max(xp, nxt)
                    if mx.ndim > 1:
                        mx = xp.max(mx, axis=1)
                health = xp.maximum(health, mx.astype(xp.float64))
            if piv is not None:
                piv_health = xp.minimum(
                    piv_health, xp.min(piv, axis=1).astype(xp.float32))
            if (track_score and prev is not None and nxt is not None
                    and S > 0 and E > 0 and nxt.size
                    and nxt.shape[-2] > 0 and nxt.shape[-1] > 0):
                Dblk = prev[:, :, S:S + E, S:S + E]
                mxD = xp.max(xp.abs(Dblk), axis=(2, 3)).astype(xp.float64)
                mxP = xp.max(xp.abs(Dblk - nxt),
                              axis=(2, 3)).astype(xp.float64)
                mxO = xp.max(xp.abs(nxt), axis=(2, 3)).astype(xp.float64)
                cancel = (mxD + mxP) / xp.maximum(mxO, 1e-30)
                cancel_max = xp.max(cancel, axis=1)
                if piv is not None:
                    pmin = xp.min(piv, axis=1).astype(xp.float64)
                else:
                    pmin = xp.ones((C,), dtype=xp.float64)
                score = cancel_max / xp.maximum(pmin, 1e-30)
                score_health = xp.maximum(score_health, score)

        # ---- leaves -----------------------------------------------------
        n_leaves = self.n_nodes[Dmax]
        D_leaf = self.d_levels[Dmax]
        S_leaf = self.s_levels[Dmax]
        E_leaf = self.e_levels[Dmax]
        base = cache["leaf_base"]
        M = xp.empty((C, n_leaves, D_leaf, D_leaf), dtype=dt)
        if len(base) == 1 and unit_coeff[0]:
            M[:] = base[0]
        else:
            M.fill(0)
            if len(base) == 1:
                ck = xp.asarray(coeff_np[:, 0], dtype=dt)
                M[:] = base[0] * ck[:, None, None, None]
            else:
                for k in range(self.n_basis):
                    ck = xp.asarray(coeff_np[:, k], dtype=dt)
                    if unit_coeff[k]:
                        M += base[k]
                    else:
                        M += base[k] * ck[:, None, None, None]
        Mflat = M.reshape(C, -1)
        for k in range(len(base), self.n_basis):
            idx = cache["cross_idx"][Dmax][k]
            if idx is not None:
                ck = xp.asarray(coeff_np[:, k], dtype=dt)
                Mflat[:, idx] += ck[:, None] * cache["cross_val"][Dmax][k]
        if len(self.leaf_pad_idx):
            Mflat[:, cache["leaf_pad_idx"]] = 1
        e_vec = xp.asarray(es_np, dtype=dt)[:, None]
        Mflat[:, cache["leaf_diag_idx"]] -= e_vec
        if deltas_chunk is not None and self.entries is None:
            dflat = deltas_chunk.reshape(C, -1)
            flat_idx = d_flat_idx if isinstance(d_flat_idx, xp.ndarray) else xp.asarray(d_flat_idx)
            src_idx = d_src if isinstance(d_src, xp.ndarray) else xp.asarray(d_src)
            coef = (None if d_coef is None else
                    (d_coef if isinstance(d_coef, xp.ndarray)
                     else xp.asarray(d_coef, dtype=dt)))
            if coef is not None and coef.dtype != dt:
                coef = coef.astype(dt, copy=False)
            vals = dflat[:, src_idx]
            if vals.dtype != dt:
                vals = vals.astype(dt, copy=False)
            if coef is not None and coef.size and not (
                    coef.ndim == 1 and coef.size == 1 and bool(coef[0] == 1)):
                vals = vals * coef[None, :]
            Mflat[:, flat_idx] += vals
        if self.entries is not None:
            dst, src = cache["entries"][Dmax]
            Mflat[:, dst] += deltas_chunk[:, src]
        piv = (xp.ones((C, n_leaves), dtype=xp.float32)
               if track_health and S_leaf else None)
        child_out = eliminate(xp, M, S_leaf, E_leaf, use_herm, bad_flag,
                               piv_out=None if piv is None else piv.reshape(-1))
        _track(M, child_out, piv, S_leaf, E_leaf)
        # Drop leaf matrix before merging upward.
        del M, Mflat
        # ---- internal merges -------------------------------------------
        for d in range(Dmax - 1, -1, -1):
            n_parent = self.n_nodes[d]
            Dpar = self.d_levels[d]
            Epar = self.e_levels[d]
            Spar = self.s_levels[d]
            E_child = self.e_levels[d + 1]
            n_children = self.n_nodes[d + 1]
            idx = cache["gather_idx"][d]
            ns = n_children * E_child * E_child
            src_pad = xp.empty((C, ns + 2), dtype=dt)
            src_pad[:, :ns] = child_out.reshape(C, -1)
            src_pad[:, ns] = 0
            src_pad[:, ns + 1] = 1
            del child_out
            gathered = xp.take(src_pad, idx, axis=1)
            del src_pad
            M = gathered.reshape(C, n_parent, Dpar, Dpar)
            del gathered
            if self.n_basis and any(
                    cache["cross_idx"][d] and len(cache["cross_idx"][d][k])
                    for k in range(self.n_basis)):
                Mflat = M.reshape(C, -1)
                for k in range(self.n_basis):
                    cidx = cache["cross_idx"][d][k]
                    if cidx is None or len(cidx) == 0:
                        continue
                    cval = cache["cross_val"][d][k]
                    if unit_coeff[k]:
                        Mflat[:, cidx] += cval
                    else:
                        ck = xp.asarray(coeff_np[:, k], dtype=dt)
                        Mflat[:, cidx] += cval[None, :] * ck[:, None]
                del Mflat
            if self.entries is not None:
                dst, src = cache["entries"][d]
                M.reshape(C, -1)[:, dst] += deltas_chunk[:, src]
            prev_M = M
            piv = (xp.ones((C, n_parent), dtype=xp.float32)
                   if track_health and Spar else None)
            child_out = eliminate(xp, M, Spar, Epar, use_herm, bad_flag,
                                   piv_out=None if piv is None else piv.reshape(-1))
            _track(prev_M, child_out, piv, Spar, Epar)
            del M, prev_M
        root = xp.ascontiguousarray(child_out[:, 0])
        if track_health:
            return root, health, piv_health, score_health
        return root

    # ------------------------------------------------------------------
    # High-level Kwant transport
    # ------------------------------------------------------------------
    def _transport(self, cuda=None, precision="float64"):
        from .surface import TransmissionBatch
        prec = normalize_precision(precision)
        if cuda is None:
            try:
                import cupy as cp
                cp.cuda.runtime.getDeviceCount()
                cuda = True
            except Exception:
                cuda = False
        key = (bool(cuda), prec)
        eng = self._lead_engines.get(key)
        if eng is not None:
            self._lead_engine = eng
            self._lead_key = key
            return eng
        if self._lead_engine is not None and self._lead_key == key:
            return self._lead_engine
        if self.system is None:
            raise NotImplementedError("Transport methods require QuadTreePlan.from_system")
        if cuda:
            import cupy as xp
        else:
            xp = np
        adapter = _LeadAdapter(self)
        tb = TransmissionBatch(adapter, cuda=cuda, precision=prec)
        eng = _LeadEngine(self, tb, xp, prec)
        self._lead_engines[key] = eng
        self._lead_engine = eng
        self._lead_key = key
        self._last_transport = (cuda, prec)
        return eng

    @staticmethod
    def _normalize_points(energies, params):
        es = np.asarray(energies, dtype=np.float64)
        if es.ndim == 0:
            scalar_e = True
            e_list = [float(es)]
        elif es.ndim == 1:
            scalar_e = False
            if es.size == 0:
                raise ValueError("Expected nonempty energies")
            e_list = es.tolist()
        else:
            raise ValueError("energies must be scalar or 1D")
        if params is None:
            points = [{} for _ in range(len(e_list))]
            vec_params = False
        elif isinstance(params, dict):
            points = [dict(params)]
            vec_params = False
        else:
            points = [dict(p) for p in params]
            if not points:
                raise ValueError("Provide at least one parameter mapping")
            vec_params = True
        if scalar_e:
            if isinstance(params, dict) or params is None:
                pass
            else:
                e_list = e_list * len(points)
        else:
            if len(points) == 1:
                points = points * len(e_list)
            elif len(points) != len(e_list):
                raise ValueError("Expected one parameter mapping per energy")
        if not scalar_e and len(points) != len(e_list):
            raise ValueError("Expected one parameter mapping per energy")
        if not scalar_e:
            es_arr = np.asarray(e_list, dtype=np.float64)
        else:
            es_arr = np.asarray(e_list, dtype=np.float64)
        return es_arr, points, scalar_e, vec_params

    def _coeffs_for_points(self, points, dtype=np.complex128):
        from .wire_grid import _real
        names = set(self.device_names + self.lead_names)
        for p in points:
            if p.keys() != names:
                raise ValueError(f"Expected parameters {sorted(names)}")
            for k, v in p.items():
                if real_input(v):
                    _real(k, v)
                elif not same_value(v, self.reference[k]):
                    raise ValueError("Expected a shared parameter")
            if self.program is None and self.n_basis == 1 and any(
                    not same_value(p[k], self.reference[k]) for k in self.device_names):
                raise ValueError("Fixed Hamiltonian requires reference device parameters")
        if self.n_basis == 1:
            return np.ones((len(points), 1), dtype=dtype)
        coeff = np.empty((len(points), self.n_basis), dtype=dtype)
        coeff[:, 0] = 1
        if self.program is not None:
            coeff[:, 1:] = self.program.evaluate_host(points)
            return coeff
        for j, name in enumerate(self.device_names, 1):
            coeff[:, j] = [float(p[name]) - float(self.reference[name]) for p in points]
        return coeff

    def _stock_transmissions(self, energy, point):
        sm = kwant.smatrix(self.system, float(energy), params=point,
                           check_hermiticity=self.check)
        return np.asarray(transmissions_from_smatrix(sm))

    def _perturbed_stock_system(self, delta_row, delta_mode, sel_sites,
                                mat_term_np, norb_site, point):
        return perturbed_system(self.system, self.norb, delta_row, delta_mode,
                                sel_sites, mat_term_np, point)

    def _surface_smatrix(self, es, points, cuda, precision):
        """Use the same contact ordering and reduced device as transmissions."""
        from .surface_scattering import SurfaceSMatrix, scattering_blocks
        eng = self._transport(cuda=cuda, precision=precision)
        xp = eng.xp
        coeff = self._coeffs_for_points(points, dtype=np.complex128)
        sigma, index = eng.leads(points, es)
        sigma = _sigma_for_samples(xp, sigma, index)
        self.stats = dict(eng.stats, reduction="quadtree", points=len(points))
        if (cuda and precision == "float64" and routing.enabled()
                and self.hermitian and not np.any(coeff.imag)):
            from .tree_retry import surface_blocks
            matrices = surface_blocks(self, es, coeff, sigma, eng.sizes, self.stats)
        else:
            ends, growth, piv = self.reduce_hamiltonians(
                es, coeffs=coeff, dtype=eng.cdtype, xp=xp,
                hermitian=self.hermitian, return_health=True)
            limit = _ILL_PIV_LIMIT_FP32 if precision == "float32" else _ILL_PIV_LIMIT_FP64
            ok = ((growth <= _ILL_GROWTH_LIMIT) & (piv >= limit)
                  & xp.isfinite(piv) & xp.isfinite(ends).all(axis=(1, 2)))
            keep = np.flatnonzero(_to_numpy(ok))
            matrices = [None] * len(es)
            if len(keep):
                good = len(keep) == len(es)
                values = scattering_blocks(ends if good else ends[keep],
                                           sigma if good else sigma[keep], eng.sizes, xp)
                for i, matrix in zip(keep, values):
                    matrices[i] = matrix
        from .surface_scattering import full_scattering
        result = []
        for i, matrix in enumerate(matrices):
            if matrix is None:
                result.append(full_scattering(eng.tb, es[i], points[i], sigma[i:i+1]))
                self.stats["full_retries"] = self.stats.get("full_retries", 0) + 1
            else:
                result.append(SurfaceSMatrix(*matrix, eng.tb.blocks))
        return result

    @_precision_scope
    def transmissions(self, energies, params=None, *, precision="float64",
                      out="numpy", chunk_bytes=None, check_finite=True):
        """Sector transmissions for one device and an energy/parameter sweep."""
        if self.system is None:
            raise NotImplementedError("transmissions requires from_system")
        if out not in ("numpy", "cupy", "dlpack"):
            raise ValueError("out must be 'numpy', 'cupy', or 'dlpack'")
        prec = normalize_precision(precision)
        # Prefer CUDA when available; fall back to numpy if CuPy unavailable.
        try:
            import cupy as _cp
            _cp.cuda.runtime.getDeviceCount()
            cuda = True
        except Exception:
            cuda = False
        if out in ("cupy", "dlpack") and not cuda:
            raise RuntimeError("out='cupy'/'dlpack' requires CUDA")
        eng = self._transport(cuda=cuda, precision=prec)
        xp = eng.xp
        es, points, scalar_e, vec_params = self._normalize_points(
            energies, self.reference if params is None else params)
        coeff_np = self._coeffs_for_points(points, dtype=np.complex128)
        cdtype = np.complex64 if prec == "float32" else np.complex128
        sigma, index = eng.leads(points, es)
        if sigma.dtype != cdtype:
            sigma = sigma.astype(cdtype, copy=False)
        real = routing.real_tree(self, prec, cuda) and not np.any(coeff_np.imag)
        from .surface import transmissions as _trans
        delayed = {}
        if (self._strip is not None and prec == "float64" and routing.enabled()
                and eng.sizes == [self._strip.w]*2 and np.all(coeff_np == 1)):
            checked = {}
            for i in self._strip.candidates(es):
                k = index[i]
                if k not in checked:
                    checked[k] = self._strip.solve(es[i], sigma[k:k+1], xp)
                if checked[k] is not None:
                    delayed[i] = checked[k]
        # Do not send predicted singular pieces to the batched LU. Keep
        # checking all ordinary rows using the original full-tree guards.
        take = (np.setdiff1d(np.arange(len(es)), list(delayed))
                if delayed else slice(None))
        ordinary = len(es) - len(delayed)
        if ordinary:
            ends, health, piv_ratio = self.reduce_hamiltonians(
                es[take], coeffs=coeff_np[take], dtype=cdtype, xp=xp,
                hermitian=self.hermitian, chunk_bytes=chunk_bytes,
                return_health=True, _real=real)
            score_np = np.asarray(_to_numpy(self._last_score), dtype=np.float64)
        sigma = _sigma_for_samples(xp, sigma, index)
        if delayed:
            result = xp.empty((len(es), 2, 2), dtype=xp.float64)
            growth = xp.zeros(len(es))
            piv = xp.ones(len(es))
            if ordinary:
                # Contiguous ranges avoid gathering a second full copy of
                # the grid for a single exceptional point.
                for run in np.split(take, np.flatnonzero(np.diff(take) != 1) + 1):
                    j = np.searchsorted(take, run[0])
                    src = slice(j, j + len(run))
                    dst = slice(run[0], run[-1]+1)
                    result[dst] = _trans(ends[src], sigma[dst], eng.sizes, xp)
                    growth[dst], piv[dst] = health[src], piv_ratio[src]
            for i, value in delayed.items():
                result[i] = value
            health, piv_ratio = growth, piv
        else:
            result = _trans(ends, sigma, eng.sizes, xp)
        reduce_s_main = self.stats.get("reduce_s", 0.0) if ordinary else 0.0
        rdtype = np.float32 if prec == "float32" else np.float64
        finite_ok = np.asarray(_to_numpy(xp.all(xp.isfinite(result), axis=(1, 2))))
        health_np = np.asarray(_to_numpy(health))
        piv_np = np.asarray(_to_numpy(piv_ratio))
        piv_limit = _ILL_PIV_LIMIT_FP32 if prec == "float32" else _ILL_PIV_LIMIT_FP64
        bad = ((~finite_ok.astype(bool)) | (health_np > _ILL_GROWTH_LIMIT)
               | (piv_np < piv_limit))
        if prec == "float64" and cuda and routing.enabled() and self.hermitian:
            bad |= (piv_np < routing.PIVOT_LIMIT) | (health_np > routing.GROWTH_LIMIT)
            bad |= ~np.isfinite(health_np) | ~np.isfinite(piv_np)
            bad |= _conservation_errors(_to_numpy(result)) > 1.e-9
        if prec == "float32":
            bad |= ~np.isfinite(health_np) | ~np.isfinite(piv_np) | ~np.isfinite(score_np)
            bad |= (score_np > _FP32_SCORE_LIMIT)
            if self.hermitian:
                unit_err = _conservation_errors(_to_numpy(result))
                bad |= (unit_err > _FP32_UNITARITY_TOL)
        retry_stats = {}
        fallbacks = 0
        retries = 0
        if not routing.retry_enabled():
            routing.record_flags(bad)
            if not check_finite and not finite_ok.all():
                result[~xp.isfinite(result)] = np.nan
        elif np.any(bad) and self.system is not None:
            bad_ids = np.flatnonzero(bad)
            if prec == "float32":
                # Re-enter the checked FP64 solver. The isolated pole may
                # persist at any precision, even for a conserving result.
                retry_res = self.transmissions(
                    es[bad_ids], params=[points[i] for i in bad_ids],
                    precision="float64", out="numpy" if xp is np else "cupy",
                    chunk_bytes=chunk_bytes, check_finite=check_finite)
                result[xp.asarray(bad_ids)] = xp.asarray(retry_res, dtype=rdtype)
                retries = int(len(bad_ids))
                fallbacks += self.stats.get("fallbacks", 0)
            elif prec == "float64" and cuda and routing.enabled() and self.hermitian:
                from .tree_retry import repeat
                ids = xp.asarray(bad_ids)
                result[ids] = repeat(
                    self, es[bad_ids], [points[i] for i in bad_ids], sigma[ids],
                    eng.sizes, chunk_bytes, retry_stats)
                fallbacks = len(bad_ids)
            else:
                for i in bad_ids:
                    ref = self._stock_transmissions(float(es[i]), points[i])
                    result[i] = xp.asarray(ref, dtype=rdtype)
                    fallbacks += 1
            finite_ok = np.asarray(_to_numpy(xp.all(xp.isfinite(result), axis=(1, 2))))
        if not routing.retry_enabled() and not np.all(finite_ok):
            routing.record_flags(~finite_ok)
            result[~finite_ok] = np.nan
        elif check_finite and not bool(np.all(finite_ok)):
            raise ArithmeticError("Nonfinite quadtree transmission")
        st = dict(eng.stats)
        st.update(
            method="quadtree", reduction="quadtree",
            backend="cuda" if cuda else "cpu", precision=prec,
            algorithm="real_quadtree" if real else "quadtree",
            points=len(points), leaf_max=self.leaf_max, depth=self.max_depth,
            contacts=self.n_contacts, batched_solver="dense_batched",
            build_s=self.build_s, fallbacks=fallbacks, delayed_points=len(delayed),
            fp32_fp64_retries=int(retries),
            reduce_s=reduce_s_main, **retry_stats,
        )
        self.stats = st
        if out == "numpy":
            result = result.get() if xp is not np else result
            return np.asarray(result)
        return result

    def _delta_map(self, xp, cdtype, delta_mode, sel_sites, mat_term_np, norb_site):
        """Cache the global-to-leaf scatter for this ordering and delta layout."""
        if delta_mode == "entries":
            return None, None, None
        n_sites, offsets = self.n_sites, self.offsets
        norb, n_orb = self.norb, self.n_orbitals
        site_key = (None if sel_sites is None
                    else np.ascontiguousarray(sel_sites).tobytes())
        term_key = (None if mat_term_np is None
                    else np.ascontiguousarray(mat_term_np).tobytes())
        cache_key = (delta_mode, site_key, term_key, norb_site)
        cached = self._delta_cpu_cache.get(cache_key)
        if (cached is None and sel_sites is None and mat_term_np is None
                and delta_mode in ("diag_orb", "scalar_site")):
            ids = self.pre_globals[-1].ravel()
            src = ids[ids >= 0]
            if delta_mode == "scalar_site" and n_orb != n_sites:
                src = np.repeat(np.arange(n_sites), norb)[src]
            cached = self.leaf_diag_idx, src, np.ones(1)
            self._delta_cpu_cache[cache_key] = cached
        if cached is None:
            actual_sites = (np.arange(n_sites, dtype=np.intp)
                            if sel_sites is None else sel_sites)
            d_rows, d_cols, d_src, d_coef = _prepare_delta_entries(
                delta_mode, actual_sites, offsets, norb, n_orb,
                mat_term_np, norb_site)
            d_rows = np.asarray(d_rows, dtype=np.int64)
            d_cols = np.asarray(d_cols, dtype=np.int64)
            d_src = np.asarray(d_src, dtype=np.int64)
            d_coef = np.asarray(d_coef, dtype=np.complex128)
            ln = self.orb_leaf_node[d_rows]
            if np.any(ln != self.orb_leaf_node[d_cols]):
                raise RuntimeError("Onsite delta spans different leaves")
            Dleaf = self.d_levels[self.max_depth]
            flat_idx = (ln.astype(np.int64) * Dleaf * Dleaf
                        + self.orb_leaf_slot[d_rows].astype(np.int64) * Dleaf
                        + self.orb_leaf_slot[d_cols].astype(np.int64))
            cached = (flat_idx, d_src, d_coef)
            self._delta_cpu_cache[cache_key] = cached
            while len(self._delta_cpu_cache) > 8:
                self._delta_cpu_cache.popitem(last=False)
        flat_idx, d_src, d_coef = cached
        if xp is np:
            gkey = (cache_key, "cpu", np.dtype(cdtype).str)
        else:
            gkey = (cache_key, int(xp.cuda.Device().id), np.dtype(cdtype).str)
        gmap = self._delta_gpu_cache.get(gkey)
        if gmap is None:
            gcoef = None if bool(np.all(d_coef == 1)) else xp.asarray(
                d_coef, dtype=cdtype)
            gmap = (xp.asarray(flat_idx), xp.asarray(d_src), gcoef)
            self._delta_gpu_cache[gkey] = gmap
            while len(self._delta_gpu_cache) > 16:
                self._delta_gpu_cache.popitem(last=False)
        return gmap

    @_precision_scope
    def batch_devices(self, energy=0.0, *, params=None, onsite_deltas=None,
                      sites=None, matrix_term=None, out="numpy",
                      check_hermiticity=None, check_finite=True,
                      precision="float64", chunk_bytes=None):
        """Batched transmissions across B disordered devices (onsite deltas)."""
        if self.system is None:
            raise NotImplementedError("batch_devices requires from_system")
        from collections.abc import Mapping
        if out not in ("numpy", "cupy", "dlpack"):
            raise ValueError("out must be 'numpy', 'cupy', or 'dlpack'")
        prec = normalize_precision(precision)
        try:
            import cupy as cp
            cp.cuda.runtime.getDeviceCount()
            cuda = True
        except Exception:
            cp = None
            cuda = False
        if out in ("cupy", "dlpack") and not cuda:
            raise RuntimeError("out='cupy'/'dlpack' requires CUDA")
        eng = self._transport(cuda=cuda, precision=prec)
        xp = eng.xp
        cdtype = np.complex64 if prec == "float32" else np.complex128
        rdtype = np.float32 if prec == "float32" else np.float64

        # Parse energy.
        if isinstance(energy, np.ndarray) and energy.ndim == 0:
            energy = energy.item()
        if np.isscalar(energy):
            es = [float(energy)]
            energy_is_vec = False
        else:
            e_arr = np.asarray(energy, dtype=float)
            if e_arr.ndim != 1 or len(e_arr) == 0:
                raise ValueError("energy must be a scalar or nonempty 1D sequence")
            es = e_arr.tolist()
            energy_is_vec = True
        if params is None:
            points = [self.reference] * len(es)
            params_is_vec = False
        elif isinstance(params, Mapping):
            points = [dict(params)] * len(es)
            params_is_vec = False
        else:
            points = [dict(p) for p in params]
            if not points:
                raise ValueError("Provide at least one parameter mapping")
            params_is_vec = True
            if energy_is_vec:
                if len(es) != len(points):
                    raise ValueError("Expected one energy per parameter mapping")
            else:
                es = es * len(points)
        n_sites = self.n_sites
        n_orb = self.n_orbitals
        norb = self.norb
        offsets = self.offsets

        sel_sites = None
        if sites is not None:
            sel_sites = np.asarray(sites, dtype=np.intp)
            if (sel_sites.ndim != 1 or np.any(sel_sites < 0)
                    or np.any(sel_sites >= n_sites)):
                raise ValueError(f"sites must be a 1D array of indices in [0, {n_sites})")
            if len(np.unique(sel_sites)) != len(sel_sites):
                raise ValueError("sites must not contain duplicate indices")
        n_sel = n_sites if sel_sites is None else len(sel_sites)

        mat_term_np = None
        if matrix_term is not None:
            mat_term_np = np.asarray(matrix_term, dtype=np.complex128)
            if mat_term_np.ndim != 2 or mat_term_np.shape[0] != mat_term_np.shape[1]:
                raise ValueError("matrix_term must be a square 2D (norb, norb) matrix")
            if not np.isfinite(mat_term_np).all():
                raise ValueError("Nonfinite matrix_term")
            sel_norb = norb if sel_sites is None else norb[sel_sites]
            if len(sel_norb) and np.any(sel_norb != mat_term_np.shape[0]):
                raise ValueError(
                    f"matrix_term shape {mat_term_np.shape} does not match site orbital count")

        check_h = self.check if check_hermiticity is None else bool(check_hermiticity)
        deltas = None
        delta_map = None
        deltas_orig = None
        delta_mode = None
        norb_site = None
        deltas_herm = True
        if self.entries is not None:
            delta_mode, b_count = "entries", len(onsite_deltas)
            deltas_orig = onsite_deltas
            deltas = onsite_deltas.astype(cdtype, copy=False)
        elif onsite_deltas is not None:
            from .surface import _to_backend_array, _is_hermitian_batch
            deltas = _to_backend_array(onsite_deltas, xp)
            deltas_orig = deltas
            if deltas.ndim not in (2, 4):
                raise ValueError(
                    f"onsite_deltas must have shape (B, N_sites), (B, N_orbitals), "
                    f"or (B, N_sites, norb, norb); got {deltas.shape}")
            if deltas.dtype.kind not in "fiuc":
                raise ValueError(f"Unsupported onsite_deltas dtype: {deltas.dtype}")
            if deltas.shape[0] < 1:
                raise ValueError("onsite_deltas batch dimension B must be >= 1")
            b_count = int(deltas.shape[0])
            if deltas.ndim == 2:
                k_dim = int(deltas.shape[1])
                if sel_sites is not None:
                    if k_dim != n_sel:
                        raise ValueError(
                            f"Expected onsite_deltas.shape[1] == len(sites) ({n_sel}), got {k_dim}")
                    delta_mode = "scalar_site"
                elif k_dim == n_sites:
                    delta_mode = "scalar_site"
                elif k_dim == n_orb:
                    if mat_term_np is not None:
                        raise ValueError(
                            "matrix_term cannot be used with per-orbital onsite_deltas")
                    delta_mode = "diag_orb"
                else:
                    raise ValueError(
                        f"Expected onsite_deltas.shape[1] to be n_sites ({n_sites}) "
                        f"or n_orbitals ({n_orb}), got {k_dim}")
            else:
                if mat_term_np is not None:
                    raise ValueError(
                        "matrix_term cannot be used with matrix (B, N_sites, norb, norb) onsite_deltas")
                sel_norb = norb if sel_sites is None else norb[sel_sites]
                if not len(sel_norb) or np.any(sel_norb != sel_norb[0]):
                    raise ValueError(
                        "Matrix onsite_deltas requires uniform norb across selected sites")
                norb_site = int(sel_norb[0])
                if (deltas.shape[1] != n_sel
                        or deltas.shape[2:] != (norb_site, norb_site)):
                    raise ValueError(
                        f"Expected onsite_deltas shape ({b_count}, {n_sel}, {norb_site}, {norb_site}), "
                        f"got {deltas.shape}")
                delta_mode = "matrix_site"
            if check_finite and not bool(xp.isfinite(deltas).all()):
                raise ValueError("Nonfinite onsite_deltas")
            if deltas.dtype.kind == "c":
                if deltas.dtype != cdtype:
                    deltas = deltas.astype(cdtype, copy=False)
            elif deltas.dtype != rdtype:
                deltas = deltas.astype(rdtype, copy=False)
            herm_tol = 1e-5 if prec == "float32" else 1e-13
            if check_h:
                if delta_mode in ("scalar_site", "diag_orb"):
                    if mat_term_np is not None and not _is_hermitian_batch(mat_term_np, np):
                        raise ValueError("matrix_term is not Hermitian")
                    if deltas.dtype.kind == "c":
                        max_im = xp.max(xp.abs(deltas.imag))
                        max_v = xp.max(xp.abs(deltas))
                        if not bool(max_im <= herm_tol * max_v + 1e-300):
                            raise ValueError("onsite_deltas is not Hermitian")
                else:
                    if not _is_hermitian_batch(deltas, xp, tol=herm_tol):
                        raise ValueError("onsite_deltas is not Hermitian")
            else:
                deltas_herm = False
        else:
            b_count = 1

        if deltas is not None:
            delta_map = self._delta_map(xp, cdtype, delta_mode, sel_sites,
                                        mat_term_np, norb_site)

        n_points = len(points)
        coeff_np = self._coeffs_for_points(points, dtype=np.complex128)
        use_herm = bool(self.hermitian and deltas_herm)
        # Compute lead self-energies for all M points once.
        es_np = np.asarray(es, dtype=np.float64)
        sigma, index = eng.leads(points, es_np)
        if sigma.dtype != cdtype:
            sigma = sigma.astype(cdtype, copy=False)

        result = xp.empty((b_count, n_points, len(eng.sizes), len(eng.sizes)),
                          dtype=rdtype)
        health_all = np.zeros((b_count, n_points), dtype=np.float64)
        piv_all = np.ones((b_count, n_points), dtype=np.float32)
        score_all = np.zeros((b_count, n_points), dtype=np.float64)
        from .surface import transmissions as _trans
        if n_points == 1:
            # Broadcast scalar energy and coefficients across the B devices.
            e_full = np.full(b_count, float(es_np[0]), dtype=np.float64)
            c_full = np.broadcast_to(coeff_np[0], (b_count, self.n_basis)).copy()
            ends, health, piv_health = self.reduce_hamiltonians(
                e_full, deltas=deltas, coeffs=c_full, delta_map=delta_map,
                dtype=cdtype, xp=xp, hermitian=use_herm,
                chunk_bytes=chunk_bytes, return_health=True)
            health_all[:, 0] = _to_numpy(health)
            piv_all[:, 0] = _to_numpy(piv_health)
            score_all[:, 0] = np.asarray(_to_numpy(self._last_score),
                                         dtype=np.float64)
            # sigma has shape (#groups, m, m); when there is one group, the
            # generic transmissions path broadcasts it over the B devices.
            sig_use = _sigma_for_samples(
                xp, sigma, index, sample_ids=np.full(b_count, int(index[0])))
            vals = _trans(ends, sig_use, eng.sizes, xp)
            result[:, 0] = vals
        else:
            # Multiple energy/parameter points: reduce each point across all B
            # devices.  Each point keeps one batched (B, ...) dense call.
            for m in range(n_points):
                e_full = np.full(b_count, float(es_np[m]), dtype=np.float64)
                c_full = np.broadcast_to(coeff_np[m], (b_count, self.n_basis)).copy()
                ends, health, piv_health = self.reduce_hamiltonians(
                    e_full, deltas=deltas, coeffs=c_full, delta_map=delta_map,
                    dtype=cdtype, xp=xp, hermitian=use_herm,
                    chunk_bytes=chunk_bytes, return_health=True)
                health_all[:, m] = _to_numpy(health)
                piv_all[:, m] = _to_numpy(piv_health)
                score_all[:, m] = np.asarray(_to_numpy(self._last_score),
                                             dtype=np.float64)
                sig_m = _sigma_for_samples(
                    xp, sigma, index, sample_ids=np.full(b_count, int(index[m])))
                result[:, m] = _trans(ends, sig_m, eng.sizes, xp)
        reduce_s_main = self.stats.get("reduce_s", 0.0)
        finite_ok = np.asarray(_to_numpy(xp.isfinite(result).all(axis=(-2, -1))))
        piv_limit = _ILL_PIV_LIMIT_FP32 if prec == "float32" else _ILL_PIV_LIMIT_FP64
        bad = ((~finite_ok.astype(bool)) | (health_all > _ILL_GROWTH_LIMIT)
               | (piv_all < piv_limit))
        if prec == "float64" and cuda and routing.enabled() and use_herm:
            bad |= ~(piv_all >= routing.PIVOT_LIMIT) | ~(health_all <= routing.GROWTH_LIMIT)
            from .surface import _sector_unitarity_bad
            bad |= _to_numpy(_sector_unitarity_bad(result, xp, 1.e-9))
        if prec == "float32":
            bad |= ~np.isfinite(health_all) | ~np.isfinite(piv_all) | ~np.isfinite(score_all)
            bad |= (score_all > _FP32_SCORE_LIMIT)
            if use_herm:
                unit_err = _conservation_errors(_to_numpy(result))
                bad |= (unit_err > _FP32_UNITARITY_TOL)
        retry_stats = {}
        fallbacks = 0
        retries = 0
        if not routing.retry_enabled():
            routing.record_flags(bad)
            if not check_finite and not finite_ok.all():
                result[~xp.isfinite(result)] = np.nan
        elif np.any(bad) and self.system is not None:
            if prec == "float32":
                bad_b, bad_m = np.nonzero(bad)
                if len(bad_b):
                    # Rebuild FP64 scatter tables from the original inputs
                    # and run all pivot, growth and conservation checks.
                    for m in np.unique(bad_m):
                        ids = xp.asarray(bad_b[bad_m == m])
                        sub = None if deltas_orig is None else deltas_orig[ids]
                        values = self.batch_devices(
                            float(es_np[m]), params=points[m], onsite_deltas=sub,
                            sites=sel_sites, matrix_term=mat_term_np,
                            check_hermiticity=check_hermiticity,
                            check_finite=check_finite, precision="float64",
                            out="numpy" if xp is np else "cupy",
                            chunk_bytes=chunk_bytes)
                        result[ids, m] = xp.asarray(values, dtype=rdtype)
                        fallbacks += self.stats.get("fallbacks", 0)
                    retries = int(len(bad_b))
            elif prec == "float64" and cuda and routing.enabled() and use_herm:
                from .tree_retry import repeat
                for m in np.flatnonzero(bad.any(axis=0)):
                    ids = xp.asarray(np.flatnonzero(bad[:, m]))
                    sig = sigma[int(index[m])][None]
                    result[ids, m] = repeat(
                        self, es_np[m:m+1], [points[m]], sig, eng.sizes,
                        chunk_bytes, retry_stats,
                        shifts=None if deltas is None else deltas[ids],
                        mode=delta_mode, sites=sel_sites, term=mat_term_np,
                        norb_site=norb_site)
                    fallbacks += len(ids)
            else:
                ref_cache = {}
                for b, m in zip(*np.nonzero(bad)):
                    b = int(b); m = int(m)
                    key = (b, m)
                    if key not in ref_cache:
                        drow = None
                        if deltas is not None:
                            drow = np.asarray(_to_numpy(deltas[b]))
                        ref_cache[key] = self._perturbed_stock_system(
                            drow, delta_mode, sel_sites, mat_term_np, norb_site,
                            points[m])
                    ref = ref_cache[key]
                    sm = kwant.smatrix(ref, float(es_np[m]), params=points[m],
                                       check_hermiticity=check_h)
                    vals = np.asarray(transmissions_from_smatrix(sm))
                    result[b, m] = xp.asarray(vals, dtype=rdtype)
                    fallbacks += 1
            finite_ok = np.asarray(_to_numpy(xp.isfinite(result).all(axis=(-2, -1))))
        if not routing.retry_enabled() and not np.all(finite_ok):
            routing.record_flags(~finite_ok)
            result[~finite_ok] = np.nan
        elif check_finite and not bool(np.all(finite_ok)):
            raise ArithmeticError("Nonfinite quadtree batch_devices transmission")
        st = dict(eng.stats)
        st.update(
            method="quadtree", reduction="quadtree",
            backend="cuda" if cuda else "cpu", precision=prec,
            devices=b_count, points=b_count * n_points,
            param_points=n_points, leaf_max=self.leaf_max, depth=self.max_depth,
            contacts=self.n_contacts, delta_mode=delta_mode,
            hermitian_shortcut=use_herm, batched_solver="dense_batched",
            build_s=self.build_s, fallbacks=fallbacks,
            fp32_fp64_retries=int(retries),
            reduce_s=reduce_s_main, **retry_stats,
        )
        self.stats = st
        if out == "numpy":
            result = result.get() if xp is not np else result
            result = np.asarray(result)
            if not (energy_is_vec or params_is_vec):
                return result[:, 0]
            return result
        if not (energy_is_vec or params_is_vec):
            return result[:, 0]
        return result


class _LeadEngine:
    """Lead self-energy evaluation using the shared compact surface cache."""

    def __init__(self, plan, tb, xp, precision):
        self.plan = plan
        self.tb = tb
        self.xp = xp
        self.precision = precision
        self.cdtype = np.complex64 if precision == "float32" else np.complex128
        self.sizes = list(tb.sizes)
        self.stats = {}

    def leads(self, points, es):
        es_np = np.asarray(es, dtype=np.float64)
        if len(points) != len(es_np):
            raise ValueError("Expected one energy per parameter point")
        sigma, index = self.tb._begin_leads(points, es_np)
        self.stats = dict(self.tb.stats)
        self.stats.setdefault("reused_lead_groups", 0)
        return sigma, index


def quadtree_plan(system, reference=None, *, leaf_max=48, check_hermiticity=True,
                  affine=None, hermitian=None):
    """Convenience constructor for :meth:`QuadTreePlan.from_system`."""
    return QuadTreePlan.from_system(
        system, reference, leaf_max=leaf_max, check_hermiticity=check_hermiticity,
        affine=affine, hermitian=hermitian)


def quadtree_transmissions(system, energies, params=None, *, leaf_max=48,
                           precision="float64", reference=None, affine=None,
                           check_hermiticity=True, out="numpy", chunk_bytes=None,
                           plan=None):
    """One-call energy sweep through :class:`QuadTreePlan`."""
    if plan is None:
        plan = QuadTreePlan.from_system(
            system, reference, leaf_max=leaf_max,
            check_hermiticity=check_hermiticity, affine=affine)
    return plan.transmissions(energies, params=params, precision=precision,
                              out=out, chunk_bytes=chunk_bytes)


def quadtree_batch_devices(system, energy=0.0, *, params=None, onsite_deltas=None,
                           sites=None, matrix_term=None, out="numpy",
                           precision="float64", reference=None, leaf_max=48,
                           affine=None, check_hermiticity=True,
                           check_finite=True, chunk_bytes=None, plan=None):
    """One-call batch-device transport through :class:`QuadTreePlan`."""
    if plan is None:
        plan = QuadTreePlan.from_system(
            system, reference, leaf_max=leaf_max,
            check_hermiticity=check_hermiticity, affine=affine)
    return plan.batch_devices(
        energy, params=params, onsite_deltas=onsite_deltas, sites=sites,
        matrix_term=matrix_term, out=out, precision=precision,
        check_hermiticity=check_hermiticity, check_finite=check_finite,
        chunk_bytes=chunk_bytes)


def perturbed_system(system, norb, delta_row, delta_mode, sel_sites, mat_term_np, point):
    """Build one failed device for an independent stock Kwant solve."""
    if delta_row is None:
        return system
    if delta_mode == "entries":
        from .device_params import _frozen
        shifts = system._entry_map.copy().astype(complex)
        shifts.data = delta_row[system._entry_map.data - 1]
        return _frozen(system, system.hamiltonian_submatrix(sparse=True) + shifts, norb)
    builder = kwant.Builder()
    sites_all = system.sites
    offsets = np.r_[0, np.cumsum(norb)]
    sel_arr = (np.arange(len(norb), dtype=np.intp)
               if sel_sites is None else np.asarray(sel_sites, dtype=np.intp))
    sel_pos = {int(s): k for k, s in enumerate(sel_arr)}
    for i, site in enumerate(sites_all):
        h_ii = system.hamiltonian(i, i, params=point)
        if delta_mode == "diag_orb":
            block = np.diag(delta_row[offsets[i]:offsets[i + 1]])
            if np.ndim(h_ii) == 0:
                h_ii = h_ii + block[0, 0]
            else:
                h_ii = h_ii + block
        else:
            k = sel_pos.get(i)
            if k is not None:
                if delta_mode == "scalar_site":
                    val = delta_row[k]
                    n = int(norb[i])
                    if n == 1 and np.ndim(h_ii) == 0:
                        term = (1.0 if mat_term_np is None
                                else complex(mat_term_np[0, 0]))
                        h_ii = h_ii + val * term
                    else:
                        term = (np.eye(n, dtype=np.complex128)
                                if mat_term_np is None else mat_term_np)
                        h_ii = (h_ii + val * term)
                elif delta_mode == "matrix_site":
                    block = delta_row[k]
                    if np.ndim(h_ii) == 0:
                        h_ii = h_ii + (block.item() if np.ndim(block) == 2
                                       else block)
                    else:
                        h_ii = h_ii + block
        builder[site] = h_ii
    for i, j in system.graph:
        if i < j:
            builder[sites_all[i], sites_all[j]] = system.hamiltonian(
                i, j, params=point)
    ref = builder.finalized()
    rmap = {s: idx for idx, s in enumerate(ref.sites)}
    ref.leads = list(system.leads)
    ref.lead_interfaces = [
        np.array([rmap[sites_all[i]] for i in iface], dtype=int)
        for iface in system.lead_interfaces
    ]
    ref.lead_paddings = [
        np.array([rmap[sites_all[i]] for i in pad], dtype=int)
        for pad in system.lead_paddings
    ]
    return ref
