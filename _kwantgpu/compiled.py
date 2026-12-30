"""Compile affine Kwant devices into exact Schur reductions for sweeps."""
from collections import defaultdict, OrderedDict
from collections.abc import Mapping
from copy import copy
from functools import lru_cache
from math import isfinite
from time import perf_counter

import kwant
import numpy as np
from kwant.solvers.common import SMatrix
from scipy import sparse
from scipy.sparse.linalg import splu

from . import routing
from .wire_grid import _real
from .expressions import lead_key, real_input
from . import lead_blocks

BTRI_SHMEM_LIMIT = 48 * 1024  # static shared memory per block for the btri kernels

_stock = kwant.smatrix
_MODE_BUDGET = 128 * 2**20


class NoReduction(ValueError):
    """The graph has no supported compact representation."""


_SPARSE_MIN_COLS = 16
_SPARSE_MAX_K = 8


def _build_sparse_meta(source):
    """Precompute compact coefficient-index tables for a dense basis matrix."""
    source = np.asarray(source)
    if (source.ndim != 2 or source.shape[0] < _SPARSE_MIN_COLS
            or source.size == 0):
        return None
    active = np.flatnonzero(np.any(source != 0, axis=0))
    n_active = int(active.size)
    if n_active == 0:
        return None
    sub = source[:, active]
    sub_mask = sub != 0
    counts_a = sub_mask.sum(axis=0)
    kmax = int(counts_a.max())
    if kmax <= 0 or kmax > _SPARSE_MAX_K:
        return None
    if n_active * kmax * 2 >= source.shape[0] * source.shape[1]:
        return None
    nz_pos, nz_row = np.nonzero(sub_mask.T)
    counts_a = counts_a.astype(np.int64, copy=False)
    offsets = np.cumsum(np.r_[np.int64(0), counts_a[:-1]])
    slot = np.arange(nz_pos.size, dtype=np.int64) - np.repeat(offsets, counts_a)
    idx = np.zeros((kmax, n_active), dtype=np.int32)
    vals = np.zeros((kmax, n_active), dtype=np.complex128)
    idx[slot, nz_pos] = nz_row.astype(np.int32)
    vals[slot, nz_pos] = sub[nz_row, nz_pos]
    return (active.astype(np.int64), idx, vals, kmax, int(source.shape[1]))


def _changed_sites(system):
    """Conservative support from finalized Builder metadata, without probes."""
    if type(system) is not kwant.builder.FiniteSystem or any(
            name in vars(system) for name in ("hamiltonian", "hamiltonian_submatrix")):
        raise NoReduction("Custom Hamiltonian")
    sites = {i for i, (_, names) in enumerate(system.onsites) if names}
    for i, (_, names) in enumerate(system.hoppings):
        if names:
            sites.update((system.graph.tail(i), system.graph.head(i)))
    return np.array(sorted(sites), dtype=np.intp)


def _errors(xp):
    if xp is np:
        return np.errstate(invalid="ignore", divide="ignore")
    from cupyx import errstate
    return errstate(linalg="raise")


def _maximum(a):
    return np.max(np.abs(a.data), initial=0.)


def _device(system, params, check):
    h, norb, _ = system.hamiltonian_submatrix(params=params, sparse=True, return_norb=True)
    h = h.astype(np.complex128, copy=False).tocsr()
    if not np.isfinite(h.data).all():
        raise ValueError("Nonfinite device Hamiltonian")
    if check and _maximum(h - h.getH()) > 1e-13 * _maximum(h) + 1e-300:
        raise ValueError("System Hamiltonian is not Hermitian")
    return h, norb


def _probes(system, reference, names, check):
    """The caller guarantees affinity. A mixed probe catches common mistakes."""
    h, norb = _device(system, reference, check)
    slopes = []
    mixed = dict(reference)
    predicted = h.copy()
    for i, name in enumerate(names):
        p = dict(reference)
        p[name] += 1.
        if p[name] == reference[name]:
            raise ValueError(f"Cannot resolve unit shift of {name}")
        shifted, counts = _device(system, p, check)
        if not np.array_equal(counts, norb):
            raise ValueError("Orbital counts must be fixed")
        slope = (shifted - h) / (p[name] - reference[name])
        slope.eliminate_zeros()
        slopes.append(slope)
        mixed[name] += (-1)**i * (.213 + .107 / (i + 1))
        predicted += (mixed[name] - reference[name]) * slope
    if names:
        observed, counts = _device(system, mixed, check)
        if not np.array_equal(counts, norb) or _maximum(observed - predicted) > (
                1e-12 * max(1., _maximum(observed))):
            raise ValueError("Device failed the affine Hamiltonian check")
    return h, slopes, np.r_[0, np.cumsum(norb)]


def _interfaces(system, offsets):
    return [np.concatenate([np.arange(offsets[i], offsets[i+1]) for i in iface])
            for iface in system.lead_interfaces]


def _contacts(system, energy, point, interfaces, size, sectors):
    """Eliminate Kwant's auxiliary mode amplitudes separately for each lead.

    The matrices follow SparseSolver._make_linear_sys, including the incoming
    phase conventions and the rectangular sqrt_hop of a rank-deficient lead.
    """
    modes = [lead_blocks.modes(lead, blocks, energy, point)
             for lead, blocks in zip(system.leads, sectors)]
    return _mode_contacts(modes, interfaces, size)


def _mode_contacts(modes, interfaces, size):
    counts = [stab.nmodes for _, stab in modes]
    m = sum(counts)
    correction = np.zeros((size, size), complex)
    rhs = np.zeros((size, m), complex)
    projection = np.zeros((m, size), complex)
    offset = np.zeros((m, m), complex)
    start = 0
    for (_, stab), idx, n in zip(modes, interfaces, counts):
        cols = slice(start, start+n)
        start += n
        u, v, hop = stab.vecs, stab.vecslmbdainv, stab.sqrt_hop
        if not len(u):
            continue
        c = hop @ u[:, n:]
        # Solve E [U V] = [G D] in the notation of ContactReduction.
        uv = np.linalg.solve(-v[:, n:], np.hstack((v[:, :n], hop.conj().T)))
        a, b = uv[:, :n], uv[:, n:]
        correction[np.ix_(idx, idx)] += c @ b
        rhs[idx, cols] = -hop @ u[:, :n] - c @ a
        projection[cols, idx] = b[:n]
        offset[cols, cols] = a[:n]
    return [x[0] for x in modes], correction, rhs, projection, offset


def _with_data(template, data):
    """Reuse Kwant 1.5's mode layout, preserving per-result mutable offsets."""
    result = copy(template)
    result.data = data
    result.lead_info = list(template.lead_info)
    result.in_leads = list(template.in_leads)
    result.out_leads = list(template.out_leads)
    result.leads_block_sizes = [copy(s) for s in template.leads_block_sizes]
    for name in ("sizes", "in_offsets", "out_offsets", "_in_block_offsets", "_out_block_offsets"):
        array = getattr(template, name).copy()
        if array.dtype == object and array.ndim == 1:
            for i, item in enumerate(array):
                array[i] = copy(item)
        setattr(result, name, array)
    return result


def _contact_bytes(value):
    """Count both the contact arrays and the accompanying mode data."""
    info, *matrices = value
    return (sum(a.nbytes for a in matrices) +
            sum(a.nbytes for lead in info for a in
                (lead.wave_functions, lead.velocities, lead.momenta)))


def _tag_slices(system, offsets, matrices):
    """Recover thin slices when shortest paths detour around holes.

    A lattice tag is only a candidate ordering. Verify that both interfaces
    are terminal and that every edge of every coefficient is within reach.
    """
    try:
        tags = np.asarray([site.tag for site in system.sites])
    except (TypeError, ValueError):
        return
    if tags.ndim != 2 or tags.dtype.kind not in "iu":
        return
    left, right = system.lead_interfaces
    for axis in tags.T:
        values, index = np.unique(axis, return_inverse=True)
        last = len(values) - 1
        if last < 1:
            continue
        if index[left[0]] > index[right[0]]:
            index = last - index
        if np.any(index[left] != 0) or np.any(index[right] != last):
            continue
        level = np.repeat(index, np.diff(offsets))
        for matrix in matrices:
            coo = matrix.tocoo()
            if np.any(abs(level[coo.row]-level[coo.col]) > 1):
                break
        else:
            yield last, level


def _chain_layout(system, offsets, matrices, contacts):
    """Try graph distance first, then check lattice coordinates for long detours."""
    if len(contacts) != 2:
        return None
    graph = system.graph
    depth = np.full(graph.num_nodes, -1, dtype=np.intp)
    queue = list(system.lead_interfaces[0])
    depth[queue] = 0
    for i in queue:
        for j in graph.out_neighbors(i):
            if depth[j] == -1:
                depth[j] = depth[i] + 1
                queue.append(j)
    terminal_depth = depth[system.lead_interfaces[1]].min()

    def candidates():
        if terminal_depth >= 1 and np.all(depth >= 0):
            # Merge any overhang with the last slice so all right contacts survive.
            yield terminal_depth, np.repeat(np.minimum(depth, terminal_depth), np.diff(offsets))
        yield from _tag_slices(system, offsets, matrices)

    best = None
    for distance, level in candidates():
        counts = np.bincount(level)
        w = int(counts.max())
        if w <= 160 and 64*distance*w*w*(len(matrices)+1) <= 1024 * 2**20:
            if best is None or w < best[0]:
                best = w, distance, level, counts
            # Wider graph-distance layers can include an entire overhang.
            # Check tag order before accepting the larger dense solve.
            if w <= 64:
                break
    if best is None:
        return None
    w, last, level, counts = best
    slot = np.empty_like(level)
    slot[np.argsort(level, kind="stable")] = np.arange(len(level)) - np.repeat(
        np.cumsum(counts) - counts, counts)
    return w, last, level, counts, slot


def _chain_blocks(system, offsets, matrices, contacts, *, return_map=False):
    layout = _chain_layout(system, offsets, matrices, contacts)
    if layout is None:
        return None
    w, last, level, counts, slot = layout
    # Each edge owns the left diagonal. The last edge owns both diagonals.
    basis = np.zeros((len(matrices)+1, last, 4, w, w), complex)
    for out, matrix in zip(basis, matrices):
        coo = matrix.tocoo()
        a, b = level[coo.row], level[coo.col]
        if np.any(abs(a-b) > 1):
            raise ValueError("Hamiltonian has off-graph couplings")
        edge = np.minimum(np.minimum(a, b), last-1)
        block = (a-edge)*2 + (b-edge)
        out[edge, block, slot[coo.row], slot[coo.col]] = coo.data
    # Padded orbitals are decoupled with unit pivots at every energy.
    i = np.arange(w)
    for s, count in enumerate(counts):
        e, d = (s, 0) if s != last else (last-1, 3)
        basis[-1, e, d, i[:count], i[:count]] = -1
        basis[0, e, d, i[count:], i[count:]] = 1
    if return_map:
        return basis, [slot[contacts[0]], slot[contacts[1]] + w], level, slot
    return basis, [slot[contacts[0]], slot[contacts[1]] + w]


def _btri_bs_for_candidate(matrices, level, slot, w, last):
    """Return smallest block size bs in (1, 2, 3, 4) dividing w with strict btri slices and block-diag bonds."""
    if w <= 4 or last < 2:
        return 0
    for bs in (1, 2, 3, 4):
        if w % bs:
            continue
        nb = w // bs
        if 3 * nb * bs * bs * 16 > BTRI_SHMEM_LIMIT:
            continue
        packed_bytes = (len(matrices) + 1) * ((last + 1) * (3 * nb - 2) + last * 2 * nb) * bs * bs * 16
        if packed_bytes > 256 * 2**20:
            continue
        ok = True
        for matrix in matrices:
            coo = matrix.tocoo(copy=False)
            a, b = level[coo.row], level[coo.col]
            br, bc = slot[coo.row] // bs, slot[coo.col] // bs
            same = a == b
            if np.any(np.abs(br[same] - bc[same]) > 1) or np.any(br[~same] != bc[~same]):
                ok = False
                break
        if ok:
            return bs
    return 0


def _btri_is_hermitian(sl_diag, sl_up, sl_lo, b_fwd, b_rev):
    """Return True if every coefficient in a packed btri basis is Hermitian."""
    for d, u, lo, f, r in zip(sl_diag, sl_up, sl_lo, b_fwd, b_rev):
        if np.max(abs(d - d.swapaxes(-1, -2).conj()), initial=0.) > 1e-13 * max(1., np.max(abs(d), initial=0.)):
            return False
        if u.size and np.max(abs(u - lo.swapaxes(-1, -2).conj()), initial=0.) > 1e-13 * max(1., np.max(abs(u), initial=0.)):
            return False
        if f.size and np.max(abs(f - r.swapaxes(-1, -2).conj()), initial=0.) > 1e-13 * max(1., np.max(abs(f), initial=0.)):
            return False
    return True


def _pack_btri_segment(sl_diag, sl_up, sl_lo, b_fwd, b_rev, e_start, e_stop, include_end_diag):
    """Pack edges [e_start, e_stop) into block_tridiag_join's exact 2D layout."""
    count = sl_diag.shape[0]
    sd = sl_diag[:, e_start:e_stop + 1]
    su = sl_up[:, e_start:e_stop + 1]
    sl_ = sl_lo[:, e_start:e_stop + 1]
    if not include_end_diag:
        sd = sd.copy()
        su = su.copy()
        sl_ = sl_.copy()
        sd[:, -1] = 0
        su[:, -1] = 0
        sl_[:, -1] = 0
    bf = b_fwd[:, e_start:e_stop]
    br = b_rev[:, e_start:e_stop]
    return np.concatenate((
        sd.reshape(count, -1),
        su.reshape(count, -1),
        sl_.reshape(count, -1),
        bf.reshape(count, -1),
        br.reshape(count, -1),
    ), axis=1)


def _pack_btri_mid(sl_diag, sl_up, sl_lo, b_fwd, b_rev, s_min, s_max):
    """Pack middle side-probe edges [s_min, s_max), or return None if empty."""
    if s_min == s_max:
        return None
    count = sl_diag.shape[0]
    return np.concatenate((
        sl_diag[:, s_min:s_max].reshape(count, -1),
        sl_up[:, s_min:s_max].reshape(count, -1),
        sl_lo[:, s_min:s_max].reshape(count, -1),
        b_fwd[:, s_min:s_max].reshape(count, -1),
        b_rev[:, s_min:s_max].reshape(count, -1),
    ), axis=1)


def _unpack_btri_edges(formed, n_edges, w, bs, xp):
    """Unpack btri-packed (batch, stride) into dense (batch, n_edges, 4, w, w)."""
    b = formed.shape[0]
    nb = w // bs
    b2 = bs * bs
    slices = n_edges + 1
    p0 = 0
    p1 = p0 + slices * nb * b2
    p2 = p1 + slices * (nb - 1) * b2
    p3 = p2 + slices * (nb - 1) * b2
    p4 = p3 + n_edges * nb * b2
    p5 = p4 + n_edges * nb * b2
    sl_d = formed[:, p0:p1].reshape(b, slices, nb, bs, bs)
    sl_u = formed[:, p1:p2].reshape(b, slices, nb - 1, bs, bs)
    sl_l = formed[:, p2:p3].reshape(b, slices, nb - 1, bs, bs)
    b_f = formed[:, p3:p4].reshape(b, n_edges, nb, bs, bs)
    b_r = formed[:, p4:p5].reshape(b, n_edges, nb, bs, bs)
    edges = xp.zeros((b, n_edges, 4, nb, nb, bs, bs), dtype=formed.dtype)
    idx = np.arange(nb)
    edges[:, :, 0, idx, idx] = sl_d[:, :-1]
    edges[:, -1, 3, idx, idx] = sl_d[:, -1]
    if nb > 1:
        iu, il = idx[:-1], idx[1:]
        edges[:, :, 0, iu, il] = sl_u[:, :-1]
        edges[:, :, 0, il, iu] = sl_l[:, :-1]
        edges[:, -1, 3, iu, il] = sl_u[:, -1]
        edges[:, -1, 3, il, iu] = sl_l[:, -1]
    edges[:, :, 1, idx, idx] = b_f
    edges[:, :, 2, idx, idx] = b_r
    return xp.ascontiguousarray(edges.transpose(0, 1, 2, 3, 5, 4, 6).reshape(b, n_edges, 4, w, w))


def _unpack_btri_mid(formed_mid, m_edges, w, bs, xp):
    """Unpack mid segment (batch, stride) into (mid_d, mid_u, mid_l) of shape (batch, m_edges, w, w)."""
    b = formed_mid.shape[0]
    nb = w // bs
    b2 = bs * bs
    p0 = 0
    p1 = p0 + m_edges * nb * b2
    p2 = p1 + m_edges * (nb - 1) * b2
    p3 = p2 + m_edges * (nb - 1) * b2
    p4 = p3 + m_edges * nb * b2
    p5 = p4 + m_edges * nb * b2
    sl_d = formed_mid[:, p0:p1].reshape(b, m_edges, nb, bs, bs)
    sl_u = formed_mid[:, p1:p2].reshape(b, m_edges, nb - 1, bs, bs)
    sl_l = formed_mid[:, p2:p3].reshape(b, m_edges, nb - 1, bs, bs)
    b_f = formed_mid[:, p3:p4].reshape(b, m_edges, nb, bs, bs)
    b_r = formed_mid[:, p4:p5].reshape(b, m_edges, nb, bs, bs)
    idx = np.arange(nb)
    dt = formed_mid.dtype
    md = xp.zeros((b, m_edges, nb, nb, bs, bs), dtype=dt)
    mu = xp.zeros((b, m_edges, nb, nb, bs, bs), dtype=dt)
    ml = xp.zeros((b, m_edges, nb, nb, bs, bs), dtype=dt)
    md[:, :, idx, idx] = sl_d
    if nb > 1:
        iu, il = idx[:-1], idx[1:]
        md[:, :, iu, il] = sl_u
        md[:, :, il, iu] = sl_l
    mu[:, :, idx, idx] = b_f
    ml[:, :, idx, idx] = b_r
    mid_d = xp.ascontiguousarray(md.transpose(0, 1, 2, 4, 3, 5).reshape(b, m_edges, w, w))
    mid_u = xp.ascontiguousarray(mu.transpose(0, 1, 2, 4, 3, 5).reshape(b, m_edges, w, w))
    mid_l = xp.ascontiguousarray(ml.transpose(0, 1, 2, 4, 3, 5).reshape(b, m_edges, w, w))
    return mid_d, mid_u, mid_l


def _btri_level0(formed, n_edges, w, bs, xp, retry=None):
    """Run level-0 btri join on GPU, or unpack directly for CPU / single-edge / failed pivots."""
    if xp is np or n_edges < 2:
        return _unpack_btri_edges(formed, n_edges, w, bs, xp)
    from .block_cuda import block_tridiag_join
    edges, ok = block_tridiag_join(formed, n_edges, w, bs)
    if not bool(xp.all(ok == 1)):
        bad_s, bad_p = np.nonzero(xp.asnumpy(ok == 0))
        u_s, inv_s = np.unique(bad_s, return_inverse=True)
        dense_bad = _unpack_btri_edges(formed[xp.asarray(u_s)], n_edges, w, bs, xp)
        paired = (2 * bad_p + 1) < n_edges
        if np.any(paired):
            ps_loc = inv_s[paired]
            ps_p = bad_p[paired]
            e0 = 2 * ps_p
            dt = formed.dtype
            itemsize = int(np.dtype(dt).itemsize)
            out_pairs = xp.empty((len(ps_p), 4, w, w), dtype=dt)
            ch = max(1, (64 * 2**20) // max(1, 2 * 4 * w * w * itemsize))
            for j in range(0, len(ps_p), ch):
                js = slice(j, j + ch)
                s_idx = xp.asarray(ps_loc[js])
                e_idx = xp.asarray(e0[js])
                a_all = dense_bad[s_idx, e_idx]
                b_all = dense_bad[s_idx, e_idx + 1]
                pivot = a_all[:, 3] + b_all[:, 0]
                both = xp.concatenate((a_all[:, 2], b_all[:, 1]), axis=-1)
                if retry is None:
                    solved = xp.linalg.solve(pivot, both)
                else:
                    from .block_cuda import batched_solve
                    failed = xp.zeros(len(pivot), dtype=xp.int32)
                    solved = batched_solve(pivot, both, bad_flag=(failed, 1))
                    xp.maximum.at(retry, xp.asarray(bad_s[paired][js]), failed)
                x, y = solved[..., :w], solved[..., w:]
                out_pairs[js, 0] = a_all[:, 0] - a_all[:, 1] @ x
                out_pairs[js, 1] = -(a_all[:, 1] @ y)
                out_pairs[js, 2] = -(b_all[:, 2] @ x)
                out_pairs[js, 3] = b_all[:, 3] - b_all[:, 2] @ y
            edges[xp.asarray(bad_s[paired]), xp.asarray(ps_p)] = out_pairs
        if np.any(~paired):
            unp_s = bad_s[~paired]
            unp_loc = inv_s[~paired]
            unp_p = bad_p[~paired]
            edges[xp.asarray(unp_s), xp.asarray(unp_p)] = dense_bad[
                xp.asarray(unp_loc), xp.asarray(2 * unp_p)]
    return edges


def _multi_chain_blocks(system, offsets, matrices, contacts, *, return_map=False):
    """Find a lattice-tag slicing for a multi-terminal device with side contacts.

    Requires at least one lead strictly on slice 0 and another strictly on
    slice last; any remaining contact orbitals in interior slices 1..last-1
    are retained through an exact batched Schur complement sweep. Prefers
    direct sparse block-tridiagonal packing when available.
    """
    if len(contacts) <= 2:
        return None
    try:
        tags = np.asarray([site.tag for site in system.sites])
    except (TypeError, ValueError):
        return None
    if tags.ndim != 2 or tags.dtype.kind not in "iu":
        return None
    orb_counts = np.diff(offsets)
    all_contacts = np.unique(np.concatenate(contacts)) if contacts else np.empty(0, dtype=np.intp)
    best = None
    for axis in tags.T:
        values, index = np.unique(axis, return_inverse=True)
        last = len(values) - 1
        if last < 1:
            continue
        at_zero = any(len(iface) and np.all(index[iface] == 0)
                      for iface in system.lead_interfaces)
        at_last = any(len(iface) and np.all(index[iface] == last)
                      for iface in system.lead_interfaces)
        if not at_zero or not at_last:
            continue
        level = np.repeat(index, orb_counts)
        valid = True
        for matrix in matrices:
            coo = matrix.tocoo(copy=False)
            if np.any(abs(level[coo.row] - level[coo.col]) > 1):
                valid = False
                break
        if not valid:
            continue
        counts = np.bincount(level)
        w = int(counts.max())
        in_interior = (level[all_contacts] > 0) & (level[all_contacts] < last)
        interior_orbs = all_contacts[in_interior]
        c = len(interior_orbs)
        if w > 160 or c > 160 or 2 * w + c > 320:
            continue
        slot = np.empty_like(level)
        slot[np.argsort(level, kind="stable")] = np.arange(len(level)) - np.repeat(
            np.cumsum(counts) - counts, counts)
        btri_bs = _btri_bs_for_candidate(matrices, level, slot, w, last)
        if not btri_bs and 64 * last * w * w * (len(matrices) + 1) > 256 * 2**20:
            continue
        score = (w, 2 * w + c, 0 if btri_bs else 1)
        if best is None or score < best[0]:
            best = score, last, level, counts, slot, btri_bs, interior_orbs
    if best is None:
        return None
    (_, _, _), last, level, counts, slot, btri_bs, interior_orbs = best
    w = int(counts.max())
    if btri_bs:
        bs = btri_bs
        nb = w // bs
        count = len(matrices) + 1
        slices = last + 1
        sl_diag = np.zeros((count, slices, nb, bs, bs), complex)
        sl_up = np.zeros((count, slices, nb - 1, bs, bs), complex)
        sl_lo = np.zeros((count, slices, nb - 1, bs, bs), complex)
        b_fwd = np.zeros((count, last, nb, bs, bs), complex)
        b_rev = np.zeros((count, last, nb, bs, bs), complex)
        for m, matrix in enumerate(matrices):
            coo = matrix.tocoo(copy=True)
            coo.sum_duplicates()
            a, b = level[coo.row], level[coo.col]
            if np.any(abs(a - b) > 1):
                raise ValueError("Hamiltonian has off-graph couplings")
            sr, sc = slot[coo.row], slot[coo.col]
            br, bc = sr // bs, sc // bs
            ri, cj = sr % bs, sc % bs
            data = coo.data
            same = a == b
            if np.any(same):
                sa = a[same]
                sbr, sbc = br[same], bc[same]
                sri, scj = ri[same], cj[same]
                sd = data[same]
                m_d = sbr == sbc
                if np.any(m_d):
                    sl_diag[m, sa[m_d], sbr[m_d], sri[m_d], scj[m_d]] = sd[m_d]
                m_u = sbc == sbr + 1
                if np.any(m_u):
                    sl_up[m, sa[m_u], sbr[m_u], sri[m_u], scj[m_u]] = sd[m_u]
                m_l = sbr == sbc + 1
                if np.any(m_l):
                    sl_lo[m, sa[m_l], sbc[m_l], sri[m_l], scj[m_l]] = sd[m_l]
            diff = ~same
            if np.any(diff):
                da, db = a[diff], b[diff]
                e = np.minimum(da, db)
                dbr, dri, dcj = br[diff], ri[diff], cj[diff]
                dd = data[diff]
                m_f = da < db
                if np.any(m_f):
                    b_fwd[m, e[m_f], dbr[m_f], dri[m_f], dcj[m_f]] = dd[m_f]
                m_r = ~m_f
                if np.any(m_r):
                    b_rev[m, e[m_r], dbr[m_r], dri[m_r], dcj[m_r]] = dd[m_r]
        orbs = np.arange(w)
        ob, oi = orbs // bs, orbs % bs
        for s, count_s in enumerate(counts):
            if count_s:
                sl_diag[-1, s, ob[:count_s], oi[:count_s], oi[:count_s]] = -1
            if count_s < w:
                sl_diag[0, s, ob[count_s:], oi[count_s:], oi[count_s:]] = 1
        basis = None
        packed_btri = (bs, sl_diag, sl_up, sl_lo, b_fwd, b_rev)
    else:
        basis = np.zeros((len(matrices) + 1, last, 4, w, w), complex)
        for out, matrix in zip(basis, matrices):
            coo = matrix.tocoo(copy=True)
            coo.sum_duplicates()
            a, b = level[coo.row], level[coo.col]
            if np.any(abs(a - b) > 1):
                raise ValueError("Hamiltonian has off-graph couplings")
            edge = np.minimum(np.minimum(a, b), last - 1)
            block = (a - edge) * 2 + (b - edge)
            out[edge, block, slot[coo.row], slot[coo.col]] = coo.data
        i = np.arange(w)
        for s, count_s in enumerate(counts):
            e, d = (s, 0) if s != last else (last - 1, 3)
            basis[-1, e, d, i[:count_s], i[:count_s]] = -1
            basis[0, e, d, i[count_s:], i[count_s:]] = 1
        packed_btri = None

    c = len(interior_orbs)
    if c == 0:
        mapped_ifaces = [
            np.where(level[iface] == 0, slot[iface], slot[iface] + w)
            for iface in contacts
        ]
        if return_map:
            return basis, packed_btri, last, w, mapped_ifaces, None, level, slot
        return basis, packed_btri, last, w, mapped_ifaces, None

    # Order retained interior orbitals slice-by-slice, then by slot within each slice.
    order = np.lexsort((slot[interior_orbs], level[interior_orbs]))
    interior_orbs = interior_orbs[order]
    int_levels = level[interior_orbs]
    s_min = int(int_levels[0])
    s_max = int(int_levels[-1])
    keep_slots = []
    elim_slots = []
    for s in range(s_min, s_max + 1):
        keep_s = slot[interior_orbs[int_levels == s]]
        keep_mask = np.zeros(w, dtype=bool)
        keep_mask[keep_s] = True
        elim_s = np.flatnonzero(~keep_mask)
        keep_slots.append(keep_s)
        elim_slots.append(elim_s)
    side_info = (s_min, s_max, tuple(keep_slots), tuple(elim_slots))

    side_map = np.full(len(level), -1, dtype=np.intp)
    side_map[interior_orbs] = np.arange(c, dtype=np.intp)
    mapped_ifaces = []
    for iface in contacts:
        lv = level[iface]
        mapped_ifaces.append(
            np.where(lv == 0, slot[iface],
                     np.where(lv == last, slot[iface] + w,
                              side_map[iface] + 2 * w))
        )
    if return_map:
        return basis, packed_btri, last, w, mapped_ifaces, side_info, level, slot
    return basis, packed_btri, last, w, mapped_ifaces, side_info


@lru_cache(maxsize=512)
def _side_step_indices(keep_tuple, elim_tuple, off, use_cuda):
    keep_np = np.asarray(keep_tuple, dtype=np.intp)
    elim_np = np.asarray(elim_tuple, dtype=np.intp)
    idx_k_np = np.concatenate((np.arange(off, dtype=np.intp), off + keep_np))
    idx_e_np = off + elim_np
    if use_cuda:
        import cupy as cp
        return (cp.asarray(keep_np), cp.asarray(idx_k_np),
                cp.asarray(elim_np), cp.asarray(idx_e_np))
    return keep_np, idx_k_np, elim_np, idx_e_np


def _reduce_side_parts(left_edges, right_edges, mid_d, mid_u, mid_l, side_info, xp, *,
                       hermitian=False, uniform_checks=False, retry=None):
    """Exact batched Schur reduction retaining [slice 0, slice last, side_interior]."""
    s_min, s_max, keep_slots, elim_slots = side_info
    b = left_edges.shape[0]
    w = left_edges.shape[-1]
    use_cuda = (xp is not np)
    bad_flag = None
    if use_cuda:
        from .block_cuda import batched_solve, check_bad_flag
        if retry is None:
            bad_flag = xp.zeros((1,), dtype=np.int32)

    def reduce_segment(edges, mask):
        if uniform_checks:
            return _reduce_maybe_uniform(edges, xp, hermitian=hermitian,
                                         bad_flag=bad_flag, trusted=False, retry=mask)
        return _reduce(edges, xp, hermitian=hermitian, _bad_flag=bad_flag,
                       retry=mask, _intermediate=True)

    def solve(pivot, rhs):
        if not use_cuda:
            return _cpu_join_solve(pivot, rhs, retry)
        flag = bad_flag if retry is None else (retry, 1)
        return batched_solve(pivot, rhs, bad_flag=flag)

    if left_edges.shape[1] == right_edges.shape[1]:
        both = None if retry is None else xp.zeros(2*b, dtype=xp.int32)
        ends = reduce_segment(xp.concatenate((left_edges, right_edges), axis=0), both)
        if retry is not None:
            retry |= both[:b] | both[b:]
        left_end, right_end = ends[:b], ends[b:]
    else:
        left_end = reduce_segment(left_edges, retry)
        right_end = reduce_segment(right_edges, retry)
    dt = left_edges.dtype
    # Current retained layout: [slice 0 (w), pinned so far (p), slice s (w)]
    s_mat = xp.empty((b, 2 * w, 2 * w), dtype=dt)
    s_mat[:, :w, :w] = left_end[:, 0]
    s_mat[:, :w, w:] = left_end[:, 1]
    s_mat[:, w:, :w] = left_end[:, 2]
    s_mat[:, w:, w:] = left_end[:, 3]
    p = 0
    n_steps = s_max - s_min + 1
    idx_step = 0
    while idx_step < n_steps:
        keep_s = keep_slots[idx_step]
        elim_s = elim_slots[idx_step]
        is_last = (idx_step == n_steps - 1)
        nk = len(keep_s)
        ne = len(elim_s)
        off = w + p

        # Collapse any contiguous gap of >= 2 unpinned slices via log2 _reduce
        # instead of serial (w+p)x(w+p) Schur updates.
        if nk == 0 and not is_last:
            end_step = idx_step + 1
            while end_step < n_steps - 1 and len(keep_slots[end_step]) == 0:
                end_step += 1
            if end_step - idx_step >= 2:
                gap_len = end_step - idx_step
                gap_edges = xp.zeros((b, gap_len, 4, w, w), dtype=dt)
                gap_edges[:, :, 0] = mid_d[:, idx_step:end_step]
                gap_edges[:, :, 1] = mid_u[:, idx_step:end_step]
                gap_edges[:, :, 2] = mid_l[:, idx_step:end_step]
                gap_end = reduce_segment(gap_edges, retry)
                s_mat[:, off:off + w, off:off + w] += gap_end[:, 0]
                n_dim = off + w
                s_next = xp.zeros((b, n_dim, n_dim), dtype=dt)
                s_next[:, :off, :off] = s_mat[:, :off, :off]
                s_next[:, off:, off:] = gap_end[:, 3]
                rhs = xp.empty((b, w, n_dim), dtype=dt)
                rhs[:, :, :off] = s_mat[:, off:, :off]
                rhs[:, :, off:] = gap_end[:, 1]
                sol = solve(s_mat[:, off:, off:], rhs)
                lhs = xp.empty((b, n_dim, w), dtype=dt)
                lhs[:, :off, :] = s_mat[:, :off, off:]
                lhs[:, off:, :] = gap_end[:, 2]
                s_next -= lhs @ sol
                s_mat = s_next
                idx_step = end_step
                continue

        if is_last:
            # right_end[:, 0] already includes slice s_max's own diagonal.
            s_mat[:, off:off + w, off:off + w] += right_end[:, 0]
            u_s = right_end[:, 1]
            l_s = right_end[:, 2]
            d_next = right_end[:, 3]
        else:
            s_mat[:, off:off + w, off:off + w] += mid_d[:, idx_step]
            u_s = mid_u[:, idx_step]
            l_s = mid_l[:, idx_step]
            d_next = None

        k_dim = off + nk
        n_dim = k_dim + w
        # Next layout: [slice 0 (w), pinned (p), keep_s (nk), next slice (w)].
        s_next = xp.zeros((b, n_dim, n_dim), dtype=dt)
        is_lead = nk > 0 and keep_s[0] == 0 and keep_s[-1] == nk - 1
        is_trail = nk > 0 and keep_s[0] == ne and keep_s[-1] == w - 1
        if nk == 0:
            s_next[:, :off, :off] = s_mat[:, :off, :off]
            if ne:
                s_ee = s_mat[:, off:, off:]
                s_ek = s_mat[:, off:, :off]
                s_ke = s_mat[:, :off, off:]
                u_en = u_s
                l_ne = l_s
        elif is_lead:
            s_next[:, :k_dim, :k_dim] = s_mat[:, :k_dim, :k_dim]
            s_next[:, off:k_dim, k_dim:] = u_s[:, :nk, :]
            s_next[:, k_dim:, off:k_dim] = l_s[:, :, :nk]
            if ne:
                s_ee = s_mat[:, k_dim:, k_dim:]
                s_ek = s_mat[:, k_dim:, :k_dim]
                s_ke = s_mat[:, :k_dim, k_dim:]
                u_en = u_s[:, nk:, :]
                l_ne = l_s[:, :, nk:]
        elif is_trail:
            split = off + ne
            s_next[:, :off, :off] = s_mat[:, :off, :off]
            s_next[:, :off, off:k_dim] = s_mat[:, :off, split:]
            s_next[:, off:k_dim, :off] = s_mat[:, split:, :off]
            s_next[:, off:k_dim, off:k_dim] = s_mat[:, split:, split:]
            s_next[:, off:k_dim, k_dim:] = u_s[:, ne:, :]
            s_next[:, k_dim:, off:k_dim] = l_s[:, :, ne:]
            if ne:
                s_ee = s_mat[:, off:split, off:split]
                s_ek = xp.empty((b, ne, k_dim), dtype=dt)
                s_ek[:, :, :off] = s_mat[:, off:split, :off]
                s_ek[:, :, off:] = s_mat[:, off:split, split:]
                s_ke = xp.empty((b, k_dim, ne), dtype=dt)
                s_ke[:, :off, :] = s_mat[:, :off, off:split]
                s_ke[:, off:, :] = s_mat[:, split:, off:split]
                u_en = u_s[:, :ne, :]
                l_ne = l_s[:, :, :ne]
        elif ne and elim_s[-1] - elim_s[0] == ne - 1:
            # Contiguous interior elimination (e.g. top+bottom Hall probes
            # keeping [0..e0-1] and [e1..w-1]): pure contiguous slice ops, no
            # 2D fancy-indexing gather kernels.
            e0 = int(elim_s[0])
            e1 = e0 + ne
            k0 = off + e0
            t0 = off + e1
            s_next[:, :k0, :k0] = s_mat[:, :k0, :k0]
            s_next[:, :k0, k0:k_dim] = s_mat[:, :k0, t0:]
            s_next[:, k0:k_dim, :k0] = s_mat[:, t0:, :k0]
            s_next[:, k0:k_dim, k0:k_dim] = s_mat[:, t0:, t0:]
            s_next[:, off:k0, k_dim:] = u_s[:, :e0, :]
            s_next[:, k0:k_dim, k_dim:] = u_s[:, e1:, :]
            s_next[:, k_dim:, off:k0] = l_s[:, :, :e0]
            s_next[:, k_dim:, k0:k_dim] = l_s[:, :, e1:]
            s_ee = s_mat[:, k0:t0, k0:t0]
            s_ek = xp.empty((b, ne, k_dim), dtype=dt)
            s_ek[:, :, :k0] = s_mat[:, k0:t0, :k0]
            s_ek[:, :, k0:] = s_mat[:, k0:t0, t0:]
            s_ke = xp.empty((b, k_dim, ne), dtype=dt)
            s_ke[:, :k0, :] = s_mat[:, :k0, k0:t0]
            s_ke[:, k0:, :] = s_mat[:, t0:, k0:t0]
            u_en = u_s[:, e0:e1, :]
            l_ne = l_s[:, :, e0:e1]
        else:
            keep_g, idx_k_g, elim_g, idx_e_g = _side_step_indices(
                tuple(int(x) for x in keep_s),
                tuple(int(x) for x in elim_s),
                off,
                use_cuda,
            )
            s_next[:, :k_dim, :k_dim] = s_mat[:, idx_k_g[:, None], idx_k_g]
            s_next[:, off:k_dim, k_dim:] = u_s[:, keep_g, :]
            s_next[:, k_dim:, off:k_dim] = l_s[:, :, keep_g]
            if ne:
                s_ee = s_mat[:, idx_e_g[:, None], idx_e_g]
                s_ek = s_mat[:, idx_e_g[:, None], idx_k_g]
                s_ke = s_mat[:, idx_k_g[:, None], idx_e_g]
                u_en = u_s[:, elim_g, :]
                l_ne = l_s[:, :, elim_g]
        if d_next is not None:
            s_next[:, k_dim:, k_dim:] = d_next

        if ne:
            rhs = xp.empty((b, ne, n_dim), dtype=dt)
            rhs[:, :, :k_dim] = s_ek
            rhs[:, :, k_dim:] = u_en
            sol = solve(s_ee, rhs)
            lhs = xp.empty((b, n_dim, ne), dtype=dt)
            lhs[:, :k_dim, :] = s_ke
            lhs[:, k_dim:, :] = l_ne
            s_next -= lhs @ sol

        s_mat = s_next
        p += nk
        idx_step += 1

    if bad_flag is not None:
        check_bad_flag(bad_flag)
    if retry is not None and routing.retry_enabled():
        # A rejected side join may leave a singular retained block.
        dummy = -1j * xp.eye(s_mat.shape[-1], dtype=dt)
        s_mat = xp.where(retry[:, None, None] != 0, dummy, s_mat)

    # Reorder [slice 0 (w), side_interior (p), slice last (w)]
    # to      [slice 0 (w), slice last (w), side_interior (p)].
    if p:
        out = xp.empty_like(s_mat)
        w2 = 2 * w
        wp = w + p
        out[:, :w, :w] = s_mat[:, :w, :w]
        out[:, :w, w:w2] = s_mat[:, :w, wp:]
        out[:, :w, w2:] = s_mat[:, :w, w:wp]
        out[:, w:w2, :w] = s_mat[:, wp:, :w]
        out[:, w:w2, w:w2] = s_mat[:, wp:, wp:]
        out[:, w:w2, w2:] = s_mat[:, wp:, w:wp]
        out[:, w2:, :w] = s_mat[:, w:wp, :w]
        out[:, w2:, w:w2] = s_mat[:, w:wp, wp:]
        out[:, w2:, w2:] = s_mat[:, w:wp, w:wp]
        return out
    return s_mat


def _compose_edges(a, b, xp, *, hermitian, bad_flag, retry=None):
    return _reduce(xp.stack((a, b), axis=1), xp,
                   hermitian=hermitian, _bad_flag=bad_flag, retry=retry,
                   _intermediate=True)


def _reduce_uniform_chain(edges, xp, *, hermitian=False, bad_flag=None, retry=None):
    """Reduce a chain whose interior edges are identical via binary powering."""
    n = edges.shape[1]
    if n <= 1:
        return edges[:, 0]
    power = edges[:, 0]
    result = None
    k = n - 1
    while k:
        if k & 1:
            result = power if result is None else _compose_edges(
                result, power, xp, hermitian=hermitian, bad_flag=bad_flag, retry=retry)
        k >>= 1
        if k:
            power = _compose_edges(power, power, xp,
                                   hermitian=hermitian, bad_flag=bad_flag, retry=retry)
    result = _compose_edges(result, edges[:, -1], xp,
                            hermitian=hermitian, bad_flag=bad_flag, retry=retry)
    # Carry the rejection through all powers. Substitute a safe block
    # only once, immediately before the contact solve.
    return _guard_contacts(result, retry, xp)


def _reduce_maybe_uniform(edges, xp, *, hermitian=False, bad_flag=None,
                          trusted=False, retry=None):
    """Use binary powering when interior edges are identical, else _reduce."""
    n = edges.shape[1]
    if xp is np or n < 6:
        return _reduce(edges, xp, hermitian=hermitian, _bad_flag=bad_flag, retry=retry)
    if not trusted:
        if not bool(xp.all(edges[:, :-1] == edges[:, :1])):
            return _reduce(edges, xp, hermitian=hermitian, _bad_flag=bad_flag, retry=retry)
    return _reduce_uniform_chain(edges, xp, hermitian=hermitian, bad_flag=bad_flag, retry=retry)


def _reduce_side(edges, side_info, xp, *, hermitian=False, retry=None):
    """Exact batched Schur reduction retaining [slice 0, slice last, side_interior]."""
    s_min, s_max = side_info[0], side_info[1]
    if s_max > s_min:
        mid_d = edges[:, s_min:s_max, 0]
        mid_u = edges[:, s_min:s_max, 1]
        mid_l = edges[:, s_min:s_max, 2]
    else:
        mid_d = mid_u = mid_l = None
    return _reduce_side_parts(edges[:, :s_min], edges[:, s_max:], mid_d, mid_u, mid_l,
                              side_info, xp, hermitian=hermitian, retry=retry)


def _guard_contacts(blocks, retry, xp):
    if retry is None or not routing.retry_enabled():
        return blocks
    # A rejected elimination may leave a singular contact block, including
    # padded orbitals outside the lead. Substitute an invertible placeholder
    # before the final batched solve and replace this row after the solve.
    w = blocks.shape[-1]
    dummy = (-1j * xp.eye(2*w, dtype=blocks.dtype)).reshape(2, w, 2, w).swapaxes(1, 2)
    return xp.where(retry[:, None, None, None] != 0, dummy.reshape(4, w, w), blocks)


def _cpu_join_solve(pivot, both, retry):
    """Keep independent rows usable when an isolated subchain is singular."""
    try:
        solved = np.linalg.solve(pivot, both)
    except np.linalg.LinAlgError:
        if retry is None:
            raise
        # NumPy stops the batch at its first singular matrix. Isolate
        # just those rows, leaving a finite placeholder until recovery.
        solved = np.zeros_like(both)
        for i in range(len(pivot)):
            try:
                solved[i] = np.linalg.solve(pivot[i], both[i])
            except np.linalg.LinAlgError:
                retry[i] = 1
                if not routing.retry_enabled():
                    solved[i] = np.nan
    if retry is not None:
        # Dimensionless amplification of the neighbouring couplings.
        # Measure it before the next Schur update can cancel the growth.
        growth = np.max(np.abs(solved), axis=tuple(range(1, solved.ndim)))
        retry[~(growth <= 1.e4)] = 1
    return solved


def _reduce(edges, xp, *, hermitian=False, _bad_flag=None, graph_blas=None,
            retry=None, _intermediate=False):
    """Pair adjacent edges, eliminating alternate slices in parallel."""
    if xp is not np and edges.shape[-1] <= 4:
        from .block_cuda import reduce_edges
        if retry is not None:
            return reduce_edges(xp.ascontiguousarray(edges), guard=True, flags=retry)
        return reduce_edges(xp.ascontiguousarray(edges), guard=retry is not None)
    w = edges.shape[-1]
    dt = edges.dtype
    use_cuda = (xp is not np)
    owns_flag = False
    bad_flag = _bad_flag
    if use_cuda:
        from .block_cuda import (SCHUR_PAIR_FP32_MAX_W, batched_solve, check_bad_flag, schur_pair,
                                 schur_pair_cm, zgemm_3m)
        from .block_cuda import fp64_matmul
        if bad_flag is None and retry is None:
            bad_flag = xp.zeros((1,), dtype=np.int32)
            owns_flag = True
        if graph_blas is not None:
            batched_solve = graph_blas.solve_blocks
            fp64_matmul = graph_blas.multiply_blocks
        if dt == xp.complex128 and 5 <= w <= 32:
            while edges.shape[1] > 1:
                edges = schur_pair(edges, hermitian=hermitian, bad_flag=bad_flag,
                                   defer=graph_blas is not None, retry=retry)
            if owns_flag:
                check_bad_flag(bad_flag)
            return edges[:, 0] if _intermediate else _guard_contacts(edges[:, 0], retry, xp)
        if dt == xp.complex64 and 5 <= w <= SCHUR_PAIR_FP32_MAX_W:
            while edges.shape[1] > 1:
                edges = schur_pair(edges, hermitian=hermitian, bad_flag=bad_flag, retry=retry)
            if owns_flag:
                check_bad_flag(bad_flag)
            return edges[:, 0] if _intermediate else _guard_contacts(edges[:, 0], retry, xp)
    half = np.float32(0.5) if dt == np.complex64 else 0.5
    use_herm = (use_cuda and hermitian and w >= 32)
    use_3m = (use_cuda and graph_blas is None and dt == xp.complex128 and w >= 80
              and routing.use_three_products())
    use_cm = use_cuda and dt == xp.complex64
    while edges.shape[1] > 1:
        if use_cm and edges.shape[1] % 2 == 0:
            # Copy-free FP32 level: strided gather straight into cuBLAS layout.
            flag = bad_flag if retry is None else (retry, edges.shape[1] // 2)
            edges = schur_pair_cm(edges, hermitian=hermitian, bad_flag=flag)
            continue
        n = edges.shape[1] // 2
        a, b = edges[:, :2*n:2], edges[:, 1::2]
        pivot = a[:, :, 3] + b[:, :, 0]
        if use_herm:
            # Rounding breaks the exact Hermitian symmetry of the pivot and
            # of the reduced diagonal blocks. Restoring it each level keeps
            # the shortcut as accurate as the full four-product update.
            pivot = half * (pivot + pivot.swapaxes(-1, -2).conj())
        both = xp.concatenate((a[:, :, 2], b[:, :, 1]), axis=-1)
        flag = bad_flag if retry is None else (retry, n)
        solved = (batched_solve(pivot, both, bad_flag=flag) if use_cuda
                  else _cpu_join_solve(pivot, both, retry))
        new = xp.empty((len(edges), (edges.shape[1]+1)//2, *edges.shape[2:]), dtype=dt)
        if xp is np:
            x, y = xp.split(solved, 2, axis=-1)
            new[:, :n, 0] = a[:, :, 0] - a[:, :, 1] @ x
            new[:, :n, 1] = -a[:, :, 1] @ y
            new[:, :n, 2] = -b[:, :, 2] @ x
            new[:, :n, 3] = b[:, :, 3] - b[:, :, 2] @ y
        elif use_herm:
            # a1 @ [x | y] is one contiguous GEMM. b2 @ x is the adjoint of
            # a1 @ y, so only b2 @ y is computed separately.
            if use_3m:
                a1_sol = zgemm_3m(a[:, :, 1], solved)
                b2_y = zgemm_3m(b[:, :, 2], solved[..., w:])
            else:
                a1_sol = fp64_matmul(a[:, :, 1], solved) if use_cuda else a[:, :, 1] @ solved
                b2_y = fp64_matmul(b[:, :, 2], solved[..., w:]) if use_cuda else b[:, :, 2] @ solved[..., w:]
            lr = -a1_sol[..., w:]
            d0 = a[:, :, 0] - a1_sol[..., :w]
            d3 = b[:, :, 3] - b2_y
            new[:, :n, 0] = half * (d0 + d0.swapaxes(-1, -2).conj())
            new[:, :n, 1] = lr
            new[:, :n, 2] = lr.swapaxes(-1, -2).conj()
            new[:, :n, 3] = half * (d3 + d3.swapaxes(-1, -2).conj())
        else:
            # One batched GEMM handles all four Schur updates.
            lhs = xp.concatenate((a[:, :, 1], b[:, :, 2]), axis=-2)
            product = (zgemm_3m(lhs, solved) if use_3m else
                       fp64_matmul(lhs, solved) if use_cuda else lhs @ solved)
            new[:, :n, 0] = a[:, :, 0] - product[:, :, :w, :w]
            new[:, :n, 1] = -product[:, :, :w, w:]
            new[:, :n, 2] = -product[:, :, w:, :w]
            new[:, :n, 3] = b[:, :, 3] - product[:, :, w:, w:]
        if edges.shape[1] % 2:
            new[:, -1] = edges[:, -1]
        edges = new
    if owns_flag:
        check_bad_flag(bad_flag)
    return edges[:, 0] if _intermediate else _guard_contacts(edges[:, 0], retry, xp)


def _basis_is_hermitian(basis):
    """Return True if every coefficient matrix in basis represents a Hermitian chain."""
    for mat in basis:
        d0 = mat[:, 0]
        if np.max(abs(d0 - d0.swapaxes(-1, -2).conj()), initial=0.) > 1e-13 * max(1., np.max(abs(d0), initial=0.)):
            return False
        dn = mat[-1, 3]
        if np.max(abs(dn - dn.T.conj()), initial=0.) > 1e-13 * max(1., np.max(abs(dn), initial=0.)):
            return False
        lr, rl = mat[:, 1], mat[:, 2]
        if np.max(abs(lr - rl.swapaxes(-1, -2).conj()), initial=0.) > 1e-13 * max(1., np.max(abs(lr), initial=0.)):
            return False
    return True


def _pack_btri_basis(basis):
    """Pack a chain basis if intra-slice blocks are block-tridiagonal and bonds block-diagonal.

    Returns (packed_2d, bs) or (None, 0). Only triggers when bs in 1..4 divides w
    and packing reduces the coefficient size meaningfully (w > 4, n >= 2).
    """
    count, n, _, w, _ = basis.shape
    if w <= 4 or n < 2:
        return None, 0
    bonds = basis[:, :, 1:3]
    diags = basis[:, :, 0]
    last_d = basis[:, -1, 3]
    for bs in (4, 3, 2, 1):
        if w % bs:
            continue
        nb = w // bs
        diag_mask = np.eye(nb, dtype=bool)
        tri_mask = np.abs(np.arange(nb)[:, None] - np.arange(nb)[None, :]) <= 1
        # Check bonds are strictly block-diagonal.
        bb = bonds.reshape(count, n, 2, nb, bs, nb, bs).transpose(0, 1, 2, 3, 5, 4, 6)
        if np.any(bb[:, :, :, ~diag_mask]):
            continue
        # Check slice diagonals are strictly block-tridiagonal.
        db = diags.reshape(count, n, nb, bs, nb, bs).transpose(0, 1, 2, 4, 3, 5)
        if np.any(db[:, :, ~tri_mask]):
            continue
        lb = last_d.reshape(count, nb, bs, nb, bs).transpose(0, 1, 3, 2, 4)
        if np.any(lb[:, ~tri_mask]):
            continue
        # Pack slices = n + 1: diag, upper, lower, then bonds = n: fwd, rev.
        idx = np.arange(nb)
        all_d = np.concatenate((db, lb[:, None]), axis=1)  # (count, n+1, nb, nb, bs, bs)
        sl_diag = all_d[:, :, idx, idx]                    # (count, n+1, nb, bs, bs)
        if nb > 1:
            sl_up = all_d[:, :, idx[:-1], idx[1:]]         # (count, n+1, nb-1, bs, bs)
            sl_lo = all_d[:, :, idx[1:], idx[:-1]]         # (count, n+1, nb-1, bs, bs)
        else:
            sl_up = np.empty((count, n + 1, 0, bs, bs), complex)
            sl_lo = np.empty((count, n + 1, 0, bs, bs), complex)
        b_fwd = bb[:, :, 0, idx, idx]                      # (count, n, nb, bs, bs)
        b_rev = bb[:, :, 1, idx, idx]                      # (count, n, nb, bs, bs)
        packed = np.concatenate((
            sl_diag.reshape(count, -1),
            sl_up.reshape(count, -1),
            sl_lo.reshape(count, -1),
            b_fwd.reshape(count, -1),
            b_rev.reshape(count, -1),
        ), axis=1)
        return packed, bs
    return None, 0


_PANEL_LIMIT = 1.e4


class _UnsafeInterior(np.linalg.LinAlgError):
    """Interior orbitals that must stay in the contact equations."""

    def __init__(self, orbitals):
        super().__init__("Singular or ill-conditioned invariant interior")
        self.orbitals = orbitals


def _delay_columns(interior, drop, rhs):
    """Locate independent large responses without shifting the physical solve."""
    scale = np.max(np.abs(interior.data), initial=0.) or 1.
    # This auxiliary factorization is only an orbital selector. Even an
    # exactly singular matrix can be probed on its whole degenerate space.
    try:
        lu = splu(interior + (1.e-10j * scale) * sparse.eye(len(drop), format="csc"))
    except RuntimeError as exc:
        raise np.linalg.LinAlgError("Cannot isolate interior pole") from exc
    panel = lu.solve(rhs.toarray(order="F"))
    if not np.isfinite(panel).all():
        raise np.linalg.LinAlgError("Invalid interior probe")
    if np.abs(panel).max() > _PANEL_LIMIT:
        raise _UnsafeInterior(_retained_orbitals(panel, drop))
    return lu


def _retained_orbitals(panel, drop):
    # Pivot the rows of the response. A w-fold level can require w
    # independent coordinates, all retained in the next factorization.
    from scipy.linalg import qr
    r, pivots = qr(panel.T, mode="r", pivoting=True, overwrite_a=True)
    rank = max(1, np.count_nonzero(np.abs(r.diagonal()) > _PANEL_LIMIT))
    return drop[pivots[:rank]]


def _compress(h, keep, energy, *, delay=False, first=True):
    """Eliminate the invariant subgraph, measuring its boundary response."""
    drop = np.setdiff1d(np.arange(h.shape[0]), keep)
    schur = h[keep][:, keep].toarray()
    schur[np.diag_indices_from(schur)] -= energy
    growth = 0.
    if len(drop):
        interior = h[drop][:, drop].tocsc() - energy*sparse.eye(len(drop), format="csc")
        left, right = h[keep][:, drop], h[drop][:, keep]
        step = max(1, (16 * 2**20) // (16 * len(drop)))
        # At the band centre an entire sublattice can be rank deficient.
        # Probe it first to avoid passing such a matrix to SuperLU.
        probe = None
        if delay and first and not interior.diagonal().any():
            probe = _delay_columns(interior, drop, right[:, :step])
        try:
            lu = splu(interior)
        except RuntimeError as exc:
            if not delay:
                raise np.linalg.LinAlgError("Singular invariant interior") from exc
            if probe is None:
                probe = _delay_columns(interior, drop, right[:, :step])
            k = np.argmin(np.abs(probe.U.diagonal()))
            raise _UnsafeInterior(drop[probe.perm_c == k]) from exc
        for j in range(0, len(keep), step):
            sl = slice(j, j+step)
            panel = lu.solve(right[:, sl].toarray(order="F"))
            if routing.enabled():
                # Dimensionless response to unit boundary data. Test before
                # a later update cancels the amplification at a closed pole.
                peak = np.abs(panel).max(axis=1)
                if not peak.max() <= _PANEL_LIMIT:
                    if not np.isfinite(peak).all():
                        if delay:
                            _delay_columns(interior, drop, right[:, sl])
                        raise np.linalg.LinAlgError("Invalid interior response")
                    if delay:
                        raise _UnsafeInterior(_retained_orbitals(panel, drop))
                    if routing.retry_enabled():
                        raise np.linalg.LinAlgError("Unsafe invariant interior")
                    # A diagnostic call finishes the original elimination.
                growth = max(growth, peak.max())
            schur[:, sl] -= left @ panel
    return schur, growth


class CompiledSweep:
    """Device coefficients and reduction schedule for an immutable system."""

    def __init__(self, system, params, check, *, affine=True, expressions=False,
                 force_chain=False, fixed=False, retain_trace=False):
        if not isinstance(system, kwant.builder.FiniteSystem) or not system.leads:
            raise ValueError("Expected a finalized Kwant Builder with leads")
        if not all(isinstance(x, (kwant.builder.InfiniteSystem, kwant.system.PrecalculatedLead))
                   for x in system.leads):
            raise NoReduction("Compiled sweeps require ordinary Kwant leads")
        self.system, self.check = system, check
        self.device_names = sorted(system.parameters)
        self.lead_names = sorted(set().union(*(x.parameters for x in system.leads)))
        self.names = set(self.device_names + self.lead_names)
        self.reference = self._point(params)
        if affine and not fixed:
            self.device_names = [k for k in self.device_names if real_input(params[k])]
        self.local_sites = None
        self._interior = OrderedDict()
        self.program = None
        self.traced_basis = None
        if fixed:
            # Keep all names for input validation and leads, but no variable
            # device columns. Scan caches this plan only at its reference.
            self.device_names = []
            h, counts = _device(system, self.reference, check)
            offsets = np.r_[0, np.cumsum(counts)]
            slopes = changes = []
        elif expressions:
            from .expressions import trace
            h, counts = _device(system, self.reference, check)
            offsets = np.r_[0, np.cumsum(counts)]
            self.program, h, slopes = trace(system, h, offsets, self.reference, check)
            if retain_trace:
                self.traced_basis = self.program, h, slopes
            changes = [idx for a in slopes for idx in a.nonzero()]
        elif affine:
            h, slopes, offsets = _probes(system, self.reference, self.device_names, check)
            changes = [idx for a in slopes for idx in a.nonzero()]
        else:
            sites = _changed_sites(system)
            if len(sites) > 256:
                raise NoReduction("Global dynamic callbacks")
            h, counts = _device(system, self.reference, check)
            offsets = np.r_[0, np.cumsum(counts)]
            changes = [np.arange(offsets[i], offsets[i+1]) for i in sites]
            slopes = []
            if changes:
                self.local_sites = sites
                self.local_base = h[np.concatenate(changes)][:, np.concatenate(changes)].toarray()
        contacts = _interfaces(system, offsets)
        keep = np.unique(np.concatenate(contacts + changes))
        self.orbitals = h.shape[0]
        self._offsets = offsets
        self._norb = np.diff(offsets)
        self._level = None
        self._slot = None
        self.stats = {}
        self._modes = OrderedDict()
        self._mode_bytes = 0
        self._sectors = [lead_blocks.sectors(x, self.reference) for x in system.leads]
        self.side_info = None
        # Local changes need no special lattice geometry or site ordering.
        if not force_chain and len(keep) <= 256 and len(keep) * 2 <= self.orbitals:
            self.method = "local"
            self._local_fast = None
            if self.local_sites is not None:
                self.local_slots = np.searchsorted(keep, np.concatenate(changes))
                # Precompile parametrized local entries so small local updates avoid
                # rebuilding sparse submatrices via hamiltonian_submatrix on every point.
                site_pos = {int(s): idx for idx, s in enumerate(self.local_sites)}
                local_offs = np.r_[0, np.cumsum(self._norb[self.local_sites])]
                ons_entries = []
                hop_entries = []
                ok_fast = True
                for idx_s, s_int in enumerate(self.local_sites):
                    val, pnames = system.onsites[int(s_int)]
                    if pnames:
                        if not callable(val):
                            ok_fast = False
                            break
                        lo, hi = int(local_offs[idx_s]), int(local_offs[idx_s + 1])
                        ons_entries.append((slice(lo, hi), int(s_int), val, pnames))
                if ok_fast:
                    # Check whether any edge inside site_set is stored as Other (conjugated).
                    # Only enable the fast path when every parametrized hopping is a
                    # single-direction callable paired with an adjoint reverse edge.
                    g = system.graph
                    site_set = set(site_pos)
                    pair_seen = set()
                    for e_idx in range(g.num_edges):
                        tail, head = g.tail(e_idx), g.head(e_idx)
                        if tail in site_set and head in site_set:
                            val, pnames = system.hoppings[e_idx]
                            if pnames:
                                if not callable(val):
                                    ok_fast = False
                                    break
                                pair_seen.add((int(tail), int(head)))
                                ti, hi_p = site_pos[tail], site_pos[head]
                                tsl = slice(int(local_offs[ti]), int(local_offs[ti + 1]))
                                hsl = slice(int(local_offs[hi_p]), int(local_offs[hi_p + 1]))
                                hop_entries.append((tsl, hsl, int(tail), int(head), val, pnames))
                    for e_idx in range(g.num_edges):
                        tail, head = g.tail(e_idx), g.head(e_idx)
                        if (int(head), int(tail)) in pair_seen:
                            val, pnames = system.hoppings[e_idx]
                            # In finalized Kwant builders, reverse edge of a Hermitian
                            # hopping is kwant.system.Other (or None with no pnames).
                            if pnames:
                                # Non-conjugate reverse callback: defer to hamiltonian_submatrix.
                                ok_fast = False
                                break
                if ok_fast:
                    self._local_fast = (ons_entries, hop_entries, system.sites)
            self.keep, self.h = keep, h
            self.interfaces = [np.searchsorted(keep, c) for c in contacts]
            self.slopes = [s[keep][:, keep].toarray() for s in slopes]
            self.size = len(keep)
            return
        if not (affine or expressions or fixed):
            raise NoReduction("No small invariant-interior reduction")
        self.entries = getattr(system, "_entry_map", None)
        if self.entries is not None:
            slopes = [self.entries]
        if len(contacts) == 2:
            chain = _chain_blocks(system, offsets, [h, *slopes], contacts, return_map=True)
            if chain is None:
                raise NoReduction("No compact reduction found. Pass the original system to smatrix_batch")
            self.basis, self.interfaces, self._level, self._slot = chain
            self._packed_btri = None
            self._chain_edges = self.basis.shape[1]
            self._chain_width = self.basis.shape[-1]
            self.side_info = None
            self.size = self._chain_width * 2
            self._hermitian = _basis_is_hermitian(self.basis)
        else:
            chain = _multi_chain_blocks(system, offsets, [h, *slopes], contacts, return_map=True)
            if chain is None:
                raise NoReduction("No compact reduction found. Pass the original system to smatrix_batch")
            (self.basis, self._packed_btri, self._chain_edges, self._chain_width,
             self.interfaces, self.side_info, self._level, self._slot) = chain
            c = sum(len(k) for k in self.side_info[2]) if self.side_info is not None else 0
            self.size = self._chain_width * 2 + c
            if self._packed_btri is not None:
                self._hermitian = _btri_is_hermitian(*self._packed_btri[1:])
            else:
                self._hermitian = _basis_is_hermitian(self.basis)
        if self.entries is not None:
            self._hermitian = self.check
        self.method = "chain"
        self._btri_bs = None
        self._btri_basis = None
        self._dense_cache = None

    def site_map(self):
        """Return site-to-chain mapping arrays for chain reductions."""
        if self.method != "chain" or self._level is None:
            raise NotImplementedError(
                f"site_map requires a chain reduction (got method={self.method!r})")
        starts = self._offsets[:-1]
        return dict(
            level=self._level[starts].copy(),
            slot=self._slot[starts].copy(),
            orb_level=self._level.copy(),
            orb_slot=self._slot.copy(),
            offsets=self._offsets.copy(),
            norb=self._norb.copy(),
            width=int(self._chain_width),
            edges=int(self._chain_edges),
            n_sites=len(self._norb),
            n_orbitals=int(self.orbitals),
            side_info=self.side_info,
        )

    def _point(self, p):
        if not isinstance(p, Mapping) or p.keys() != self.names:
            raise ValueError(f"Expected real parameters {sorted(self.names)}")
        for k, x in p.items():
            if real_input(x) and not isfinite(x):
                raise ValueError(f"Expected a finite real value for {k!r}")
        return dict(p)

    def _register_sparse_source(self, key, source):
        cache = getattr(self, "_sparse_meta_cache", None)
        if cache is None:
            cache = {}
            self._sparse_meta_cache = cache
        if key not in cache:
            cache[key] = _build_sparse_meta(source)

    def _form_coefficients(self, coeff, basis_matrix, key, xp, cdtype):
        cache = getattr(self, "_sparse_meta_cache", None)
        meta = None if cache is None or key not in cache else cache[key]
        if meta is not None and xp is not np:
            active, idx, vals, kmax, stride = meta
            count = basis_matrix.shape[0]
            if (count * stride == basis_matrix.size
                    and coeff.shape[1] == count
                    and int(idx.max(initial=0)) < count):
                b = int(coeff.shape[0])
                out = xp.zeros((b, stride), dtype=cdtype)
                if b:
                    from .block_cuda import sparse_coeff_mul
                    dev = xp.cuda.Device().id
                    gkey = (key, np.dtype(cdtype).name, dev)
                    gcache = getattr(self, "_sparse_gpu_cache", None)
                    if gcache is None:
                        gcache = {}
                        self._sparse_gpu_cache = gcache
                    arrs = gcache.get(gkey)
                    if arrs is None:
                        arrs = (xp.asarray(active), xp.asarray(idx),
                                xp.asarray(vals, dtype=cdtype))
                        gcache[gkey] = arrs
                    g_active, g_idx, g_vals = arrs
                    sparse_coeff_mul(xp.ascontiguousarray(coeff, dtype=cdtype),
                                     g_idx, g_vals, g_active, out, kmax)
                return out
        return coeff @ basis_matrix.reshape(len(basis_matrix), -1)

    def _packed_uniform(self):
        flag = getattr(self, "_packed_uniform_flag", None)
        if flag is None:
            flag = True
            if self._packed_btri is not None:
                for field in self._packed_btri[1:]:
                    if field.shape[1] >= 2 and not np.array_equal(
                            field[:, 1:], field[:, :-1]):
                        flag = False
                        break
            else:
                flag = False
            self._packed_uniform_flag = flag
        return flag

    def _basis_uniform(self):
        flag = getattr(self, "_basis_uniform_flag", None)
        if flag is None:
            basis = self.basis
            if basis is None or basis.ndim != 5 or basis.shape[1] < 6:
                flag = False
            else:
                flag = bool(np.array_equal(basis[:, 1:-1], basis[:, :-2]))
            self._basis_uniform_flag = flag
        return flag

    def device_basis(self, xp, dtype=np.complex128):
        """Pack exact diagonal or block-tridiagonal structures on wider chains."""
        dt = np.dtype(dtype)
        if self._packed_btri is not None:
            bs, sl_diag, sl_up, sl_lo, b_fwd, b_rev = self._packed_btri
            if self.side_info is None:
                p_full = _pack_btri_segment(sl_diag, sl_up, sl_lo, b_fwd, b_rev,
                                            0, self._chain_edges, True)
                if xp is not np:
                    self._register_sparse_source("main", p_full)
                    self._packed_uniform()
                return ("btri", xp.asarray(p_full, dtype=dt), bs)
            s_min, s_max = self.side_info[0], self.side_info[1]
            p_left = _pack_btri_segment(sl_diag, sl_up, sl_lo, b_fwd, b_rev, 0, s_min, False)
            p_right = _pack_btri_segment(sl_diag, sl_up, sl_lo, b_fwd, b_rev,
                                         s_max, self._chain_edges, True)
            p_mid = _pack_btri_mid(sl_diag, sl_up, sl_lo, b_fwd, b_rev, s_min, s_max)
            if xp is not np:
                self._register_sparse_source("left", p_left)
                self._register_sparse_source("right", p_right)
                if p_mid is not None:
                    self._register_sparse_source("mid", p_mid)
                self._packed_uniform()
            return ("btri_side", xp.asarray(p_left, dtype=dt), xp.asarray(p_right, dtype=dt),
                    None if p_mid is None else xp.asarray(p_mid, dtype=dt), bs)
        basis = self.basis
        if self.side_info is not None:
            if xp is not np:
                self._register_sparse_source("main", basis.reshape(basis.shape[0], -1))
                self._basis_uniform()
            return xp.asarray(basis, dtype=dt)
        count, n, _, w, _ = basis.shape
        if xp is not np and w > 4 and n >= 2:
            bonds = basis[:, :, 1:3]
            diagonals = bonds.diagonal(axis1=-2, axis2=-1)
            if np.count_nonzero(bonds) == np.count_nonzero(diagonals):
                tri_mask = np.abs(np.arange(w)[:, None] - np.arange(w)[None, :]) > 1
                self._diag_tridiag = bool(
                    not np.any(basis[:, :, 0][:, :, tri_mask])
                    and not np.any(basis[:, -1, 3][:, tri_mask])
                )
                packed = np.concatenate((basis[:, :, 0].reshape(count, -1),
                                         basis[:, -1, 3].reshape(count, -1),
                                         diagonals.swapaxes(1,2).reshape(count, -1)), axis=1)
                self._register_sparse_source("main", packed)
                return xp.asarray(packed, dtype=dt)
            if self._btri_bs is None:
                self._btri_basis, self._btri_bs = _pack_btri_basis(basis)
            if self._btri_basis is not None:
                self._register_sparse_source(
                    "main", self._btri_basis.reshape(self._btri_basis.shape[0], -1))
                self._basis_uniform()
                return xp.asarray(self._btri_basis, dtype=dt), self._btri_bs
        self._diag_tridiag = False
        if xp is not np:
            self._register_sparse_source("main", basis.reshape(count, -1))
            self._basis_uniform()
        return xp.asarray(basis, dtype=dt)

    def weights(self, points, xp, energies=None):
        """Map physical parameter dictionaries to columns of the device basis."""
        if getattr(self, "entries", None) is not None:
            # Plane 1 holds scatter indices, never physical coefficients.
            return np.column_stack((np.ones(len(points)), np.zeros(len(points)), energies))
        if self.program is not None:
            if self.program.preferred_host(points, xp):
                values_np = self.program.evaluate_host(points)
                coeff_np = np.empty(
                    (len(points), 1 + values_np.shape[1] + int(energies is not None)),
                    complex)
                coeff_np[:, 0] = 1.
                coeff_np[:, 1:1 + values_np.shape[1]] = values_np
                if energies is not None:
                    e_np = energies.get() if hasattr(energies, "get") else np.asarray(energies)
                    coeff_np[:, -1] = e_np
                return xp.asarray(coeff_np)
            values = self.program.evaluate(points, xp)
            coeff = xp.empty((len(points), 1+values.shape[1]+int(energies is not None)), complex)
            coeff[:, 1:1+values.shape[1]] = values
        else:
            coeff = np.empty((len(points), 1+len(self.device_names)+int(energies is not None)), complex)
            for j, name in enumerate(self.device_names, 1):
                coeff[:, j] = [float(p[name]) - float(self.reference[name]) for p in points]
        coeff[:, 0] = 1.
        if energies is not None:
            coeff[:, -1] = xp.asarray(energies) if self.program is not None else energies
        return coeff

    def _chains(self, points, energies, xp):
        basis = self.device_basis(xp)
        coeff = self.weights(points, xp, energies)
        mask = xp.zeros(len(points), dtype=xp.int32) if routing.enabled() else None
        result = self.reduce_coefficients(coeff, basis, xp, retry=mask)
        if mask is not None:
            # solve() handles a nonfinite block with the original Kwant
            # equations, preserving Bloch phases and selected lead indices.
            result[mask != 0] = np.nan
        return result if xp is np else xp.asnumpy(result)

    def _chunk_size(self, basis, xp, *, chunk_bytes=None, b_extra_per_sample=0):
        w = self._chain_width
        n_edges = self._chain_edges
        tag = basis[0] if isinstance(basis, tuple) and isinstance(basis[0], str) else None
        arr0 = basis[1] if tag is not None else (basis[0] if isinstance(basis, tuple) else basis)
        itemsize = int(np.dtype(arr0.dtype).itemsize)
        if chunk_bytes is not None:
            budget = max(1, int(chunk_bytes))
        elif xp is not np and self.size > 8:
            # Allow larger batches on idle GPUs, leaving headroom for the
            # factorization, dense products, and existing CUDA allocations.
            free = xp.cuda.runtime.memGetInfo()[0]
            budget = min(2 * 2**30, free // 6)
        else:
            budget = 96 * 2**20
        if tag == "btri_side":
            s_min, s_max = self.side_info[0], self.side_info[1]
            n_left, n_right, m_edges = s_min, n_edges - s_max, s_max - s_min
            l_e = (n_left + 1) // 2 if (xp is not np and n_left >= 2) else n_left
            r_e = (n_right + 1) // 2 if (xp is not np and n_right >= 2) else n_right
            formed_bytes = (basis[1].shape[1] + basis[2].shape[1] +
                            (basis[3].shape[1] if basis[3] is not None else 0)) * itemsize
            per_sample = max(formed_bytes + 2 * (l_e + r_e) * 4 * w * w * itemsize + m_edges * 3 * w * w * itemsize,
                             4 * self.size * self.size * itemsize)
        elif tag == "btri" or (isinstance(basis, tuple) and not isinstance(basis[0], str)):
            bp = basis[1] if tag == "btri" else basis[0]
            n_e = (n_edges + 1) // 2 if (xp is not np and n_edges >= 2) else n_edges
            per_sample = max(bp.shape[1] * itemsize + 2 * n_e * 4 * w * w * itemsize,
                             4 * self.size * self.size * itemsize)
        elif self.basis is not None:
            sample_bytes = self.basis[0].size * itemsize
            per_sample = (max(sample_bytes, 4 * self.size * self.size * itemsize)
                          if self.side_info is not None else sample_bytes)
        else:
            n_e = (n_edges + 1) // 2 if (xp is not np and n_edges >= 2) else n_edges
            per_sample = max(2 * n_e * 4 * w * w * itemsize, 4 * self.size * self.size * itemsize)
        per_sample += b_extra_per_sample
        return max(1, budget // max(1, per_sample))

    def _dense_basis_array(self, xp, dtype=np.complex128):
        dt = np.dtype(dtype)
        if self.basis is not None:
            return xp.asarray(self.basis, dtype=dt)
        if self._dense_cache is None:
            bs, sl_diag, sl_up, sl_lo, b_fwd, b_rev = self._packed_btri
            packed = _pack_btri_segment(sl_diag, sl_up, sl_lo, b_fwd, b_rev,
                                        0, self._chain_edges, True)
            self._dense_cache = _unpack_btri_edges(
                packed, self._chain_edges, self._chain_width, bs, np)
        return xp.asarray(self._dense_cache, dtype=dt)

    def build_delta_plan(self, basis, xp, *, mode, sites=None, matrix_term=None, norb=None):
        """Build precomputed scatter tables for per-device onsite perturbations.

        Returns (target_basis, seg_tables) where target_basis may be downgraded
        to dense if a matrix onsite perturbation straddles a btri block boundary.
        """
        if self.method != "chain" or self._level is None:
            raise NotImplementedError(
                f"Onsite device batching requires a chain reduction (got method={self.method!r})")
        n_edges = self._chain_edges
        w = self._chain_width
        offsets = self._offsets
        orb_counts = self._norb
        level = self._level
        slot = self._slot
        n_sites = len(orb_counts)

        if mode == "entries":
            def table(segment):
                if segment is None:
                    return None
                labels = segment[1].ravel().real
                dst = xp.flatnonzero(labels)
                return dst, labels[dst].astype(xp.int32) - 1, None

            if isinstance(basis, tuple):
                if isinstance(basis[0], str) and basis[0] == "btri_side":
                    return basis, ("btri_side", table(basis[1]), table(basis[3]), table(basis[2]))
                packed = basis[1] if isinstance(basis[0], str) else basis[0]
            else:
                packed = basis
            return basis, ("single", table(packed))

        # Gather raw (global_slice, sr, sc, src_idx, coef_or_None) entries.
        if mode == "diag_orb":
            g_s = level
            g_sr = slot
            g_sc = slot
            g_src = np.arange(self.orbitals, dtype=np.int32)
            g_coef = None
        elif mode == "scalar_site":
            if sites is None:
                sel = np.arange(n_sites, dtype=np.intp)
            else:
                sel = np.asarray(sites, dtype=np.intp)
            if matrix_term is None:
                if sites is None:
                    g_s = level
                    g_sr = slot
                    g_sc = slot
                    g_src = np.repeat(np.arange(n_sites, dtype=np.int32), orb_counts)
                else:
                    orbs_list = [np.arange(offsets[i], offsets[i + 1], dtype=np.intp) for i in sel]
                    orbs = np.concatenate(orbs_list) if orbs_list else np.empty(0, dtype=np.intp)
                    g_s = level[orbs]
                    g_sr = slot[orbs]
                    g_sc = slot[orbs]
                    g_src = np.repeat(np.arange(len(sel), dtype=np.int32), orb_counts[sel])
                g_coef = None
            else:
                nz_r, nz_c = np.nonzero(matrix_term)
                nz_vals = np.asarray(matrix_term[nz_r, nz_c], dtype=np.complex128)
                n_nz = len(nz_r)
                if n_nz == 0 or len(sel) == 0:
                    g_s = np.empty(0, dtype=np.intp)
                    g_sr = np.empty(0, dtype=np.intp)
                    g_sc = np.empty(0, dtype=np.intp)
                    g_src = np.empty(0, dtype=np.int32)
                    g_coef = np.empty(0, dtype=np.complex128)
                else:
                    base_o = offsets[sel]
                    r_orb = (base_o[:, None] + nz_r[None, :]).reshape(-1)
                    c_orb = (base_o[:, None] + nz_c[None, :]).reshape(-1)
                    g_s = level[r_orb]
                    g_sr = slot[r_orb]
                    g_sc = slot[c_orb]
                    g_src = np.repeat(np.arange(len(sel), dtype=np.int32), n_nz)
                    g_coef = np.tile(nz_vals, len(sel))
        elif mode == "matrix_site":
            if sites is None:
                sel = np.arange(n_sites, dtype=np.intp)
            else:
                sel = np.asarray(sites, dtype=np.intp)
            k = int(norb)
            if len(sel) == 0:
                g_s = np.empty(0, dtype=np.intp)
                g_sr = np.empty(0, dtype=np.intp)
                g_sc = np.empty(0, dtype=np.intp)
                g_src = np.empty(0, dtype=np.int32)
            else:
                rr, cc = np.divmod(np.arange(k * k, dtype=np.intp), k)
                base_o = offsets[sel]
                r_orb = (base_o[:, None] + rr[None, :]).reshape(-1)
                c_orb = (base_o[:, None] + cc[None, :]).reshape(-1)
                g_s = level[r_orb]
                g_sr = slot[r_orb]
                g_sc = slot[c_orb]
                g_src = np.arange(len(sel) * k * k, dtype=np.int32)
            g_coef = None
        else:
            raise ValueError(f"Unknown delta mode: {mode!r}")

        def _btri_map(s_arr, sr_arr, sc_arr, slices_seg, bs):
            if not len(s_arr):
                return (np.empty(0, dtype=np.int64), np.ones(0, dtype=bool))
            nb = w // bs
            b2 = bs * bs
            br, bc = sr_arr // bs, sc_arr // bs
            ri, cj = sr_arr % bs, sc_arr % bs
            ok = np.abs(br - bc) <= 1
            p1 = slices_seg * nb * b2
            p2 = p1 + slices_seg * (nb - 1) * b2
            off = np.empty(len(s_arr), dtype=np.int64)
            m_d = br == bc
            m_u = bc == br + 1
            m_l = br == bc + 1
            if np.any(m_d):
                off[m_d] = ((s_arr[m_d] * nb + br[m_d]) * bs + ri[m_d]) * bs + cj[m_d]
            if np.any(m_u):
                off[m_u] = p1 + ((s_arr[m_u] * (nb - 1) + br[m_u]) * bs + ri[m_u]) * bs + cj[m_u]
            if np.any(m_l):
                off[m_l] = p2 + ((s_arr[m_l] * (nb - 1) + bc[m_l]) * bs + ri[m_l]) * bs + cj[m_l]
            return off, ok

        tag = basis[0] if isinstance(basis, tuple) and isinstance(basis[0], str) else None
        is_legacy_btri = isinstance(basis, tuple) and not isinstance(basis[0], str)
        arr0 = basis[1] if tag is not None else (basis[0] if is_legacy_btri else basis)
        np_cdtype = np.complex64 if np.dtype(arr0.dtype) == np.complex64 else np.complex128

        def _pack_table(mask, off, src, coef):
            if mask is not None:
                off = off[mask]
                src = src[mask]
                coef = None if coef is None else coef[mask]
            if not len(off):
                return None
            return (
                xp.asarray(np.ascontiguousarray(off, dtype=np.int64)),
                xp.asarray(np.ascontiguousarray(src, dtype=np.int32)),
                None if coef is None else xp.asarray(np.ascontiguousarray(coef, dtype=np_cdtype)),
            )

        if tag == "btri_side":
            bs = basis[4]
            s_min, s_max = self.side_info[0], self.side_info[1]
            m_l = g_s < s_min
            m_m = (g_s >= s_min) & (g_s < s_max)
            m_r = g_s >= s_max
            off_l, ok_l = _btri_map(g_s[m_l], g_sr[m_l], g_sc[m_l], s_min + 1, bs)
            off_m, ok_m = _btri_map(g_s[m_m] - s_min, g_sr[m_m], g_sc[m_m], s_max - s_min, bs)
            off_r, ok_r = _btri_map(g_s[m_r] - s_max, g_sr[m_r], g_sc[m_r], (n_edges - s_max) + 1, bs)
            if np.all(ok_l) and np.all(ok_m) and np.all(ok_r):
                tbl_l = _pack_table(None, off_l, g_src[m_l], None if g_coef is None else g_coef[m_l])
                tbl_m = _pack_table(None, off_m, g_src[m_m], None if g_coef is None else g_coef[m_m])
                tbl_r = _pack_table(None, off_r, g_src[m_r], None if g_coef is None else g_coef[m_r])
                return basis, ("btri_side", tbl_l, tbl_m, tbl_r)
            # Downgrade cleanly to dense if perturbation leaves btri sparsity.
            basis = self._dense_basis_array(xp, dtype=np_cdtype)
            tag = None
        elif tag == "btri" or is_legacy_btri:
            bs = basis[2] if tag == "btri" else basis[1]
            off, ok = _btri_map(g_s, g_sr, g_sc, n_edges + 1, bs)
            if np.all(ok):
                tbl = _pack_table(None, off, g_src, g_coef)
                return basis, ("single", tbl)
            basis = self._dense_basis_array(xp, dtype=np_cdtype)
            tag = None
            is_legacy_btri = False

        if basis.ndim == 2:
            # Diagonal-packed 2-terminal: first (n_edges + 1) * w * w entries are dense slices.
            off = ((g_s * w + g_sr) * w + g_sc).astype(np.int64)
            tbl = _pack_table(None, off, g_src, g_coef)
            return basis, ("single", tbl)

        # Dense (n_coef, n_edges, 4, w, w).
        edge = np.minimum(g_s, n_edges - 1)
        blk = np.where(g_s < n_edges, 0, 3)
        off = (((edge * 4 + blk) * w + g_sr) * w + g_sc).astype(np.int64)
        tbl = _pack_table(None, off, g_src, g_coef)
        return basis, ("single", tbl)

    def _inject_segment(self, base_seg, deltas_sl, tbl, b_c, m_c, xp):
        if tbl is None:
            if b_c == 1:
                return base_seg
            return xp.ascontiguousarray(xp.tile(base_seg, (b_c, 1)))
        dst_off, src_idx, coef = tbl
        if xp is np:
            from .block_cuda import inject_device_deltas_cpu
            return inject_device_deltas_cpu(
                base_seg, deltas_sl, dst_off, src_idx, coef, b_count=b_c, m_count=m_c)
        from .block_cuda import inject_device_deltas
        return inject_device_deltas(
            base_seg, deltas_sl, dst_off, src_idx, coef, b_count=b_c, m_count=m_c)

    def reduce_with_deltas(self, base_segments, deltas_sl, tables, basis, b_c, m_c, xp,
                           *, hermitian=False, retry=None):
        """Inject per-device deltas onto precomputed base_segments and reduce to endpoints."""
        w = self._chain_width
        n_edges = self._chain_edges
        tag = None
        btri_bs = 0
        if isinstance(basis, tuple):
            if isinstance(basis[0], str):
                tag = basis[0]
                if tag == "btri":
                    _, basis_p, btri_bs = basis
                elif tag == "btri_side":
                    _, basis_l, basis_r, basis_m, btri_bs = basis
                else:
                    raise ValueError(f"Unknown packed basis tag: {tag!r}")
            else:
                basis_p, btri_bs = basis
        else:
            basis_p = basis

        with _errors(xp):
            if tag == "btri_side":
                s_min, s_max = self.side_info[0], self.side_info[1]
                n_left, n_right, m_edges = s_min, n_edges - s_max, s_max - s_min
                base_l, base_r, base_m = base_segments
                _, tbl_l, tbl_m, tbl_r = tables
                formed_l = self._inject_segment(base_l, deltas_sl, tbl_l, b_c, m_c, xp)
                formed_r = self._inject_segment(base_r, deltas_sl, tbl_r, b_c, m_c, xp)
                left_edges = _btri_level0(formed_l, n_left, w, btri_bs, xp, retry=retry)
                right_edges = _btri_level0(formed_r, n_right, w, btri_bs, xp, retry=retry)
                if base_m is not None:
                    formed_m = self._inject_segment(base_m, deltas_sl, tbl_m, b_c, m_c, xp)
                    mid_d, mid_u, mid_l = _unpack_btri_mid(formed_m, m_edges, w, btri_bs, xp)
                else:
                    mid_d = mid_u = mid_l = None
                return _reduce_side_parts(
                    left_edges, right_edges, mid_d, mid_u, mid_l,
                    self.side_info, xp, hermitian=hermitian, retry=retry)
            base_seg = base_segments[0]
            _, tbl = tables
            formed = self._inject_segment(base_seg, deltas_sl, tbl, b_c, m_c, xp)
            if tag == "btri" or btri_bs:
                edges = _btri_level0(formed, n_edges, w, btri_bs, xp, retry=retry)
            elif basis_p.ndim == 2:
                from .block_cuda import diagonal_join
                edges = diagonal_join(formed, n_edges, w,
                                      tridiag=getattr(self, "_diag_tridiag", False), retry=retry)
            else:
                edges = formed.reshape(-1, *basis_p.shape[1:])
            if self.side_info is not None:
                return _reduce_side(edges, self.side_info, xp, hermitian=hermitian, retry=retry)
            blocks = _reduce(edges, xp, hermitian=hermitian, retry=retry)
            return blocks.reshape(-1, 2, 2, w, w).swapaxes(2, 3).reshape(
                -1, self.size, self.size)

    def reduce_coefficients(self, coeff, basis, xp, *, chunk_bytes=None,
                            allow_hermitian=None, dtype=None, retry=None):
        """Reduce an explicit [1, parameter deltas..., energy] batch in place of callbacks."""
        n = len(coeff)
        btri_bs = 0
        tag = None
        if isinstance(basis, tuple):
            if isinstance(basis[0], str):
                tag = basis[0]
                if tag == "btri":
                    _, basis_p, btri_bs = basis
                    cdtype = basis_p.dtype
                elif tag == "btri_side":
                    _, basis_l, basis_r, basis_m, btri_bs = basis
                    cdtype = basis_l.dtype
                else:
                    raise ValueError(f"Unknown packed basis tag: {tag!r}")
            else:
                basis_p, btri_bs = basis
                cdtype = basis_p.dtype
        else:
            basis_p = basis
            cdtype = basis_p.dtype
        if dtype is not None:
            cdtype = np.dtype(dtype)
        w = self._chain_width
        n_edges = self._chain_edges
        # Limit temporary edge storage. Keep the endpoint blocks on the device.
        chunk = self._chunk_size(basis, xp, chunk_bytes=chunk_bytes)
        result = xp.empty((n, self.size, self.size), dtype=cdtype)
        base_herm = (getattr(self, "_hermitian", False) and self.check
                     if allow_hermitian is None else bool(allow_hermitian and getattr(self, "_hermitian", False)))
        check_herm = base_herm and xp is not np and (w >= 64 or cdtype == np.complex128)
        basis_uniform = self._basis_uniform()
        packed_uniform = self._packed_uniform()
        for i in range(0, n, chunk):
            sl = slice(i, i+chunk)
            mask = None if retry is None else retry[sl]
            coeff_sl = xp.asarray(coeff[sl], dtype=cdtype)
            if check_herm:
                if isinstance(coeff, np.ndarray):
                    hermitian = not np.iscomplexobj(coeff) or not bool(np.any(coeff[sl].imag))
                else:
                    hermitian = not bool(xp.any(coeff_sl.imag))
            else:
                hermitian = False
            with _errors(xp):
                if tag == "btri_side":
                    s_min, s_max = self.side_info[0], self.side_info[1]
                    n_left, n_right, m_edges = s_min, n_edges - s_max, s_max - s_min
                    formed_l = self._form_coefficients(coeff_sl, basis_l, "left", xp, cdtype)
                    formed_r = self._form_coefficients(coeff_sl, basis_r, "right", xp, cdtype)
                    left_edges = _btri_level0(formed_l, n_left, w, btri_bs, xp, retry=mask)
                    right_edges = _btri_level0(formed_r, n_right, w, btri_bs, xp, retry=mask)
                    if basis_m is not None:
                        formed_m = self._form_coefficients(coeff_sl, basis_m, "mid", xp, cdtype)
                        mid_d, mid_u, mid_l = _unpack_btri_mid(formed_m, m_edges, w, btri_bs, xp)
                    else:
                        mid_d = mid_u = mid_l = None
                    result[sl] = _reduce_side_parts(
                        left_edges, right_edges, mid_d, mid_u, mid_l,
                        self.side_info, xp, hermitian=hermitian,
                        uniform_checks=bool(packed_uniform and xp is not np), retry=mask)
                    continue
                if tag == "btri":
                    formed = self._form_coefficients(coeff_sl, basis_p, "main", xp, cdtype)
                    edges = _btri_level0(formed, n_edges, w, btri_bs, xp, retry=mask)
                    if packed_uniform and xp is not np:
                        blocks = _reduce_maybe_uniform(edges, xp, hermitian=hermitian, retry=mask)
                    else:
                        blocks = _reduce(edges, xp, hermitian=hermitian, retry=mask)
                    result[sl] = blocks.reshape(-1, 2, 2, w, w).swapaxes(2, 3).reshape(
                        -1, self.size, self.size)
                    continue
                formed = self._form_coefficients(coeff_sl, basis_p, "main", xp, cdtype)
                if btri_bs:
                    edges = _btri_level0(formed, n_edges, w, btri_bs, xp, retry=mask)
                elif basis_p.ndim == 2:
                    from .block_cuda import diagonal_join
                    edges = diagonal_join(formed, n_edges, w,
                                          tridiag=getattr(self, "_diag_tridiag", False), retry=mask)
                else:
                    edges = formed.reshape(-1, *basis_p.shape[1:])
                if self.side_info is not None:
                    result[sl] = _reduce_side(edges, self.side_info, xp, hermitian=hermitian, retry=mask)
                else:
                    if basis_uniform and xp is not np:
                        # Legacy packed bases ran a btri level-0 join first, so
                        # verify uniformity on the resulting edges. Dense bases
                        # are structurally uniform along the edge axis.
                        trusted = (tag is None and not isinstance(basis, tuple)
                                   and basis_p.ndim > 2 and not btri_bs)
                        blocks = _reduce_maybe_uniform(
                            edges, xp, hermitian=hermitian, trusted=trusted, retry=mask)
                    else:
                        blocks = _reduce(edges, xp, hermitian=hermitian, retry=mask)
                    result[sl] = blocks.reshape(-1, 2, 2, w, w).swapaxes(2, 3).reshape(
                        -1, self.size, self.size)
        return result

    def solve(self, points, energies, *, gpu, check, in_leads, out_leads):
        if check != self.check:
            raise ValueError("Use the check_hermiticity setting used at compilation")
        arguments = dict(check_hermiticity=check, in_leads=in_leads, out_leads=out_leads)
        points = [self._point(p) for p in points]
        energies = [_real("energy", e) for e in energies]
        result = [None] * len(points)
        stats = self.stats = dict(method=self.method, orbitals=self.orbitals,
                                  retained=self.size, points=len(points), fallbacks=0,
                                  lead_groups=0, mode_misses=0, leads_s=0., reduce_s=0., finish_s=0.,
                                  backend="cuda" if gpu else "cpu")

        def retry(indices):
            for i in indices:
                result[i] = _stock(self.system, energies[i], params=points[i], **arguments)
                stats["fallbacks"] += 1

        n_leads = len(self.system.leads)
        leads = list(range(n_leads))

        def _norm_leads(sel):
            if sel is None:
                return leads
            try:
                arr = list(sel)
            except TypeError:
                return None
            out = []
            seen = set()
            for item in arr:
                if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)):
                    return None
                idx = int(item)
                if not (0 <= idx < n_leads) or idx in seen:
                    return None
                seen.add(idx)
                out.append(idx)
            return out

        out_l = _norm_leads(out_leads)
        in_l = _norm_leads(in_leads)
        if out_l is None or in_l is None:
            retry(range(len(points)))
            return result
        full_leads = (out_l == leads and in_l == leads)
        xp = np
        if gpu:
            import cupy as xp
        groups = defaultdict(lambda: defaultdict(list))
        for i, (e, p) in enumerate(zip(energies, points)):
            groups[e][lead_key(p, self.lead_names)].append(i)
        # The chain kernel sees the full batch, including distinct lead groups.
        if self.method == "chain":
            t = perf_counter()
            try:
                ends = self._chains(points, energies, xp)
            except np.linalg.LinAlgError:
                retry(range(len(points)))
                return result
            stats["reduce_s"] += perf_counter()-t
        for energy, by_lead in groups.items():
            if self.method == "local":
                t = perf_counter()
                try:
                    base = self.interior(energy, delay=routing.retry_enabled())
                except np.linalg.LinAlgError:
                    for ids in by_lead.values():
                        retry(ids)
                    continue
                stats["reduce_s"] += perf_counter()-t
            for key, ids in by_lead.items():
                t = perf_counter()
                try:
                    k = (energy, key)
                    if k not in self._modes:
                        value = _contacts(self.system, energy, points[ids[0]], self.interfaces,
                                          self.size, self._sectors)
                        stats["mode_misses"] += 1
                        # Channels and array sizes can change with energy.
                        cost = _contact_bytes(value)
                        if cost <= _MODE_BUDGET:
                            while (self._mode_bytes + cost > _MODE_BUDGET
                                   or len(self._modes) >= 1024):
                                _, (_, removed) = self._modes.popitem(last=False)
                                self._mode_bytes -= removed
                            self._modes[k] = value, cost
                            self._mode_bytes += cost
                    else:
                        self._modes.move_to_end(k)
                        value, _ = self._modes[k]
                    info, corr, rhs, proj, offset = value
                except np.linalg.LinAlgError:
                    retry(ids)
                    continue
                stats["lead_groups"] += 1
                stats["leads_s"] += perf_counter()-t
                t = perf_counter()
                # Channel counts, conservation sectors and lead ordering are
                # identical throughout this group. Build their layout once.
                if full_leads:
                    rhs_s, proj_s, offset_s = rhs, proj, offset
                else:
                    counts = [len(lead.momenta) // 2 for lead in info]
                    starts = np.cumsum([0, *counts])
                    in_cols = (np.concatenate([np.arange(starts[l], starts[l + 1], dtype=np.intp)
                                               for l in in_l])
                               if in_l else np.empty(0, dtype=np.intp))
                    out_rows = (np.concatenate([np.arange(starts[l], starts[l + 1], dtype=np.intp)
                                                for l in out_l])
                                if out_l else np.empty(0, dtype=np.intp))
                    rhs_s = rhs[:, in_cols]
                    proj_s = proj[out_rows, :]
                    offset_s = offset[np.ix_(out_rows, in_cols)]
                if self.method == "local" and len(base) > self.size:
                    # Retained interior orbitals carry no lead correction.
                    extra = len(base) - self.size
                    corr = np.pad(corr, ((0, extra), (0, extra)))
                    rhs_s = np.pad(rhs_s, ((0, extra), (0, 0)))
                    proj_s = np.pad(proj_s, ((0, 0), (0, extra)))
                layout = SMatrix(offset_s, list(info), out_l, in_l, check)
                chunk = max(1, (48 * 2**20) // corr.nbytes)
                for j in range(0, len(ids), chunk):
                    subset = ids[j:j+chunk]
                    if not offset_s.size:
                        data = np.empty((len(subset), offset_s.shape[0], offset_s.shape[1]), complex)
                    else:
                        try:
                            if self.method == "chain":
                                x = np.linalg.solve(ends[subset]-corr, rhs_s[None])
                                data = offset_s - proj_s @ x
                            else:
                                data = self._local(points, subset, base-corr, rhs_s, proj_s, offset_s, xp)
                        except np.linalg.LinAlgError:
                            retry(subset)
                            continue
                    valid = np.isfinite(data).all(axis=(1, 2))
                    if check and offset_s.size:
                        gram = data.conj().swapaxes(1, 2) @ data
                        if len(out_l) == n_leads and len(in_l) == n_leads:
                            valid &= np.max(abs(gram - np.eye(offset_s.shape[1])), axis=(1, 2)) < 1.e-8
                        elif set(out_l) == set(range(n_leads)):
                            valid &= np.max(abs(gram - np.eye(offset_s.shape[1])), axis=(1, 2)) < 1.e-8
                        else:
                            valid &= np.max(np.linalg.eigvalsh(gram), axis=1) <= 1.0 + 1.e-8
                    for i, good, s in zip(subset, valid, data):
                        if good:
                            result[i] = _with_data(layout, s)
                        else:
                            retry([i])
                stats["finish_s"] += perf_counter()-t
        return result

    def interior(self, energy, *, delay=False, with_growth=False):
        """Cache one reduction per energy, including any retained pole orbitals."""
        # Keep raw and repaired complements independent. In particular,
        # an earlier repair must not hide a pole on a diagnostic call.
        key = (energy, "raw") if not delay and not routing.retry_enabled() else energy
        if key not in self._interior:
            keep = self.keep
            while True:
                try:
                    base, growth = _compress(self.h, keep, energy, delay=delay,
                                             first=keep is self.keep)
                except _UnsafeInterior as exc:
                    if not delay or len(keep) + len(exc.orbitals) > 512:
                        raise
                    # Append after the contacts and all variable sites. The
                    # local coefficients need no reindexing or re-evaluation.
                    keep = np.append(keep, exc.orbitals)
                else:
                    break
            self._interior[key] = base, growth
            if len(self._interior) > 8:
                self._interior.popitem(last=False)
        self._interior.move_to_end(key)
        base, growth = self._interior[key]
        if len(base) != self.size and not delay:
            raise np.linalg.LinAlgError("Unsafe invariant interior")
        return (base, growth) if with_growth else base

    def local_matrices(self, points, ids, base, xp, dtype=np.complex128):
        """Assemble a batch on retained sites, without adding lead corrections."""
        dt = np.dtype(dtype)
        if len(base) != self.size:
            block = self.local_matrices(points, ids, base[:self.size, :self.size], xp, dt)
            a = xp.broadcast_to(xp.asarray(base, dtype=dt), (len(ids), *base.shape)).copy()
            a[:, :self.size, :self.size] = block
            return a
        if self.local_sites is not None:
            # Preserve arbitrary nonlinear Python callbacks on the active sites.
            a = np.broadcast_to(base, (len(ids), *base.shape)).copy()
            idx = np.ix_(self.local_slots, self.local_slots)
            fast = getattr(self, "_local_fast", None)
            if fast is not None:
                ons_entries, hop_entries, sites_seq = fast
                lbase = self.local_base
                check = self.check
                for row, i in zip(a, ids):
                    p = points[i]
                    local = lbase.copy()
                    for sl, s_int, fn, pnames in ons_entries:
                        v = fn(sites_seq[s_int], *[p[k] for k in pnames])
                        local[sl, sl] = v
                    for tsl, hsl, tail, head, fn, pnames in hop_entries:
                        v = fn(sites_seq[tail], sites_seq[head], *[p[k] for k in pnames])
                        local[tsl, hsl] = v
                        local[hsl, tsl] = np.conj(v).T if np.ndim(v) == 2 else np.conj(v)
                    if not np.isfinite(local).all():
                        raise ValueError("Invalid local Hamiltonian")
                    if check and not np.allclose(local, local.T.conj(), rtol=0.,
                                                 atol=1e-13 * np.max(abs(local))):
                        raise ValueError("System Hamiltonian is not Hermitian")
                    row[idx] += local - lbase
            else:
                for row, i in zip(a, ids):
                    local = self.system.hamiltonian_submatrix(
                        to_sites=self.local_sites, from_sites=self.local_sites, params=points[i])
                    if local.shape != self.local_base.shape or not np.isfinite(local).all():
                        raise ValueError("Invalid local Hamiltonian")
                    if self.check and not np.allclose(local, local.T.conj(), rtol=0.,
                                                      atol=1e-13*np.max(abs(local))):
                        raise ValueError("System Hamiltonian is not Hermitian")
                    row[idx] += local - self.local_base
            a = xp.asarray(a, dtype=dt)
        else:
            basis = xp.asarray(np.stack([base, *self.slopes]), dtype=dt)
            weights = self.weights([points[i] for i in ids], xp)
            a = (xp.asarray(weights, dtype=dt) @ basis.reshape(len(basis), -1)).reshape(
                len(ids), self.size, self.size)
        return a

    def _local(self, points, ids, base, rhs, proj, offset, xp):
        a = self.local_matrices(points, ids, base, xp)
        b = xp.broadcast_to(xp.asarray(rhs), (len(ids), *rhs.shape))
        with _errors(xp):
            data = xp.asarray(offset) - xp.asarray(proj) @ xp.linalg.solve(a, b)
        return data if xp is np else xp.asnumpy(data)


def compile_sweep(system, *, params, check_hermiticity=True):
    """Compile an immutable finalized Builder with an affine device Hamiltonian.

    Supply a reference mapping of all real scalar device and lead parameters.
    Device callbacks must be deterministic and affine over the sweep domain.
    Compilation evaluates unit shifts and a mixed point, which cannot prove
    the contract. Lead modes are evaluated by Kwant for every distinct energy
    and lead parameter tuple. Use the same check_hermiticity at solve time.
    """
    return CompiledSweep(system, params, check_hermiticity)
