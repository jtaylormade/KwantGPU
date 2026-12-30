"""Reversible contact reductions of a batch of augmented Kwant equations.

Only contact rows have a source. Keep all auxiliary lead unknowns at the
root, so no inverse of a possibly singular outgoing-mode block is required.
For a separator A with coupling B the upward pass needs T = solve(A, B).
Retain only T for waves. The downward substitution is then -T @ psi_ext.
"""
import cupy as cp
import numpy as np
from scipy import sparse

from . import cudss_residual, routing
from .compiled import _chain_layout, _interfaces
from .quadtree import QuadTreePlan, _batched_solve, _eliminate


class _Health:
    def __init__(self, count):
        self.pivot = cp.ones(count)
        self.growth = cp.zeros(count)
        self.flag = cp.zeros(1, dtype='i')

    def update(self, ratio, reduced):
        b = len(self.pivot)
        self.pivot = cp.minimum(self.pivot, ratio.reshape(b, -1).min(axis=1))
        if reduced.size:
            self.growth = cp.maximum(self.growth, cp.abs(reduced).reshape(b, -1).max(axis=1))

    def solve(self, a, b):
        ratio = cp.ones(a.shape[:-2], dtype=cp.float32)
        x = _batched_solve(cp, a, b, self.flag, piv_out=ratio.ravel())
        self.update(ratio, x)
        return x

    def bad(self):
        # getrf singularities also give a zero pivot ratio for that matrix.
        bad = ~((self.pivot >= routing.PIVOT_LIMIT) & (self.growth <= routing.GROWTH_LIMIT))
        return bad | ((self.flag[0] != 0) & ~bad.any())


class _Reduction:
    def __init__(self, group, system, norb):
        # Hold back every matrix entry whose two indices are at the contacts
        # (including overlapping interfaces and all self-energies). This also
        # keeps dense lead couplings out of the geometry and its fill estimate.
        contact = np.r_[group.contact, np.arange(group.n, group.size)]
        held = np.zeros(group.size, bool)
        held[contact] = True
        r, c = divmod(group.keys, group.size)
        keep = held[r] & held[c]
        rows, cols = r[~keep], c[~keep]
        if np.any(rows >= group.n) or np.any(cols >= group.n):
            raise ValueError("Lead couplings outside interfaces")
        pattern = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), (group.n, group.n))
        end = self.prepare(group, system, norb, pattern, rows, cols, np.flatnonzero(~keep))
        self.end = len(end)
        root = np.r_[end, np.arange(group.n, group.size)]
        self.dim = len(root)
        local = np.full(group.size + 1, -1, int)
        local[root] = np.arange(self.dim)
        if np.any(local[contact] < 0) or np.any(local[group.source] < 0):
            raise ValueError("A source would be eliminated")
        self.held = cp.asarray(np.flatnonzero(keep))
        self.inject = cp.asarray(local[r[keep]] * self.dim + local[c[keep]])
        self.src = cp.asarray(local[group.source])
        self.out = cp.asarray(local[group.equations[0].keep])
        self.bytes += 16 * 6 * self.dim**2

    def solve(self, group, kind, data, points, *, real=False):
        count = len(points)
        green = kind == "greens_function"
        tape = None if green else []
        health = _Health(count)
        reduced = self.up(data, tape, health, real)
        a = cp.zeros((count, self.dim, self.dim), complex)
        a[:, :self.end, :self.end] = reduced
        a.reshape(count, -1)[:, self.inject] += data[:, self.held]
        b = cp.zeros((count, self.dim, group.width), complex)
        b[:, self.src] = group.rhs[points].swapaxes(1, 2)
        x = health.solve(a, b)
        bad = health.bad()
        if green:
            # Same relative Frobenius defect as cudss_residual.relative.
            # The contact Schur complement is dense and B has one -1 per column.
            defect = cp.linalg.norm(a @ x - b, axis=(1, 2)) / np.sqrt(group.width)
            return x[:, self.out], defect, bad | ~(defect <= cudss_residual.LIMIT)
        contact = x[:, :self.end]
        if real:
            # Apply the same real matrix to real and imaginary components.
            pair = cp.ascontiguousarray(contact).view(cp.float64)
            psi = self.down(pair, tape, group.n).view(cp.complex128)
        else:
            psi = self.down(contact, tape, group.n)
        if group.size > group.n:
            psi = cp.concatenate((psi, x[:, self.end:]), axis=1)
        psi = cp.ascontiguousarray(psi.swapaxes(1, 2))
        rhs = cp.zeros_like(psi)
        rhs[:, :, group.source_g] = group.rhs[points]
        defect = group.residual(data, psi, rhs)
        group.validate(points, psi, defect, bad)
        result = psi[:, :, :group.n]
        if kind == "ldos":
            from .interior import accumulate
            result = cp.zeros((count, group.n))
            accumulate(psi, result)
            result *= 0.5 / np.pi
        return result, defect, bad


class Chain(_Reduction):
    method = "chain"

    def prepare(self, group, system, norb, pattern, rows, cols, source):
        offsets = np.r_[0, np.cumsum(norb)]
        layout = _chain_layout(system, offsets, [pattern], _interfaces(system, offsets))
        if layout is None:
            raise ValueError("No two-terminal chain")
        w, last, level, counts, slot = layout
        self.width, self.last = w, last
        if np.any(abs(level[rows] - level[cols]) > 1):
            raise ValueError("Off-chain hopping")
        edge = np.minimum(np.minimum(level[rows], level[cols]), last - 1)
        i = (level[rows] - edge) * w + slot[rows]
        j = (level[cols] - edge) * w + slot[cols]
        self.source = cp.asarray(source)
        self.index = cp.asarray((edge * (2*w) + i) * (2*w) + j)
        pad, k = np.where(np.arange(w)[None] >= counts[:, None])
        k += (pad == last) * w
        self.pad = cp.asarray((np.minimum(pad, last - 1) * (2*w) + k) * (2*w) + k)
        self.order = cp.asarray(level * w + slot)
        self.bytes = 16 * last * w*w * 16
        end = np.full(2*w, -1, int)
        ids = np.flatnonzero((level == 0) | (level == last))
        end[slot[ids] + w * (level[ids] == last)] = ids
        return end

    def up(self, data, tape, health, real):
        if real:
            data = data.real
        count, w = len(data), self.width
        edges = cp.zeros((count, self.last * 4 * w*w), data.dtype)
        edges[:, self.index] = data[:, self.source]
        if self.pad.size:
            edges[:, self.pad] = 1
        edges = edges.reshape(count, self.last, 2*w, 2*w)
        while edges.shape[1] > 1:
            n = edges.shape[1]
            left, right = edges[:, :n-1:2], edges[:, 1::2]
            a = left[..., w:, w:] + right[..., :w, :w]
            b = cp.concatenate((left[..., w:, :w], right[..., :w, w:]), axis=-1)
            t = health.solve(a, b)
            if tape is not None:
                tape.append((n, t))
            c = cp.concatenate((left[..., :w, w:], right[..., w:, :w]), axis=-2)
            joined = -(c @ t)
            joined[..., :w, :w] += left[..., :w, :w]
            joined[..., w:, w:] += right[..., w:, w:]
            health.growth = cp.maximum(health.growth, cp.abs(joined).max(axis=(1, 2, 3)))
            edges = cp.concatenate((joined, edges[:, -1:]), axis=1) if n % 2 else joined
        return edges[:, 0]

    def down(self, root, tape, n_orb):
        count, _, modes = root.shape
        w = self.width
        x = root.reshape(count, 2, w, modes)
        for n, t in reversed(tape):
            # Each pair shared one removed slice. An unpaired last edge
            # carried its right endpoint through the upward pass unchanged.
            k = n // 2
            ends = cp.concatenate((x[:, :k], x[:, 1:k+1]), axis=2)
            y = cp.empty((count, n + 1, w, modes), root.dtype)
            y[:, ::2] = x[:, :k+1]
            y[:, 1:2*k:2] = -(t @ ends)
            if n % 2:
                y[:, -1] = x[:, -1]
            x = y
        return x.reshape(count, -1, modes)[:, self.order]


class Tree(_Reduction):
    method = "quadtree"
    packed = True

    def prepare(self, group, system, norb, pattern, rows, cols, source):
        positions = np.asarray([s.pos for s in system.sites])
        tree = QuadTreePlan.from_hamiltonian(pattern, positions, norb=norb,
                                             interfaces=[group.contact])
        self.levels = []
        self.maps = []
        self.bytes = tree._per_sample_bytes(complex)
        leaf = tree.max_depth
        for d in range(leaf + 1):
            size, sep, ext = tree.d_levels[d], tree.s_levels[d], tree.e_levels[d]
            n = tree.n_nodes[d]
            grid = tree.pre_globals[d]
            if d == leaf:
                local = tree.orb_leaf_node[rows] == tree.orb_leaf_node[cols]
                i, j = tree.orb_leaf_slot[rows[local]], tree.orb_leaf_slot[cols[local]]
                dst = (tree.orb_leaf_node[rows[local]] * size + i) * size + j
                src = source[local]
                pad = tree.leaf_pad_idx
                gather = None
            else:
                gather = tree.gather_idx[d]
                dst = tree.cross_idx[d][0]
                tile, pos = divmod(dst, size * size)
                i, j = divmod(pos, size)
                keys = grid[tile, i].astype(np.int64) * group.size + grid[tile, j]
                src = np.searchsorted(group.keys, keys)
                pad = None
            interior = grid[:, :sep].ravel()
            ids = np.flatnonzero(interior >= 0)
            if self.packed and not group.green:
                from .interior_tree import layout
                stride = tree.n_nodes[d+1]*tree.e_levels[d+1]**2 if d < leaf else 0
                order = layout(n, sep, ext, stride, gather, pad, dst, src)
                self.maps.append((n, sep, ext, order))
                upward = ()
            else:
                upward = tuple(cp.asarray(x) if x is not None else None
                               for x in (gather, pad, dst, src))
            self.levels.append((n, size, sep, ext, *upward, cp.asarray(grid[:, sep:]),
                                cp.asarray(ids), cp.asarray(interior[ids])))
            self.bytes += 16 * n * sep * ext
        self.order = cp.asarray(group.contact)
        return group.contact

    def up(self, data, tape, health, real):
        if tape is not None and self.maps:
            from .interior_tree import reduce
            return reduce(self.maps, data, tape, health, real)
        if real:
            data = data.real
        count = len(data)
        for level in reversed(self.levels):
            n, size, sep, ext, gather, pad, dst, src = level[:8]
            if gather is None:
                m = cp.zeros((count, n * size * size), data.dtype)
                m[:, pad] = 1
            else:
                # The two sentinels in the static gather map supply zero
                # off-block entries and unit pivots for padding.
                padded = cp.empty((count, reduced.size // count + 2), data.dtype)
                padded[:, :-2] = reduced.reshape(count, -1)
                padded[:, -2] = 0
                padded[:, -1] = 1
                m = padded[:, gather]
                del padded, reduced
            if dst.size:
                m[:, dst] += data[:, src]
            ratio = cp.ones(count*n, dtype=cp.float32)
            reduced = _eliminate(cp, m.reshape(count, n, size, size), sep, ext,
                                 False, health.flag, piv_out=ratio, retain=tape)
            health.update(ratio, reduced)
            del m
        return reduced[:, 0]

    def down(self, root, tape, n_orb):
        count, _, modes = root.shape
        # All -1 padding indices alias one read-only zero row.
        x = cp.zeros((count, n_orb + 1, modes), root.dtype)
        x[:, self.order] = root
        for level in self.levels:
            sep, ext = level[2:4]
            if sep and ext:
                boundary, valid, orbitals = level[-3:]
                y = -(tape.pop() @ x[:, boundary])
                x[:, orbitals] = y.reshape(count, -1, modes)[:, valid]
        return x[:, :n_orb]
