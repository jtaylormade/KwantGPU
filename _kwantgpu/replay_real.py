"""Experimental real FP64 tree reduction with the usual complex contact solve."""
import numpy as np

from .cuda_graph import _Replay, _delta_indices
from .surface_scattering import _couplings


def _maps(plan, energy):
    """Each entry is a constant plus at most one shift or child entry."""
    for level in range(plan.max_depth, -1, -1):
        s, b = plan.s_levels[level], plan.e_levels[level]
        shape = (plan.n_nodes[level], s + b, s + b)
        if level == plan.max_depth:
            base = plan.leaf_base[0].real.copy()
            base.flat[plan.leaf_pad_idx] = 1
            base.flat[plan.leaf_diag_idx] -= energy
            src = np.full(shape, -1, np.int32)
            if plan.entries is None:
                src.flat[plan.leaf_diag_idx] = _delta_indices(plan)
        else:
            # The two slots beyond the child buffer encode zero and one.
            size = plan.n_nodes[level + 1] * plan.e_levels[level + 1]**2
            src = plan.gather_idx[level].reshape(shape).copy()
            base = (src == size + 1).astype(np.float64)
            src[src >= size] = -1
            base.flat[plan.cross_idx[level][0]] = plan.cross_val[level][0].real
        yield s, b, base, src


class _RealReplay(_Replay):
    def _prepare(self, plan, energy, batch, cp):
        eng = plan._transport(cuda=True, precision="float64")
        sigma, _ = eng.leads([plan.reference], np.array([energy]))
        w, counts = _couplings(sigma, eng.sizes, plan.n_contacts, cp)
        self.maps = [(s, b, cp.asarray(base), cp.asarray(src))
                     for s, b, base, src in _maps(plan, energy)]
        self.entries = [(cp.asarray(dst), cp.asarray(src))
                        for dst, src in reversed(plan.entry_maps)]
        self.minus_one = np.array(-1., np.float64)
        self.one = np.array(1., np.float64)
        self.assemble = cp.ElementwiseKernel(
            'raw float64 base, raw int32 src, raw float64 prev, int64 stride, int64 width',
            'float64 value', '''
            long long k = i % stride;
            int p = src[k];
            value = base[k];
            if (p >= 0) value += prev[(i / stride)*width + p];
            ''', 'real_tree_assemble')
        return sigma, w, counts, eng.sizes, plan.n_sites

    def _eliminate(self, cp, blocks, s, b):
        from nvmath.bindings import cublas

        # cuBLAS sees the transpose of each C-order block. Factor A.T and
        # overwrite C.T with X = solve(A.T, C.T). The other two quadrants
        # remain intact for D.T -= B.T @ X. All leading dimensions are d.
        count, d, _ = blocks.shape
        handle = self.blas.handle
        ptr = blocks.data.ptr
        item = blocks.itemsize
        stride = d*d
        pa = cp.arange(count, dtype=cp.uint64) * np.uint64(stride*item) + np.uint64(ptr)
        px = pa + np.uint64(s*d*item)
        piv = cp.empty((count, s), cp.int32)
        info = cp.empty(count, cp.int32)
        cublas.dgetrf_batched(handle, s, pa.data.ptr, d, piv.data.ptr, info.data.ptr, count)
        error = np.zeros(1, np.int32)
        cublas.dgetrs_batched(handle, 0, s, b, pa.data.ptr, d, piv.data.ptr,
                              px.data.ptr, d, error.ctypes.data, count)
        if error[0]:
            raise ValueError(f"Invalid cuBLAS solve argument {error[0]}")
        cublas.dgemm_strided_batched(
            handle, 0, 0, b, b, s, self.minus_one.ctypes.data,
            ptr + s*item, d, stride, ptr + s*d*item, d, stride,
            self.one.ctypes.data, ptr + s*(d+1)*item, d, stride, count)
        diag = cp.abs(cp.diagonal(blocks[:, :s, :s], axis1=1, axis2=2))
        ratio = diag.min(axis=1) / cp.maximum(diag.max(axis=1), np.finfo(float).tiny)
        return ((info != 0) | ~(ratio >= self.pivot_limit)).reshape(len(self.flag), -1).any(axis=1)

    def _reduce(self, cp):
        batch = len(self.delta)
        prev = self.delta
        bad = cp.zeros(len(self.flag), bool)
        for level, (s, b, base, src) in enumerate(self.maps):
            data = self.assemble(base, src, prev, base.size, prev.size // batch,
                                 size=batch*base.size)
            if self.entries:
                dst, col = self.entries[level]
                data.reshape(batch, -1)[:, dst] += self.delta[:, col]
            blocks = data.reshape(batch * len(base), s+b, s+b)
            if s and b:
                bad |= self._eliminate(cp, blocks, s, b)
                out = blocks[:, s:, s:]
                prev = (out + out.transpose(0, 2, 1)) * .5
                del out
            else:
                prev = blocks[:, s:, s:]
            del data, blocks
            if prev.size:
                bad |= (~(cp.abs(prev) <= self.growth_limit)).reshape(len(bad), -1).any(axis=1)
        # _Replay._finish promotes the root to complex128 when subtracting sigma.
        return prev, bad

    def run(self, delta, *, replay=True):
        values = np.asarray(delta)
        if np.iscomplexobj(values):
            raise NotImplementedError("Real tree replay requires real site shifts")
        if values.shape != self.delta.shape or values.dtype.kind not in "iuf":
            raise ValueError(f"Expected real site shifts of shape {self.delta.shape}")
        return super().run(np.ascontiguousarray(values, dtype=np.float64), replay=replay)


def make(plan, energy, batch, budget):
    """Capture a real fixed-Hamiltonian tree and complex lead solve."""
    if (plan.n_basis != 1 or not plan.hermitian or np.iscomplexobj(energy)
            or np.any(plan.basis_csr[0].data.imag)):
        raise NotImplementedError("Expected a fixed real symmetric Hamiltonian and real energy")
    return _RealReplay(plan, float(energy), batch, budget)
