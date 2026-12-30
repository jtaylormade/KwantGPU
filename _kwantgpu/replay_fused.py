"""Fixed-energy tree replay with direct assembly into cuBLAS storage."""
import numpy as np

from .cuda_graph import _Replay, _delta_indices, _shift_width
from .surface_scattering import _couplings


def _maps(plan, energy):
    """Pack each node as A.T, B.T, C, D for the Schur complement D-C inv(A) B."""
    if plan.n_basis != 1 or not plan.hermitian:
        raise ValueError("Expected a fixed Hermitian tree")
    for depth in range(plan.max_depth, -1, -1):
        s, b = plan.s_levels[depth], plan.e_levels[depth]
        n, d = plan.n_nodes[depth], s + b
        if not b:
            raise NotImplementedError("Tree level without retained orbitals")
        # Negative codes address constants, nonnegative codes address either
        # a real onsite shift at a leaf or a complex child entry at a join.
        if depth == plan.max_depth:
            base = plan.leaf_base[0].flatten()
            base[plan.leaf_pad_idx] = 1
            base[plan.leaf_diag_idx] -= energy
            code = np.full(base.size, -1, np.int32)
            if plan.entries is None:
                code[plan.leaf_diag_idx] = _delta_indices(plan)
            stride = _shift_width(plan)
        else:
            stride = plan.n_nodes[depth+1] * plan.e_levels[depth+1]**2
            code = plan.gather_idx[depth].copy()
            # The original gather uses two extra child entries for 0 and 1.
            # Cross bonds always connect distinct children, hence replace 0.
            code[code == stride] = -1
            code[code == stride+1] = -2
            idx = plan.cross_idx[depth][0]
            base = np.r_[0j, 1+0j, plan.cross_val[depth][0]]
            code[idx] = -3 - np.arange(len(idx), dtype=np.int32)

        slots = np.arange(n*d*d).reshape(n, d, d)
        order = np.concatenate([block.reshape(n, -1) for block in (
            slots[:, :s, :s].swapaxes(1, 2), slots[:, :s, s:].swapaxes(1, 2),
            slots[:, s:, :s], slots[:, s:, s:])], axis=1).ravel()
        if depth == plan.max_depth:
            base = base[order]
        entries = None
        if plan.entries is not None:
            dst, col = plan.entry_maps[depth]
            inverse = np.empty_like(order)
            inverse[order] = np.arange(len(order))
            entries = inverse[dst], col
        yield s, b, n, stride, base, code[order], entries


_CUDA = r"""
#if REAL_TREE
using Scalar = double;
#else
using Scalar = double2;
#endif
extern "C" __global__ void assemble(
    const Scalar* base, const int* code, const double* delta, const Scalar* child,
    Scalar* work, Scalar** pa, Scalar** pb, int size, int stride, int d2, int s2,
    int leaf) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= size) return;
    long long i = (long long)blockIdx.y * size + k;
    long long src = (long long)blockIdx.y * stride;
    int p = code[k];
    Scalar v;
    if (leaf) {
        v = base[k];
        if (p >= 0) {
#if REAL_TREE
            v += delta[src + p];
#else
            v.x += delta[src + p];
#endif
        }
    } else {
        v = p < 0 ? base[-1-p] : child[src + p];
    }
    work[i] = v;
    if (k < size / d2) {
        long long node = (long long)blockIdx.y * (size / d2) + k;
        pa[node] = work + node*d2;
        pb[node] = work + node*d2 + s2;
    }
}

// form (D - product + (D - product)^H)/2 and check every output entry.
// One thread per node also checks LU status and the pivot ratio.
extern "C" __global__ void finish_level(
    const Scalar* work, const Scalar* product, const int* info, Scalar* out,
    int* flag, int group, int count, int s, int b, double growth, double pivot) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int b2 = b*b, d2 = (s+b)*(s+b);
    if (i >= (long long)count*b2) return;
    if (s && i < count) {
        double lo = 1.7976931348623157e308, hi = 0.;
        bool bad = info[i] != 0;
        for (int j = 0; j < s; ++j) {
            Scalar z = work[i*d2 + j*(s+1)];
#if REAL_TREE
            double a = fabs(z);
#else
            double a = hypot(z.x, z.y);
#endif
            bad |= !isfinite(a);
            lo = fmin(lo, a);
            hi = fmax(hi, a);
        }
#if REAL_TREE
        double ratio = lo / fmax(hi, 2.2250738585072014e-308);
        if (bad || !(ratio >= pivot)) atomicExch(flag + i/group, 1);
#else
        float ratio = (float)(lo / fmax(hi, 2.2250738585072014e-308));
        if (bad || !(ratio >= (float)pivot)) atomicExch(flag + i/group, 1);
#endif
    }
    int k = i % b2;
    long long start = (i / b2 + 1)*d2 - b2;
    Scalar a = work[start+k];
    if (s) {
        int t = (k % b)*b + k/b;
        Scalar z = work[start+t], p = product[i], q = product[i-k+t];
#if REAL_TREE
        a = ((a-p) + (z-q)) * 0.5;
#else
        a.x = ((a.x-p.x) + (z.x-q.x)) * 0.5;
        a.y = ((a.y-p.y) - (z.y-q.y)) * 0.5;
#endif
    }
#if REAL_TREE
    if (!(fabs(a) <= growth)) atomicExch(flag + (i/b2)/group, 1);
#else
    if (!(a.x*a.x + a.y*a.y <= growth*growth)) atomicExch(flag + (i/b2)/group, 1);
#endif
    out[i] = a;
}
"""


class _FusedReplay(_Replay):
    real = False

    def _prepare(self, plan, energy, batch, cp):
        eng = plan._transport(cuda=True, precision="float64")
        sigma, _ = eng.leads([plan.reference], np.array([energy]))
        w, counts = _couplings(sigma, eng.sizes, plan.n_contacts, cp)
        if self.real and (np.any(plan.basis_csr[0].data.imag) or np.iscomplexobj(energy)):
            raise ValueError("Real tree requires real device blocks")
        self.levels = [(s, b, n, stride, cp.asarray(base.real if self.real else base), cp.asarray(code),
                        None if entries is None else tuple(map(cp.asarray, entries)))
                       for s, b, n, stride, base, code, entries in _maps(plan, energy)]
        options = (f"-DREAL_TREE={int(self.real)}",)
        self.assemble = cp.RawKernel(_CUDA, "assemble", options=options)
        self.finish_level = cp.RawKernel(_CUDA, "finish_level", options=options)
        dtype = float if self.real else complex
        self.zero = cp.zeros(1, dtype=dtype)
        self.alpha = np.array(1, dtype=dtype)
        self.beta = np.array(0, dtype=dtype)
        return sigma, w, counts, eng.sizes, _shift_width(plan)

    def _step(self, cp, child, s, b, n, stride, base, code, entries):
        from nvmath.bindings import cublas

        if getattr(self, "use_tiles", False) and entries is None:
            from .tree_tile import eligible, step
            if eligible(s, b):
                return step(self, cp, child, s, b, n, stride, base, code)
        batch = len(self.delta)
        count, d2 = batch*n, (s+b)**2
        work = cp.empty((count, d2), base.dtype)
        pa = cp.empty(count, cp.uint64)
        pb = cp.empty_like(pa)
        self.assemble(((code.size+255)//256, batch), (256,),
                      (base, code, self.delta, child, work, pa, pb, np.int32(code.size),
                       np.int32(stride), np.int32(d2), np.int32(s*s),
                       np.int32(child is self.zero)))
        if entries is not None:
            dst, col = entries
            work.reshape(batch, -1)[:, dst] += self.delta[:, col]
        info = cp.empty(count, cp.int32)
        out = cp.empty((count, b, b), base.dtype)
        product = self.zero
        if s:
            handle = self.blas.handle
            piv = cp.empty((count, s), cp.int32)
            if self.real:
                factor, solve, gemm = cublas.dgetrf_batched, cublas.dgetrs_batched, cublas.dgemm_strided_batched
            else:
                factor, solve, gemm = cublas.zgetrf_batched, cublas.zgetrs_batched, cublas.zgemm_strided_batched
            factor(handle, s, pa.data.ptr, s, piv.data.ptr, info.data.ptr, count)
            error = np.zeros(1, np.int32)
            solve(handle, 0, s, b, pa.data.ptr, s, piv.data.ptr, pb.data.ptr, s, error.ctypes.data, count)
            if error[0]:
                raise ValueError(f"Invalid cuBLAS solve argument {error[0]}")
            # X = inv(A) B is already column major. Compute X.T @ C.T
            # into column-major storage for a row-major product C @ X.
            product = cp.empty_like(out)
            ptr = work.data.ptr
            gemm(
                handle, 1, 0, b, b, s, self.alpha.ctypes.data,
                ptr + s*s*work.itemsize, s, d2,
                ptr + s*(s+b)*work.itemsize, s, d2,
                self.beta.ctypes.data, product.data.ptr, b, b*b, count)
        self.finish_level(((out.size+255)//256,), (256,),
                          (work, product, info, out, self.flag, np.int32(count//len(self.flag)), np.int32(count),
                           np.int32(s), np.int32(b), np.float64(self.growth_limit),
                           np.float64(self.pivot_limit)))
        return out

    def _reduce(self, cp):
        child = self.zero
        for level in self.levels:
            child = self._step(cp, child, *level)
        # _Replay._finish incorporates the shared error flag in its result.
        return child, False


class _PackedRealReplay(_FusedReplay):
    """Pack and solve real interiors in FP64. Contacts stay complex."""
    real = True


def make(plan, energy, batch, budget):
    return _FusedReplay(plan, energy, batch, budget)
