"""Experimental two-terminal chain orders, selected by KWANTGPU_CHAIN_ORDER.

'sparse' joins alternate edges using the exact block sparsity of the bonds.
'oneway' folds the two ends into a central slice carrying only open modes.
'auto' chooses an order for FP64 disordered device batches.
Both consume the ordinary dense edge layout (H - E, left-owned diagonals).
"""
from functools import lru_cache

import numpy as np

from . import routing
from .block_cuda import batched_solve, check_bad_flag
from .compiled import _reduce
from .surface import adj, transmissions, _sector_unitarity_bad
from .surface_scattering import _couplings


def select_order(width, edges, batch, bond, packed, low_fp64, chunk_bytes):
    """Route Hermitian FP64 disorder using the matched-budget GPU sweep.

    Packed cyclic reduction already exploits structured slices. On GPUs
    with low FP64 throughput, fewer products can offset its advantage.
    Otherwise the serial order needs wider slices or a large dense batch.
    """
    if width <= 32 or batch < 64 or bond > 4:
        return "cyclic"
    # Four complex128 blocks per dense edge. Very small chunks leave
    # too few independent end slices for the one-way LU calls.
    capacity = chunk_bytes // (64 * edges * width**2)
    if low_fp64:
        if width > 160 and capacity < 32:
            return "cudss"
        if packed and width <= 64 and min(batch, capacity) < 256:
            return "cyclic"
    else:
        if packed and width <= 64 and (width < 48 or batch < 512):
            return "cyclic"
        if (packed or width <= 64) and batch < 256:
            return "cyclic"
    return "oneway"


def bond_width(basis):
    """Smallest supported aligned block containing every coefficient's bonds."""
    w = basis.shape[-1]
    i, j = np.nonzero(np.any(basis[:, :, 1:3], axis=(0, 1, 2)))
    for size in (1, 2, 4, 8):
        if w % size == 0 and np.all(i // size == j // size):
            return size
    return w


@lru_cache(None)
def _kernel(bs, single):
    import cupy as cp
    # One thread per output entry. Both operands are row-major, and the
    # sparse factor is read directly from the dense edge storage.
    return cp.RawKernel(r'''
    #include <cupy/complex.cuh>
    using T = complex<REAL>;
    extern "C" __global__ void product(const T* a, const T* b, T* c,
                                       int w, int cols, int n, int right) {
        int p = blockDim.x * blockIdx.x + threadIdx.x;
        if (p >= n) return;
        int i = p / cols % w, j = p % cols, m = p / (w*cols);
        int k0 = (right ? j : i) / BS * BS;
        T v(0,0);
        #pragma unroll
        for (int k = 0; k < BS; ++k)
            v += a[(m*w+i)*w + k0+k] * b[(m*w+k0+k)*cols + j];
        c[p] = v;
    }
    '''.replace('REAL', 'float' if single else 'double').replace('BS', str(bs)), 'product')


def _product(a, b, bs, xp, right=False):
    if xp is np or bs == a.shape[-1]:
        return a @ b
    c = xp.empty(b.shape, a.dtype)
    _kernel(bs, a.dtype == np.complex64)(
        ((c.size + 255) // 256,), (256,),
        (xp.ascontiguousarray(a), xp.ascontiguousarray(b), c,
         np.int32(a.shape[-1]), np.int32(c.shape[-1]), np.int32(c.size), np.int32(right)))
    return c


def _solve(a, b, xp, flag):
    if xp is np:
        return np.linalg.solve(a, b)
    return batched_solve(a, b, bad_flag=flag)


def _cyclic(tb, edges, sigma, bs=None):
    xp, w = tb.xp, edges.shape[-1]
    if bs is not None:
        n = edges.shape[1] // 2
        a, b = edges[:, :2*n:2], edges[:, 1::2]
        pivot = a[:, :, 3] + b[:, :, 0]
        inv = _solve(pivot, xp.broadcast_to(xp.eye(w, dtype=edges.dtype), pivot.shape),
                     xp, None)
        left = _product(a[:, :, 1], inv, bs, xp)
        right = _product(b[:, :, 2], inv, bs, xp)
        new = xp.empty_like(edges[:, ::2])
        new[:, :n, 0] = a[:, :, 0] - _product(left, a[:, :, 2], bs, xp, True)
        new[:, :n, 1] = -_product(left, b[:, :, 1], bs, xp, True)
        new[:, :n, 2] = adj(new[:, :n, 1])
        new[:, :n, 3] = b[:, :, 3] - _product(right, b[:, :, 1], bs, xp, True)
        if edges.shape[1] % 2:
            new[:, -1] = edges[:, -1]
        edges = new
    blocks = _reduce(edges, xp, hermitian=True)
    ends = blocks.reshape(-1, 2, 2, w, w).swapaxes(2, 3).reshape(-1, 2*w, 2*w)
    if tb.order is not None:
        ends = ends[:, tb.order][:, :, tb.order]
    return transmissions(ends, sigma, tb.sizes, xp)


def _oneway(tb, edges, sigma, bs):
    xp = tb.xp
    n, last, _, w, _ = edges.shape
    dtype = edges.dtype
    flag = None if xp is np else xp.zeros(1, dtype=np.int32)
    # Scatter sector-ordered self energies and modes back to endpoint slots.
    order = xp.arange(2*w) if tb.order is None else tb.order
    shift = xp.zeros((2, len(sigma), w, w), dtype=dtype)
    modes, ranks = [], []
    start = 0
    for side, contact in enumerate(tb.plan.interfaces):
        stop = start + len(contact)
        sizes = [s for s, (lead, _) in zip(tb.sizes, tb.blocks) if lead == side]
        sig = sigma[:, start:stop, start:stop]
        ids = order[start:stop] - side*w
        shift[side][:, ids[:, None], ids] = sig
        mode, counts = _couplings(sig, sizes, len(contact), xp)
        modes.append((ids, mode))
        ranks.append(counts)
        start = stop
    k = max(m.shape[-1] for _, m in modes)
    if not k:
        return xp.zeros((n, len(tb.sizes), len(tb.sizes)), dtype=tb.real_dtype)
    c = xp.zeros((2, n, w, k), dtype=dtype)
    for side, (ids, mode) in enumerate(modes):
        c[side][:, ids, :mode.shape[-1]] = mode
    r = adj(c)
    accum = xp.zeros((2, n, k, k), dtype=dtype)
    d = xp.stack((edges[:, 0, 0], edges[:, -1, 3])) + shift

    solve = _solve
    if getattr(tb, "oneway_kernel", "") in ("recursive", "fused") and xp is not np:
        from .recursive_cuda import batched_solve as recursive_solve

        def solve(a, b, xp, flag):
            return recursive_solve(a, b, flag)

    def step(d, c, r, accum, upper, lower, diag):
        # Eliminate a row of [H-E+Sigma, W; W*, 0]. The lower-right
        # Schur complement is W* G^r W, including the minus sign.
        x = solve(d, xp.concatenate((upper, c), axis=-1), xp, flag)
        rx = r @ x
        update = _product(lower, x, bs, xp)
        return (diag - update[..., :w], -update[..., w:],
                -rx[..., :w], accum - rx[..., w:])

    mid = last // 2
    if (getattr(tb, "oneway_kernel", "") == "fused" and xp is not np and bs in (1, 2, 4, 8)
            and w <= 256 and dtype == np.complex128 and edges.flags.c_contiguous
            and 2*n <= 65535 and edges.size <= np.iinfo(np.int32).max):
        from .oneway_fused import fold
        d, c, r, accum = fold(edges, d, c, r, accum, flag, bs)
    else:
        for i in range(mid):
            a, b = edges[:, i], edges[:, last-1-i]
            d, c, r, accum = step(
                d, c, r, accum, xp.stack((a[:, 1], b[:, 2])),
                xp.stack((a[:, 2], b[:, 1])),
                xp.stack((edges[:, i+1, 0], b[:, 0])))
    if last % 2:
        # Two central slices remain. Fold the left into the right.
        bridge = edges[:, mid]
        dl, cl, rl, al = step(d[0], c[0], r[0], accum[0],
                              bridge[:, 1], bridge[:, 2], d[1])
        d = dl
    else:
        d = d[0] + d[1] - edges[:, mid, 0]
        cl, rl, al = c[0], r[0], accum[0]
    x = solve(d, xp.concatenate((cl, c[1]), axis=-1), xp, flag)
    if flag is not None:
        check_bad_flag(flag)
    g = -(xp.concatenate((rl, r[1]), axis=-2) @ x)
    g[:, :k, :k] += al
    g[:, k:, k:] += accum[1]
    # Extend S by -I on padded channels. Their reflection deficits vanish.
    s = 1j * g - xp.eye(2*k, dtype=dtype)
    masks = []
    for side, counts in enumerate(ranks):
        ends = xp.asarray(counts.cumsum(axis=1))
        cols = xp.arange(2*k) - side*k
        masks.append((cols >= (ends - xp.asarray(counts))[:, :, None]) &
                     (cols < ends[:, :, None]))
    mask = xp.concatenate(masks, axis=1).astype(tb.real_dtype)
    result = mask @ (abs(s)**2) @ mask.swapaxes(1, 2)
    idx = xp.arange(len(tb.sizes))
    result[:, idx, idx] = mask.sum(axis=2) - result[:, idx, idx]
    return result


def evaluate(tb, edges, sigma):
    """Isolate failed pivots by bisection only on the exceptional path."""
    xp = tb.xp
    fn = _cyclic if tb.chain_order == 'sparse' else _oneway
    try:
        values = fn(tb, edges, sigma, tb.bond_width)
    except (np.linalg.LinAlgError, ArithmeticError):
        if not routing.retry_enabled():
            # The one-way LU returns one failure bit for the entire chunk.
            return xp.full((len(edges), len(tb.sizes), len(tb.sizes)), np.nan, tb.real_dtype)
        if len(edges) == 1:
            tb.order_retries += 1
            return _cyclic(tb, edges, sigma)
        mid = len(edges) // 2
        return xp.concatenate([evaluate(tb, edges[sl], sigma if len(sigma) == 1 else sigma[sl])
                               for sl in (slice(None, mid), slice(mid, None))])
    if not routing.retry_enabled():
        return values  # The caller checks the full grid and reports global indices.
    bad = _sector_unitarity_bad(values, xp, 1e-4 if edges.dtype == np.complex64 else 1e-9)
    if bool(bad.any()):
        ids = xp.flatnonzero(bad)
        tb.order_retries += len(ids)
        values[ids] = _cyclic(tb, edges[ids], sigma if len(sigma) == 1 else sigma[ids])
    return values
