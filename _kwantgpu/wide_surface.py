"""Batched retarded lead self-energies for square, spin-mixing contacts."""
from concurrent.futures import ThreadPoolExecutor
import os

import kwant
import numpy as np
from scipy.linalg.lapack import zggev as _zggev

from .compiled import _errors


def _adj(a):
    return a.swapaxes(-1, -2).conj()


def _solve_batch(xp, a, b):
    """Batched solve through the sync-free cuBLAS path on GPU."""
    if xp is np:
        return xp.linalg.solve(a, b)
    from .block_cuda import batched_solve_native
    return batched_solve_native(a, b, bad_flag=None)


def _weights(nodes):
    """Polynomial extrapolation from the upper half plane to zero."""
    k = len(nodes)
    return np.linalg.solve(np.vander(nodes, k, increasing=True).T, np.eye(k)[0])


# Complex nodes keep the extrapolation weights small. Both approximations
# use only retarded probes. There is no finite eta in the output Hamiltonian.
def _rule(k, radius, steps):
    nodes = np.exp(1j * np.pi * (np.arange(k) + .5) / k)
    weights = np.stack((_weights(nodes), np.r_[_weights(nodes[:-1]), 0]))
    return nodes * radius, weights, steps


_FIRST = _rule(3, 1.25e-5, 25)
_RETRY = _rule(5, 8.e-6, 26)
_POLISH_STEPS = 12
_POLISH_LIMIT = 1.e-6
_EIG_WORKERS = min(4, max(1, (os.cpu_count() or 1)))
_POOL = None


def _get_pool():
    global _POOL
    if _POOL is None and _EIG_WORKERS > 1:
        _POOL = ThreadPoolExecutor(max_workers=_EIG_WORKERS)
    return _POOL


def _pair_leads(h, b):
    """Group adjacent reversed contacts with identical cell and adjoint hopping."""
    forward, reverse = [], []
    for i in range(len(h)):
        if (forward and reverse[-1] == -1 and np.array_equal(h[i-1], h[i])
                and np.array_equal(b[i-1].conj().T, b[i])):
            reverse[-1] = i
        else:
            forward.append(i)
            reverse.append(-1)
    return np.asarray(forward), np.asarray(reverse)


def _detect_btri_bs(hg, bg, h0, b0, xp):
    """Detect largest block size bs in 1..4 where h is block-tridiagonal and b is block-diagonal."""
    n, w, _ = hg.shape
    for bs in (4, 3, 2, 1):
        if w % bs:
            continue
        nb = w // bs
        if 3 * nb * bs * bs * 16 > 48 * 1024:
            continue
        diag_mask = np.eye(nb, dtype=bool)
        tri_mask = np.abs(np.arange(nb)[:, None] - np.arange(nb)[None, :]) <= 1
        if h0 is not None and b0 is not None:
            hb0 = h0.reshape(nb, bs, nb, bs).transpose(0, 2, 1, 3)
            bb0 = b0.reshape(nb, bs, nb, bs).transpose(0, 2, 1, 3)
            if np.any(bb0[~diag_mask]) or np.any(hb0[~tri_mask]):
                continue
        dm = xp.asarray(~diag_mask)
        tm = xp.asarray(~tri_mask)
        bb = bg.reshape(n, nb, bs, nb, bs).transpose(0, 1, 3, 2, 4)
        hb = hg.reshape(n, nb, bs, nb, bs).transpose(0, 1, 3, 2, 4)
        if not bool(xp.any(bb[:, dm])) and not bool(xp.any(hb[:, tm])):
            return bs
    return 0


def _real_decimate(hg, bg, steps, xp, btri_bs=0, *, decimate_fp32=False):
    """Run real-axis doubling for Hermitian leads, returning (L, R, a, d)."""
    use_fp32 = (decimate_fp32 and xp is not np)
    use_cuda = (xp is not np)
    if use_fp32:
        hg = xp.asarray(hg, dtype=xp.complex64)
        bg = xp.asarray(bg, dtype=xp.complex64)
    half = np.float32(0.5) if use_fp32 else 0.5
    n, w, _ = hg.shape
    bad_flag = None
    mm = None
    if use_cuda:
        from .block_cuda import batched_solve, check_bad_flag, fp64_matmul as mm
        bad_flag = xp.zeros((1,), dtype=np.int32)
    if btri_bs > 0 and use_cuda:
        from .block_cuda import block_tridiag_lead0
        L, R, a, d, ok0 = block_tridiag_lead0(hg, bg, btri_bs)
        if not bool(xp.all(ok0 == 1)):
            bad = xp.flatnonzero(ok0 == 0)
            hb, bb = hg[bad], bg[bad]
            ab = _adj(bb)
            yb = batched_solve(-hb, xp.concatenate((bb, ab), axis=-1), bad_flag=bad_flag)
            y1, y2 = yb[:, :, :w], yb[:, :, w:]
            plus = ab @ y1
            minus = bb @ y2
            lb = half * (plus + _adj(plus))
            rb = half * (minus + _adj(minus))
            L[bad] = lb
            R[bad] = rb
            a[bad] = ab @ y2
            d[bad] = -hb - lb - rb
        start = 1
    else:
        d = -hg.copy()
        a = _adj(bg).copy()
        L = xp.zeros_like(a)
        R = xp.zeros_like(a)
        start = 0
    use_split_gemm = (use_cuda and w >= 32)
    for _ in range(start, steps):
        c = _adj(a)
        rhs = xp.concatenate((c, a), axis=-1)
        Y = batched_solve(d, rhs, bad_flag=bad_flag) if use_cuda else xp.linalg.solve(d, rhs)
        if use_split_gemm:
            # a @ [y1 | y2] gives both the plus update and the next coupling.
            a_y = mm(a, Y)
            plus = a_y[:, :, :w]
            minus = mm(c, Y[:, :, w:])
            a = a_y[:, :, w:]
        else:
            update = xp.concatenate((a, c), axis=-2) @ Y
            plus, minus = update[:, :w, :w], update[:, w:, w:]
            a = update[:, :w, w:]
        L += half * (plus + _adj(plus))
        R += half * (minus + _adj(minus))
        d = -hg - L - R
    if use_cuda:
        check_bad_flag(bad_flag)
    if use_fp32:
        return (L.astype(xp.complex128), R.astype(xp.complex128),
                a.astype(xp.complex128), d.astype(xp.complex128))
    return L, R, a, d


def _eig_single_T(T, r):
    """Solve a single symplectic 2r x 2r transfer matrix T on CPU."""
    try:
        vals, vecs = np.linalg.eig(T)
        J = -np.sum(vecs[r:].conj() * vecs[:r], axis=0).imag
        on_circle = np.abs(np.abs(vals) - 1.0) <= 1.e-5
        plus = np.where(on_circle, J > 0.0, np.abs(vals) < 1.0)
        if (np.count_nonzero(plus) != r
                or np.any(np.abs(J[on_circle]) <= 1.e-7)):
            return False, None, None
        p_plus = vecs[:, plus]
        p_minus = vecs[:, ~plus]
        X = np.linalg.solve(p_plus[r:].T, p_plus[:r].T).T
        Y = np.linalg.solve(p_minus[:r].T, p_minus[r:].T).T
        if not (np.isfinite(X).all() and np.isfinite(Y).all()):
            return False, None, None
        gx = np.linalg.eigvalsh(1j * (X - X.conj().T))
        gy = np.linalg.eigvalsh(1j * (Y - Y.conj().T))
        if (gx[0] < -1.e-10 * max(1.0, float(np.max(abs(X))))
                or gy[0] < -1.e-10 * max(1.0, float(np.max(abs(Y))))):
            return False, None, None
        return True, X, Y
    except np.linalg.LinAlgError:
        return False, None, None


def _eig_T_chunk(args):
    """Batched symplectic eigensolve for a (m_c, 2r, 2r) transfer-matrix chunk on CPU."""
    grp_idx, T_chunk = args
    m_c, two_r, _ = T_chunk.shape
    r = two_r // 2
    try:
        vals, vecs = np.linalg.eig(T_chunk)
    except np.linalg.LinAlgError:
        return [(int(grp_idx[j]), *_eig_single_T(T_chunk[j], r)) for j in range(m_c)]
    J = -np.sum(vecs[:, r:].conj() * vecs[:, :r], axis=1).imag
    abs_v = np.abs(vals)
    on_circle = np.abs(abs_v - 1.0) <= 1.e-5
    plus = np.where(on_circle, J > 0.0, abs_v < 1.0)
    good = (np.all(np.isfinite(vals), axis=1)
            & (np.count_nonzero(plus, axis=1) == r)
            & ~np.any(on_circle & (np.abs(J) <= 1.e-7), axis=1))
    out = [(int(grp_idx[j]), False, None, None) for j in np.flatnonzero(~good)]
    good_ids = np.flatnonzero(good)
    if not len(good_ids):
        return out
    vg = vecs[good_ids]
    pg = plus[good_ids]
    mg = len(good_ids)
    idx_p = np.argwhere(pg)[:, 1].reshape(mg, r)
    idx_m = np.argwhere(~pg)[:, 1].reshape(mg, r)
    p_plus = np.take_along_axis(vg, idx_p[:, None, :], axis=2)
    p_minus = np.take_along_axis(vg, idx_m[:, None, :], axis=2)
    try:
        X = np.linalg.solve(p_plus[:, r:].swapaxes(1, 2),
                            p_plus[:, :r].swapaxes(1, 2)).swapaxes(1, 2)
        Y = np.linalg.solve(p_minus[:, :r].swapaxes(1, 2),
                            p_minus[:, r:].swapaxes(1, 2)).swapaxes(1, 2)
        fin = np.isfinite(X).all(axis=(1, 2)) & np.isfinite(Y).all(axis=(1, 2))
        causal = np.zeros(mg, bool)
        fin_ids = np.flatnonzero(fin)
        if len(fin_ids):
            Xf, Yf = X[fin_ids], Y[fin_ids]
            gx = np.linalg.eigvalsh(1j * (Xf - Xf.swapaxes(1, 2).conj()))
            gy = np.linalg.eigvalsh(1j * (Yf - Yf.swapaxes(1, 2).conj()))
            sx = np.maximum(1.0, np.max(np.abs(Xf), axis=(1, 2)))
            sy = np.maximum(1.0, np.max(np.abs(Yf), axis=(1, 2)))
            causal[fin_ids] = (gx[:, 0] >= -1.e-10 * sx) & (gy[:, 0] >= -1.e-10 * sy)
        for k, j in enumerate(good_ids):
            if causal[k]:
                out.append((int(grp_idx[j]), True, X[k], Y[k]))
            else:
                out.append((int(grp_idx[j]), False, None, None))
    except np.linalg.LinAlgError:
        for k, j in enumerate(good_ids):
            pp, pm = p_plus[k], p_minus[k]
            try:
                Xk = np.linalg.solve(pp[r:].T, pp[:r].T).T
                Yk = np.linalg.solve(pm[:r].T, pm[r:].T).T
                if not (np.isfinite(Xk).all() and np.isfinite(Yk).all()):
                    out.append((int(grp_idx[j]), False, None, None))
                    continue
                gxk = np.linalg.eigvalsh(1j * (Xk - Xk.conj().T))
                gyk = np.linalg.eigvalsh(1j * (Yk - Yk.conj().T))
                if (gxk[0] < -1.e-10 * max(1.0, float(np.max(abs(Xk))))
                        or gyk[0] < -1.e-10 * max(1.0, float(np.max(abs(Yk))))):
                    out.append((int(grp_idx[j]), False, None, None))
                    continue
                out.append((int(grp_idx[j]), True, Xk, Yk))
            except np.linalg.LinAlgError:
                out.append((int(grp_idx[j]), False, None, None))
    return out


def _eig_generalized_M(mh, r):
    """Solve the O(1) symplectic generalized pencil P v = lambda Q v for a reduced M."""
    r_max = mh.shape[0] // 2
    c = mh[:r, :r]
    A = mh[r_max:r_max + r, :r]
    B = mh[r_max:r_max + r, r_max:r_max + r]
    P = np.zeros((2 * r, 2 * r), complex, order="F")
    Q = np.zeros((2 * r, 2 * r), complex, order="F")
    idx = np.arange(r)
    P[idx, idx] = 1.0
    P[:r, r:] = -B
    P[r:, r:] = A.conj().T
    Q[:r, :r] = A
    Q[r:, :r] = -c
    Q[r + idx, r + idx] = 1.0
    alpha, beta, _, vecs, _, info = _zggev(
        P, Q, compute_vl=0, compute_vr=1, overwrite_a=1, overwrite_b=1)
    if info != 0:
        return False, None, None
    with np.errstate(divide="ignore", invalid="ignore"):
        vals = alpha / beta
    if np.any(np.isnan(vals)) or not np.isfinite(vecs).all():
        return False, None, None
    J = -np.sum(vecs[r:].conj() * vecs[:r], axis=0).imag
    abs_v = np.abs(vals)
    on_circle = np.isfinite(abs_v) & (np.abs(abs_v - 1.0) <= 1.e-5)
    plus = np.where(on_circle, J > 0.0, np.isfinite(abs_v) & (abs_v < 1.0))
    if np.count_nonzero(plus) != r or np.any(on_circle & (np.abs(J) <= 1.e-7)):
        return False, None, None
    pp = vecs[:, plus]
    pm = vecs[:, ~plus]
    try:
        X = np.linalg.solve(pp[r:].T, pp[:r].T).T
        Y = np.linalg.solve(pm[:r].T, pm[r:].T).T
        if not (np.isfinite(X).all() and np.isfinite(Y).all()):
            return False, None, None
        gx = np.linalg.eigvalsh(1j * (X - X.conj().T))
        gy = np.linalg.eigvalsh(1j * (Y - Y.conj().T))
        if (gx[0] < -1.e-10 * max(1.0, float(np.max(abs(X))))
                or gy[0] < -1.e-10 * max(1.0, float(np.max(abs(Y))))):
            return False, None, None
        return True, X, Y
    except np.linalg.LinAlgError:
        return False, None, None


def _solve_reduced_eig(items):
    """Solve symplectic generalized pencils from (lead_idx, M, r) tuples on CPU."""
    results = []
    for lead_idx, mh, r in items:
        if r == 0:
            results.append((int(lead_idx), True, None, None))
            continue
        results.append((int(lead_idx), *_eig_generalized_M(mh, r)))
    return results


def _submit_eig_chunks(chunks, fallback_items, *, overlap=False):
    """Submit (grp_idx, T_chunk) and generalized-pencil chunks across up to 4 threads."""
    gen_chunks = []
    if fallback_items:
        # Keep small generalized batches together to avoid GIL thrashing while
        # overlapping with GPU device reduction.
        if len(fallback_items) <= 24:
            gen_chunks = [fallback_items]
        else:
            n_g = min(_EIG_WORKERS, max(2, len(fallback_items) // 16))
            cs = (len(fallback_items) + n_g - 1) // n_g
            gen_chunks = [fallback_items[i:i + cs] for i in range(0, len(fallback_items), cs)]
    pool = _get_pool()
    total = len(chunks) + len(gen_chunks)
    if pool is None or total == 0 or (not overlap and total <= 1):
        res = []
        for ch in chunks:
            res.extend(_eig_T_chunk(ch))
        for gch in gen_chunks:
            res.extend(_solve_reduced_eig(gch))
        return None, res
    futures = [pool.submit(_eig_T_chunk, ch) for ch in chunks]
    futures.extend(pool.submit(_solve_reduced_eig, gch) for gch in gen_chunks)
    return futures, None


def _map_parallel(fn, items, min_chunk=8):
    pool = _get_pool()
    if pool is None or len(items) < 2 * min_chunk:
        return fn(items)
    n_workers = min(_EIG_WORKERS, max(1, len(items) // min_chunk))
    size = (len(items) + n_workers - 1) // n_workers
    chunks = [items[i:i+size] for i in range(0, len(items), size)]
    res = []
    for part in pool.map(fn, chunks):
        res.extend(part)
    return res


def _submit_parallel(fn, items, min_chunk=8):
    pool = _get_pool()
    if pool is None or len(items) < 2 * min_chunk:
        return None, fn(items)
    n_workers = min(_EIG_WORKERS, max(1, len(items) // min_chunk))
    size = (len(items) + n_workers - 1) // n_workers
    chunks = [items[i:i+size] for i in range(0, len(items), size)]
    futures = [pool.submit(fn, c) for c in chunks]
    return futures, None


def _doubling(h, b, xp, retry):
    """Eliminate every other cell, accumulating both orientations together."""
    n, w, _ = h.shape
    nodes, weights, steps = _RETRY if retry else _FIRST
    k = len(nodes)
    use_cuda = (xp is not np)
    if use_cuda:
        from .block_cuda import batched_solve_native
        dummy_flag = xp.zeros((1,), dtype=np.int32)
        def _solve(mat, rhs):
            return batched_solve_native(mat, rhs, bad_flag=dummy_flag)
    else:
        _solve = xp.linalg.solve

    def largest(a):
        return xp.max(abs(a), axis=(-1, -2))

    scale = xp.maximum(largest(h), largest(b))
    z = xp.asarray(nodes)[:, None] * scale
    d = (z[..., None, None] * xp.eye(w) - h).reshape(-1, w, w)
    a, c = xp.tile(_adj(b), (k, 1, 1)), xp.tile(b, (k, 1, 1))
    left, right = xp.zeros_like(d), xp.zeros_like(d)
    m = d.shape[0]
    rhs_buf = xp.empty((m, w, 2 * w), dtype=d.dtype)
    ac_buf = xp.empty((m, 2 * w, w), dtype=d.dtype)
    # One pivoted solve and one batched GEMM per doubling. Keep all probes
    # and independent leads in the same batch to amortize launch overhead.
    for _ in range(steps):
        rhs_buf[:, :, :w] = c
        rhs_buf[:, :, w:] = a
        xy = _solve(d, rhs_buf)
        ac_buf[:, :w, :] = a
        ac_buf[:, w:, :] = c
        update = ac_buf @ xy
        plus, minus = update[:, :w, :w], update[:, w:, w:]
        left += plus
        right += minus
        d -= plus + minus
        a, c = update[:, :w, w:], update[:, w:, :w]

    tail = xp.maximum(largest(a), largest(c)).reshape(k, n).max(axis=0)
    weights = xp.asarray(weights)

    def project(values, coupling):
        fine, coarse = (weights @ values.reshape(k, -1)).reshape(2, n, w, w)
        backward = _adj(coupling)
        residual = fine - backward @ _solve(-h-fine, coupling)
        if retry:
            # Damped Dyson iterations reduce roundoff for modes near the
            # band center. Keep the same residual and extrapolation tests.
            for _ in range(10):
                fine -= .5 * residual
                residual = fine - backward @ _solve(-h-fine, coupling)
        valid = ((scale > 0) & (tail <= 1.e-12 * scale)
                 & (largest(fine-coarse) <= 1.e-7 * scale)
                 & (largest(residual) <= 1.e-11 * scale))
        return fine, valid

    return project(left, b), project(right, _adj(b))




def _polish(xp, residual, s, r, h, c, scale, *, tol=1.e-11, max_steps=_POLISH_STEPS):
    """Damped Dyson steps with depth-2 Anderson mixing on the few near misses.

    The plain damped iteration contracts slowly for modes near a threshold.
    Mixing the last two steps converges in about three. The caller applies
    the same strict residual gate afterwards, so a failed polish only costs time.
    """
    def relative(res):
        return xp.asnumpy(xp.max(abs(res), axis=(-1, -2)) / scale)

    m, count = 2, len(s)
    err = relative(r)
    xs, fs = [s], [-.5 * r]
    for _ in range(max_steps):
        f = fs[-1]
        depth = min(m, len(fs) - 1)
        if depth:
            d_f = xp.stack([fs[-i] - fs[-i-1] for i in range(1, depth + 1)],
                           axis=-1).reshape(count, -1, depth)
            d_x = xp.stack([xs[-i] - xs[-i-1] for i in range(1, depth + 1)],
                           axis=-1).reshape(count, -1, depth)
            # Elementwise reductions beat a skinny batched GEMM by 30x here.
            d_fc = d_f.conj()
            gram = (d_fc[..., :, None] * d_f[..., None, :]).sum(axis=1)
            rhs = (d_fc * f.reshape(count, -1, 1)).sum(axis=1)[..., None]
            gram += (1.e-12 * xp.max(abs(gram), axis=(-1, -2))[:, None, None] + 1.e-300) * xp.eye(depth)
            gamma = _solve_batch(xp, gram, rhs)
            s = s + f - ((d_x + d_f) @ gamma).reshape(s.shape)
        else:
            s = s + f
        r = residual(s, h, c)
        err = relative(r)
        xs.append(s)
        fs.append(-.5 * r)
        if np.all(err <= tol):
            break
    return s, err


class _CompressedJob:
    """In-flight compressed real-axis lead solve so CPU eig overlaps GPU work."""

    def __init__(self, h, b, forward, reverse, xp, *, steps=7, btri_bs=None,
                 hermitian=False, overlap=False, is_gpu=False, decimate_fp32=False):
        self.h = h
        self.b = b
        self.is_gpu = is_gpu
        self.decimate_fp32 = bool(decimate_fp32 and xp is not np)
        self._steps = steps
        self._btri_bs = btri_bs
        self._hermitian = hermitian
        self.forward = forward
        self.reverse = reverse
        self.xp = xp
        self.output = xp.empty(h.shape, dtype=complex)
        self.bad = np.ones(len(h), bool)
        self._pending = None
        self._done = False
        self._prepare(steps, btri_bs, hermitian, overlap)

    def _fallback_solve(self, ids, back, retry=False):
        xp, h, b = self.xp, self.h, self.b
        h_sub = h[xp.asarray(ids)] if self.is_gpu else xp.asarray(h[ids])
        b_sub = b[xp.asarray(ids)] if self.is_gpu else xp.asarray(b[ids])
        try:
            with _errors(xp):
                first, second = _doubling(h_sub, b_sub, xp, retry)
        except np.linalg.LinAlgError:
            if len(ids) > 1:
                mid = len(ids) // 2
                self._fallback_solve(ids[:mid], back[:mid], retry)
                self._fallback_solve(ids[mid:], back[mid:], retry)
            return
        for idx, (sigma, ok) in ((ids, first), (back, second)):
            use = np.flatnonzero(idx >= 0)
            if retry:
                use = use[self.bad[idx[use]]]
            if len(use):
                self.output[xp.asarray(idx[use])] = sigma[xp.asarray(use)]
                self.bad[idx[use]] = ~(ok if xp is np else xp.asnumpy(ok))[use]
        if not retry:
            retry_pair = self.bad[ids]
            has_back = back >= 0
            retry_pair[has_back] |= self.bad[back[has_back]]
            failed = np.flatnonzero(retry_pair)
            if len(failed):
                self._fallback_solve(ids[failed], back[failed], True)

    def _prepare(self, steps, btri_bs, hermitian, overlap):
        xp, h, b = self.xp, self.h, self.b
        ids, back = self.forward, self.reverse
        n, w = len(ids), h.shape[1]
        if xp is np:
            self._done = True
            return

        # Only run the compressed real-axis path for Hermitian leads with w >= 12
        # where the rank reduction strongly outweighs the compression overhead.
        budget = min(2**31, xp.cuda.runtime.memGetInfo()[0] // 4)
        chunk = max(1, budget // (128 * w * w * 16))
        if len(ids) > chunk:
            # Multi-chunk batches fall back to synchronous per-chunk execution.
            for j in range(0, len(ids), chunk):
                self._run_chunk(ids[j:j+chunk], back[j:j+chunk], steps, btri_bs, hermitian, False)
            return
        # Leads the compressed path rejects always reach result(), which runs
        # complex doubling before any Kwant mode solve.
        self._run_chunk(ids, back, steps, btri_bs, hermitian, overlap)

    def _run_chunk(self, ids, back, steps, btri_bs, hermitian, overlap):
        xp, h, b = self.xp, self.h, self.b
        n, w = len(ids), h.shape[1]
        if self.is_gpu:
            id_g = xp.asarray(ids)
            hg = h[id_g]
            bg = b[id_g]
        else:
            hg = xp.asarray(h[ids])
            bg = xp.asarray(b[ids])
        scale = xp.maximum(xp.max(abs(hg), axis=(-1, -2)),
                           xp.max(abs(bg), axis=(-1, -2)))
        if not hermitian:
            herm_ok = (xp.max(abs(hg - _adj(hg)), axis=(-1, -2)) <= 1.e-13 * scale) & (scale > 0)
            if not bool(xp.all(herm_ok)):
                return
        elif not bool(xp.all(scale > 0)):
            return

        if btri_bs is None:
            h0 = None if self.is_gpu else h[ids[0]]
            b0 = None if self.is_gpu else b[ids[0]]
            btri_bs = _detect_btri_bs(hg, bg, h0, b0, xp)
            self._btri_bs = btri_bs
        try:
            with _errors(xp):
                L, R, a, d = _real_decimate(
                    hg, bg, steps, xp, btri_bs, decimate_fp32=self.decimate_fp32)
        except np.linalg.LinAlgError:
            return
        fp32_dec = self.decimate_fp32
        closed_tol = 1.e-6 if fp32_dec else 1.e-12
        recon_tol = 1.e-4 if fp32_dec else 1.e-10
        sv_tol = 1.e-5 if fp32_dec else 1.e-11
        tail = xp.max(abs(a), axis=(-1, -2))
        closed_mask = (tail <= closed_tol * scale)
        closed_h = xp.asnumpy(closed_mask)

        # Closed leads need no compression or eigensolve.
        closed_local = np.flatnonzero(closed_h)
        if len(closed_local):
            cl_g = xp.asarray(closed_local)
            self._verify_and_store(ids[closed_local], back[closed_local],
                                   hg[cl_g], bg[cl_g], scale[cl_g], L[cl_g], R[cl_g])

        open_local = np.flatnonzero(~closed_h)
        if not len(open_local):
            return
        op_g = xp.asarray(open_local)
        a_op, d_op = a[op_g], d[op_g]
        L_op, R_op = L[op_g], R[op_g]
        hg_op, bg_op, sc_op = hg[op_g], bg[op_g], scale[op_g]
        sc_op_h = xp.asnumpy(sc_op)

        # Randomized range finder with fast CUDA MGS2 (no cuSOLVER SVD/QR).
        q = min(w, 16 if w <= 32 else (20 if w <= 48 else (24 if w <= 96 else 32)))
        rng = np.random.default_rng(12345)
        om = xp.asarray(rng.standard_normal((w, q)) + 1j * rng.standard_normal((w, q)))
        from .block_cuda import mgs2_columns
        U = mgs2_columns(a_op @ om, tol=1.e-13)
        B = _adj(U) @ a_op
        recon = xp.max(abs(a_op - U @ B), axis=(-1, -2))
        # Roundoff leaves a floor of a few 1e-12 in the discarded singular
        # values. The strict Dyson residual gate decides what is accepted.
        recon_ok = xp.asnumpy(recon <= recon_tol * sc_op)
        good_open = np.flatnonzero(recon_ok)
        if not len(good_open):
            return
        go_g = xp.asarray(good_open)
        U, B = U[go_g], B[go_g]
        d_op = d_op[go_g]
        L_op, R_op = L_op[go_g], R_op[go_g]
        hg_op, bg_op, sc_op = hg_op[go_g], bg_op[go_g], sc_op[go_g]
        sc_op_h = sc_op_h[good_open]
        ids_op = ids[open_local[good_open]]
        back_op = back[open_local[good_open]]

        # Compute right basis on GPU without squaring the condition number, then
        # run batched CPU SVD on the small (m, q, q) factor Rm.
        V = mgs2_columns(_adj(B), tol=1.e-14)
        Rm = B @ V
        Rh = xp.asnumpy(Rm)
        try:
            pool = _get_pool()
            if pool is not None and len(Rh) >= 32:
                cs = (len(Rh) + _EIG_WORKERS - 1) // _EIG_WORKERS
                parts = list(pool.map(np.linalg.svd, [Rh[i:i + cs] for i in range(0, len(Rh), cs)]))
                Ub = np.concatenate([p[0] for p in parts], axis=0)
                sv = np.concatenate([p[1] for p in parts], axis=0)
                Vh = np.concatenate([p[2] for p in parts], axis=0)
            else:
                Ub, sv, Vh = np.linalg.svd(Rh)
        except np.linalg.LinAlgError:
            return
        active = sv > sv_tol * sc_op_h[:, None]
        ranks = active.sum(axis=1).astype(np.intp)
        r_max = int(ranks.max())
        if r_max == 0:
            self._verify_and_store(ids_op, back_op, hg_op, bg_op, sc_op, L_op, R_op)
            return

        # Reconstruct (u_r, v_r) on GPU with no 1 / sqrt(sv) division.
        sv_r = xp.asarray(np.ascontiguousarray(sv[:, :r_max]))
        Ub_r = xp.asarray(np.ascontiguousarray(Ub[:, :, :r_max]))
        Vh_r = xp.asarray(np.ascontiguousarray(Vh[:, :r_max, :]))
        act_r = xp.asarray(np.ascontiguousarray(active[:, :r_max]))
        sq = xp.where(act_r, xp.sqrt(sv_r), 0.0)
        u_r = (U @ Ub_r) * sq[:, None, :]
        v_r = (V @ _adj(Vh_r)) * sq[:, None, :]
        uv = xp.concatenate((u_r, v_r), axis=-1)
        try:
            with _errors(xp):
                M = _adj(uv) @ _solve_batch(xp, d_op, uv)
        except np.linalg.LinAlgError:
            return

        # Route well-conditioned leads to GPU transfer matrix T; route
        # near-threshold leads to the O(1) symplectic generalized pencil.
        min_act_sv = np.ones(len(ranks))
        nz = ranks > 0
        min_act_sv[nz] = sv[nz, ranks[nz] - 1] / sc_op_h[nz]
        need_gen = nz & (min_act_sv <= 1.e-4)

        chunks = []
        fallback_items = []
        zero_ids = np.flatnonzero(ranks == 0)
        sync_zero = [(int(j), True, None, None) for j in zero_ids]
        for r_val in np.unique(ranks):
            r = int(r_val)
            if r == 0:
                continue
            grp = np.flatnonzero((ranks == r) & ~need_gen)
            if not len(grp):
                continue
            grp_g = xp.asarray(grp)
            M_g = M[grp_g]
            c_m = M_g[:, :r, :r]
            A_m = M_g[:, r_max:r_max + r, :r]
            B_m = M_g[:, r_max:r_max + r, r_max:r_max + r]
            eye_r = xp.broadcast_to(xp.eye(r, dtype=complex), (len(grp), r, r))
            rhs = xp.concatenate((eye_r, -B_m), axis=-1)
            try:
                with _errors(xp):
                    f = _solve_batch(xp, A_m, rhs)
            except np.linalg.LinAlgError:
                Mh_grp = xp.asnumpy(M_g)
                for k, j in enumerate(grp):
                    fallback_items.append((int(j), Mh_grp[k], r))
                continue
            g = c_m @ f
            g[:, :, r:] += _adj(A_m)
            T = xp.concatenate((f, g), axis=1)
            Th = xp.asnumpy(T)
            n_chunks = min(_EIG_WORKERS, max(1, len(grp) // 8))
            if n_chunks > 1:
                csize = (len(grp) + n_chunks - 1) // n_chunks
                for start_i in range(0, len(grp), csize):
                    chunks.append((grp[start_i:start_i + csize], Th[start_i:start_i + csize]))
            else:
                chunks.append((grp, Th))

        gen_ids = np.flatnonzero(need_gen)
        if len(gen_ids):
            Mh_gen = xp.asnumpy(M[xp.asarray(gen_ids)])
            for k, j in enumerate(gen_ids):
                fallback_items.append((int(j), Mh_gen[k], int(ranks[j])))

        state = (ids_op, back_op, hg_op, bg_op, sc_op, L_op, R_op, u_r, v_r, r_max, sync_zero)
        if overlap:
            futures, sync_res = _submit_eig_chunks(chunks, fallback_items, overlap=True)
            self._pending = (futures, sync_res, state)
        else:
            futures, sync_res = _submit_eig_chunks(chunks, fallback_items, overlap=False)
            if futures is not None:
                res = []
                for f in futures:
                    res.extend(f.result())
            else:
                res = sync_res
            self._apply_eig(res, state)

    def _apply_eig(self, eig_res, state):
        xp = self.xp
        ids_op, back_op, hg_op, bg_op, sc_op, L_op, R_op, u_r, v_r, r_max, sync_zero = state
        all_res = list(sync_zero) + eig_res if sync_zero else eig_res
        ok_items = [(j, X, Y) for j, ok, X, Y in all_res if ok]
        if not ok_items:
            return
        ok_idx = [j for j, _, _ in ok_items]
        X_pad = np.zeros((len(ok_items), r_max, r_max), complex)
        Y_pad = np.zeros((len(ok_items), r_max, r_max), complex)
        for pos, (_, X, Y) in enumerate(ok_items):
            if X is not None:
                r = len(X)
                X_pad[pos, :r, :r] = X
                Y_pad[pos, :r, :r] = Y
        take = xp.asarray(ok_idx)
        u_ok, v_ok = u_r[take], v_r[take]
        sig_L = L_op[take] + u_ok @ xp.asarray(X_pad) @ _adj(u_ok)
        sig_R = R_op[take] + v_ok @ xp.asarray(Y_pad) @ _adj(v_ok)
        self._verify_and_store(ids_op[ok_idx], back_op[ok_idx],
                               hg_op[take], bg_op[take], sc_op[take],
                               sig_L, sig_R)

    def _verify_and_store(self, ids_s, back_s, hg_s, bg_s, sc_s, sig_L, sig_R):
        """Gate both orientations on the Dyson residual, polishing near misses.

        The left and right solves share one batched launch. A lead whose
        residual is a few orders above the gate gets damped Dyson steps. It
        is stored only after it passes the same strict residual test.
        """
        xp = self.xp
        has_back = back_s >= 0
        hb = np.flatnonzero(has_back)
        n = len(ids_s)
        if len(hb):
            hb_g = xp.asarray(hb)
            sig = xp.concatenate((sig_L, sig_R[hb_g]))
            h_all = xp.concatenate((hg_s, hg_s[hb_g]))
            c_all = xp.concatenate((bg_s, _adj(bg_s[hb_g])))
            sc = xp.concatenate((sc_s, sc_s[hb_g]))
        else:
            sig, h_all, c_all, sc = sig_L, hg_s, bg_s, sc_s

        def residual(s, h, c):
            return s - _adj(c) @ _solve_batch(xp, -h - s, c)

        gate = 1.e-4 if self.decimate_fp32 else 1.e-11
        polish_limit = 1.e-2 if self.decimate_fp32 else _POLISH_LIMIT
        polish_steps = 2 if self.decimate_fp32 else _POLISH_STEPS
        try:
            with _errors(xp):
                if self.decimate_fp32:
                    from .block_cuda import batched_solve, check_bad_flag
                    s32 = sig.astype(xp.complex64)
                    h32 = h_all.astype(xp.complex64)
                    c32 = c_all.astype(xp.complex64)
                    bf = xp.zeros((1,), dtype=np.int32)
                    y32 = batched_solve(-h32 - s32, c32, bad_flag=bf)
                    check_bad_flag(bf)
                    res32 = s32 - _adj(c32) @ y32
                    err = xp.asnumpy(xp.max(abs(res32), axis=(-1, -2)) / sc.astype(xp.float32))
                    near = np.flatnonzero((err > gate) & (err <= polish_limit))
                    if len(near):
                        ng = xp.asarray(near)
                        res_n = residual(sig[ng], h_all[ng], c_all[ng])
                        s_n, e_n = _polish(xp, residual, sig[ng], res_n, h_all[ng], c_all[ng], sc[ng],
                                           tol=gate, max_steps=polish_steps)
                        sig[ng] = s_n
                        err[near] = e_n
                else:
                    res = residual(sig, h_all, c_all)
                    err = xp.asnumpy(xp.max(abs(res), axis=(-1, -2)) / sc)
                    near = np.flatnonzero((err > gate) & (err <= polish_limit))
                    if len(near):
                        ng = xp.asarray(near)
                        s_n, e_n = _polish(xp, residual, sig[ng], res[ng], h_all[ng], c_all[ng], sc[ng],
                                           tol=gate, max_steps=polish_steps)
                        sig[ng] = s_n
                        err[near] = e_n
        except np.linalg.LinAlgError:
            return
        ok = err <= gate
        good_L = np.flatnonzero(ok[:n])
        if len(good_L):
            self.output[xp.asarray(ids_s[good_L])] = sig[xp.asarray(good_L)]
            self.bad[ids_s[good_L]] = False
        if len(hb):
            keep = np.flatnonzero(ok[n:])
            if len(keep):
                self.output[xp.asarray(back_s[hb[keep]])] = sig[xp.asarray(n + keep)]
                self.bad[back_s[hb[keep]]] = False

    def result(self):
        """Finish any pending CPU eigensolve, fall back on failed leads, and return (Sigma, fallbacks)."""
        if self._pending is not None:
            futures, sync_res, state = self._pending
            self._pending = None
            if futures is not None:
                res = []
                for f in futures:
                    res.extend(f.result())
            else:
                res = sync_res
            self._apply_eig(res, state)
        if not self._done:
            self._done = True
            # Run standard complex doubling on any leads that were not resolved.
            ids, back = self.forward, self.reverse
            need = self.bad[ids].copy()
            has_back = back >= 0
            need[has_back] |= self.bad[back[has_back]]
            rem = np.flatnonzero(need)
            if self.decimate_fp32 and len(rem):
                # Re-run only the few leads that missed the FP32 gate using
                # exact FP64 real-axis decimation before complex doubling.
                xp = self.xp
                rem_ids = ids[rem]
                rem_back = back[rem]
                has_b = rem_back >= 0
                b_ids = rem_back[has_b]
                all_ids = np.concatenate((rem_ids, b_ids)) if len(b_ids) else rem_ids
                sub_fwd = np.arange(len(rem_ids), dtype=np.intp)
                sub_rev = np.full(len(rem_ids), -1, dtype=np.intp)
                if len(b_ids):
                    sub_rev[has_b] = np.arange(len(rem_ids), len(all_ids), dtype=np.intp)
                sub_h = self.h[xp.asarray(all_ids)] if self.is_gpu else self.h[all_ids]
                sub_b = self.b[xp.asarray(all_ids)] if self.is_gpu else self.b[all_ids]
                sub_job = _CompressedJob(
                    sub_h, sub_b, sub_fwd, sub_rev, xp,
                    steps=self._steps, btri_bs=self._btri_bs,
                    hermitian=self._hermitian, overlap=False,
                    is_gpu=self.is_gpu, decimate_fp32=False)
                sub_out, _ = sub_job.result()
                good_sub = np.flatnonzero(~sub_job.bad)
                if len(good_sub):
                    self.output[xp.asarray(all_ids[good_sub])] = sub_out[xp.asarray(good_sub)]
                    self.bad[all_ids[good_sub]] = False
                need = self.bad[ids].copy()
                need[has_back] |= self.bad[back[has_back]]
                rem = np.flatnonzero(need)
            if len(rem):
                xp, w = self.xp, self.h.shape[1]
                budget = 128 * 2**20 if xp is np else min(2**31, xp.cuda.runtime.memGetInfo()[0] // 4)
                chunk = max(1, budget // (128 * w * w * 16))
                for j in range(0, len(rem), chunk):
                    sel = rem[j:j+chunk]
                    self._fallback_solve(ids[sel], back[sel])
        for i in np.flatnonzero(self.bad):
            hi = self.xp.asnumpy(self.h[i]) if self.is_gpu else self.h[i]
            bi = self.xp.asnumpy(self.b[i]) if self.is_gpu else self.b[i]
            self.output[i] = self.xp.asarray(kwant.physics.selfenergy(hi, bi))
        return self.output, int(self.bad.sum())


def start_wide_surface(h, b, xp=np, *, hermitian=False, btri_bs=None, overlap=False, paired=None,
                       decimate_fp32=False):
    """Launch batched wide self-energies, optionally overlapping CPU eig with GPU work."""
    is_gpu = (xp is not np and isinstance(h, xp.ndarray) and isinstance(b, xp.ndarray))
    if is_gpu:
        h = xp.asarray(h, dtype=xp.complex128)
        b = xp.asarray(b, dtype=xp.complex128)
    else:
        def host(a):
            if xp is not np and isinstance(a, xp.ndarray):
                a = xp.asnumpy(a)
            return np.asarray(a, dtype=np.complex128)

        h, b = host(h), host(b)
    if (h.ndim != 3 or h.shape != b.shape or not len(h)
            or h.shape[1] != h.shape[2] or not 5 <= h.shape[1] <= 160):
        raise ValueError("Expected a nonempty batch of square 5..160 orbital leads")
    if paired is not None:
        forward = np.asarray(paired[0], dtype=np.intp)
        reverse = np.asarray(paired[1], dtype=np.intp)
    elif is_gpu:
        forward, reverse = _pair_leads(xp.asnumpy(h), xp.asnumpy(b))
    else:
        forward, reverse = _pair_leads(h, b)
    if xp is not np and h.shape[1] >= 5 and len(forward) >= 2:
        return _CompressedJob(h, b, forward, reverse, xp,
                              hermitian=hermitian, btri_bs=btri_bs,
                              overlap=overlap, is_gpu=is_gpu,
                              decimate_fp32=decimate_fp32)
    # Use the original complex doubling path for small blocks, CPU, or tiny batches.
    output = xp.empty(h.shape, dtype=complex)
    bad = np.ones(len(h), bool)
    w = h.shape[1]

    def solve(ids, back, retry=False):
        h_sub = h[xp.asarray(ids)] if is_gpu else xp.asarray(h[ids])
        b_sub = b[xp.asarray(ids)] if is_gpu else xp.asarray(b[ids])
        try:
            with _errors(xp):
                first, second = _doubling(h_sub, b_sub, xp, retry)
        except np.linalg.LinAlgError:
            if len(ids) > 1:
                mid = len(ids) // 2
                solve(ids[:mid], back[:mid], retry)
                solve(ids[mid:], back[mid:], retry)
            return
        for idx, (sigma, ok) in ((ids, first), (back, second)):
            use = np.flatnonzero(idx >= 0)
            if retry:
                use = use[bad[idx[use]]]
            if len(use):
                output[xp.asarray(idx[use])] = sigma[xp.asarray(use)]
                bad[idx[use]] = ~(ok if xp is np else xp.asnumpy(ok))[use]
        if not retry:
            retry_pair = bad[ids]
            has_back = back >= 0
            retry_pair[has_back] |= bad[back[has_back]]
            failed = np.flatnonzero(retry_pair)
            if len(failed):
                solve(ids[failed], back[failed], True)

    budget = 128 * 2**20 if xp is np else min(2**31, xp.cuda.runtime.memGetInfo()[0] // 4)
    chunk = max(1, budget // (128 * w * w * 16))
    for j in range(0, len(forward), chunk):
        solve(forward[j:j+chunk], reverse[j:j+chunk])
    for i in np.flatnonzero(bad):
        hi = xp.asnumpy(h[i]) if is_gpu else h[i]
        bi = xp.asnumpy(b[i]) if is_gpu else b[i]
        output[i] = xp.asarray(kwant.physics.selfenergy(hi, bi))
    return _ReadyJob(output, int(bad.sum()))


class _ReadyJob:
    __slots__ = ("_out", "_bad")

    def __init__(self, out, bad):
        self._out, self._bad = out, bad

    def result(self):
        return self._out, self._bad


def wide_surface(h, b, xp=np):
    """Return (Sigma, Kwant fallback count) for batches of H_cell-E and B.

    An adjacent reversed contact with identical cell and adjoint hopping uses
    the opposite end of the same decimation. Each result passes its own Dyson
    residual check. A sensitive or singular contact uses Kwant's mode solver.
    """
    return start_wide_surface(h, b, xp, overlap=False).result()
