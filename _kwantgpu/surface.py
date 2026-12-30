"""Experimental batched surface self-energies and contact Green functions.

These routines use actual lead matrices. They do not assume a spin basis,
lattice dispersion, particle-hole symmetry or a particular device model.
"""
import os

import numpy as np
import kwant

from . import routing

from . import lead_blocks
from .block_cuda import OZAKI_GEMM_MIN_W, mixed_active, mixed_fp64
from .compiled import _reduce, _errors, _PANEL_LIMIT
from .precision import normalize_precision

_SURFACE_BUDGET = 512 * 2**20  # hard ceiling, never a reservation
_SMALL_GRID = 64 * 2**20

# Hermitian full-sector FP32 transmissions have an exact column-conservation
# relation (diagonal N_i - R_ii equals the sum of the off-diagonal entries in
# its column).  Ill-conditioned chain reductions can amplify single-precision
# rounding beyond what non-finite checks catch, with architecture-dependent
# accumulation order; retry violating samples in FP64 like quadtree/cuDSS.
_FP32_SURFACE_UNITARITY_TOL = 1e-4


def _sector_unitarity_bad(result, xp, tol):
    """Flag samples whose sector transmission matrix violates conservation."""
    if result.ndim < 2 or result.shape[-2] < 2 or result.shape[-1] < 2:
        return xp.zeros(result.shape[:-2], dtype=bool)
    finite = xp.isfinite(result).all(axis=(-2, -1))
    rr = xp.where(xp.isfinite(result), result, 0.0)
    diag = xp.diagonal(rr, axis1=-2, axis2=-1)
    col = rr.sum(axis=-2) - diag
    err = xp.max(xp.abs(col - diag), axis=-1)
    scale = xp.maximum(1.0, xp.max(xp.abs(rr), axis=(-2, -1)))
    return (~finite) | ((err / scale) > tol)


def _weights_are_real(weights):
    try:
        w = weights.get() if hasattr(weights, "get") else weights
        return not bool(np.any(np.asarray(w).imag))
    except Exception:
        return False


def _mixed_method(method):
    """Run a TransmissionBatch method with mixed-FP64 kernels iff precision == "mixed"."""
    import functools

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with mixed_fp64(self.precision == "mixed"):
            return method(self, *args, **kwargs)
    return wrapper


def adj(a):
    return a.swapaxes(-1, -2).conj()


def surface(h, b, xp=np, *, _retry=False):
    """Return retarded self-energies for batches of H_cell-E and H_hop.

    Double the length of an identical lead segment at six upper-half-plane
    energies. Extrapolate the surface matrix to the real axis. Check both
    successive orders and the real-axis Dyson residual, then send sensitive
    blocks (e.g. band edges) to the ordinary Kwant mode solver.
    """
    h = xp.asarray(h, dtype=complex)
    b = xp.asarray(b, dtype=complex)
    n, w, v = h.shape
    if b.shape != h.shape or not n or w != v or not 1 <= w <= 4:
        raise ValueError("Expected square lead blocks with 1..4 orbitals")
    scale = xp.maximum(xp.max(abs(h), axis=(1,2)), xp.max(abs(b), axis=(1,2)))
    scale = xp.maximum(scale, np.finfo(float).tiny)
    radius = 2.5e-5 if _retry else 4.e-4
    z = 1j * radius * xp.arange(1, 7)[:, None] * scale
    d = z[:, :, None, None]*xp.eye(w) - h
    edges = xp.zeros((6, n, 4, w, w), complex)
    edges[:, :, 0] = d
    edges[:, :, 1] = -adj(b)
    edges[:, :, 2] = -b
    edges = edges.reshape(-1, 4, w, w)
    if xp is np:
        for _ in range(21):
            edges = _reduce(np.stack([edges, edges], axis=1), np)
    else:
        from .block_cuda import double_segments
        edges = double_segments(edges, 21)
    values = d - edges[:, 0].reshape(6, n, w, w)
    # Forward differences at the origin for fifth and sixth order.
    a, c, f, g, j, k = values
    coarse = 5*a - 10*c + 10*f - 5*g + j
    sigma = 6*a - 15*c + 20*f - 15*g + 6*j - k
    def largest(x):
        return xp.max(abs(x), axis=(1, 2))
    with _errors(xp):
        try:
            # One Newton step on Sigma = B†(-H-Sigma)^-1 B removes
            # cancellation error from doubling near the band center.
            green = xp.linalg.inv(-h-sigma)
            left, right = adj(b) @ green, green @ b
            residual = sigma - left @ b
            tensor = left[:, :, None, :, None] * right.swapaxes(1, 2)[:, None, :, None, :]
            jacobian = xp.eye(w*w) - tensor.reshape(n, w*w, w*w)
            step = xp.linalg.solve(jacobian, residual.reshape(n, w*w, 1)).reshape(n,w,w)
            sigma -= step
            residual = sigma - adj(b) @ xp.linalg.solve(-h-sigma, b)
            err = xp.maximum(largest(sigma-coarse), 100*largest(residual))
        except np.linalg.LinAlgError:
            err = xp.full(n, xp.inf)
    bad = ~(err <= 2.e-11*scale)
    ids = np.flatnonzero(bad if xp is np else xp.asnumpy(bad))
    if len(ids) and not _retry:
        # A nearby threshold may shrink the analytic region. Retry just those
        # blocks at 1/16 of the original radius before falling back to modes.
        take = xp.asarray(ids)
        better, count = surface(h[take], b[take], xp, _retry=True)
        sigma[take] = better
        return sigma, count
    for i in ids:
        hh, bb = (h[i], b[i]) if xp is np else (xp.asnumpy(h[i]), xp.asnumpy(b[i]))
        sigma[i] = xp.asarray(kwant.physics.selfenergy(hh, bb))
    return sigma, len(ids)


def _uniform_lead(h, coupling, energies, xp, *, channels=False):
    """Retarded self-energy for an arbitrary Hermitian cell and B=t*I.

    The transverse eigenvectors are independent of energy. Each eigenvalue
    gives a scalar quadratic with the root selected by retarded boundary
    conditions. Outside the band use the reciprocal form to avoid cancellation.
    """
    cells, inverse, seen = [], [], {}
    shared = isinstance(h, np.ndarray) and h.strides[0] == 0
    for cell in h:
        key = None if shared else cell.tobytes()
        if key not in seen:
            seen[key] = len(cells)
            cells.append(cell)
        inverse.append(seen[key])
    with _errors(xp):
        values, vectors = xp.linalg.eigh(xp.asarray(np.stack(cells)))
    take = xp.asarray(inverse)
    q = vectors[take]
    d = xp.asarray(energies)[:, None] - values[take]
    t = xp.asarray(abs(coupling))[:, None]
    delta = d*d - 4*t*t
    inside = .5 * (d - 1j*xp.sqrt(xp.maximum(-delta, 0.)))
    den = d + xp.copysign(xp.sqrt(xp.maximum(delta, 0.)), d)
    outside = 2*t*t / xp.where(den == 0, 1., den)
    roots = xp.where(delta > 0, outside, inside)
    sigma = (q * roots[:, None, :]) @ adj(q)
    if channels:
        # Close to a band edge, obtain the mode count from Kwant instead.
        return sigma, q, roots, xp.any(abs(delta) <= 1.e-4*(d*d + 4*t*t), axis=1)
    near = xp.any(abs(delta) <= 1.e-12*(d*d + 4*t*t), axis=1)
    ids = np.flatnonzero(near if xp is np else xp.asnumpy(near))
    eye = np.eye(q.shape[-1])
    for i in ids:
        sigma[i] = xp.asarray(kwant.physics.selfenergy(
            h[i]-energies[i]*eye, coupling[i]*eye))
    return sigma, len(ids)


def _uniform_lead_gpu(h_distinct_g, t_distinct_g, row_g, es_g, grp_es_np, xp):
    """GPU retarded self-energy for a compiled Hermitian lead with B = t*I."""
    with _errors(xp):
        values, vectors = xp.linalg.eigh(h_distinct_g)
    t_g = t_distinct_g[row_g]
    q = vectors[row_g]
    d = es_g[:, None] - values[row_g]
    t = xp.abs(t_g)[:, None]
    delta = d * d - 4 * t * t
    inside = 0.5 * (d - 1j * xp.sqrt(xp.maximum(-delta, 0.)))
    den = d + xp.copysign(xp.sqrt(xp.maximum(delta, 0.)), d)
    outside = 2 * t * t / xp.where(den == 0, 1., den)
    roots = xp.where(delta > 0, outside, inside)
    sigma = (q * roots[:, None, :]) @ adj(q)
    near = xp.any(abs(delta) <= 1.e-12 * (d * d + 4 * t * t), axis=1) | (t_g == 0)
    ids = np.flatnonzero(xp.asnumpy(near))
    if len(ids):
        ids_g = xp.asarray(ids)
        hh = xp.asnumpy(h_distinct_g[row_g[ids_g]])
        tt = xp.asnumpy(t_g[ids_g])
        ee = grp_es_np[ids]
        eye = np.eye(h_distinct_g.shape[-1], dtype=complex)
        for k, i in enumerate(ids):
            sigma[i] = xp.asarray(kwant.physics.selfenergy(
                hh[k] - ee[k] * eye, tt[k] * eye))
    return sigma, len(ids)


def _uniform_mask(bs, ts, eye):
    """Test whether each matrix in bs equals t * I without allocating a full tensor."""
    if not len(bs):
        return np.zeros(0, bool)
    ok = ts != 0
    if not np.any(ok):
        return ok
    # Fast reject using one off-diagonal entry before scanning full matrices.
    if bs.shape[1] > 1:
        ok &= (bs[:, 0, 1] == 0) & (bs[:, 1, 0] == 0)
    for idx in np.flatnonzero(ok):
        if not np.array_equal(bs[idx], ts[idx] * eye):
            ok[idx] = False
    return ok


def _uniform_sigma(h, coupling, energies, xp):
    """Optionally avoid CUDA launch overhead for small uniform leads."""
    if (xp is not np and os.environ.get("KWANTGPU_UNIFORM_LEADS") == "cpu"
            and routing.enabled()):
        sigma, bad = _uniform_lead(h, coupling, energies, np)
        return xp.asarray(sigma), bad
    return _uniform_lead(h, coupling, energies, xp)


def _selfenergies(items, size, xp, stats, *, overlap=False, hermitian=False):
    """Group equal cell, hopping and energy triples across all terminals."""
    def finish(job_list):
        values = xp.empty((len(unique), size, size), complex)
        for ids, job, is_wide in job_list:
            val, bad = job.result() if is_wide else job
            values[xp.asarray(ids)] = val
            stats["lead_fallbacks"] += bad
        return values[xp.asarray(inverse)]

    # A periodic lead can couple only a subset of its cell to the device.
    # Kwant solves such a lead in the full cell and projects to the interface.
    def cached_bytes(arr, cache):
        ident = id(arr)
        got = cache.get(ident)
        if got is not None and got[0] is arr:
            return got[1]
        val = arr.tobytes()
        cache[ident] = (arr, val)
        return val

    rectangular = [i for i, (h, _, _) in enumerate(items) if len(h) != size]
    if rectangular:
        values = xp.empty((len(items), size, size), complex)
        cache = {}
        item_keys = []
        hbytes, bbytes = {}, {}
        for i in rectangular:
            h, b, e = items[i]
            key = (h.shape, cached_bytes(h, hbytes), cached_bytes(b, bbytes), e)
            item_keys.append((i, key))
            if key not in cache:
                cache[key] = (h, b, e)
        computed = {}
        if len(cache) > 1 and xp is not np:
            from .wide_surface import _get_pool
            pool = _get_pool()
        else:
            pool = None
        if pool is not None:
            def _rect(entry):
                key, (h, b, e) = entry
                return key, kwant.physics.selfenergy(h - e * np.eye(len(h)), b)
            futures = [pool.submit(_rect, entry) for entry in cache.items()]
            for future in futures:
                key, value = future.result()
                computed[key] = value
        else:
            for key, (h, b, e) in cache.items():
                computed[key] = kwant.physics.selfenergy(h - e * np.eye(len(h)), b)
        for key, value in computed.items():
            cache[key] = xp.asarray(value)
        for i, key in item_keys:
            values[i] = cache[key]
        stats["unique_blocks"] += len(cache)
        stats["lead_fallbacks"] += len(cache)
        square = [i for i, (h, _, _) in enumerate(items) if len(h) == size]
        if square:
            values[xp.asarray(square)] = _selfenergies(
                [items[i] for i in square], size, xp, stats, hermitian=hermitian)
        return (lambda: values) if overlap else values
    eye = np.eye(size)
    unique, inverse, seen = [], [], {}
    hbytes, bbytes = {}, {}
    for h, b, energy in items:
        key = (cached_bytes(h, hbytes), cached_bytes(b, bbytes), energy)
        if key not in seen:
            seen[key] = len(unique)
            unique.append((h, b, energy))
        inverse.append(seen[key])
    stats["unique_blocks"] += len(unique)
    # A fixed lead swept over energy has the same cell and hopping at
    # every point. Check its structure once, without stacking N copies.
    if len(unique) > 1 and all(h is unique[0][0] and b is unique[0][1]
                               for h, b, _ in unique):
        h, b, _ = unique[0]
        t = b[0, 0]
        if t != 0 and np.array_equal(b, t * eye):
            energies = np.asarray([e for _, _, e in unique])
            cells = np.broadcast_to(h, (len(unique), size, size))
            val, bad = _uniform_sigma(cells, np.full(len(unique), t), energies, xp)
            stats["spectral_blocks"] += len(unique)
            stats["lead_fallbacks"] += bad
            result = val[xp.asarray(inverse)]
            return (lambda: result) if overlap else result
    hs, bs, energies = map(np.stack, zip(*unique))
    # Test the structural condition exactly. Even small off-diagonal hopping
    # can matter near a channel threshold.
    ts = bs[:, 0, 0]
    uniform = _uniform_mask(bs, ts, eye)
    jobs = []
    if np.any(uniform):
        ids = np.flatnonzero(uniform)
        val, bad = _uniform_sigma(hs[ids], ts[ids], energies[ids], xp)
        stats["spectral_blocks"] += len(ids)
        jobs.append((ids, (val, bad), False))
    if not np.all(uniform):
        ids = np.flatnonzero(~uniform)
        shifted = hs[ids] - energies[ids, None, None] * eye
        if size <= 4:
            val, bad = surface(shifted, bs[ids], xp)
            jobs.append((ids, (val, bad), False))
        elif size <= 160 and xp is not np:
            from . import wide_surface as _ws
            if overlap and len(jobs) == 0:
                job = _ws.start_wide_surface(shifted, bs[ids], xp,
                                             hermitian=hermitian, overlap=True)
                stats["wide_blocks"] = stats.get("wide_blocks", 0) + len(ids)
                jobs.append((ids, job, True))
                return lambda: finish(jobs)
            val, bad = _ws.wide_surface(shifted, bs[ids], xp)
            stats["wide_blocks"] = stats.get("wide_blocks", 0) + len(ids)
            jobs.append((ids, (val, bad), False))
        else:
            val = xp.asarray(np.stack([kwant.physics.selfenergy(a, b)
                                       for a,b in zip(shifted, bs[ids])]))
            jobs.append((ids, (val, len(ids)), False))
    if overlap:
        return lambda: finish(jobs)
    return finish(jobs)


def _is_cupy_array(obj):
    return type(obj).__module__.startswith("cupy")


def _to_backend_array(arr, xp):
    """Convert NumPy / CuPy / DLPack tensor to xp array without host-device bounce."""
    if xp is np:
        if isinstance(arr, np.ndarray):
            return arr
        if _is_cupy_array(arr):
            return arr.get()
        if hasattr(arr, "__dlpack__"):
            try:
                return np.from_dlpack(arr)
            except (TypeError, RuntimeError):
                import cupy as cp
                return cp.asnumpy(cp.from_dlpack(arr))
        return np.asarray(arr)
    if isinstance(arr, xp.ndarray):
        return arr
    if isinstance(arr, np.ndarray):
        return xp.asarray(arr)
    if hasattr(arr, "__dlpack__"):
        if hasattr(arr, "__dlpack_device__"):
            dev_type, dev_id = arr.__dlpack_device__()
            if dev_type == 1:  # kDLCPU
                return xp.asarray(np.from_dlpack(arr))
            if dev_type == 2 and dev_id != xp.cuda.Device().id:
                raise ValueError(
                    f"DLPack tensor is on CUDA device {dev_id}, "
                    f"expected device {xp.cuda.Device().id}")
        return xp.from_dlpack(arr)
    return xp.asarray(arr)


def _is_hermitian_batch(a, xp, *, tol=1e-13):
    if a.size == 0:
        return True
    diff = xp.max(xp.abs(a - a.swapaxes(-1, -2).conj()))
    scale = xp.max(xp.abs(a))
    return bool(diff <= tol * scale + 1e-300)


def transmissions(ends, sigma, sizes, xp=np):
    """Sector-resolved transmission probabilities and reflection deficits.

    Order the contact orbitals first, then the other retained orbitals.
    Off-diagonal entries are T(i <- j). Diagonal entries are N_i - R_ii,
    including interference with the incident wave.
    """
    n, w, _ = ends.shape
    m = sum(sizes)
    if m > w or (sigma.shape != (n, m, m) and sigma.shape != (1, m, m)):
        raise ValueError("Invalid contact or reduced matrix dimensions")
    cdtype = np.dtype(ends.dtype)
    is_fp32 = (cdtype == np.complex64)
    rdtype = np.float32 if is_fp32 else np.float64
    one_j = np.complex64(1j) if is_fp32 else 1j
    neg_two = np.float32(-2.0) if is_fp32 else -2.0
    if sigma.dtype != cdtype:
        sigma = sigma.astype(cdtype, copy=False)
    bounds = np.cumsum([0, *sizes])
    cols = [slice(l, r) for l, r in zip(bounds, bounds[1:])]
    # Sigma is block diagonal over the sectors, so Gamma @ G and G @ Gamma
    # decouple into one small product per sector block. This halves the GEMM
    # work for two terminals. Many tiny sectors keep the single dense product.
    blockwise = 2 <= len(sizes) <= 4 and min(sizes) >= 16
    use_cuda = (xp is not np)
    # For short, equal-width contacts a pair of dense products can avoid
    # the per-sector launches, even though the extra blocks contain zeros.
    if (blockwise and use_cuda and not is_fp32 and len(sizes) == 2
            and sizes[0] == sizes[1] <= 32 and not mixed_active()
            and routing.enabled() and os.environ.get("KWANTGPU_CONTACT") == "dense"):
        blockwise = False
    # One block per device and sector pair also covers unequal Hall probes.
    fused_contact = (use_cuda and not is_fp32 and 2 <= len(sizes) <= 6
                     and min(sizes) > 0 and m <= 192 and not mixed_active()
                     and routing.enabled() and os.environ.get("KWANTGPU_CONTACT") == "fused")
    if fused_contact:
        blockwise = False
    use_3m = (use_cuda and not is_fp32 and (
        min(sizes) >= 80 or (mixed_active() and min(sizes) >= OZAKI_GEMM_MIN_W))
              and routing.use_three_products())
    use_block2 = (use_cuda and not is_fp32 and m == w and len(sizes) == 2
                  and min(sizes) >= 64 and sigma.shape[0] == n)
    if use_block2:
        from .block_cuda import batched_solve, check_bad_flag, zgemm_3m
        s0 = sizes[0]
        s1 = sizes[1]
        a_full = -ends - sigma
        A = a_full[:, :s0, :s0]
        B = a_full[:, :s0, s0:]
        C = a_full[:, s0:, :s0]
        D = a_full[:, s0:, s0:]
        bad_flag = xp.zeros((1,), dtype=np.int32)
        eye0 = xp.broadcast_to(xp.eye(s0, dtype=cdtype), (n, s0, s0))
        eye1 = xp.broadcast_to(xp.eye(s1, dtype=cdtype), (n, s1, s1))
        try:
            WA = batched_solve(A, xp.concatenate((B, eye0), axis=-1), bad_flag=bad_flag)
            W = WA[:, :, :s1]
            Ainv = WA[:, :, s1:]
            if use_3m:
                CA = zgemm_3m(C, Ainv)
                S = D - zgemm_3m(C, W)
            else:
                CA = C @ Ainv
                S = D - C @ W
            GG = batched_solve(S, xp.concatenate((-CA, eye1), axis=-1), bad_flag=bad_flag)
            check_bad_flag(bad_flag)
            G10 = GG[:, :, :s0]
            G11 = GG[:, :, s0:]
            if use_3m:
                G01 = -zgemm_3m(W, G11)
                G00 = Ainv - zgemm_3m(W, G10)
            else:
                G01 = -W @ G11
                G00 = Ainv - W @ G10
            blocks_g = ((G00, G01), (G10, G11))
            gammas = [one_j * (sigma[:, c, c] - adj(sigma[:, c, c])) for c in cols]
            result = xp.empty((n, 2, 2), dtype=rdtype)
            for i in range(2):
                for j in range(2):
                    g = blocks_g[i][j]
                    if use_3m:
                        x = zgemm_3m(gammas[i], g)
                        y = zgemm_3m(g, gammas[j])
                    else:
                        x = gammas[i] @ g
                        y = g @ gammas[j]
                    s = (x * y.conj()).real.sum(axis=(1, 2))
                    if i == j:
                        s = neg_two * x.trace(axis1=1, axis2=2).imag - s
                    result[:, i, j] = s
            if bool(xp.isfinite(result).all()):
                return result
        except np.linalg.LinAlgError:
            pass
    if use_cuda:
        from .block_cuda import batched_solve, zgemm_3m
        if m == w:
            green = batched_solve(-ends - sigma, xp.broadcast_to(
                xp.eye(w, dtype=cdtype), (n, w, w)))
        else:
            a = -ends
            a[:, :m, :m] -= sigma
            rhs = xp.broadcast_to(xp.eye(w, m, dtype=cdtype), (n, w, m))
            green = batched_solve(a, rhs)[:, :m, :]
    else:
        with _errors(xp):
            if m == w:
                # getrf+getrs on the identity beats the batched inverse.
                green = xp.linalg.solve(-ends - sigma, xp.broadcast_to(
                    xp.eye(w, dtype=cdtype), (n, w, w)))
            else:
                # Solve only for the contacted columns. The unused rows can be
                # padded endpoint slots, overhangs, or internal gate orbitals.
                a = -ends
                a[:, :m, :m] -= sigma
                rhs = xp.broadcast_to(xp.eye(w, m, dtype=cdtype), (n, w, m))
                green = xp.linalg.solve(a, rhs)[:, :m, :]
    result = xp.empty((n, len(sizes), len(sizes)), dtype=rdtype)
    if blockwise:
        gammas = [one_j * (sigma[:, c, c] - adj(sigma[:, c, c])) for c in cols]
        for i, a in enumerate(cols):
            for j, b in enumerate(cols):
                g = green[:, a, b]
                if use_3m:
                    x = zgemm_3m(gammas[i], g)
                    y = zgemm_3m(g, gammas[j])
                else:
                    x = gammas[i] @ g
                    y = g @ gammas[j]
                s = (x * y.conj()).real.sum(axis=(1, 2))
                if i == j:
                    s = neg_two * x.trace(axis1=1, axis2=2).imag - s
                result[:, i, j] = s
        return result
    gamma = one_j * (sigma - adj(sigma))
    x = gamma @ green
    y = green @ gamma
    if fused_contact:
        from .contact_cuda import contract
        return contract(x, y, sizes)
    probabilities = (x * y.conj()).real
    if (use_cuda and not is_fp32 and not mixed_active() and routing.enabled()
            and len(sizes) >= 2 and min(sizes) == max(sizes) and sizes[0] > 0):
        # All sector blocks have the same shape. One reduction computes all
        # squared norms, and a second one handles the reflection interference.
        sectors, width = len(sizes), sizes[0]
        result = probabilities.reshape(n, sectors, width, sectors, width).sum(axis=(2, 4))
        trace = xp.diagonal(x, axis1=1, axis2=2).imag.reshape(n, sectors, width).sum(axis=2)
        ids = xp.arange(sectors)
        result[:, ids, ids] = neg_two * trace - result[:, ids, ids]
        return result
    for i, a in enumerate(cols):
        for j, b in enumerate(cols):
            s = probabilities[:, a, b].sum(axis=(1, 2))
            if i == j:
                s = neg_two * x[:, a, a].trace(axis1=1, axis2=2).imag - s
            result[:, i, j] = s
    return result


def _balanced_chunk(n, limit):
    """Largest chunk within limit that avoids a small trailing remainder."""
    limit = max(1, limit)
    return -(-n // -(-n // limit))


class TransmissionBatch:
    """Batched transport for affine chains or local changes on any graph.

    Contacts must be disjoint. Rectangular lead hopping is supported for
    single-sector leads. Uses the plan's canonical sectors where available.
    """
    def __init__(self, plan, *, cuda=True, precision="float64"):
        if cuda:
            import cupy as xp
        else:
            xp = np
        precision = normalize_precision(precision)
        self.xp, self.plan = xp, plan
        self.precision = precision
        self.complex_dtype = xp.complex64 if precision == "float32" else xp.complex128
        self.real_dtype = xp.float32 if precision == "float32" else xp.float64
        if plan.method == "chain":
            self.basis = plan.device_basis(xp, dtype=self.complex_dtype)
        self._batch_cache = None
        self.order_retries = 0
        self.order_basis = None
        self.chain_order = os.getenv("KWANTGPU_CHAIN_ORDER", "auto")
        if self.chain_order not in ("cyclic", "auto", "oneway", "sparse"):
            raise ValueError("Expected cyclic, auto, oneway or sparse")
        if (not routing.enabled() or plan.method != "chain" or len(plan.interfaces) != 2
                or plan.side_info is not None or plan._chain_edges < 2
                or not plan._hermitian or not plan.check
                or (self.chain_order == "auto" and
                    (xp is np or precision != "float64" or plan._chain_width <= 32))):
            self.chain_order = "cyclic"
        elif self.chain_order in ("oneway", "sparse"):
            self._order_basis()
        order = np.concatenate(plan.interfaces)
        if len(np.unique(order)) != len(order):
            raise ValueError("Transmission batches require disjoint lead interfaces")
        self.contacts = len(order)
        rest = np.setdiff1d(np.arange(plan.size), order)
        self.sizes = []
        contact_order = []
        self.blocks = []
        self.lead_programs = {}
        self._last_surfaces = None
        for i, (lead, idx, sectors) in enumerate(zip(plan.system.leads, plan.interfaces,
                                                    plan._sectors)):
            if not isinstance(lead, kwant.builder.InfiniteSystem):
                raise ValueError("Expected periodic Kwant leads")
            if plan.program is not None and lead.parameters and 5 <= len(idx) <= 160:
                from .expressions import LeadProgram, Unsupported
                try:
                    self.lead_programs[i] = LeadProgram(lead, plan.reference)
                except Unsupported:
                    # A branch in one lead does not invalidate the device
                    # program or require the other leads to rebuild in Python.
                    pass
            if sectors is None:
                if lead._cons_law is not None:
                    raise ValueError("Noncanonical conservation sectors require Kwant modes")
                sectors = [slice(0, len(idx))]
            for block in sectors:
                self.sizes.append(lead_blocks.size(block))
                self.blocks.append((i, block))
                # Contact orbitals run sector by sector, in the order of the
                # sector projector columns, to match the blocks of sigma.
                contact_order.append(idx[lead_blocks.indices(block)])
        permutation = np.concatenate([*contact_order, rest]).astype(np.intp, copy=False)
        self.order = None if np.array_equal(permutation, np.arange(plan.size)) else xp.asarray(permutation)
        # Fast GPU path for compiled, square leads (including multi-size). A
        # conservation sector is a square sub-lead of its own.
        n_leads = len(plan.system.leads)
        n_blocks = len(self.sizes)

        def _is_scalar_id_basis(basis_hop):
            w_ = basis_hop.shape[-1]
            eye_ = np.eye(w_, dtype=complex)
            return all(np.array_equal(m, m[0, 0] * eye_) for m in basis_hop)

        is_uniform = {}
        self._block_programs = []
        self._block_leads = [i for i, _ in self.blocks]
        self._block_index = [None if plan._sectors[i] is None else lead_blocks.indices(sl)
                             for i, sl in self.blocks]
        eligible_gpu = (
            xp is not np
            and n_leads >= 1
            and len(self.lead_programs) == n_leads
            and all(5 <= size <= 160 for size in self.sizes)
        )
        if eligible_gpu:
            for i, idx_s in zip(self._block_leads, self._block_index):
                lp = self.lead_programs[i]
                self._block_programs.append(lp if idx_s is None else lp.sector(idx_s))
            eligible_gpu = all(
                bp is not None and bp.basis.shape[1:] == (size, 2 * size)
                for bp, size in zip(self._block_programs, self.sizes))
        if eligible_gpu:
            is_uniform = {
                i: _is_scalar_id_basis(self._block_programs[i].basis[:, :, self.sizes[i]:])
                for i in range(n_blocks)
            }
        self._wide_gpu_leads = eligible_gpu and any(not is_uniform[i] for i in range(n_blocks))
        self._lead_partners = ([], [])
        self._lead_btri_bs = 0
        self._lead_wide_groups = []
        self._lead_uniform_groups = []
        self._lead_slices = []
        if self._wide_gpu_leads:
            bounds = np.cumsum([0, *self.sizes])
            self._lead_slices = [slice(int(bounds[i]), int(bounds[i + 1])) for i in range(n_blocks)]

            def _code_sig(code):
                return tuple(
                    (idx, op, (type(arg), repr(arg)) if op == "constant" else arg)
                    for idx, op, arg in code
                )

            wide_by_size = {}
            uniform_by_size = {}
            for i in range(n_blocks):
                w = self.sizes[i]
                if is_uniform[i]:
                    uniform_by_size.setdefault(w, []).append(i)
                else:
                    wide_by_size.setdefault(w, []).append(i)

            for w, g_indices in wide_by_size.items():
                bs_vals = [self._block_programs[i].btri_bs for i in g_indices]
                btri_bs = min(bs_vals) if all(b > 0 for b in bs_vals) else 0
                fwd_leads, rev_leads = [], []
                for i in g_indices:
                    b = self._block_programs[i]
                    paired_pos = -1
                    for pos, f in enumerate(fwd_leads):
                        if rev_leads[pos] != -1:
                            continue
                        a = self._block_programs[f]
                        if (a.program.inputs == b.program.inputs
                                and _code_sig(a.program.code) == _code_sig(b.program.code)
                                and a.program.columns == b.program.columns
                                and np.array_equal(a.basis[:, :, :w], b.basis[:, :, :w])
                                and np.array_equal(a.basis[:, :, w:].swapaxes(-1, -2).conj(),
                                                   b.basis[:, :, w:])):
                            rev_leads[pos] = i
                            paired_pos = pos
                            break
                    if paired_pos == -1:
                        fwd_leads.append(i)
                        rev_leads.append(-1)
                self._lead_wide_groups.append((w, g_indices, fwd_leads, rev_leads, btri_bs))

            for w, u_indices in uniform_by_size.items():
                self._lead_uniform_groups.append((w, u_indices))

            if len(self._lead_wide_groups) == 1 and not self._lead_uniform_groups:
                _, _, fwd_leads, rev_leads, btri_bs = self._lead_wide_groups[0]
                self._lead_partners = (fwd_leads, rev_leads)
                self._lead_btri_bs = btri_bs

    def _surface_fits(self, nbytes, n, overlap):
        """Bound retention only. Never take space from a reduction chunk."""
        xp = self.xp
        if nbytes > _SURFACE_BUDGET:
            return False
        if xp is np:
            return nbytes <= _SMALL_GRID
        try:
            free = xp.cuda.runtime.memGetInfo()[0]
            pool = xp.get_default_memory_pool()
            limit = pool.get_limit()
            if limit:
                free = min(free, limit - pool.used_bytes())
        except (MemoryError, RuntimeError):
            return False
        if nbytes > free // 32:
            return False
        # Only the overlapped chain can choose its chunk *before* sigma
        # exists on a cold call. Require the normal 2 GiB ceiling or room
        # for the entire sweep with sigma already resident.
        if overlap and self.plan.size > 8 and free // 6 < 2 * 2**30:
            return self.plan._chunk_size(self.basis, xp, chunk_bytes=free // 6) >= n
        return True

    def _remember_surfaces(self, groups, sigma, index, overlap):
        # Retain the solver's own compact buffer, never a copy or row views
        # that would require stacking another full grid on every hit.
        tree = self.plan.method == "quadtree"
        if tree:
            sigma = sigma.astype(self.complex_dtype, copy=False)
        if ((tree or self.plan.program is not None or getattr(self.plan, "entries", None) is not None)
                and len(groups) <= 4096
                and self._surface_fits(sigma.nbytes, len(index), overlap)):
            self._last_surfaces = groups, sigma
        return sigma, index

    def _cached_surfaces(self, keys, es, overlap):
        previous, sigma = self._last_surfaces
        if not self._surface_fits(sigma.nbytes, len(es), overlap):
            return None
        try:
            rows = [previous[key, e] for key, e in zip(keys, es)]
        except KeyError:
            return None
        # Small grids support subsets and permutations. On a large grid a
        # gather could keep both the full cache and its replacement alive.
        if (sigma.nbytes > _SMALL_GRID
                and list(dict.fromkeys(rows)) != list(range(len(previous)))):
            return None
        count = len(set(rows))
        self.stats = dict(points=len(es), lead_groups=count, lead_fallbacks=0,
                          blocks=0, unique_blocks=0, spectral_blocks=0,
                          reduction=self.plan.method, reused_lead_groups=count,
                          compiled_leads=len(self.lead_programs))
        return sigma, np.asarray(rows)

    def _begin_wide_gpu_leads(self, points, es, keys, *, overlap=False):
        xp, plan = self.xp, self.plan
        n_blocks = len(self.sizes)
        key_to_row = {}
        distinct_pts = []
        groups = {}
        grp_rows = []
        grp_es = []
        index = []
        for key, p, e in zip(keys, points, es):
            row = key_to_row.get(key)
            if row is None:
                row = len(distinct_pts)
                key_to_row[key] = row
                distinct_pts.append(p)
            g_idx = groups.get((key, e))
            if g_idx is None:
                g_idx = len(grp_rows)
                groups[key, e] = g_idx
                grp_rows.append(row)
                grp_es.append(e)
            index.append(g_idx)

        n_groups = len(grp_rows)
        row_g = xp.asarray(grp_rows, dtype=np.intp)
        grp_es_np = np.asarray(grp_es, dtype=float)
        es_g = xp.asarray(grp_es_np, dtype=float)

        from . import wide_surface as _ws
        evaluated = {}

        def block_pair(k):
            # Evaluate each compiled lead once and cut out the sector blocks.
            i = self._block_leads[k]
            if i not in evaluated:
                evaluated[i] = self.lead_programs[i].evaluate(distinct_pts, xp)
            hf, bf = evaluated[i]
            ix = self._block_index[k]
            if ix is None:
                return hf, bf
            ix = xp.asarray(ix)
            return hf[:, ix[:, None], ix[None, :]], bf[:, ix[:, None], ix[None, :]]

        wide_jobs = []
        n_wide_leads = 0
        for w, g_indices, fwd_leads, rev_leads, btri_bs in self._lead_wide_groups:
            m = len(g_indices)
            n_wide_leads += m
            pos_of = {lead_i: pos for pos, lead_i in enumerate(g_indices)}
            eval_pairs = {i: block_pair(i) for i in fwd_leads}
            eye_g = xp.eye(w, dtype=complex)
            h_all = xp.empty((n_groups, m, w, w), dtype=complex)
            b_all = xp.empty((n_groups, m, w, w), dtype=complex)
            fwd_idx = []
            rev_idx = []
            base_g = np.arange(n_groups, dtype=np.intp) * m
            for f, r in zip(fwd_leads, rev_leads):
                pf = pos_of[f]
                hf, bf = eval_pairs[f]
                h_f = hf[row_g] - es_g[:, None, None] * eye_g
                b_f = bf[row_g]
                h_all[:, pf] = h_f
                b_all[:, pf] = b_f
                fwd_idx.append(base_g + pf)
                if r >= 0:
                    pr = pos_of[r]
                    h_all[:, pr] = h_f
                    b_all[:, pr] = adj(b_f)
                    rev_idx.append(base_g + pr)
                else:
                    rev_idx.append(np.full(n_groups, -1, dtype=np.intp))
            fwd_arr = np.concatenate(fwd_idx)
            rev_arr = np.concatenate(rev_idx)
            use_dec32 = (self.precision == "float32" and w >= 48
                         and w * w * n_groups * m >= 600_000)
            job = _ws.start_wide_surface(
                h_all.reshape(-1, w, w), b_all.reshape(-1, w, w), xp,
                hermitian=True,
                btri_bs=(btri_bs if btri_bs > 0 else None),
                overlap=overlap,
                paired=(fwd_arr, rev_arr),
                decimate_fp32=use_dec32,
            )
            wide_jobs.append((w, g_indices, job))

        uniform_evals = []
        n_uniform_leads = 0
        for w, u_indices in self._lead_uniform_groups:
            n_uniform_leads += len(u_indices)
            for i in u_indices:
                hf, bf = block_pair(i)
                uniform_evals.append((i, hf, bf[:, 0, 0]))

        self.stats = dict(points=len(es), lead_groups=n_groups, lead_fallbacks=0,
                          blocks=n_groups * n_blocks, unique_blocks=n_groups * n_blocks,
                          spectral_blocks=n_groups * n_uniform_leads,
                          wide_blocks=n_groups * n_wide_leads,
                          reduction=plan.method, compiled_leads=len(self.lead_programs))

        idx_arr = np.asarray(index)

        def finish():
            sigma = xp.zeros((n_groups, self.contacts, self.contacts), complex)
            # Run uniform-lead GPU eigh before waiting on CPU wide eigensolves.
            for i, hf, t_distinct_g in uniform_evals:
                val, bad = _uniform_lead_gpu(hf, t_distinct_g, row_g, es_g, grp_es_np, xp)
                self.stats["lead_fallbacks"] += bad
                sl = self._lead_slices[i]
                sigma[:, sl, sl] = val
            for w, g_indices, job in wide_jobs:
                val, bad = job.result()
                self.stats["lead_fallbacks"] += bad
                parts = val.reshape(n_groups, len(g_indices), w, w)
                for pos, i in enumerate(g_indices):
                    sl = self._lead_slices[i]
                    sigma[:, sl, sl] = parts[:, pos]
            return self._remember_surfaces(groups, sigma, idx_arr, overlap)

        return finish if overlap else finish()

    def _begin_leads(self, points, es, *, overlap=False):
        xp, plan = self.xp, self.plan
        cells, grouped_cells, groups, inputs, index = {}, {}, {}, {}, []
        from .expressions import lead_key
        keys = [lead_key(p, plan.lead_names) for p in points]
        if self._last_surfaces is not None:
            cached = self._cached_surfaces(keys, es, overlap)
            if cached is not None:
                return (lambda: cached) if overlap else cached
            # No frame-local views of the old allocation survive a miss.
            self._last_surfaces = None
        if self._wide_gpu_leads:
            return self._begin_wide_gpu_leads(points, es, keys, overlap=overlap)
        batches = {}
        if self.lead_programs:
            # Dict insertion order follows the first occurrence of each key,
            # matching the rows assigned in cells below.
            distinct = list(dict(zip(keys, points)).values())
            batches = {i: program.evaluate(distinct) for i, program in self.lead_programs.items()}
        for key, p, e in zip(keys, points, es):
            if key not in cells:
                row = len(cells)
                pairs = [(batches[i][0][row], batches[i][1][row]) if i in batches else
                         (x.cell_hamiltonian(params=p), x.inter_cell_hopping(params=p))
                         for i, x in enumerate(plan.system.leads)]
                for i, ((h, b), idx, sectors) in enumerate(zip(pairs, plan.interfaces, plan._sectors)):
                    if b.shape != (len(h), len(idx)) or h.shape != (len(h), len(h)):
                        raise ValueError("Expected Hermitian cell and matching lead interface")
                    if i not in batches and not np.allclose(h, adj(h), rtol=0., atol=1e-13):
                        raise ValueError("Expected Hermitian cell and matching lead interface")
                    if sectors is not None and h.shape != b.shape:
                        raise ValueError("Rectangular hopping with conservation sectors requires Kwant modes")
                for i, sl in self.blocks:
                    if plan._sectors[i] is None:
                        continue
                    for a in pairs[i]:
                        if lead_blocks.mixes(a, sl):
                            raise ValueError("Lead mixes conservation sectors")
                cells[key] = pairs
                prepared = []
                for (i, sl), size in zip(self.blocks, self.sizes):
                    h, b = pairs[i]
                    if plan._sectors[i] is not None:
                        h, b = lead_blocks.take(h, sl), lead_blocks.take(b, sl)
                    prepared.append((size, h, b))
                grouped_cells[key] = prepared
            if (key,e) not in groups:
                groups[key,e] = len(groups)
                for size, h, b in grouped_cells[key]:
                    inputs.setdefault(size, []).append((h, b, e))
            index.append(groups[key,e])
        self.stats = dict(points=len(es), lead_groups=len(groups), lead_fallbacks=0, blocks=0,
                          unique_blocks=0, spectral_blocks=0, reduction=plan.method)
        if batches:
            self.stats["compiled_leads"] = len(batches)
        can_overlap = (overlap and xp is not np and len(inputs) == 1
                       and 5 <= next(iter(inputs)) <= 160)
        pending = []
        for size, items in inputs.items():
            self.stats["blocks"] += len(items)
            if can_overlap:
                fn = _selfenergies(items, size, xp, self.stats, overlap=True, hermitian=True)
                pending.append((size, fn))
            else:
                values = _selfenergies(items, size, xp, self.stats, hermitian=True)
                pending.append((size, values))
        idx_arr = np.asarray(index)

        def finish():
            sigma = xp.zeros((len(groups), self.contacts, self.contacts), complex)
            for size, item in pending:
                values = item() if can_overlap else item
                parts = values.reshape(len(groups), -1, size, size)
                j = 0
                start = 0
                for w in self.sizes:
                    if size == w:
                        sl = slice(start, start+w)
                        sigma[:, sl, sl] = parts[:, j]
                        j += 1
                    start += w
            return self._remember_surfaces(groups, sigma, idx_arr, overlap)

        return finish if overlap else finish()

    def _leads(self, points, es):
        return self._begin_leads(points, es, overlap=False)

    def _retry_mask(self, shape):
        if self.plan.method == "chain" and routing.enabled():
            return self.xp.zeros(shape, dtype=np.int32)

    def _stock_retry(self, point, energy, delta=None, mode=None, sites=None, term=None, check=None):
        from .quadtree import perturbed_system, transmissions_from_smatrix
        system = perturbed_system(self.plan.system, self.plan._norb, delta, mode,
                                  sites, term, point)
        sm = kwant.smatrix(system, energy, params=point,
                           check_hermiticity=self.plan.check if check is None else check)
        return np.asarray(transmissions_from_smatrix(sm))

    def _shifted_values(self, edges, sigma, hermitian):
        """Check two different suffix cuts independently for every paired row."""
        xp = self.xp
        n, w = len(edges), edges.shape[-1]
        bad = np.zeros(n, dtype=bool)
        results = []
        for cut in (1, 2):
            retry = xp.zeros(n, dtype=np.int32)
            tail = _reduce(xp.ascontiguousarray(edges[:, cut:]), xp, retry=retry)
            joined = xp.concatenate((edges[:, :cut], tail[:, None]), axis=1)
            ends = _reduce(joined, xp, retry=retry)
            # Invalid pivots give NaNs at widths 1..4 or set retry.
            # Keep them out of the batched contact solve.
            failed = (retry != 0) | ~xp.isfinite(ends).all(axis=(1, 2, 3))
            bad |= _to_backend_array(failed, np)
            good = np.flatnonzero(~bad)
            if not len(good):
                return None, bad
            sig = sigma
            if len(good) < n:
                ends = ends[good]
                if len(sigma) != 1:
                    sig = sigma[good]
            ends = ends.reshape(-1, 2, 2, w, w).swapaxes(2, 3).reshape(-1, 2*w, 2*w)
            if self.order is not None:
                ends = ends[:, self.order][:, :, self.order]
            values = _to_backend_array(transmissions(ends, sig, self.sizes, xp), np)
            bad[good] |= ~np.isfinite(values).all(axis=(1, 2))
            if hermitian:
                bad[good] |= _sector_unitarity_bad(values, np, 1.e-9)
            block = np.full((n, *values.shape[1:]), np.nan)
            block[good] = values
            results.append(block)
        # Conservation alone cannot exclude a spurious transmission.
        bad |= ~np.isclose(*results, rtol=0., atol=1.e-9).all(axis=(1, 2))
        return results[0], bad

    def _fold_values(self, edges, sigma):
        """Repeat a checked two-terminal chain from the lead ends inward."""
        from .oneway import _oneway
        values = _oneway(self, edges, sigma, self.bond_width)
        bad = _sector_unitarity_bad(values, self.xp, 1.e-9)
        return values, _to_backend_array(bad, np)

    def _retry_pairs(self, rows, cols, result, es, points, sigma, index, hermitian,
                     deltas=None, mode=None, sites=None, term=None, norb=None,
                     check=None, chunk_bytes=None, prepared=None):
        """Pass only unresolved device/point pairs to the next method."""
        plan, xp = self.plan, self.xp
        target = np if isinstance(result, np.ndarray) else xp
        methods = []
        if plan.side_info is None:
            fold = hermitian and len(plan.interfaces) == 2 and plan._chain_edges >= 2
            narrow = xp is not np and plan._chain_width <= 4
            if plan._chain_edges >= 5 and plan._chain_width <= 32 and (narrow or not fold):
                methods.append(lambda e, s: self._shifted_values(e, s, hermitian))
            if fold:
                methods.append(self._fold_values)

        pending = np.ones(len(rows), dtype=bool)
        if methods:
            basis = self._order_basis()
            base = table = None
            if prepared is not None:
                base, table = prepared
            else:
                weights = xp.asarray(plan.weights(points, xp, es))
                if deltas is not None:
                    # Packed first joins use different scatter offsets.
                    basis, tables = plan.build_delta_plan(
                        basis, xp, mode=mode, sites=sites, matrix_term=term, norb=norb)
                    table = tables[1]
            chunk = max(1, (chunk_bytes or 96 * 2**20) // basis[0].nbytes)
            for start in range(0, len(rows), chunk):
                ids = np.arange(start, min(start + chunk, len(rows)))
                b, m = rows[ids], cols[ids]
                sig = sigma if len(sigma) == 1 else sigma[index[m]]
                formed = (base[m] if base is not None else
                          weights[m] @ basis.reshape(len(basis), -1))
                if table is not None:
                    dst, src, coef = table
                    delta = deltas[b].reshape(len(b), -1)[:, src]
                    formed[:, dst] += delta if coef is None else delta * coef
                edges = formed.reshape(-1, *basis.shape[1:])
                for solve in methods:
                    try:
                        values, bad = solve(edges, sig)
                    except (np.linalg.LinAlgError, ArithmeticError, MemoryError):
                        continue
                    if bad.all():
                        continue
                    good = ids[~bad]
                    result[rows[good], cols[good]] = _to_backend_array(values[~bad], target)
                    pending[good] = False
                    if not bad.any():
                        break
                    ids, edges = ids[bad], edges[bad]
                    if len(sig) != 1:
                        sig = sig[bad]
        for j in np.flatnonzero(pending):
            b, m = rows[j], cols[j]
            delta = None if deltas is None else _to_backend_array(deltas[b], np)
            result[b, m] = target.asarray(self._stock_retry(
                points[m], es[m], delta, mode, sites, term, check=check))
        return int(pending.sum())

    def _large_interior(self, energy, points, amplitudes):
        """Use a batched chain or tree before resorting to individual solves."""
        from .compiled import CompiledSweep
        from .quadtree import QuadTreePlan
        plan, gpu = self.plan, self.xp is not np
        es = np.full(len(points), energy)
        errors = (ValueError, ArithmeticError, np.linalg.LinAlgError, NotImplementedError)
        try:
            chain = CompiledSweep(plan.system, points[0], plan.check, affine=False,
                                  expressions=True, force_chain=True)
            batch = TransmissionBatch(chain, cuda=gpu)
            return batch(es, points, amplitudes=amplitudes)
        except errors:
            pass
        try:
            tree = QuadTreePlan.from_system(plan.system, points[0], leaf_max=48,
                                            check_hermiticity=plan.check)
            if amplitudes:
                return tree._surface_smatrix(es, points, gpu, "float64")
            if gpu:
                return tree.transmissions(es, params=points)
            # The tree probability interface auto-selects CUDA. Preserve
            # an explicit NumPy backend by recovering T from the same S.
            mats = tree._surface_smatrix(es, points, False, "float64")
            from .quadtree import transmissions_from_smatrix
            return [transmissions_from_smatrix(s) for s in mats]
        except errors:
            return None

    def _fp32_retry_transmissions(self, es, points, result, weights_real, flagged=None):
        """Retry FP32 chain samples violating Hermitian sector unitarity in FP64."""
        plan = self.plan
        retries = 0
        if self.precision == "float32" and getattr(plan, "method", None) == "chain":
            bad = ~np.isfinite(result).all(axis=(-1, -2))
            if flagged is not None:
                bad |= flagged
            if (plan.check and plan._hermitian and weights_real and result.shape[-1] >= 2):
                bad |= _sector_unitarity_bad(result, np, _FP32_SURFACE_UNITARITY_TOL)
            if not routing.retry_enabled():
                routing.record_flags(bad)
            elif np.any(bad):
                bad_ids = np.flatnonzero(bad)
                retry_tb = TransmissionBatch(
                    plan, cuda=(self.xp is not np), precision="float64")
                retry_res = retry_tb(
                    np.asarray(es, dtype=float)[bad_ids],
                    [points[i] for i in bad_ids])
                retry_res = np.asarray(retry_res, dtype=self.real_dtype)
                if not np.isfinite(retry_res).all():
                    raise ArithmeticError(
                        "Nonfinite FP64 retry after FP32 reduction")
                result[bad_ids] = retry_res
                retries = int(len(bad_ids))
        if retries:
            self.stats = dict(getattr(self, "stats", {}),
                              fp32_fp64_retries=retries)
        if not np.isfinite(result).all():
            if not routing.retry_enabled():
                invalid = ~np.isfinite(result).all(axis=(-1, -2))
                routing.record_flags(invalid)
                result[invalid] = np.nan
                return result
            raise ArithmeticError("Nonfinite reduction. Retry with kwant.smatrix")
        return result

    @_mixed_method
    def __call__(self, energies, points, *, amplitudes=False):
        """Return sector probabilities or a list of surface scattering matrices."""
        xp, plan = self.xp, self.plan
        points = [plan._point(p) for p in points]
        n = len(points)
        es = np.broadcast_to(np.asarray(energies, float), (n,))
        if not np.all(np.isfinite(es)) or not n:
            raise ValueError("Expected a nonempty batch of finite energies")
        if not amplitudes and self.chain_order in ("oneway", "sparse"):
            return self.batch_devices(es, points)[0]
        # Overlap CPU eigensolves inside wide_surface with GPU device reduction
        # when using the unpatched production path.
        use_overlap = (not amplitudes and plan.method == "chain"
                       and type(self)._leads is TransmissionBatch._leads
                       and "_leads" not in self.__dict__)
        if use_overlap:
            weights = plan.weights(points, xp, es)
            weights_real = _weights_are_real(weights)
            finish_leads = self._begin_leads(points, es, overlap=True)
            leads_done = False
            try:
                retry = self._retry_mask(n)
                ends = plan.reduce_coefficients(weights, self.basis, xp, retry=retry)
                sigma, index = finish_leads()
                leads_done = True
            finally:
                if not leads_done:
                    try:
                        finish_leads()
                    except Exception:
                        pass
            sig_use = sigma if sigma.dtype == self.complex_dtype else sigma.astype(self.complex_dtype, copy=False)
            itemsize = 8 if self.precision == "float32" else 16
            result = np.empty((n, len(self.sizes), len(self.sizes)), dtype=self.real_dtype)
            chunk = _balanced_chunk(n, (96 * 2**20) // (itemsize * plan.size**2))
            for j in range(0, n, chunk):
                sl = slice(j, j+chunk)
                block = ends[sl]
                if self.order is not None:
                    block = block[:, self.order][:, :, self.order]
                sig_sl = sig_use if sig_use.shape[0] == 1 else sig_use[xp.asarray(index[sl])]
                values = transmissions(block, sig_sl, self.sizes, xp)
                result[sl] = values if xp is np else xp.asnumpy(values)
            if retry is not None and self.precision == "float32":
                # Use the original coefficients and FP64 leads on retry.
                return self._fp32_retry_transmissions(
                    es, points, result, weights_real, flagged=_to_backend_array(retry, np) != 0)
            if retry is not None:
                bad = (_to_backend_array(retry, np) != 0) | ~np.isfinite(result).all(axis=(-1, -2))
                hermitian = plan.check and plan._hermitian and weights_real
                if hermitian:
                    bad |= _sector_unitarity_bad(result, np, 1.e-9)
                if routing.retry_enabled():
                    count = int(bad.sum())
                    stock = 0
                    if count:
                        stock = self._retry_pairs(*np.nonzero(bad[None]), result[None],
                                                  es, points, sig_use, index, hermitian)
                else:
                    routing.record_flags(bad)
                    count = stock = 0
                self.stats.update(algorithm="chain", order_retries=count,
                                  stock_retries=stock)
            return self._fp32_retry_transmissions(
                es, points, result, weights_real)
        sigma, index = self._leads(points, es)
        sig_use = sigma if amplitudes or sigma.dtype == self.complex_dtype else sigma.astype(self.complex_dtype, copy=False)
        itemsize = 8 if self.precision == "float32" else 16
        if plan.method == "chain":
            weights = plan.weights(points, xp, es)
            weights_real = _weights_are_real(weights)
            groups = {None: np.arange(n)}
        else:
            weights_real = False
            groups = {}
            for i, e in enumerate(es):
                groups.setdefault(e, []).append(i)
        if amplitudes:
            from .surface_scattering import SurfaceSMatrix, scattering_blocks
            result = [None] * n
        else:
            result = np.empty((n, len(self.sizes), len(self.sizes)), dtype=self.real_dtype)
        chunk = max(1, (48 * 2**20) // (itemsize * plan.size**2))
        for energy, indices in groups.items():
            order = self.order
            dtype = self.complex_dtype
            sig_source = sig_use
            if energy is not None:
                try:
                    base, growth = plan.interior(
                        energy, delay=routing.retry_enabled(), with_growth=True)
                except np.linalg.LinAlgError:
                    if not routing.retry_enabled():
                        failed = np.zeros(n, bool)
                        failed[indices] = True
                        routing.record_flags(failed)
                        result[indices] = np.nan
                        continue
                    recovered = self._large_interior(
                        energy, [points[i] for i in indices], amplitudes)
                    if recovered is not None:
                        for i, value in zip(indices, recovered):
                            result[i] = value
                        self.stats["order_retries"] = self.stats.get("order_retries", 0) + len(indices)
                        continue
                    # No small safe complement exists. Use the full equations.
                    for i in indices:
                        if amplitudes:
                            from .surface_scattering import full_scattering
                            k = index[i]
                            result[i] = full_scattering(self, energy, points[i], sigma[k:k+1])
                        else:
                            result[i] = self._stock_retry(points[i], energy)
                    self.stats["stock_retries"] = self.stats.get("stock_retries", 0) + len(indices)
                    continue
                if growth > _PANEL_LIMIT and not routing.retry_enabled():
                    failed = np.zeros(n, bool)
                    failed[indices] = True
                    routing.record_flags(failed)
                if self.precision == "float32" and (
                        growth > 8. or len(base) > plan.size or self.stats.get("lead_fallbacks")):
                    # The sparse panel and lead data are already FP64. Keep
                    # them at that precision until after the contact solve.
                    dtype, sig_source = xp.complex128, sigma
                if len(base) > plan.size:
                    self.stats["order_retries"] = self.stats.get("order_retries", 0) + len(indices)
                    if order is not None:
                        order = xp.concatenate((order, xp.arange(plan.size, len(base))))
                chunk = max(1, (48 * 2**20) // (np.dtype(dtype).itemsize * len(base)**2))
            for j in range(0, len(indices), chunk):
                ids = np.asarray(indices[j:j+chunk])
                mask = None
                if energy is None:
                    mask = self._retry_mask(len(ids))
                    ends = plan.reduce_coefficients(weights[ids], self.basis, xp, retry=mask)
                else:
                    ends = plan.local_matrices(points, ids, base, xp, dtype=dtype)
                if order is not None:
                    ends = ends[:, order][:, :, order]
                sig_sl = sig_source if len(sig_source) == 1 else sig_source[xp.asarray(index[ids])]
                if amplitudes:
                    bad = np.zeros(len(ids), bool)
                    if mask is not None:
                        failed = (mask != 0) | ~xp.isfinite(ends).all(axis=(1, 2))
                        bad = _to_backend_array(failed, np)
                    keep = np.flatnonzero(~bad)
                    if len(keep):
                        if len(keep) < len(ids):
                            ends = ends[keep]
                            if len(sig_sl) != 1:
                                sig_sl = sig_sl[keep]
                        if self.precision == "float32" and energy is None:
                            weak = xp.zeros(len(keep), bool)
                            matrices = scattering_blocks(ends, sig_sl, self.sizes, xp, weak=weak)
                            # A near-pole Schur block can be inaccurate
                            # even if it remains exactly Hermitian.
                            scale = xp.maximum(1., abs(sig_sl).max(axis=(1, 2)))
                            weak |= abs(ends).max(axis=(1, 2)) > 128.*scale
                            bad[keep] |= weak if xp is np else xp.asnumpy(weak)
                            if plan.check and plan._hermitian and weights_real:
                                for i, (mat, _) in zip(keep, matrices):
                                    defect = mat.conj().T @ mat - np.eye(len(mat))
                                    bad[i] |= np.max(abs(defect), initial=0.) > 1.e-4
                        else:
                            matrices = scattering_blocks(ends, sig_sl, self.sizes, xp)
                        for i, (data, counts) in zip(ids[keep], matrices):
                            result[i] = SurfaceSMatrix(data, counts, self.blocks)
                    if bad.any():
                        from .surface_scattering import full_scattering
                        for i in ids[bad]:
                            k = index[i]
                            result[i] = full_scattering(self, es[i], points[i], sigma[k:k+1])
                        self.stats["order_retries"] = self.stats.get("order_retries", 0) + int(bad.sum())
                else:
                    values = transmissions(ends, sig_sl, self.sizes, xp)
                    result[ids] = values if xp is np else xp.asnumpy(values)
        if amplitudes:
            return result
        return self._fp32_retry_transmissions(
            es, points, result, weights_real)

    def _order_basis(self):
        if self.order_basis is None:
            from .oneway import bond_width
            dense = self.plan._dense_basis_array(np)
            self.bond_width = bond_width(dense)
            self.packed = isinstance(self.basis, tuple) or self.basis.ndim == 2
            self.order_basis = (self.xp.asarray(dense, dtype=self.complex_dtype)
                                if self.packed else self.basis)
        return self.order_basis

    def _auto_order(self, batch, chunk_bytes):
        from .oneway import select_order
        from .precision import is_low_fp64_gpu
        self._order_basis()
        return select_order(self.plan._chain_width, self.plan._chain_edges, batch,
                            self.bond_width, self.packed, is_low_fp64_gpu(), chunk_bytes)

    @_mixed_method
    def batch_devices(self, energies, points, *, onsite_deltas=None, sites=None,
                      matrix_term=None, out="numpy", check_hermiticity=None,
                      check_finite=True, chunk_bytes=None):
        """Evaluate batched transmissions across B disordered devices and M points.

        Returns shape (B, M, n_sec, n_sec) (caller squeezes axis 1 when M was scalar).
        Zero-copy for CuPy / DLPack inputs and out="cupy" | "dlpack" on CUDA.
        """
        from collections.abc import Mapping
        if out not in ("numpy", "cupy", "dlpack"):
            raise ValueError("out must be 'numpy', 'cupy', or 'dlpack'")
        xp, plan = self.xp, self.plan
        if out == "cupy" and xp is np:
            raise RuntimeError("out='cupy' requires a CUDA backend")
        if plan.method != "chain":
            raise NotImplementedError(
                f"batch_devices requires a chain reduction (got method={plan.method!r})")
        if check_hermiticity is None:
            check_hermiticity = plan.check
        check_hermiticity = bool(check_hermiticity)

        n_pts = len(points)
        es = np.broadcast_to(np.asarray(energies, float), (n_pts,))
        if not n_pts or not np.all(np.isfinite(es)):
            raise ValueError("Expected a nonempty batch of finite energies")

        # Validate sites and matrix_term.
        n_sites = len(plan._norb)
        sel_sites = None
        if sites is not None:
            sel_sites = np.asarray(sites, dtype=np.intp)
            if sel_sites.ndim != 1 or np.any(sel_sites < 0) or np.any(sel_sites >= n_sites):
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
            sel_norb = plan._norb if sel_sites is None else plan._norb[sel_sites]
            if len(sel_norb) and np.any(sel_norb != mat_term_np.shape[0]):
                raise ValueError(
                    f"matrix_term shape {mat_term_np.shape} does not match site orbital count")

        # Convert and validate onsite_deltas (zero-copy when already on target backend).
        deltas = None
        deltas_orig = None
        delta_mode = None
        norb = None
        deltas_herm = True
        if plan.entries is not None:
            deltas_orig = onsite_deltas
            deltas = onsite_deltas.astype(self.complex_dtype if onsite_deltas.dtype.kind == "c"
                                          else self.real_dtype, copy=False)
            delta_mode, b_count = "entries", len(deltas)
        elif onsite_deltas is not None:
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
                elif k_dim == plan.orbitals:
                    if mat_term_np is not None:
                        raise ValueError(
                            "matrix_term cannot be used with per-orbital onsite_deltas")
                    delta_mode = "diag_orb"
                else:
                    raise ValueError(
                        f"Expected onsite_deltas.shape[1] to be n_sites ({n_sites}) "
                        f"or n_orbitals ({plan.orbitals}), got {k_dim}")
            else:
                if mat_term_np is not None:
                    raise ValueError(
                        "matrix_term cannot be used with matrix (B, N_sites, norb, norb) onsite_deltas")
                sel_norb = plan._norb if sel_sites is None else plan._norb[sel_sites]
                if not len(sel_norb) or np.any(sel_norb != sel_norb[0]):
                    raise ValueError(
                        "Matrix onsite_deltas requires uniform norb across selected sites")
                norb = int(sel_norb[0])
                if deltas.shape[1] != n_sel or deltas.shape[2:] != (norb, norb):
                    raise ValueError(
                        f"Expected onsite_deltas shape ({b_count}, {n_sel}, {norb}, {norb}), "
                        f"got {deltas.shape}")
                delta_mode = "matrix_site"

            if check_finite and not bool(xp.isfinite(deltas).all()):
                raise ValueError("Nonfinite onsite_deltas")
            if deltas.dtype.kind == "c":
                if deltas.dtype != self.complex_dtype:
                    deltas = deltas.astype(self.complex_dtype, copy=False)
            elif deltas.dtype != self.real_dtype:
                deltas = deltas.astype(self.real_dtype, copy=False)

            herm_tol = 1e-5 if self.precision == "float32" else 1e-13
            if check_hermiticity:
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

        # Compute lead self-energies once for all M points.
        sigma, index = self._leads(points, es)
        sig_use = sigma if sigma.dtype == self.complex_dtype else sigma.astype(self.complex_dtype, copy=False)
        auto_chunk = chunk_bytes is None and xp is not np
        if auto_chunk:
            chunk_bytes = routing.chain_budget(xp.cuda.runtime.memGetInfo()[0], self.precision)
        base_herm = bool(plan._hermitian and check_hermiticity and deltas_herm)
        use_order = self.chain_order != "cyclic" and base_herm and routing.enabled()
        if use_order and self.chain_order == "auto":
            use_order = (deltas is not None and n_pts == 1 and b_count >= 64
                         and self._auto_order(b_count, chunk_bytes) == "oneway"
                         and bool(xp.any(deltas)))
        # Only the last fixed working point is retained. Site selections and
        # matrix terms can be mutable, so key by their validated contents.
        key = None
        if (n_pts == 1 and deltas is not None and xp is not np
                and self.precision == "float64" and routing.enabled()):
            key = (float(es[0]), tuple(sorted(points[0].items())), delta_mode, norb,
                   None if sel_sites is None else sel_sites.tobytes(),
                   None if mat_term_np is None else (mat_term_np.shape, mat_term_np.tobytes()),
                   use_order)
        cached = key is not None and self._batch_cache is not None and self._batch_cache[0] == key
        if cached:
            _, work_basis, tables, base_segs, weights_herm = self._batch_cache
            use_order = use_order and weights_herm
        else:
            weights = xp.asarray(plan.weights(points, xp, es))
            w_use = weights.astype(self.complex_dtype, copy=False)
            weights_herm = weights.dtype.kind != "c" or not bool(xp.any(weights.imag))
            use_order = use_order and weights_herm
            basis = self.order_basis if use_order else self.basis
            if deltas is not None:
                work_basis, tables = plan.build_delta_plan(
                    basis, xp, mode=delta_mode, sites=sel_sites,
                    matrix_term=mat_term_np, norb=norb)
            else:
                work_basis, tables = basis, None

            tag = (work_basis[0] if isinstance(work_basis, tuple) and isinstance(work_basis[0], str)
                   else None)
            if tag == "btri_side":
                basis_segs = (work_basis[1], work_basis[2], work_basis[3])
            elif tag == "btri":
                basis_segs = (work_basis[1],)
            elif isinstance(work_basis, tuple):
                basis_segs = (work_basis[0],)
            else:
                basis_segs = (work_basis,)

            base_segs = tuple(
                None if seg is None else xp.ascontiguousarray(w_use @ seg.reshape(len(seg), -1))
                for seg in basis_segs
            )

            if key is not None:
                self._batch_cache = key, work_basis, tables, base_segs, weights_herm
        narrow = (key is not None and 5 <= plan._chain_width <= 32
                  and plan.side_info is None and routing.enabled())
        use_herm = bool(base_herm and weights_herm and xp is not np
                        and (plan._chain_width >= 64 or narrow))
        chunk = plan._chunk_size(work_basis, xp, chunk_bytes=chunk_bytes)

        itemsize = 8 if self.precision == "float32" else 16
        n_sec = len(self.sizes)
        result = xp.empty((b_count, n_pts, n_sec, n_sec), dtype=self.real_dtype)
        single_sigma = (sig_use.shape[0] == 1)

        self.order_retries = 0
        stock = 0
        merge4_mode = real_input = None
        retry = None if use_order else self._retry_mask((b_count, n_pts))
        if use_order:
            from .oneway import evaluate
            if self.chain_order == "auto":
                from .precision import is_low_fp64_gpu
                self.oneway_kernel = routing.fold_kernel(
                    plan._chain_width, b_count, self.bond_width, is_low_fp64_gpu())
            # Dense edges in device-major, point-minor order. Bound both
            # axes, also when the original plan used a compact basis.
            budget = chunk_bytes or 96 * 2**20
            chunk = min(chunk, max(1, budget // work_basis[0].nbytes))
            for m0 in range(0, n_pts, chunk):
                msl = slice(m0, m0 + chunk)
                base = xp.ascontiguousarray(base_segs[0][msl])
                mc = len(base)
                bc = max(1, chunk // mc)
                for b0 in range(0, b_count, bc):
                    bsl = slice(b0, b0 + bc)
                    count = min(b_count - b0, bc)
                    formed = base if deltas is None else plan._inject_segment(
                        base, deltas[bsl], tables[1], count, mc, xp)
                    edges = formed.reshape(-1, *work_basis.shape[1:])
                    sig = sig_use if single_sigma else sig_use[xp.asarray(np.tile(index[msl], count))]
                    vals = evaluate(self, edges, sig)
                    result[bsl, msl] = vals.reshape(count, mc, n_sec, n_sec)
        elif deltas is None:
            ends = plan.reduce_coefficients(
                weights, work_basis, xp, chunk_bytes=chunk_bytes,
                allow_hermitian=use_herm, retry=None if retry is None else retry[0])
            tx_chunk = max(1, (96 * 2**20) // max(1, itemsize * plan.size**2))
            for m0 in range(0, n_pts, tx_chunk):
                msl = slice(m0, m0 + tx_chunk)
                block = ends[msl]
                if self.order is not None:
                    block = block[:, self.order][:, :, self.order]
                sig_sl = sig_use if single_sigma else sig_use[xp.asarray(index[msl])]
                result[0, msl] = transmissions(block, sig_sl, self.sizes, xp)
        elif n_pts <= chunk:
            merge = os.environ.get("KWANTGPU_MERGE")
            if (merge == "direct" and key is not None and retry is not None
                    and plan._chain_width in (16, 20) and plan._chain_edges > 1
                    and plan.side_info is None and getattr(work_basis, "ndim", 0) in (2, 5)
                    and delta_mode == "scalar_site" and sel_sites is None
                    and mat_term_np is None and deltas.dtype == xp.float64 and not mixed_active()):
                from . import real_chain
                base = base_segs[0]
                cache = getattr(self, "_real_cache", None)
                if cache is None or cache[0] is not base:
                    cache = base, real_chain.prepare(plan, base, work_basis.ndim == 2)
                    self._real_cache = cache
                real_input = cache[1]
            if (merge in ("lanes", "fused", "paired") and key is not None and retry is not None
                    and plan._chain_width == 4 and plan._chain_edges > 1
                    and plan.side_info is None and getattr(work_basis, "ndim", 0) == 5):
                from . import merge4
                merge4_mode = "lanes"
                if (merge in ("fused", "paired") and deltas.dtype == xp.float64
                        and merge4.can_fuse(plan, mat_term_np, sel_sites, delta_mode)):
                    merge4_mode = merge
                    if auto_chunk:
                        # The first output level is the largest allocation.
                        stride = 4 if merge == "paired" else 2
                        pairs = (plan._chain_edges + stride - 1) // stride
                        chunk = max(1, chunk_bytes // (pairs * 4 * 4 * 4 * itemsize))
            b_chunk = max(1, chunk // n_pts)
            for b0 in range(0, b_count, b_chunk):
                bsl = slice(b0, b0 + b_chunk)
                b_c = int(min(b0 + b_chunk, b_count) - b0)
                flags = None if retry is None else retry[bsl].reshape(-1)
                if real_input is not None:
                    ends = real_chain.endpoints(real_input, deltas[bsl], flags, use_herm)
                elif merge4_mode:
                    ends = merge4.endpoints(plan, base_segs[0], deltas[bsl], tables[1],
                                            flags, merge4_mode != "lanes", paired=merge4_mode == "paired")
                else:
                    ends = plan.reduce_with_deltas(
                        base_segs, deltas[bsl], tables, work_basis, b_c, n_pts, xp,
                        hermitian=use_herm, retry=flags)
                if self.order is not None:
                    ends = ends[:, self.order][:, :, self.order]
                if single_sigma:
                    sig_sl = sig_use
                elif n_pts == 1:
                    sig_sl = sig_use[index[0]:index[0] + 1]
                else:
                    sig_sl = xp.tile(sig_use[xp.asarray(index)], (b_c, 1, 1))
                vals = transmissions(ends, sig_sl, self.sizes, xp)
                result[bsl] = vals.reshape(b_c, n_pts, n_sec, n_sec)
        else:
            # More parameter points than fit in one chunk: iterate over M points, chunking B.
            for m0 in range(n_pts):
                m_segs = tuple(None if s is None else xp.ascontiguousarray(s[m0:m0 + 1])
                               for s in base_segs)
                sig_m = sig_use if single_sigma else sig_use[index[m0]:index[m0] + 1]
                for b0 in range(0, b_count, chunk):
                    bsl = slice(b0, b0 + chunk)
                    b_c = int(min(b0 + chunk, b_count) - b0)
                    mask = None if retry is None else xp.zeros(b_c, dtype=xp.int32)
                    ends = plan.reduce_with_deltas(
                        m_segs, deltas[bsl], tables, work_basis, b_c, 1, xp,
                        hermitian=use_herm, retry=mask)
                    if retry is not None:
                        retry[bsl, m0] = mask
                    if self.order is not None:
                        ends = ends[:, self.order][:, :, self.order]
                    result[bsl, m0] = transmissions(ends, sig_m, self.sizes, xp)

        fp32_pivots = None
        if retry is not None and self.precision == "float32":
            fp32_pivots = _to_backend_array(retry, np) != 0
        elif retry is not None:
            failed = (retry != 0) | ~xp.isfinite(result).all(axis=(-1, -2))
            herm = bool(base_herm and weights_herm)
            if herm:
                failed |= _sector_unitarity_bad(result, xp, 1.e-9)
            if not routing.retry_enabled():
                routing.record_flags(failed)
            elif bool(failed.any()):
                # Change elimination order on the failed rows only. Retain the
                # original input here, since the Schur updates are destructive.
                rows, cols = np.nonzero(failed if xp is np else xp.asnumpy(failed))
                self.order_retries = len(rows)
                prepared = None
                if deltas is not None and getattr(work_basis, "ndim", 0) == 5:
                    prepared = base_segs[0], tables[1]
                stock = self._retry_pairs(
                    rows, cols, result, es, points, sig_use, index, herm, deltas,
                    delta_mode, sel_sites, mat_term_np, norb, plan.check and check_hermiticity,
                    chunk_bytes, prepared)
        retries = 0
        unit_bad = fp32_pivots
        if (self.precision == "float32"
                and getattr(plan, "method", None) == "chain"
                and bool(base_herm) and bool(weights_herm) and n_sec >= 2):
            bad_xp = _sector_unitarity_bad(
                result, xp, _FP32_SURFACE_UNITARITY_TOL)
            unit_bad = np.asarray(
                bad_xp if xp is np else xp.asnumpy(bad_xp), dtype=bool
            ).reshape(b_count, n_pts)
            if fp32_pivots is not None:
                unit_bad |= fp32_pivots
        if not routing.retry_enabled():
            if unit_bad is not None:
                routing.record_flags(unit_bad)
            if use_order:
                tol = 1.e-4 if self.precision == "float32" else 1.e-9
                routing.record_flags(_sector_unitarity_bad(result, xp, tol))
            invalid = ~xp.isfinite(result).all(axis=(-1, -2))
            if bool(invalid.any()):
                routing.record_flags(invalid)
                result[invalid] = np.nan
        nonfinite = bool(not xp.isfinite(result).all()) if check_finite else False
        if routing.retry_enabled() and (check_finite or fp32_pivots is not None) and (nonfinite or (unit_bad is not None
                                          and bool(np.any(unit_bad)))):
            if self.precision == "float32":
                finite_dev = xp.isfinite(result).reshape(b_count, -1).all(axis=1)
                finite_np = np.asarray(
                    finite_dev if xp is np else xp.asnumpy(finite_dev),
                    dtype=bool)
                bad_dev_bool = ~finite_np
                if unit_bad is not None:
                    bad_dev_bool |= unit_bad.reshape(b_count, -1).any(axis=1)
                bad_ids = np.flatnonzero(bad_dev_bool)
                if not len(bad_ids):
                    raise ArithmeticError("Nonfinite reduction. Retry with kwant.smatrix")
                bad_idx_xp = bad_ids if xp is np else xp.asarray(bad_ids)
                retry_tb = TransmissionBatch(
                    self.plan, cuda=(xp is not np), precision="float64")
                retry_deltas = (None if deltas_orig is None
                                else deltas_orig[bad_idx_xp])
                try:
                    retry_res = retry_tb.batch_devices(
                        energies, points, onsite_deltas=retry_deltas,
                        sites=sites, matrix_term=matrix_term, out="numpy",
                        check_hermiticity=check_hermiticity,
                        check_finite=True, chunk_bytes=chunk_bytes)
                except ArithmeticError as exc:
                    raise ArithmeticError(
                        "Nonfinite FP64 retry after FP32 reduction") from exc
                retry_res = np.asarray(retry_res, dtype=self.real_dtype)
                if not np.isfinite(retry_res).all():
                    raise ArithmeticError(
                        "Nonfinite FP64 retry after FP32 reduction")
                if xp is np:
                    result[bad_ids] = retry_res
                else:
                    result[bad_idx_xp] = xp.asarray(retry_res)
                retries = int(len(bad_ids))
                if not bool(xp.isfinite(result).all()):
                    raise ArithmeticError(
                        "Nonfinite reduction after FP64 retry")
            else:
                raise ArithmeticError("Nonfinite reduction. Retry with kwant.smatrix")
        self.stats = dict(
            self.stats,
            devices=b_count,
            points=b_count * n_pts,
            param_points=n_pts,
            chunk_samples=chunk,
            delta_mode=delta_mode,
            hermitian_shortcut=use_herm,
            precision=self.precision,
            fp32_fp64_retries=retries,
        )
        self.stats["merge4"] = merge4_mode
        self.stats["direct_real"] = real_input is not None
        self.stats.update(prepared=key is not None, reused_preparation=cached,
                          chain_order="cyclic", chunk_bytes=chunk_bytes)
        self.stats.update(order_retries=self.order_retries, stock_retries=stock,
                          algorithm=("fused_oneway" if use_order and getattr(self, "oneway_kernel", "") == "fused" else
                                     "oneway" if use_order else
                                     "hermitian_chain" if narrow and use_herm else "chain"))
        if self.chain_order != "cyclic":
            self.stats["chain_order"] = (("sparse" if self.chain_order == "sparse" else "oneway")
                                         if use_order else "cyclic")
            self.stats["order_retries"] = self.order_retries
        if out == "numpy":
            return result if xp is np else xp.asnumpy(result)
        return result
