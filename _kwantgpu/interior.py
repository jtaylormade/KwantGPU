"""FP64 device solves for the open equations, with or without lead variables."""
from collections import defaultdict
from functools import lru_cache

import cupy as cp
import numpy as np

from . import cudss_batch as cu
from . import cudss_residual
from .compiled import _interfaces
from .observables import _geometry


@lru_cache(None)
def _power():
    return cp.RawKernel(r"""
    extern "C" __global__ void power(const double2* waves, double* result,
                                     long long batch_stride, int stride,
                                     int modes, int orbitals) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= orbitals) return;
        long long row = blockIdx.y;
        const double2* p = waves + row * batch_stride + i;
        double sum = 0.;
        for (int j = 0; j < modes; ++j, p += stride)
            sum += p->x * p->x + p->y * p->y;
        result[row * orbitals + i] += sum;
    }
    """, "power")


def accumulate(waves, out):
    """Sum the squared amplitudes without allocating an array per mode."""
    batch, n = out.shape
    _power()(((n + 255)//256, batch), (256,),
             (waves, out, np.int64(waves.strides[0]//16), np.int32(waves.strides[1]//16),
              np.int32(waves.shape[1]), np.int32(n)))


class _Group:
    """One CSR union and compact source block per compatible sweep group."""

    def __init__(self, system, norb, equations, delta, kind):
        first = equations[0]
        self.green = kind == "greens_function"
        self.n = first.n
        widths = [eq.rhs.shape[1] for eq in equations]
        self.size, self.width = first.rhs.shape[0], max(widths)
        self.widths = None if min(widths) == self.width else cp.asarray(widths)
        self.equations = equations
        self.keep = cp.asarray(first.keep)
        self.contact = None
        if norb is not None and norb.sum() == self.n:
            interfaces = _interfaces(system, np.r_[0, np.cumsum(norb)])
            self.contact = np.unique(np.concatenate(interfaces))
        self.source = np.unique(np.concatenate([eq.rhs.indices for eq in equations]))
        self.source_g = cp.asarray(self.source)

        def stack(items, rows, columns):
            if self.widths is None:
                return cp.asarray(np.stack(items))
            packed = np.zeros((len(items), rows, columns), complex)
            for out, item in zip(packed, items):
                out[:item.shape[0], :item.shape[1]] = item
            return cp.asarray(packed)

        self.rhs = stack([eq.rhs[self.source].toarray().T for eq in equations],
                         self.width, len(self.source))
        self.prop = None
        self.scattering = None
        if first.scattering is not None:
            contacts = first.scattering[0]
            project = stack([eq.scattering[1].T for eq in equations], len(contacts), self.width)
            offset = stack([eq.scattering[2].T for eq in equations], self.width, self.width)
            self.scattering = cp.asarray(contacts), project, offset
        if first.propagating is not None and len(first.propagating) == self.width:
            self.prop = cp.asarray(np.stack([eq.propagating for eq in equations]))
        keys = [cu._csr_combined_keys(eq.lhs.indptr, eq.lhs.indices, self.size)
                for eq in equations]
        shift = delta.rows * self.size + delta.cols
        same = not shift.size and all(np.array_equal(keys[0], k) for k in keys[1:])
        self.keys = keys[0] if same else np.unique(np.concatenate(keys + [shift]))
        self.shift = cp.asarray(np.searchsorted(self.keys, shift))
        rows, cols = divmod(self.keys, self.size)
        if max(self.size, len(cols)) >= 2**31:
            raise OverflowError("cuDSS requires a 32-bit CSR index layout")
        self.indptr = np.r_[0, np.cumsum(np.bincount(rows, minlength=self.size))].astype('i')
        self.indices = cols.astype('i')
        self.indptr_g = cp.asarray(self.indptr)
        self.indices_g = cp.asarray(self.indices)
        if same:
            base = np.stack([eq.lhs.data for eq in equations])
        else:
            base = np.zeros((len(keys), len(cols)), complex)
            for row, eq, k in zip(base, equations, keys):
                row[np.searchsorted(self.keys, k)] = eq.lhs.data
        self.base = cp.asarray(base)
        self.real = False
        if self.contact is not None and not self.green:
            held = np.ones(self.size, bool)
            held[:self.n] = False
            held[self.contact] = True
            imag = np.any(base.imag, axis=0)
            self.real = bool(np.all(held[rows[imag]] & held[cols[imag]]))
        self.solver = self.plan = None

    def values(self, points, delta, devices):
        data = self.base[points]
        if self.shift.size:
            entries = delta.values[devices[:, None], cp.asarray(delta.src)]
            data[:, self.shift] += entries * cp.asarray(delta.coef)
        return data

    def residual(self, data, x, b):
        return cudss_residual.relative(data, self.indptr_g, self.indices_g, x, b)

    def shape(self, kind):
        if kind == "wave_function":
            return self.width, self.n
        return self.equations[0].shape(kind)

    def validate(self, points, x, defect, bad, column=0):
        bad |= ~(defect <= cudss_residual.LIMIT)
        if self.scattering is not None:
            rows, project, offset = self.scattering
            s = x[:, :, rows] @ project[points] + offset[points, column:column + x.shape[1]]
        elif self.prop is not None:
            # Column flux in all outgoing propagating channels must be one.
            s = cp.take_along_axis(x, self.prop[points, None, :], axis=2)
        else:
            return bad
        flux = cp.sum(cp.abs(s)**2, axis=2)
        expected = 1
        if self.widths is not None:
            expected = cp.arange(column, column+x.shape[1]) < self.widths[points, None]
        bad |= ~(cp.abs(flux - expected).max(axis=1) <= cu._FP64_UNITARITY_TOL)
        return bad

    def direct(self, kind, data, points, budget, *, retry=False):
        """Factor once and replace only the column-major RHS between solves."""
        count = len(points)
        width = min(self.width, max(1, budget // (count * self.size * 16 * 5)))
        if retry:
            session = cu._Session(cu._cudss(), cp, self.indptr_g, self.indices_g,
                                  self.size, len(self.indices), width, np.complex128,
                                  count, matching=True, ir_steps=6)
        else:
            if self.solver is None:
                self.solver = cu.BatchedCUDSS(self.indptr, self.indices, ir_steps=1)
            session = self.solver._session(count, width)
        try:
            # _Session binds cuDSS to the null stream. Order uploads and
            # reuses explicitly for nonblocking callers (including DLPack).
            stream = cp.cuda.get_current_stream()
            session.vals[:] = data
            if stream.ptr:
                stream.synchronize()
            session.factor(count)
            defect = cp.zeros(count)
            bad = cp.zeros(count, dtype=bool)
            shape = self.shape(kind)
            result = cp.zeros((count, *shape), float if kind == "ldos" else complex)
            for j in range(0, self.width, width):
                k = min(self.width - j, width)
                session.rhs.fill(0)
                session.rhs[:, :k, self.source_g] = self.rhs[points, j:j + k]
                if stream.ptr:
                    stream.synchronize()
                session.solve_only(count)
                x = session.x
                defect = cp.maximum(defect, self.residual(data, x, session.rhs))
                self.validate(points, x[:, :k], defect, bad, j)
                if kind == "ldos":
                    accumulate(x[:, :k], result)
                elif kind == "wave_function":
                    result[:, j:j + k] = x[:, :k, :self.n]
                else:
                    result[:, :, j:j + k] = x[:, :k, self.keep].swapaxes(1, 2)
            if kind == "ldos":
                result *= 0.5 / np.pi
            return result, defect, bad
        finally:
            if retry:
                session.close()


def _candidates(system, group, count, kind, prepared):
    """H100 controls include recovery, verification and transfer to NumPy."""
    two = len(system.leads) == 2
    planar = len(getattr(system.sites[0], "pos", ())) == 2
    width = len(group.contact) // 2
    # With one fresh assembly the chain avoids both symbolic sparse analysis
    # and construction of a tree. A repeated, short Scan amortizes analysis.
    if count > 1:
        if kind == "greens_function":
            if prepared and group.n <= 512:
                return ()
            if prepared and two and planar and (width >= 64 or count > 8 and width >= 48):
                return ("quadtree", "chain")
        else:
            # The small cuDSS batch maximum can precede a second, higher
            # one on the tree. Even small batches of wide strips amortize
            # gathering the real separator matrices.
            if group.n <= 512 or count <= 8 and group.n < 8192:
                return ()
            if not planar and width >= 128:
                return ()
            # Thin, low-degree lattices can still have cheap chain slices.
            thin = two and width <= 32 and len(group.indices) < 4.5 * group.n
            if planar and not thin:
                return ("quadtree", "chain") if two else ("quadtree",)
    if two:
        return ("chain", "quadtree") if planar else ("chain",)
    return ("quadtree",) if planar else ()


def _plan(group, system, norb, count, kind, prepared):
    if group.contact is None or not len(group.contact) or not hasattr(system, "sites"):
        return None
    from .interior_reduction import Chain, Tree

    candidates = _candidates(system, group, count, kind, prepared)
    if not candidates:
        return None
    reuse = (not prepared and count == 1 and kind != "greens_function"
             and group.size == group.n and len(group.keys) < 2**21)
    if reuse:
        # Reassemble all numeric values and validate even the source layout
        # before reusing gather maps. A hopping can vanish as parameters vary.
        key = (cp.cuda.Device().id, group.n, candidates, group.keys.tobytes(),
               norb.tobytes(), group.contact.tobytes(), group.source.tobytes())
        if system in _geometry and _geometry[system][0] == key:
            return _geometry[system][1]
    if group.plan is None or group.plan.method not in candidates:
        group.plan = None
        for name in candidates:
            cls = Chain if name == "chain" else Tree
            try:
                group.plan = cls(group, system, norb)
            except (ValueError, AttributeError):
                continue
            break
    if reuse:
        _geometry.clear()
        _geometry[system] = (key, group.plan)
    return group.plan


def _run(group, kind, delta, devices, points, budget, stats, plan):
    data = group.values(points, delta, devices)
    if plan is None:
        try:
            result, defect, bad = group.direct(kind, data, points, budget)
        except Exception as exc:
            if not cudss_residual.ir_failed(exc):
                raise
            # No usable per-sample result from this batch. Retry individually.
            group.solver.close()
            shape = group.shape(kind)
            result = cp.empty((len(points), *shape), float if kind == "ldos" else complex)
            defect = cp.full(len(points), cp.inf)
            bad = cp.ones(len(points), dtype=bool)
    else:
        real = group.real and (delta.values is None or
                               (delta.values.dtype.kind != 'c' and not np.any(np.imag(delta.coef))))
        stats['real'] = real
        result, defect, bad = plan.solve(group, kind, data, points, real=real)
    bad |= ~cp.isfinite(result).reshape(len(points), -1).all(axis=1)
    record = cp.asnumpy(cp.stack((bad, defect)))
    peak = float(record[1].max())
    stats["initial_residual"] = max(stats["initial_residual"],
                                    peak if np.isfinite(peak) else np.inf)
    for i in np.flatnonzero(record[0]):
        stats["retries"] += 1
        stats.setdefault("retry_devices", []).append(int(devices[i]))
        if not record[1, i] <= cudss_residual.LIMIT:
            stats["residual_retries"] += 1
        if plan is None:
            stats["cudss_refinements"] += 1
        one = slice(i, i + 1)
        try:
            fixed, resid, failed = group.direct(kind, data[one], points[one], budget,
                                                retry=True)
            record[1, i] = float(resid[0])
            good = not bool(failed[0]) and bool(cp.isfinite(fixed).all())
        except Exception as exc:
            if not cudss_residual.ir_failed(exc):
                raise
            record[1, i] = np.inf
            good = False
        if good:
            result[i] = fixed[0]
        else:
            stats["cpu_retries"] += 1
            eq = group.equations[int(points[i])]
            value = eq.stock(kind, delta, int(devices[i]))
            result[i].fill(0)
            result[i, :len(value)] = cp.asarray(value)
            if not bool(cp.isfinite(result[i]).all()):
                raise ArithmeticError("Non-finite result from stock Kwant")
    peak = float(record[1].max())
    stats["residual"] = max(stats["residual"], peak if np.isfinite(peak) else np.inf)
    return result


def solve(system, norb, equations, kind, delta, out, chunk_bytes, cache, stats, prepared):
    """Bound workspace across the device × point product, including the reverse pass."""
    target = np if out == "numpy" else cp
    dtype = float if kind == "ldos" else complex
    from cupyx import empty_pinned

    def allocate(eq):
        shape = (delta.count, *eq.shape(kind))
        size = np.prod(shape) * np.dtype(dtype).itemsize
        # Even two wide-strip wave functions can exceed half a GiB.
        limit = 2**31 if kind == "wave_function" else 2**29
        if target is np and len(equations) == 1 and 2**20 <= size <= limit:
            try:
                return empty_pinned(shape, dtype=dtype)
            except Exception as exc:
                if not cu._is_oom(exc):
                    raise
        return target.empty(shape, dtype=dtype)

    # A complete GPU batch can be returned directly from _run. Delay output
    # allocation until the actual chunk size (including OOM recovery) is known.
    results = [None] * len(equations)

    def buffer(index):
        if results[index] is None:
            results[index] = allocate(equations[index])
        return results[index]

    stats.update(backend="cuda", method="closed", chunk_samples=0)
    groups = defaultdict(list)
    for i, eq in enumerate(equations):
        if not eq.rhs.shape[1]:
            buffer(i).fill(0)
        elif eq.original is not None:
            # An opening channel changes the source rank but not the
            # geometry. Share an analysis and zero-pad only within a bucket.
            groups["contact", eq.n, (eq.rhs.shape[1]-1)//32].append(i)
        else:
            groups[eq.rhs.shape, eq.n, eq.keep.tobytes() if kind == "greens_function"
                   else None].append(i)
    for ids in groups.values():
        key = tuple(ids)
        if key not in cache:
            cache[key] = _Group(system, norb, [equations[i] for i in ids], delta, kind)
        group = cache[key]
        total = delta.count * len(ids)
        plan = _plan(group, system, norb, total, kind, prepared)
        budget = chunk_bytes or min(6 * 2**30, cp.cuda.runtime.memGetInfo()[0] // 3)
        work = group.width * group.size
        if plan is not None and kind == "greens_function":
            work = group.width * plan.dim
        per = 16 * (17 * len(group.indices) + 5 * work)
        if plan is not None:
            per = plan.bytes + 16 * (len(group.indices) + 6 * work)
        chunk = int(min(total, 4096, max(1, budget // per)))
        stats.update(method="cudss" if plan is None else plan.method,
                     chunk_samples=chunk, chunk_bytes=budget)
        start = 0
        while start < total:
            stop = min(start + chunk, total)
            which, devices = np.divmod(np.arange(start, stop), delta.count)
            try:
                result = _run(group, kind, delta, cp.asarray(devices), cp.asarray(which),
                              budget, stats, plan)
            except Exception as exc:
                if not cu._is_oom(exc):
                    raise
                if group.solver is not None:
                    group.solver.close()
                if chunk > 1:
                    chunk = (chunk + 1) // 2
                    stats["chunk_samples"] = chunk
                    continue
                if plan is not None:
                    plan = None
                    stats["method"] = "cudss"
                    continue
                if budget > 5 * 16 * group.size:
                    budget //= 2
                    continue
                raise
            method = stats["method"]
            methods = stats.setdefault("methods", {})
            methods[method] = methods.get(method, 0) + stop - start
            if target is np and which[0] == which[-1]:
                dst = buffer(ids[which[0]])[devices[0]:devices[-1]+1]
                result[:, :dst.shape[1]].get(out=dst)
            elif target is cp and start == 0 and stop == total and len(ids) == 1:
                results[ids[0]] = result
            else:
                if target is np:
                    result = cp.asnumpy(result)
                for p in range(which[0], which[-1] + 1):
                    a = max(0, p * delta.count - start)
                    b = min(stop, (p + 1) * delta.count) - start
                    dst = buffer(ids[p])[devices[a]:devices[b - 1] + 1]
                    dst[:] = result[a:b, :dst.shape[1]]
            del result
            start = stop
    return results
