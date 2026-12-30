"""Map Kwant callback outputs to the existing per-device scatter tables."""
from collections import Counter
from collections.abc import Mapping
from copy import copy

import kwant
import numpy as np
from scipy import sparse

from . import routing
from .compiled import _device
from .expressions import point_key, same_point, same_value, trace_entries
from .observables import _Deltas, _layout
from .surface import _balanced_chunk, _to_backend_array


def _point(shared, columns, i):
    point = dict(shared)
    for name, column in columns.items():
        value = column[i]
        point[name] = value.get()[()] if hasattr(value, "__cuda_array_interface__") else value
    return point


def _columns(values, shifts):
    if not isinstance(values, Mapping):
        raise ValueError("device_params must be a mapping")
    cols = {}
    count = None
    for k, v in values.items():
        if not isinstance(v, (list, tuple, np.ndarray)):
            if not hasattr(v, "__dlpack__"):
                raise ValueError(f"Expected a device axis for {k!r}")
            if v.__dlpack_device__()[0] == 1:
                v = np.from_dlpack(v)
            else:
                import cupy as cp
                v = _to_backend_array(v, cp)
        if getattr(v, "ndim", 1) == 0 or not len(v):
            raise ValueError(f"Expected a nonempty device axis for {k!r}")
        if count is not None and count != len(v):
            raise ValueError("All device_params must have the same first axis")
        count = len(v)
        cols[k] = v
    if cols and shifts is not None and (not getattr(shifts, "ndim", 0) or len(shifts) != count):
        raise ValueError("First axis of onsite_deltas must agree with device_params")
    return count, cols


def _frozen(system, h, norb):
    """Keep the graph and leads. Supply the constant part to each solver."""
    def submatrix(args=(), *, params=None, sparse=False, return_norb=False):
        a = h.tocoo() if sparse else h.toarray()
        return (a, norb, norb) if return_norb else a
    fixed = copy(system)
    fixed.parameters = frozenset()
    fixed.hamiltonian_submatrix = submatrix
    return fixed


class _Assembly:
    def __init__(self, scan, shared, cols, delta, check, numeric):
        system = scan.system
        norb = _layout(system)
        if norb is None:
            _, counts = _device(system, _point(shared, cols, 0), scan.check)
            norb = np.asarray(counts, int)
        offsets = np.r_[0, np.cumsum(norb)]
        # Kwant assembles the constant part. Only trace variable callbacks.
        base = copy(system)
        base.onsites, base.hoppings = list(system.onsites), list(system.hoppings)
        blocks = []
        for terms in (base.onsites, base.hoppings):
            for k, (_, names) in enumerate(terms):
                if not names or cols.keys().isdisjoint(names):
                    continue
                i, j = ((k, k) if terms is base.onsites
                        else (system.graph.tail(k), system.graph.head(k)))
                blocks.append((i, j))
                terms[k] = np.zeros((norb[i], norb[j])), None
        h, _ = _device(base, shared, scan.check)
        n = h.shape[0]
        keys = []
        self.onsite = 0
        for i, j in blocks:
            r = range(offsets[i], offsets[i+1])
            c = range(offsets[j], offsets[j+1])
            keys.extend(a*n + b for a in r for b in c)
            if i != j:
                keys.extend(b*n + a for b in c for a in r)
            else:  # All onsite blocks precede the hoppings.
                self.onsite = len(keys)
        keys = np.asarray(keys, int)
        self.rows, self.cols = divmod(keys, n)
        # One-based indices survive packing, including zero reference bonds.
        extra = delta.rows*n + delta.cols
        keys = np.r_[keys, np.setdiff1d(extra, keys)]
        order = keys.argsort()
        self.shifts = order[np.searchsorted(keys[order], extra)]
        self.index = sparse.csr_matrix((np.arange(1, len(keys)+1), divmod(keys, n)), h.shape)
        self.sparse_bytes = 32 * (self.index.nnz + h.nnz)
        if self.onsite:
            ids = self.index[self.cols[:self.onsite], self.rows[:self.onsite]]
            self.adjoint = np.asarray(ids).ravel()-1
        self.program = None
        self.reason = None
        if scan.compile and not numeric:
            self.reason = "Python device parameters"
        elif scan.compile:
            try:
                self.program = trace_entries(system, shared, cols,
                    [(i, j, norb[i], norb[j]) for i, j in blocks])
            except (kwant.UserCodeError, TypeError, ValueError, IndexError, AttributeError) as exc:
                self.reason = str(exc)
        fixed = _frozen(system, h, norb)
        fixed._entry_map = self.index
        self.scan = type(scan)(fixed, check_hermiticity=scan.check and check, precision=scan.precision)

    def values(self, scan, shared, cols, delta, sl, xp, finite):
        batch = sl.stop - sl.start
        real = (self.program is not None and self.program.real and
                (delta.values is None or (delta.values.dtype.kind != "c"
                 and not np.any(np.imag(delta.coef)))))
        out = xp.zeros((batch, self.index.nnz), dtype=float if real else complex)
        if self.program is None:
            rows = np.empty((batch, len(self.rows)), complex)
            for i, row in enumerate(rows, sl.start):
                h, _ = _device(scan.system, _point(shared, cols, i), scan.check)
                row[:] = np.asarray(h[self.rows, self.cols]).ravel()
            out[:, :len(self.rows)] = xp.asarray(rows)
        else:
            inputs = {k: _to_backend_array(v[sl], xp) for k, v in cols.items()}
            self.program.evaluate(inputs, out, xp)
            valid = xp.isfinite(out).all()
            if finite:
                for col in inputs.values():
                    if col.dtype.kind in "fc":
                        valid &= xp.isfinite(col).all()
            if not bool(valid):
                raise ValueError("Nonfinite device Hamiltonian")
            if scan.check and self.onsite:
                a = out[:, :self.onsite]
                b = out[:, xp.asarray(self.adjoint)]
                if bool(xp.any(xp.abs(a-b.conj()).max(axis=1) >
                               1.e-13 * xp.abs(out).max(axis=1) + 1.e-300)):
                    raise ValueError("System Hamiltonian is not Hermitian")
        if delta.values is not None:
            shifts = xp.asarray(delta.values[sl])[:, xp.asarray(delta.src)]
            factor = xp.asarray(np.real(delta.coef) if real else delta.coef)
            out[:, xp.asarray(self.shifts)] += shifts * factor
        return out


def batch(scan, es, points, device_params, shifts, sites, term, out, check, finite,
          chunk_bytes, precision):
    import kwantgpu
    if shifts is None and (sites is not None or term is not None):
        raise ValueError("sites and matrix_term require onsite_deltas")
    if chunk_bytes is not None and chunk_bytes < 1:
        raise ValueError("chunk_bytes must be positive")
    if shifts is not None and not hasattr(shifts, "ndim"):
        shifts = _to_backend_array(shifts, np)
    count, cols = _columns(device_params, shifts)
    leads = set().union(*(lead.parameters for lead in scan.system.leads))
    names = leads.union(scan.system.parameters)
    for p in points:
        if p.keys() & cols.keys():
            raise ValueError(f"Names in both params and device_params: {sorted(p.keys() & cols.keys())}")
        supplied = p.keys() | cols.keys()
        if supplied != names:
            raise ValueError(f"Missing parameters {sorted(names-supplied)}, unknown {sorted(supplied-names)}")
    options = dict(sites=sites, matrix_term=term, out=out, check_hermiticity=check,
                   check_finite=finite, chunk_bytes=chunk_bytes, precision=precision)
    if not cols:
        return scan.batch_devices(es, params=points, onsite_deltas=shifts, **options)
    xp = np
    if kwantgpu._use_gpu(scan.system, count*len(points), specialized=True):
        import cupy as xp
    elif out == "cupy":
        raise RuntimeError("out='cupy' requires a CUDA backend")
    check = scan.check if check is None else bool(check)
    fixed = {k: v[0] for k, v in cols.items() if isinstance(v, (list, tuple))
             and all(same_value(x, v[0]) for x in v)}
    if fixed:
        points = [dict(p, **fixed) for p in points]
        cols = {k: v for k, v in cols.items() if k not in fixed}
    result_xp = np if out == "numpy" else xp
    answers = []
    totals = Counter()

    def record(stats):
        totals.update({k: v for k, v in stats.items() if k.endswith(("_retries", "fallbacks"))})

    varying_leads = not leads.isdisjoint(cols)
    if cols and not varying_leads:
        layout = _layout(scan.system)
        if shifts is not None and layout is None:
            _, layout = _device(scan.system, _point(points[0], cols, 0), scan.check)
            layout = np.asarray(layout)
        delta = _Deltas(np if isinstance(shifts, np.ndarray) else xp, layout,
                        shifts, sites, term, check, finite)
        numeric = all(hasattr(v, "dtype") and v.dtype.kind in "biufc" for v in cols.values())
        if numeric:
            schema = tuple((k, v.shape[1:], v.dtype) for k, v in sorted(cols.items()))
            schema = schema, check, delta.rows.tobytes(), delta.cols.tobytes()
    # Reuse each device Hamiltonian for a sweep over energies alone.
    sweep = (len(es) > 1 and cols and not varying_leads
             and all(same_point(p, points[0]) for p in points[1:]))
    jobs = [(es, points[0])] if sweep else zip(es, points)
    for m, (energy, shared) in enumerate(jobs):
        if not cols:
            with routing.subset(0, m, copies=count if shifts is None else 1):
                answer = scan.batch_devices(energy, params=shared, onsite_deltas=shifts, **options)
            answers.append(answer if shifts is not None else result_xp.repeat(answer, count, axis=0))
            record(scan.stats)
            continue
        if varying_leads:
            rows = []
            for i in range(count):
                point = _point(shared, cols, i)
                with routing.subset(i, m):
                    rows.append(scan.batch_devices(
                        energy, params=point, onsite_deltas=None if shifts is None else shifts[i:i+1],
                        **options)[0])
                record(scan.stats)
            answers.append(result_xp.stack(rows))
            scan.stats.update(compiled=False, compile_reason="varying lead parameters")
            continue
        key = point_key(shared) if numeric else None
        if key is not None:
            key = key, schema
        if key is None or scan._device_batch is None or scan._device_batch[0] != key:
            scan._device_batch = key, _Assembly(scan, shared, cols, delta, check, numeric)
        assembly = scan._device_batch[1]
        budget = chunk_bytes or (256 << 20 if xp is np else
                                 routing.chain_budget(xp.cuda.runtime.memGetInfo()[0], precision))
        work = assembly.sparse_bytes * (len(es) if sweep else 1)
        if delta.values is not None:
            work += delta.values[0].nbytes
        if assembly.program is not None:
            work += assembly.program.work + sum(v[0].nbytes for v in cols.values())
        chunk = _balanced_chunk(count, int(budget) // max(1, 2*work))
        pieces = []
        for start in range(0, count, chunk):
            sl = slice(start, min(start + chunk, count))
            values = assembly.values(scan, shared, cols, delta, sl, xp, finite)
            with routing.subset(start, m):
                pieces.append(assembly.scan.batch_devices(
                    energy, params={k: shared[k] for k in leads}, onsite_deltas=values,
                    out=out, check_finite=finite, precision=precision,
                    chunk_bytes=max(1, int(budget) - values.nbytes)))
            record(assembly.scan.stats)
        answers.append(pieces[0] if len(pieces) == 1 else result_xp.concatenate(pieces))
        scan.stats = dict(assembly.scan.stats, compiled=assembly.program is not None,
                          compile_reason=assembly.reason, delta_mode="entries")
    scan.stats.update(totals, devices=count, param_points=len(es), points=count*len(es))
    if sweep:
        return answers[0]
    if len(answers) == 1:
        return answers[0][:, None]
    return result_xp.stack(answers, axis=1)


def stock_batch(scan, es, points, values, sites, term, check, finite):
    """CPU fallback for systems without a compact chain."""
    from .cudss_batch import transmissions_from_smatrix
    from .quadtree import perturbed_system

    entries = getattr(scan.system, "_entry_map", None)
    columns = []
    for e, p in zip(es, points):
        h, counts = _device(scan.system, p, scan.check)
        norb = np.asarray(counts)
        if entries is not None:
            systems = (perturbed_system(scan.system, norb, row, "entries", None, None, p)
                       for row in _to_backend_array(values, np))
        else:
            delta = _Deltas(np, norb, values, sites, term, check, finite)
            systems = (_frozen(scan.system, delta.add(h, i), norb) for i in range(delta.count))
        columns.append([transmissions_from_smatrix(kwant.smatrix(
            f, e, params=p, check_hermiticity=check)) for f in systems])
    scan.stats = dict(method="general", reduction="general", solver="kwant", backend="cpu")
    return np.stack(columns, axis=1)
